"""kernel-opt-impl round 2 (MLA kv_len block cut, on top of round 1) for mla_sparse_attn_sc_gather/decode.

Runs next to the frozen bench v4 files (bench.py / inputs.py / arm0.py) and the kernel-perf-
diagnosis diag.py, all unchanged; this file only imports them. The framework under test is
chosen by PYTHONPATH (Arm 0 = vllm-torchtpu 5d6a8c6e, candidate = 5d6a8c6e + the two files of
the candidate commit), so both arms call the same frozen `arm0.make_arm0` entry.

    Round 2 arms: arm0 (5d6a8c6e), r1 (d29258b), r2 (round 2 candidate).
    python3 opt_bench.py --mode time  --arm arm0|r1|r2 --rep R --out DIR [--profile]
    python3 opt_bench.py --mode numerics --arm arm0|cand --out DIR
    python3 opt_bench.py --mode aot --arm arm0|cand --out DIR      # LIBTPU dump flags set by caller
    python3 opt_bench.py --mode summarize --out DIR

time: one sweep (one rep) of the frozen bench v4 instrument (diag.build_loop = bench v4
build_loop): M in (2, 4, 8, 16), WARMUP 3 + 30 samples per M, per-call = (sample - t0)/16 with
t0 the intercept of this rep's T(M) fit. The job alternates arm0, cand, arm0b processes per
sweep, 3 sweeps; summarize pools the 3 reps per arm (90 samples) as bench v4 does.
"""

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

M_SWEEP = (2, 4, 8, 16)
M_PRIMARY = 16
WARMUP = 3
N_SAMPLES = 30
NUM_CASES = {"target": None, "live512x512": "live512x512", "live1536x512": "live1536x512"}


def _fw():
    import vllm_torchtpu
    p = pathlib.Path(vllm_torchtpu.__file__).resolve().parent
    f = {n: hashlib.sha256((p / n).read_bytes()).hexdigest() for n in (
        "kernels/mla/sparse/kernel.py", "kernels/mla/sparse/native_sc_gather.py")}
    return {"path": str(p), "sha256": f}


def _ctx(case_name="target"):
    import arm0
    import inputs
    devices = arm0.pick_dcp_devices()
    assert all(d.platform == "tpu" for d in devices) and len(devices) == 2, devices
    mesh = arm0.make_mesh(devices)
    nope_spec, rope_spec = arm0.cache_specs()
    case = inputs.TARGET if NUM_CASES[case_name] is None else inputs.PROBES[NUM_CASES[case_name]]
    c = inputs.make_case(case)
    fn = arm0.make_arm0(mesh, nope_spec, rope_spec, c["sm_scale"], c["k_scale"])
    d = inputs.to_device(c, mesh, nope_spec, rope_spec)
    return mesh, nope_spec, rope_spec, c, fn, d


def run_time(arm, rep, out, profile):
    import jax
    import diag
    jax_, fn, state, desc, _, _, cache_elems, devs = diag.setup("arm0", None)
    res = {"arm": arm, "rep": rep, "framework": _fw(), "workload": desc, "mesh_devices": devs}
    exe, counts = {}, {}
    for M in M_SWEEP:
        exe[M] = diag.build_loop(jax, fn, M).lower(state["caches"], state["inputs"],
                                                   state["acc"]).compile()
        counts[M] = diag.hlo_counts(exe[M].as_text(), cache_elems)
        c = counts[M]
        assert c["cache_copies"] == 0 and c["mla_custom_calls"] == M \
            and c["sc_gather_starts"] == 2 * M, (arm, M, c)
    names = counts[M_PRIMARY]["sc_gather_names"]
    want_atoms = arm in ("r1", "r2")
    assert any(n.endswith("_atoms") for n in names) == want_atoms, (arm, names)
    res["hlo_counts_by_M"] = counts

    def call(M):
        c, i, a = exe[M](state["caches"], state["inputs"], state["acc"])
        jax.block_until_ready((c, a))
        state["caches"], state["inputs"], state["acc"] = c, i, a

    raw = []
    for M in M_SWEEP:
        for _ in range(WARMUP):
            call(M)
        smp = []
        for _ in range(N_SAMPLES):
            t0 = time.perf_counter_ns()
            call(M)
            smp.append((time.perf_counter_ns() - t0) / 1e3)
        raw.append({"M": M, "samples_us": smp})
    res["raw"] = raw
    res["output_finite"] = bool(jax.numpy.isfinite(state["acc"][0].astype("float32")).all())
    if profile:
        try:
            tdir = pathlib.Path("/tmp/tpu_logs/profile") / f"{arm}_rep{rep}"
            jax.profiler.start_trace(str(tdir), create_perfetto_trace=True)
            for _ in range(2):
                call(M_PRIMARY)
            jax.profiler.stop_trace()
            res["profile"] = diag.parse_trace(tdir, M_PRIMARY, keep_timeline=False)
            os.system(f"mkdir -p '{out}/profile' && cp -a '{tdir}' '{out}/profile/'")
        except Exception as e:
            res["profile"] = {"error": repr(e)}
    (out / f"time_{arm}_rep{rep}.json").write_text(json.dumps(res, indent=1))
    meds = {r["M"]: statistics.median(r["samples_us"]) for r in raw}
    print(arm, rep, "MEDIANS", json.dumps(meds), "names", names, flush=True)


def run_numerics(arm, out):
    import jax
    import numpy as np
    res = {"arm": arm, "framework": _fw(), "cases": {}}
    for name in NUM_CASES:
        mesh, ns, rs, c, fn, d = _ctx(name)
        keys = ("ql_nope", "q_pe", "kv_c_normed", "k_pe", "kv_cache_nope", "kv_cache_rope",
                "local_topk_indices", "seq_lens", "block_tables", "query_start_loc",
                "request_distribution")
        n2, r2, o, l = jax.jit(fn)(*(d[k] for k in keys))
        o = np.asarray(jax.device_get(o)).astype(np.float32)
        l = np.asarray(jax.device_get(l)).astype(np.float32)
        np.save(out / f"num_{arm}_{name}_out.npy", o)
        np.save(out / f"num_{arm}_{name}_lse.npy", l)
        hc = [hashlib.sha256(np.asarray(jax.device_get(x)).tobytes()).hexdigest()
              for x in (n2, r2)]
        res["cases"][name] = {"live_per_rank": c["live_per_rank"], "seed": c["seed"],
                              "out_shape": list(o.shape), "lse_shape": list(l.shape),
                              "out_finite_where_lse_finite": bool(np.isfinite(
                                  o[np.isfinite(l)]).all()),
                              "cache_sha256": hc}
        print(arm, name, "NUMERICS", json.dumps(res["cases"][name])[:400], flush=True)
    (out / f"numerics_{arm}.json").write_text(json.dumps(res, indent=1))


def run_aot(arm, out):
    import jax
    mesh, ns, rs, c, fn, d = _ctx("target")
    keys = ("ql_nope", "q_pe", "kv_c_normed", "k_pe", "kv_cache_nope", "kv_cache_rope",
            "local_topk_indices", "seq_lens", "block_tables", "query_start_loc",
            "request_distribution")
    t = time.perf_counter()
    comp = jax.jit(fn, donate_argnums=(4, 5)).lower(*(d[k] for k in keys)).compile()
    txt = comp.as_text()
    (out / f"aot_{arm}_hlo.txt").write_text(txt)
    import re
    calls = []
    for line in txt.splitlines():
        if "custom_call_target=" not in line:
            continue
        kn = re.search(r'kernel_name\\?"?\s*[:=]\s*\\?"([A-Za-z0-9_.\-]+)', line)
        vm = re.search(r'vmem_limit_bytes\\?"?\s*[:=]\s*\\?"?(\d+)', line)
        sc = re.search(r"used_scoped_memory_configs=\{([^}]*)\}", line)
        calls.append({"kernel_name": kn.group(1) if kn else None,
                      "vmem_limit_bytes": int(vm.group(1)) if vm else None,
                      "used_scoped_memory": sc.group(1)[:400] if sc else None})
    ma = comp.memory_analysis()
    res = {"arm": arm, "framework": _fw(), "compile_s": time.perf_counter() - t,
           "custom_calls": calls,
           "memory_analysis": {k: getattr(ma, k, None) for k in (
               "temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes",
               "alias_size_in_bytes", "peak_memory_in_bytes")} if ma is not None else None}
    (out / f"aot_{arm}.json").write_text(json.dumps(res, indent=1, default=str))
    print(arm, "AOT", json.dumps(res, default=str)[:3000], flush=True)


def _fit(ms, ts):
    n = len(ms)
    mx, mt = sum(ms) / n, sum(ts) / n
    sxx = sum((m - mx) ** 2 for m in ms)
    t1 = sum((m - mx) * (t - mt) for m, t in zip(ms, ts)) / sxx
    return {"t0_us": mt - t1 * mx, "t1_us": t1}


def _pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(out):
    import numpy as np
    S = {"estimator": f"per-call = (sample - t0 of that rep's T(M) fit)/{M_PRIMARY}, "
                      f"M sweep {M_SWEEP}, WARMUP {WARMUP} + {N_SAMPLES}, pooled over reps"}
    arms = {}
    for p in sorted(out.glob("time_*_rep*.json")):
        d = json.loads(p.read_text())
        a = arms.setdefault(d["arm"], {"per_call": [], "t1": [], "reps": {}, "profile": []})
        meds = {r["M"]: statistics.median(r["samples_us"]) for r in d["raw"]}
        f = _fit(list(meds), list(meds.values()))
        pc = [(s - f["t0_us"]) / M_PRIMARY for r in d["raw"] if r["M"] == M_PRIMARY
              for s in r["samples_us"]]
        a["per_call"] += pc
        a["t1"].append(f["t1_us"])
        a["reps"][d["rep"]] = {"fit": f, "median_us": statistics.median(pc),
                               "medians_by_M": meds, "finite": d["output_finite"],
                               "gather_names": d["hlo_counts_by_M"][str(M_PRIMARY)][
                                   "sc_gather_names"],
                               "fw_sha": d["framework"]["sha256"]}
        if "profile" in d:
            a["profile"].append({k: v.get("per_call") for k, v in
                                 (d["profile"].get("devices") or {}).items()})
    S["arms"] = {}
    for n, a in arms.items():
        S["arms"][n] = {"median_us": statistics.median(a["per_call"]),
                        "p90_us": _pct(a["per_call"], 0.9), "p10_us": _pct(a["per_call"], 0.1),
                        "n": len(a["per_call"]), "slope_t1_median_us": statistics.median(a["t1"]),
                        "slope_rel_range": (max(a["t1"]) - min(a["t1"]))
                        / statistics.median(a["t1"]),
                        "reps": a["reps"], "profile_per_call": a["profile"]}
    A = S["arms"]
    if "arm0" in A and "arm0b" in A:
        m0, mb = A["arm0"]["median_us"], A["arm0b"]["median_us"]
        S["aa_rel"] = abs(m0 - mb) / ((m0 + mb) / 2)
    for c in ("r1", "r2"):
        if "arm0" in A and c in A:
            S[f"{c}_vs_arm0_rel"] = A[c]["median_us"] / A["arm0"]["median_us"] - 1
    if "r1" in A and "r2" in A:
        S["r2_vs_r1_rel"] = A["r2"]["median_us"] / A["r1"]["median_us"] - 1
    num = {}
    for cand, name in [(c, n) for c in ("r1", "r2") for n in NUM_CASES]:
        f0, f1 = out / f"num_arm0_{name}_out.npy", out / f"num_{cand}_{name}_out.npy"
        if not (f0.is_file() and f1.is_file()):
            continue
        o0, o1 = np.load(f0), np.load(f1)
        l0 = np.load(out / f"num_arm0_{name}_lse.npy")
        l1 = np.load(out / f"num_{cand}_{name}_lse.npy")
        fin = np.isfinite(l0)
        same_inf = bool((np.isfinite(l0) == np.isfinite(l1)).all())
        rows = fin  # [tokens, heads]: compare out only where the rank owns live keys
        num[f"{cand}/{name}"] = {
            "out_max_abs_err": float(np.abs(o0[rows] - o1[rows]).max()) if rows.any() else 0.0,
            "lse_max_abs_err": float(np.abs(l0[fin] - l1[fin]).max()) if fin.any() else 0.0,
            "lse_inf_pattern_equal": same_inf,
            "out_bit_equal": bool(np.array_equal(o0[rows], o1[rows])),
            "cand_finite": bool(np.isfinite(o1[rows]).all()),
        }
    S["numerics"] = num
    for arm in ("arm0", "r1", "r2"):
        p = out / f"numerics_{arm}.json"
        if p.is_file():
            S.setdefault("numerics_meta", {})[arm] = json.loads(p.read_text())
        p = out / f"aot_{arm}.json"
        if p.is_file():
            S.setdefault("aot", {})[arm] = json.loads(p.read_text())
    p = out / "llo_audit_summary.json"
    if p.is_file():
        S["llo_audit"] = json.loads(p.read_text())
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    print("SUMMARY", json.dumps({k: S.get(k) for k in ("r1_vs_arm0_rel", "r2_vs_arm0_rel", "r2_vs_r1_rel", "numerics")}),
          {n: (a["median_us"], a["p90_us"], a["slope_t1_median_us"]) for n, a in A.items()},
          flush=True)


def audit(dump_root, out):
    import llo_audit
    res = {}
    for d in sorted(p for p in pathlib.Path(dump_root).iterdir() if p.is_dir()):
        files = [p for p in d.rglob("*") if p.is_file()]
        progs = []
        for p in files:
            if not p.name.endswith(("final_bundles.txt", "packed-bundles-post-ra.txt")):
                continue
            try:
                c = llo_audit.audit_llo_files(p).to_dict().get("candidate", {})
            except Exception as e:
                c = {"error": repr(e)}
            progs.append({"file": str(p.relative_to(d)), "bundles": c.get("bundles_total"),
                          "spill": c.get("spill_total"), "error": c.get("error")})
        res[d.name] = {"files": len(files), "sc_files": sum("/sc/" in str(p) for p in files),
                       "sc_names": sorted({p.name for p in files if "/sc/" in str(p)
                                           and "gather" in p.name})[:40],
                       "programs": sorted(progs, key=lambda x: -(x["spill"] or 0))[:40]}
    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    print("AUDIT", json.dumps({k: v["programs"][:6] for k, v in res.items()})[:4000], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=("time", "numerics", "aot", "summarize", "audit"))
    ap.add_argument("--arm", default="arm0")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--dump-root", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "time":
        run_time(a.arm, a.rep, out, a.profile)
    elif a.mode == "numerics":
        run_numerics(a.arm, out)
    elif a.mode == "aot":
        run_aot(a.arm, out)
    elif a.mode == "audit":
        audit(a.dump_root, out / "llo_audit_summary.json")
    else:
        summarize(out)


if __name__ == "__main__":
    main()
