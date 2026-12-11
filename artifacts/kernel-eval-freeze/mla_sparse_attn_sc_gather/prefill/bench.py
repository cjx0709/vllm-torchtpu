"""Frozen device benchmark: Arm 0 sparse MLA prefill (M1-M4, M6, A/A noise).

Run inside the Falcon job (see render_manifest.py):

    python3 bench.py --out "$OUT"

Timing scope: one full `sparse_mla_attention` entry call (KV write + 16 x
SparseCore gather + 16 x TensorCore MLA, the production per-layer unit).

Instrument (frozen):
- M1: every (arm, case, M) loop executable is AOT-compiled before any timing;
  compile seconds recorded. Per (arm, M, rep): WARMUP executions discarded,
  then N_SAMPLES timed executions.
- M2: `lax.fori_loop` over M entry calls. Loop carry = (nope cache, rope
  cache, q): each call consumes the caches the previous call wrote and the
  next ql_nope is the previous output `out[T,64,512]` (same shape/dtype), so
  no call can be hoisted and every call does production work. No
  `.at[].set` in the carry, no scalar reduction, single device. M sweep
  {2,4,8,16}; T(M) = t0 + t1*M by least squares. The HLO while body is
  checked for 16 gather + 16 MLA + 2 scatter custom calls (body x trip count).
  Empty-loop self check: same harness with `optimization_barrier(carry)` as
  the body; its slope must be sub-microsecond.
- M3: one host sync (`block_until_ready` on the real carried outputs) per
  executed loop, i.e. per sample of M calls; wall clock (perf_counter_ns).
- A/A: arms "A" and "B" are two independently compiled copies of the same
  Arm 0, interleaved per repeat (A,B,A,B,...). REPEATS full sweeps.
- Noise (frozen): max( |median_A - median_B| / mean(median_A, median_B),
  (max - min) / median of the per-repeat slopes t1 over both arms ).
  Estimator: per-call time = sample / M at M = 16, pooled over repeats.
  Stability threshold 0.03; above it the run is flagged unstable.
  Exclusion: only warmup executions; no outlier rejection.
- M6: same instrument on workload probes (fresh first chunk, half tokens).
- Device time: one profiler trace of the M=16 loop; per-kernel device time
  aggregated from the perfetto trace when available.
"""

import argparse
import gzip
import hashlib
import importlib.metadata as md
import json
import os
import pathlib
import platform
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

M_SWEEP = (2, 4, 8, 16)
M_PRIMARY = 16
WARMUP = 3
N_SAMPLES = 30
REPEATS = 3
ARMS = ("A", "B")
PROBE_M = 8
PROBE_SAMPLES = 20
STABILITY_THRESHOLD = 0.03
CALLS_PER_ENTRY = {"gather": 16, "mla": 16, "scatter": 2}


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _fit(ms, ts):
    n = len(ms)
    mx, mt = sum(ms) / n, sum(ts) / n
    sxx = sum((m - mx) ** 2 for m in ms)
    t1 = sum((m - mx) * (t - mt) for m, t in zip(ms, ts)) / sxx
    t0 = mt - t1 * mx
    res = [t - (t0 + t1 * m) for m, t in zip(ms, ts)]
    return {"t0_us": t0, "t1_us": t1,
            "max_abs_residual_us": max(abs(r) for r in res),
            "rel_rmse": (sum(r * r for r in res) / n) ** 0.5 / mt}


def _sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def runtime_info():
    import jax
    import vllm_torchtpu

    pkgs = {}
    for k in ["jax", "jaxlib", "libtpu", "torch", "torch-tpu", "vllm",
              "vllm-torchtpu", "numpy", "ml_dtypes"]:
        try:
            pkgs[k] = md.version(k)
        except Exception:
            pkgs[k] = None
    root = pathlib.Path(vllm_torchtpu.__file__).parent
    srcs = ["layers/core/attention_interface.py", "layers/adapter/attention.py",
            "kernels/mla/sparse/kernel.py", "kernels/mla/sparse/native_sc_gather.py",
            "kernels/mla/sparse/dsa_gather.py",
            "kernels/mla/sparse/native_sc_cache_layout.py",
            "kernels/mla/kv_cache_utils.py", "kernels/mla/scatter.py",
            "kernels/mla/scatter_utils.py", "kernels/mla/dispatch.py", "envs.py"]
    dev = jax.devices()[0]
    return {
        "python": platform.python_version(),
        "packages": pkgs,
        "vllm_torchtpu_file": vllm_torchtpu.__file__,
        "arm0_source_sha256": {s: _sha(root / s) for s in srcs},
        "bench_files_sha256": {p.name: _sha(p) for p in sorted(HERE.glob("*.py"))},
        "device": {"platform": dev.platform, "kind": dev.device_kind,
                   "id": dev.id, "num_devices": len(jax.devices())},
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("TPU_", "LIBTPU", "XLA_", "JAX_", "VLLM_"))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--skip-profile", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import jax
    import jax.numpy as jnp
    from jax import lax

    import arm0
    import inputs

    rt = runtime_info()
    (out / "runtime.json").write_text(json.dumps(rt, indent=2))
    print("runtime:", json.dumps(rt["packages"]), rt["device"], flush=True)
    assert rt["device"]["platform"] == "tpu", rt["device"]

    device = jax.devices()[0]
    mesh = arm0.make_mesh(device)
    nope_spec, rope_spec = arm0.cache_specs()
    spec_info = {
        "nope": {"layout": nope_spec.layout.value, "shape": list(nope_spec.shape),
                 "dtype": str(jnp.dtype(nope_spec.jax_dtype)),
                 "page_size": nope_spec.page_size, "head_dim": nope_spec.head_dim},
        "rope": {"layout": rope_spec.layout.value, "shape": list(rope_spec.shape),
                 "dtype": str(jnp.dtype(rope_spec.jax_dtype)),
                 "page_size": rope_spec.page_size, "head_dim": rope_spec.head_dim},
    }
    print("cache specs:", spec_info, flush=True)

    def build_loop(fn, M, empty=False):
        def run(nope, rope, ql_nope, q_pe, kv_c, k_pe, topk, sl, bt, qsl, rd):
            def body(_, c):
                nope_, rope_, q_ = c
                if empty:
                    return lax.optimization_barrier(c)
                n2, r2, o = fn(q_, q_pe, kv_c, k_pe, nope_, rope_, topk, sl, bt,
                               qsl, rd)
                return (n2, r2, o.astype(q_.dtype))
            return lax.fori_loop(0, M, body, (nope, rope, ql_nope))
        return jax.jit(run, donate_argnums=(0, 1, 2))

    def arg_tuple(d):
        return (d["kv_cache_nope"], d["kv_cache_rope"], d["ql_nope"], d["q_pe"],
                d["kv_c_normed"], d["k_pe"], d["topk_indices"], d["seq_lens"],
                d["block_tables"], d["query_start_loc"], d["request_distribution"])

    def hlo_ops(compiled_text):
        import re
        names = re.findall(r'custom_call_target="([^"]+)"', compiled_text)
        kern = re.findall(r'(?:kernel_name|name)\\?"?[:=]\s*\\?"([A-Za-z0-9_\-\.]+)', compiled_text)
        counts = {}
        for n in names:
            counts[n] = counts.get(n, 0) + 1
        tags = {"gather": 0, "mla": 0, "scatter": 0}
        for tag, pat in (("gather", "sc_native_sc_gather"), ("mla", "MLA-sparsecore"),
                         ("scatter", "_sparsecore_cache")):
            tags[tag] = compiled_text.count(pat)
        whiles = compiled_text.count(" while(")
        return {"custom_call_targets": counts, "kernel_name_hits": tags,
                "while_ops": whiles, "kernel_names_sample": sorted(set(kern))[:80]}

    results = {"instrument": {
        "m_sweep": M_SWEEP, "m_primary": M_PRIMARY, "warmup": WARMUP,
        "n_samples": N_SAMPLES, "repeats": REPEATS, "arms": ARMS,
        "stability_threshold": STABILITY_THRESHOLD,
        "noise_algorithm": "max(|medA-medB|/mean(medA,medB), (max-min)/median of per-repeat slopes)",
        "estimator": "per-call = sample_us / M at M=16, pooled over repeats",
        "timer": "perf_counter_ns around loop call + block_until_ready(outputs)",
    }, "cache_specs": spec_info}

    def run_case(case, ms, arms, repeats, n_samples, tag):
        case_np = inputs.make_case(case)
        desc = inputs.describe(case_np)
        print(tag, "workload:", desc, flush=True)
        fn = {arm: arm0.make_arm0(mesh, nope_spec, rope_spec, case_np["sm_scale"],
                                  case_np["k_scale"]) for arm in arms}
        state = {arm: arg_tuple(inputs.to_device(case_np, nope_spec, rope_spec,
                                                 device)) for arm in arms}
        exe, compile_s, ops = {}, {}, {}
        for arm in arms:
            for M in ms:
                t = time.perf_counter()
                lowered = build_loop(fn[arm], M).lower(*state[arm])
                comp = lowered.compile()
                compile_s[f"{arm}/M{M}"] = time.perf_counter() - t
                exe[(arm, M)] = comp
                if arm == arms[0] and M == ms[-1]:
                    txt = comp.as_text()
                    (out / f"{tag}_M{M}_compiled_hlo.txt").write_text(txt)
                    ops = hlo_ops(txt)
        print(tag, "compile_s:", compile_s, "ops:", ops["kernel_name_hits"], flush=True)

        def execute(arm, M):
            s = state[arm]
            t0 = time.perf_counter_ns()
            n2, r2, q2 = exe[(arm, M)](*s)
            jax.block_until_ready((n2, r2, q2))
            dt = (time.perf_counter_ns() - t0) / 1e3
            state[arm] = (n2, r2, q2) + s[3:]
            return dt

        raw = []
        for rep in range(repeats):
            for M in ms:
                for arm in arms:
                    for _ in range(WARMUP):
                        execute(arm, M)
                    samples = [execute(arm, M) for _ in range(n_samples)]
                    raw.append({"rep": rep, "arm": arm, "M": M, "samples_us": samples})
        q = state[arms[0]][2]
        finite = bool(jnp.isfinite(q.astype(jnp.float32)).all())
        return case_np, desc, compile_s, ops, raw, finite

    # ---- empty-loop self check ------------------------------------------
    case_np = inputs.make_case(inputs.TARGET)
    fn0 = arm0.make_arm0(mesh, nope_spec, rope_spec, case_np["sm_scale"], case_np["k_scale"])
    st = arg_tuple(inputs.to_device(case_np, nope_spec, rope_spec, device))
    empty_med = {}
    for M in M_SWEEP:
        ex = build_loop(fn0, M, empty=True).lower(*st).compile()
        ts = []
        for i in range(WARMUP + N_SAMPLES):
            t0 = time.perf_counter_ns()
            o = ex(*st)
            jax.block_until_ready(o)
            ts.append((time.perf_counter_ns() - t0) / 1e3)
            st = tuple(o) + st[3:]
        empty_med[M] = statistics.median(ts[WARMUP:])
    empty_fit = _fit(list(empty_med), list(empty_med.values()))
    results["empty_loop"] = {"median_us_by_M": empty_med, "fit": empty_fit,
                             "pass": abs(empty_fit["t1_us"]) < 1.0}
    print("empty loop:", results["empty_loop"], flush=True)
    del st, fn0

    # ---- target: M sweep x repeats x A/A ----------------------------------
    case_np, desc, compile_s, ops, raw, finite = run_case(
        inputs.TARGET, M_SWEEP, ARMS, REPEATS, N_SAMPLES, "target")
    hits = ops["kernel_name_hits"]
    slopes, per_call = {}, {arm: [] for arm in ARMS}
    for rep in range(REPEATS):
        for arm in ARMS:
            meds = {r["M"]: statistics.median(r["samples_us"]) for r in raw
                    if r["rep"] == rep and r["arm"] == arm}
            slopes[f"{arm}/rep{rep}"] = _fit(list(meds), list(meds.values()))
    for r in raw:
        if r["M"] == M_PRIMARY:
            per_call[r["arm"]] += [s / M_PRIMARY for s in r["samples_us"]]
    med = {arm: statistics.median(v) for arm, v in per_call.items()}
    aa = abs(med["A"] - med["B"]) / ((med["A"] + med["B"]) / 2)
    t1s = [v["t1_us"] for v in slopes.values()]
    slope_range = (max(t1s) - min(t1s)) / statistics.median(t1s)
    noise = max(aa, slope_range)
    pooled = per_call["A"] + per_call["B"]
    summary = {
        "arm0_median_us": med["A"],
        "arm0_p90_us": _pct(per_call["A"], 0.9),
        "arm0_p10_us": _pct(per_call["A"], 0.1),
        "arm0_n": len(per_call["A"]),
        "armB_median_us": med["B"],
        "armB_p90_us": _pct(per_call["B"], 0.9),
        "pooled_median_us": statistics.median(pooled),
        "pooled_p90_us": _pct(pooled, 0.9),
        "slope_t1_us_median": statistics.median(t1s),
        "slopes": slopes,
        "aa_rel_median_diff": aa,
        "slope_rel_range": slope_range,
        "noise_floor_relative": noise,
        "stable": noise <= STABILITY_THRESHOLD,
        "output_finite": finite,
        "compile_s": compile_s,
        "hlo_ops_M16": ops,
        "hlo_kernel_hits_expected_per_entry": CALLS_PER_ENTRY,
        "workload": desc,
    }
    results["target"] = summary
    (out / "raw_samples_target.json").write_text(json.dumps(raw))
    print("TARGET SUMMARY:", json.dumps({k: v for k, v in summary.items()
                                         if k not in ("slopes", "hlo_ops_M16")}),
          flush=True)

    # ---- M6 workload probes -----------------------------------------------
    if not a.skip_probes:
        results["probes"] = {}
        for name, case in inputs.PROBES.items():
            _, pdesc, pcomp, _, praw, pfin = run_case(
                case, (PROBE_M,), ("A",), 1, PROBE_SAMPLES, name)
            pc = [s / PROBE_M for s in praw[0]["samples_us"]]
            results["probes"][name] = {
                "M": PROBE_M, "median_us": statistics.median(pc),
                "p90_us": _pct(pc, 0.9), "workload": pdesc, "compile_s": pcomp,
                "samples_us": praw[0]["samples_us"], "output_finite": pfin}
            print("PROBE", name, results["probes"][name]["median_us"], flush=True)

    # ---- device-time profile ------------------------------------------------
    if not a.skip_profile:
        try:
            results["device_profile"] = profile(out, jax, inputs, arm0, mesh,
                                                nope_spec, rope_spec, build_loop,
                                                arg_tuple, device)
        except Exception as e:  # profiling is evidence, not the timing source
            results["device_profile"] = {"error": repr(e)}
        print("DEVICE PROFILE:", json.dumps(results["device_profile"])[:3000], flush=True)

    (out / "result.json").write_text(json.dumps(results, indent=2))
    print("DONE", flush=True)


def profile(out, jax, inputs, arm0, mesh, nope_spec, rope_spec, build_loop,
            arg_tuple, device):
    case_np = inputs.make_case(inputs.TARGET)
    fn = arm0.make_arm0(mesh, nope_spec, rope_spec, case_np["sm_scale"], case_np["k_scale"])
    st = arg_tuple(inputs.to_device(case_np, nope_spec, rope_spec, device))
    M, n_exec = M_PRIMARY, 3
    ex = build_loop(fn, M).lower(*st).compile()
    for _ in range(WARMUP):
        o = ex(*st)
        jax.block_until_ready(o)
        st = tuple(o) + st[3:]
    tdir = out / "xprof"
    jax.profiler.start_trace(str(tdir), create_perfetto_trace=True)
    for _ in range(n_exec):
        o = ex(*st)
        jax.block_until_ready(o)
        st = tuple(o) + st[3:]
    jax.profiler.stop_trace()
    files = sorted(tdir.rglob("*.json.gz"))
    res = {"trace_dir": "xprof", "files": [str(f.relative_to(out)) for f in tdir.rglob("*") if f.is_file()],
           "calls_profiled": M * n_exec}
    if not files:
        res["error"] = "no perfetto trace"
        return res
    with gzip.open(files[0], "rt") as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    pname, tname = {}, {}
    for e in ev:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pname[e["pid"]] = e["args"].get("name", "")
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tname[(e["pid"], e.get("tid"))] = e["args"].get("name", "")
    agg = {}
    for e in ev:
        if e.get("ph") != "X":
            continue
        p = pname.get(e.get("pid"), "")
        if "TPU" not in p and "/device" not in p:
            continue
        th = tname.get((e.get("pid"), e.get("tid")), "")
        args = e.get("args") or {}
        label = e.get("name", "")
        for k in ("long_name", "tf_op", "hlo_op", "kernel_name"):
            if k in args:
                label += " | " + str(args[k])[:200]
        key = (p, th, label)
        a = agg.setdefault(key, [0, 0.0])
        a[0] += 1
        a[1] += float(e.get("dur", 0.0))
    rows = sorted(({"process": k[0], "thread": k[1], "name": k[2], "count": v[0],
                    "total_us": v[1]} for k, v in agg.items()),
                  key=lambda r: -r["total_us"])
    calls = M * n_exec
    # Count each kernel once: prefer the "XLA Ops" line of each device process.
    op_rows = [r for r in rows if r["thread"] == "XLA Ops"] or rows
    def total(sub):
        return sum(r["total_us"] for r in op_rows if sub in r["name"])
    def count(sub):
        return sum(r["count"] for r in op_rows if sub in r["name"])
    res.update({
        "process_names": sorted(set(pname.values())),
        "top_ops": rows[:60],
        "per_entry_call_us": {
            "MLA-sparsecore": total("MLA-sparsecore") / calls,
            "sc_native_sc_gather": total("sc_native_sc_gather") / calls,
            "scatter_sparsecore_cache": total("_sparsecore_cache") / calls,
        },
        "per_entry_call_counts": {
            "MLA-sparsecore": count("MLA-sparsecore") / calls,
            "sc_native_sc_gather": count("sc_native_sc_gather") / calls,
            "scatter_sparsecore_cache": count("_sparsecore_cache") / calls,
        },
    })
    return res


if __name__ == "__main__":
    main()
