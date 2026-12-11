"""kernel-perf-diagnosis for mla_sparse_attn_sc_gather / prefill (round 0, no design).

Runs next to the frozen bench v1 files (bench.py / inputs.py / arm0.py are
imported or copied unchanged; nothing here edits them). Two modes:

    python3 diag.py --mode arm  --arm <name> --out DIR   # one arm, own process
    python3 diag.py --mode deep --out DIR                # Arm 0 timeline + counters

Arms (diagnostic only, never delivered; numerics not checked):
  arm0         unchanged incumbent (frozen arm0.make_arm0), in-job reference
  kvlen1       topk keeps column 0, rest -1 (kv_len = 1 for every token)
  same_page    every topk entry j -> position j % 1024 (one page, valid, 2x dup)
  topk1024     topk width 1024 (first 1024 entries, all valid)
  mla_only     chunk 0 gathers, chunks 1..15 reuse its buffers (MLA work kept)
  gather_only  the 16 MLA pallas_calls replaced by optimization_barrier(q, kv)
  <other name> unchanged workload; the caller sets an env switch for it
               (e.g. chunk128: TPU_SPARSE_MLA_CHUNK_TOKENS=128)

Timing instrument copies the frozen bench: lax.fori_loop over M entry calls,
carry = (nope cache, rope cache, q = previous out), AOT compile before timing,
WARMUP 3, N 30 per (rep, M), M in (2,4,8,16), 3 repeats, per-call = sample/16.
"""

import argparse
import gzip
import json
import os
import pathlib
import statistics
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

M_SWEEP = (2, 4, 8, 16)
M_PRIMARY = 16
WARMUP = 3
N_SAMPLES = 30
REPEATS = 3


def _pct(xs, q):
    xs = sorted(xs)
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
    return {"t0_us": t0, "t1_us": t1, "max_abs_residual_us": max(abs(r) for r in res)}


# --------------------------------------------------------------------------
# Arm definitions
# --------------------------------------------------------------------------

def make_case_np(arm):
    import numpy as np
    import inputs

    c = inputs.make_case(inputs.TARGET)
    tk = c["topk_indices"]
    if arm == "kvlen1":
        tk = tk.copy()
        tk[:, 1:] = -1
    elif arm == "same_page":
        T, K = tk.shape
        tk = np.broadcast_to((np.arange(K, dtype=np.int32) % 1024)[None], (T, K)).copy()
    elif arm == "topk1024":
        tk = np.ascontiguousarray(tk[:, :1024])
    c["topk_indices"] = tk
    return c


def apply_patch(arm):
    """Trace-time patches; frozen files and framework files stay untouched."""
    if arm == "mla_only":
        from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as g

        orig = g.dsa_gather_native_sc
        memo = {}

        def patched(nope_cache, rope_cache, indices, **kw):
            key = id(nope_cache)
            hit = memo.get(key)
            if hit is not None and hit[0] is nope_cache and hit[1] == indices.shape:
                return hit[2]
            res = orig(nope_cache, rope_cache, indices, **kw)
            memo.clear()
            memo[key] = (nope_cache, indices.shape, res)
            return res

        g.dsa_gather_native_sc = patched
        return "native_sc_gather.dsa_gather_native_sc memoised per cache tracer"
    if arm == "gather_only":
        import jax.experimental.pallas as pl
        from jax import lax

        orig = pl.pallas_call

        def patched(body, *a, name=None, **kw):
            if name and name.startswith("MLA-"):
                def fake(*args):
                    # 3 scalar prefetches, then q, gathered nope, gathered rope.
                    return lax.optimization_barrier(tuple(args[3:6]))[0]
                return fake
            return orig(body, *a, name=name, **kw)

        pl.pallas_call = patched
        return "pallas_call(name='MLA-*') -> optimization_barrier(q, nope, rope)[0]"
    return None


# --------------------------------------------------------------------------
# Trace parsing
# --------------------------------------------------------------------------

def _union(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _len(iv):
    return sum(e - s for s, e in iv)


def _inter(a, b):
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def _cat(name):
    if name.startswith("MLA-sparsecore"):
        return "mla"
    if "sc_native_sc_gather" in name:
        return "gather_tc"
    if "sparsecore_cache" in name or name.startswith("scatter"):
        return "scatter"
    return "glue"


def parse_trace(tdir, calls_per_module):
    files = sorted(pathlib.Path(tdir).rglob("perfetto_trace.json.gz")) or sorted(
        pathlib.Path(tdir).rglob("*.trace.json.gz"))
    if not files:
        return {"error": "no trace json"}
    with gzip.open(files[0], "rt") as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    pname, tname = {}, {}
    for e in ev:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pname[e["pid"]] = e["args"].get("name", "")
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tname[(e["pid"], e.get("tid"))] = e["args"].get("name", "")
    mods, tc, sc, mla_label_hits = [], [], {}, {}
    for e in ev:
        if e.get("ph") != "X":
            continue
        p = pname.get(e.get("pid"), "")
        th = tname.get((e.get("pid"), e.get("tid")), "")
        s, d = float(e["ts"]), float(e.get("dur", 0.0))
        name = e.get("name", "")
        args = e.get("args") or {}
        if p == "/device:TPU:0" and th == "XLA Modules":
            mods.append((s, s + d, name))
        elif p == "/device:TPU:0" and th == "XLA Ops":
            label = name + " | " + str(args.get("long_name", ""))
            if "MLA-sparsecore" in label:
                mla_label_hits[name] = mla_label_hits.get(name, 0) + 1
            tc.append((s, s + d, name))
        elif p.startswith("/device:TPU:0 SparseCore") and th == "Sparse Core Ops":
            sc.setdefault(p, []).append((s, s + d, name))
    mods.sort()
    run_mods = [m for m in mods if m[2].startswith("jit_run")] or mods
    res = {"trace_file": str(files[0].name), "num_modules": len(run_mods),
           "mla_label_hits_by_event_name": mla_label_hits}
    per = []
    for ms, me, mname in run_mods:
        ops = [o for o in tc if o[0] >= ms and o[1] <= me]
        whiles = [o for o in ops if o[2].startswith("while")]
        inner = [o for o in ops if not o[2].startswith("while")]
        w = max(whiles, key=lambda o: o[1] - o[0]) if whiles else (ms, me, "none")
        cat = {}
        for o in inner:
            if not (o[0] >= w[0] and o[1] <= w[1]):
                k = "outside_while"
            else:
                k = _cat(o[2])
            c = cat.setdefault(k, {"us": 0.0, "n": 0})
            c["us"] += o[1] - o[0]
            c["n"] += 1
        glue_top = {}
        for o in inner:
            if o[0] >= w[0] and o[1] <= w[1] and _cat(o[2]) == "glue":
                base = o[2].split(".")[0]
                glue_top[o[2]] = glue_top.get(o[2], 0.0) + o[1] - o[0]
        outside = sorted(((o[1] - o[0], o[2]) for o in inner
                          if not (o[0] >= w[0] and o[1] <= w[1])), reverse=True)
        tc_in = [(o[0], o[1]) for o in inner if o[0] >= w[0] and o[1] <= w[1]]
        mla_iv = _union([(o[0], o[1]) for o in inner if _cat(o[2]) == "mla"
                         and o[0] >= w[0] and o[1] <= w[1]])
        tc_u = _union(tc_in)
        sc_u = {}
        for p, lst in sc.items():
            sc_u[p] = _union([(o[0], o[1]) for o in lst if o[0] >= w[0] and o[1] <= w[1]])
        sc_all = _union([iv for u in sc_u.values() for iv in u])
        wlen = w[1] - w[0]
        both = _union(tc_u + sc_all)
        # Per-chunk sequence on the while window.
        mla_ev = sorted(o for o in inner if _cat(o[2]) == "mla" and o[0] >= w[0] and o[1] <= w[1])
        sc0 = sorted(sc.get("/device:TPU:0 SparseCore 0", []))
        sc0 = [o for o in sc0 if o[0] >= w[0] and o[1] <= w[1]]
        gaps = [mla_ev[i + 1][0] - mla_ev[i][1] for i in range(len(mla_ev) - 1)]
        mla_overlap = [(_inter([[o[0], o[1]]], sc_all) / max(o[1] - o[0], 1e-9)) for o in mla_ev]
        iter_starts = [mla_ev[i][0] for i in range(0, len(mla_ev), 16)]
        iter_d = [iter_starts[i + 1] - iter_starts[i] for i in range(len(iter_starts) - 1)]
        per.append({
            "module_us": me - ms, "while_us": wlen,
            "pre_while_us": w[0] - ms, "post_while_us": me - w[1],
            "tc_by_category_us": cat, "outside_while_top": outside[:15],
            "glue_in_while_top": sorted(glue_top.items(), key=lambda kv: -kv[1])[:25],
            "tc_busy_us": _len(tc_u), "tc_idle_us": wlen - _len(tc_u),
            "mla_busy_us": _len(mla_iv),
            "sc_busy_us": {p: _len(u) for p, u in sc_u.items()},
            "sc_any_busy_us": _len(sc_all),
            "tc_or_sc_busy_us": _len(both), "both_idle_us": wlen - _len(both),
            "tc_sc_overlap_us": _inter(tc_u, sc_all),
            "mla_sc_overlap_us": _inter(mla_iv, sc_all),
            "n_mla_events": len(mla_ev), "n_sc0_events": len(sc0),
            "mla_dur_us": [o[1] - o[0] for o in mla_ev[:32]],
            "mla_gap_us_first32": gaps[:32],
            "mla_gap_us_median": statistics.median(gaps) if gaps else None,
            "mla_gap_us_sum": sum(gaps),
            "mla_frac_overlapped_by_sc_first32": mla_overlap[:32],
            "iteration_us": iter_d,
            "timeline_first_2_iters": [
                (round(o[0] - w[0], 2), round(o[1] - o[0], 2), o[2][:70], "TC")
                for o in sorted(inner) if w[0] <= o[0] and o[1] <= (iter_starts[2] if len(iter_starts) > 2 else w[1])
            ] + [
                (round(o[0] - w[0], 2), round(o[1] - o[0], 2), o[2][:70], "SC0")
                for o in sc0 if o[1] <= (iter_starts[2] if len(iter_starts) > 2 else w[1])
            ],
        })
    res["per_module"] = per
    if per:
        k = calls_per_module
        agg = {}
        for key in ("module_us", "while_us", "pre_while_us", "tc_busy_us", "tc_idle_us",
                    "mla_busy_us", "sc_any_busy_us", "tc_or_sc_busy_us", "both_idle_us",
                    "tc_sc_overlap_us", "mla_sc_overlap_us", "mla_gap_us_sum"):
            vals = [p[key] for p in per]
            agg[key + "_per_call"] = statistics.median(vals) / k
        cats = {}
        for p in per:
            for c, v in p["tc_by_category_us"].items():
                cats.setdefault(c, []).append(v["us"])
        agg["tc_category_us_per_call"] = {c: statistics.median(v) / k for c, v in cats.items()}
        scb = {}
        for p in per:
            for c, v in p["sc_busy_us"].items():
                scb.setdefault(c, []).append(v)
        agg["sc_busy_us_per_call"] = {c: statistics.median(v) / k for c, v in scb.items()}
        res["per_call"] = agg
    return res


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------

def setup(arm):
    import jax
    import arm0
    import inputs

    device = jax.devices()[0]
    assert device.platform == "tpu", device
    mesh = arm0.make_mesh(device)
    nope_spec, rope_spec = arm0.cache_specs()
    patch = apply_patch(arm)
    case_np = make_case_np(arm)
    fn = arm0.make_arm0(mesh, nope_spec, rope_spec, case_np["sm_scale"], case_np["k_scale"])
    st = inputs.to_device(case_np, nope_spec, rope_spec, device)
    args = (st["kv_cache_nope"], st["kv_cache_rope"], st["ql_nope"], st["q_pe"],
            st["kv_c_normed"], st["k_pe"], st["topk_indices"], st["seq_lens"],
            st["block_tables"], st["query_start_loc"], st["request_distribution"])
    return jax, fn, args, case_np, inputs.describe(case_np), patch


def build_loop(jax, fn, M):
    from jax import lax

    def run(nope, rope, ql_nope, q_pe, kv_c, k_pe, topk, sl, bt, qsl, rd):
        def body(_, c):
            nope_, rope_, q_ = c
            n2, r2, o = fn(q_, q_pe, kv_c, k_pe, nope_, rope_, topk, sl, bt, qsl, rd)
            return (n2, r2, o.astype(q_.dtype))
        return lax.fori_loop(0, M, body, (nope, rope, ql_nope))
    return jax.jit(run, donate_argnums=(0, 1, 2))


def hlo_counts(txt):
    import re
    return {"gather": len(re.findall(r"%sc_native_sc_gather[\w.\-]* = ", txt)),
            "mla_custom_call": len(re.findall(r"%MLA-sparsecore[\w.\-]* = [^\n]*custom-call\(", txt)),
            "mla_substring": txt.count("MLA-sparsecore"),
            "scatter": txt.count("_sparsecore_cache"),
            "concatenate": len(re.findall(r" concatenate\(", txt)),
            "while": txt.count(" while(")}


def run_arm(arm, out):
    res = {"arm": arm, "env": {k: v for k, v in os.environ.items()
                               if k.startswith(("TPU_", "LIBTPU", "XLA_"))}}
    jax, fn, args, case_np, desc, patch = setup(arm)
    res.update({"workload": desc, "patch": patch,
                "topk_shape": list(case_np["topk_indices"].shape)})
    print(arm, "workload", desc, "patch", patch, flush=True)
    state = args
    exe, comp_s = {}, {}
    for M in M_SWEEP:
        t = time.perf_counter()
        exe[M] = build_loop(jax, fn, M).lower(*state).compile()
        comp_s[M] = time.perf_counter() - t
        if M == M_PRIMARY:
            txt = exe[M].as_text()
            (out / f"{arm}_M16_compiled_hlo.txt").write_text(txt)
            res["hlo_M16"] = hlo_counts(txt)
    res["compile_s"] = comp_s

    def execute(M):
        nonlocal state
        t0 = time.perf_counter_ns()
        n2, r2, q2 = exe[M](*state)
        jax.block_until_ready((n2, r2, q2))
        dt = (time.perf_counter_ns() - t0) / 1e3
        state = (n2, r2, q2) + state[3:]
        return dt

    raw = []
    for rep in range(REPEATS):
        for M in M_SWEEP:
            for _ in range(WARMUP):
                execute(M)
            raw.append({"rep": rep, "M": M, "samples_us": [execute(M) for _ in range(N_SAMPLES)]})
    per_call = [s / M_PRIMARY for r in raw if r["M"] == M_PRIMARY for s in r["samples_us"]]
    slopes = []
    for rep in range(REPEATS):
        meds = {r["M"]: statistics.median(r["samples_us"]) for r in raw if r["rep"] == rep}
        slopes.append(_fit(list(meds), list(meds.values())))
    t1s = [s["t1_us"] for s in slopes]
    res.update({
        "median_us": statistics.median(per_call), "p90_us": _pct(per_call, 0.9),
        "p10_us": _pct(per_call, 0.1), "n": len(per_call),
        "slopes": slopes, "slope_t1_median_us": statistics.median(t1s),
        "slope_rel_range": (max(t1s) - min(t1s)) / statistics.median(t1s),
        "per_call_by_M_median_us": {M: statistics.median(
            [s / M for r in raw if r["M"] == M for s in r["samples_us"]]) for M in M_SWEEP},
        "output_finite": bool(jax.numpy.isfinite(state[2].astype("float32")).all()),
    })
    (out / f"{arm}_raw.json").write_text(json.dumps(raw))
    (out / f"{arm}_result.json").write_text(json.dumps(res, indent=1))
    print(arm, "TIMING", json.dumps({k: res[k] for k in ("median_us", "p90_us",
          "slope_t1_median_us", "slope_rel_range", "per_call_by_M_median_us", "hlo_M16")}),
          flush=True)
    # Light profile: M=16, 2 executions, plain trace (no extra flags).
    try:
        tdir = pathlib.Path("/tmp/tpu_logs/profile") / arm
        jax.profiler.start_trace(str(tdir), create_perfetto_trace=True)
        for _ in range(2):
            execute(M_PRIMARY)
        jax.profiler.stop_trace()
        res["profile"] = parse_trace(tdir, M_PRIMARY)
        res["profile"].pop("per_module_timeline", None)
        os.system(f"mkdir -p '{out}/profile' && cp -a '{tdir}' '{out}/profile/'")
    except Exception:
        res["profile"] = {"error": traceback.format_exc()}
    (out / f"{arm}_result.json").write_text(json.dumps(res, indent=1))
    print(arm, "PROFILE", json.dumps(res["profile"].get("per_call", res["profile"]))[:3000], flush=True)
    if arm == "arm0":
        # Small-M fixed cost: profile the M=2 loop (pre/post-while work).
        try:
            tdir = pathlib.Path("/tmp/tpu_logs/profile") / "arm0_M2"
            jax.profiler.start_trace(str(tdir), create_perfetto_trace=True)
            for _ in range(3):
                execute(2)
            jax.profiler.stop_trace()
            res["profile_M2"] = parse_trace(tdir, 2)
            os.system(f"cp -a '{tdir}' '{out}/profile/'")
        except Exception:
            res["profile_M2"] = {"error": traceback.format_exc()}
        (out / f"{arm}_result.json").write_text(json.dumps(res, indent=1))
        print(arm, "PROFILE_M2", json.dumps(res["profile_M2"].get("per_call", res["profile_M2"]))[:2000], flush=True)


def run_deep(out):
    jax, fn, args, case_np, desc, _ = setup("arm0")
    state = args
    ex = build_loop(jax, fn, M_PRIMARY).lower(*state).compile()
    for _ in range(WARMUP):
        o = ex(*state)
        jax.block_until_ready(o)
        state = tuple(o) + state[3:]
    res = {"libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", "")}
    # Window 1: timeline only (Mechanism A flag comes from LIBTPU_INIT_ARGS).
    t1 = pathlib.Path("/tmp/tpu_logs/profile/deep_timeline")
    jax.profiler.start_trace(str(t1), create_perfetto_trace=True)
    for _ in range(3):
        o = ex(*state)
        jax.block_until_ready(o)
        state = tuple(o) + state[3:]
    jax.profiler.stop_trace()
    try:
        res["timeline"] = parse_trace(t1, M_PRIMARY)
    except Exception:
        res["timeline"] = {"error": traceback.format_exc()}
    (out / "deep_result.json").write_text(json.dumps(res, indent=1))
    print("DEEP TIMELINE", json.dumps(res["timeline"].get("per_call", res["timeline"]))[:4000], flush=True)
    # Window 2: Mechanism C periodic TC counter sampling (1 us), one execution.
    try:
        opts = jax.profiler.ProfileOptions()
        opts.advanced_configuration = {
            "tpu_enable_periodic_counter_sampling": True,
            "tpu_tc_perf_counter_sampling_options":
                "interval_us:1 scaling:0 counter_size_bits:1 indices:1 indices:10 "
                "indices:11 indices:56 indices:57 indices:58",
        }
        t2 = pathlib.Path("/tmp/tpu_logs/profile/deep_counters")
        jax.profiler.start_trace(str(t2), profiler_options=opts)
        o = ex(*state)
        jax.block_until_ready(o)
        state = tuple(o) + state[3:]
        jax.profiler.stop_trace()
        res["counters_trace"] = [str(p.relative_to(t2)) for p in t2.rglob("*") if p.is_file()]
    except Exception:
        res["counters_trace"] = {"error": traceback.format_exc()}
    os.system(f"mkdir -p '{out}/profile' && cp -a /tmp/tpu_logs/profile/deep_timeline "
              f"/tmp/tpu_logs/profile/deep_counters '{out}/profile/'")
    (out / "deep_result.json").write_text(json.dumps(res, indent=1))
    print("DEEP DONE", json.dumps(res.get("counters_trace"))[:500], flush=True)


def run_glue(out, solution_dir):
    """Task-ABI wrapper (solution.py: pack + pad + incumbent + unpack) per call.

    Same fori_loop instrument; carry = (logical nope, logical rope, q). The
    difference to Arm 0 is the ABI conversion that production never runs.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    import inputs

    sys.path.insert(0, str(solution_dir))
    import solution

    c = inputs.make_case(inputs.TARGET)
    dev = jax.devices()[0]
    put = lambda x: jax.device_put(jnp.asarray(x), dev)  # noqa: E731
    names = ("kv_cache_nope", "kv_cache_rope", "ql_nope", "q_pe", "kv_c_normed", "k_pe",
             "topk_indices", "seq_lens", "block_tables", "query_start_loc",
             "request_distribution")
    state = tuple(put(c[n]) for n in names)
    sm, ks = c["sm_scale"], c["k_scale"]

    def build(M):
        def run(nope, rope, ql, q_pe, kv_c, k_pe, topk, sl, bt, qsl, rd):
            def body(_, cc):
                n_, r_, q_ = cc
                n2, r2, o = solution.mla_sparse_attn_sc_gather(
                    q_, q_pe, kv_c, k_pe, n_, r_, topk, sl, bt, qsl, rd, sm, ks)
                return (n2, r2, o.astype(q_.dtype))
            return lax.fori_loop(0, M, body, (nope, rope, ql))
        return jax.jit(run, donate_argnums=(0, 1, 2))

    res = {"arm": "glue_solution"}
    exe = {}
    for M in (2, 16):
        exe[M] = build(M).lower(*state).compile()
        if M == 16:
            txt = exe[M].as_text()
            (out / "glue_M16_compiled_hlo.txt").write_text(txt)
            res["hlo_M16"] = hlo_counts(txt)
    samples = {2: [], 16: []}
    for rep in range(REPEATS):
        for M in (2, 16):
            for _ in range(WARMUP):
                o = exe[M](*state); jax.block_until_ready(o); state = tuple(o) + state[3:]
            for _ in range(N_SAMPLES):
                t0 = time.perf_counter_ns()
                o = exe[M](*state); jax.block_until_ready(o)
                samples[M].append((time.perf_counter_ns() - t0) / 1e3)
                state = tuple(o) + state[3:]
    m2, m16 = statistics.median(samples[2]), statistics.median(samples[16])
    res.update({"median_us": m16 / 16, "p90_us": _pct([s / 16 for s in samples[16]], 0.9),
                "slope_t1_us_2pt": (m16 - m2) / 14, "M2_per_call_us": m2 / 2})
    (out / "glue_result.json").write_text(json.dumps(res, indent=1))
    print("GLUE", json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("arm", "deep", "glue"), required=True)
    ap.add_argument("--solution-dir", default="")
    ap.add_argument("--arm", default="arm0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "arm":
        run_arm(a.arm, out)
    elif a.mode == "glue":
        run_glue(out, pathlib.Path(a.solution_dir))
    else:
        run_deep(out)


if __name__ == "__main__":
    main()
