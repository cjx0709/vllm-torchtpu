"""Frozen device benchmark for dsa_indexer_topk / prefill (Arm 0 + A/A + M6 sweep).

Timing method (M1-M3, frozen, v3):
- One jitted program per (arm, case, M): M full `glm52_dense_indexer` calls
  (dense_logits_v2 + streaming_topk, 4 x 256-row tiles) statically unrolled, call i
  using scheduling_group_slot 42 + i. (v1 used a rolled fori_loop; streaming_topk
  does not compile inside a while body on this toolchain, see make_chain.)
- Chain: call i+1 reads weights masked by `out_i[:, :1] < -1` (never true), a real
  data dependency the compiler cannot remove. No `.at[].set`, no scalar reduction,
  only one [T,32] select per call; final (topk, weights) consumed by block_until_ready.
- Empty-body control program (the select only) for the slope self-check. Before timing,
  the compiled HLO of each M must hold M x the custom calls of M=1 (assert).
- Precompile all programs (compile time recorded), then WARMUP runs per (program, M)
  that are not sampled.
- Host wall clock around `fn(M, ...)` + `block_until_ready` of the real output.
- M in MS; per sweep the M order is shuffled with a fixed seed and arms are interleaved
  per M. N_SAMPLES runs per (sweep, arm, M).
Estimators (frozen):
- per-call sample = (T_i(M_max) - median T(M_min)) / (M_max - M_min) within a sweep
  (removes launch/sync t0). Arm 0 baseline = median of pooled per-call samples of arm A
  over all sweeps; p90 on the same pool.
- slope t1 = least-squares fit of T(M) = t0 + t1*M on per-M medians, per sweep.
- noise = max(|med_A - med_A'| / med_A, (max - min) / median of per-sweep slopes over
  all A and A' sweeps). Stability threshold 0.02; no sample exclusion beyond warmup.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Import the framework first so vllm_torchtpu.env_override sets the production
# LIBTPU_INIT_ARGS defaults before the TPU client starts.
import arm0 as arm0_mod  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

import inputs  # noqa: E402

MS = (1, 2, 4)  # v3: M=8 compile ~370 s per arm; 3 points meet M2
N_SAMPLES = 10
WARMUP = 3
SWEEPS_PRIMARY = 5
SWEEPS_DIST = 3
STABILITY_THRESHOLD = 0.02
PRIMARY_CASE = "prod_1m_local_skew"
DIST_CASES = ("prod_1m_random", "prod_1m_rising", "spec_64p_random")
ARG_NAMES = ("weights", "cache_kv", "seq_lens", "page_indices", "cu_q_lens", "distribution")


def make_chain(m, empty=False):
    """M calls statically unrolled. Each call gets its own scheduling_group_slot
    (SLOT + i), like distinct layers.

    v1 used a rolled fori_loop, which fails to compile: SparseCore lowering cannot
    find the streaming_topk block-order constant (`order_refs`) inside a while body
    (RET_CHECK lowering_emitter.cc:5506).
    v2 only chained calls through optimization_barrier((q, out)); XLA dropped the
    barrier and the first M-1 calls as dead code (8 custom calls for every M).
    v3: call i+1 reads weights_{i+1} = where(out_i[:, :1] < -1, 0, weights_i).
    Real outputs are >= -1, so the values are unchanged, but the compiler cannot
    prove it: a true data dependency over a [T,1] slice, no scalar reduction, no
    .at[].set. compile_program asserts M x the custom calls of M=1."""
    def run(q_bytes, weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution):
        t = q_bytes.shape[0]
        w, out = weights, jnp.full((t, arm0_mod.TOPK), -1, jnp.int32)
        for i in range(m):
            if not empty:
                out = arm0_mod.arm0(q_bytes, w, cache_kv, seq_lens, page_indices,
                                    cu_q_lens, distribution, k=arm0_mod.TOPK,
                                    scheduling_group_slot=arm0_mod.SCHEDULING_GROUP_SLOT + i)
            w = jnp.where(out[:, :1] < -1, jnp.zeros_like(w), w)
        return out, w

    return jax.jit(run)


def device_args(case, dev):
    q_bytes = np.asarray(case["q"]).view(np.uint8)
    arrs = [q_bytes] + [np.asarray(case[n]) for n in ARG_NAMES]
    return [jax.device_put(a, dev) for a in arrs]


def hlo_inventory(text):
    targets = re.findall(r'custom_call_target="([^"]+)"', text)
    names = re.findall(r'(?:kernel_name|name)\\?"\s*:\s*\\?"([A-Za-z0-9_.\-]+)', text)
    count = lambda xs: dict(sorted({x: xs.count(x) for x in set(xs)}.items()))
    return dict(
        custom_call_targets=count(targets),
        kernel_names=count([n for n in names if len(n) > 3]),
        while_loops=len(re.findall(r"\bwhile\(", text)),
        all_reduce=len(re.findall(r"all-reduce", text)),
        all_gather=len(re.findall(r"all-gather", text)),
        collective_permute=len(re.findall(r"collective-permute", text)),
        dynamic_update_slice=len(re.findall(r"dynamic-update-slice", text)),
        opt_barrier=len(re.findall(r"opt-barrier", text)),
        streaming_topk_mentions=len(re.findall(r"streaming_topk", text)),
        dense_score_mentions=len(re.findall(r"glm52_dense_score|paged_mqa_logits", text)),
    )


def compile_program(fn, args, out_dir, tag):
    t0 = time.perf_counter()
    lowered = fn.lower(*args)
    compiled = lowered.compile()
    secs = time.perf_counter() - t0
    text = compiled.as_text()
    (out_dir / "hlo").mkdir(exist_ok=True)
    (out_dir / "hlo" / f"{tag}.compiled.hlo.txt").write_text(text)
    return compiled, dict(compile_s=secs, inventory=hlo_inventory(text))


def timed(compiled, m, args):
    """compiled: {m: executable} for one arm. Returns (us, final topk)."""
    t0 = time.perf_counter()
    out = compiled[m](*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) * 1e6, out[0]


def n_custom_calls(info):
    return sum(info["inventory"]["custom_call_targets"].values())


def fit(ms, ts):
    a = np.vstack([np.ones(len(ms)), np.asarray(ms, float)]).T
    (t0, t1), res, *_ = np.linalg.lstsq(a, np.asarray(ts, float), rcond=None)
    pred = a @ np.array([t0, t1])
    return dict(t0_us=float(t0), t1_us=float(t1),
                max_abs_resid_us=float(np.max(np.abs(pred - np.asarray(ts)))))


def sweep(programs, args_by_prog, sweeps, seed):
    """programs: {arm: compiled}. Returns raw samples and per-sweep fits."""
    rng = np.random.default_rng(seed)
    raw = {arm: [] for arm in programs}
    fits = {arm: [] for arm in programs}
    for s in range(sweeps):
        order = list(MS)
        rng.shuffle(order)
        per = {arm: {m: [] for m in MS} for arm in programs}
        for m in order:
            for i in range(N_SAMPLES):
                arms = list(programs)
                if (i + s) % 2:
                    arms.reverse()
                for arm in arms:
                    us, _ = timed(programs[arm], m, args_by_prog[arm])
                    per[arm][m].append(us)
        for arm in programs:
            med = [float(np.median(per[arm][m])) for m in MS]
            fits[arm].append(dict(sweep=s, order=order, median_us=dict(zip(map(str, MS), med)),
                                  **fit(MS, med)))
            raw[arm].append(dict(sweep=s, samples_us={str(m): per[arm][m] for m in MS}))
    return raw, fits


def per_call(raw_arm):
    lo, hi = min(MS), max(MS)
    xs = []
    for sw in raw_arm:
        base = float(np.median(sw["samples_us"][str(lo)]))
        xs += [(t - base) / (hi - lo) for t in sw["samples_us"][str(hi)]]
    xs = np.asarray(xs)
    return dict(n=int(xs.size), median_us=float(np.median(xs)),
                p90_us=float(np.percentile(xs, 90)), mean_us=float(xs.mean()),
                min_us=float(xs.min()), max_us=float(xs.max()))


def slope_spread(fit_lists):
    s = np.asarray([f["t1_us"] for fl in fit_lists for f in fl])
    return dict(slopes_us=s.tolist(), median_us=float(np.median(s)),
                rel_range=float((s.max() - s.min()) / np.median(s)))


def output_check(case, out):
    """Light sanity (not numeric acceptance): valid-count per row and id range."""
    out = np.asarray(out)
    lens = inputs.visible_lengths(case)
    valid = (out >= 0).sum(1)
    exp = np.minimum(lens, arm0_mod.TOPK)
    return dict(rows_count_ok=int((valid == exp).sum()), rows=int(out.shape[0]),
                max_id_lt_visible=bool(np.all(out.max(1) < np.maximum(lens, 1))),
                out_sha256=hashlib.sha256(out.tobytes()).hexdigest())


def oracle_check(case, out, rows):
    """Overlap of Arm 0 top-k with the float64 oracle on a few rows (layout probe)."""
    # Row-wise float64 oracle using the task-package unpack_sal (avoids the
    # [T, width] score matrix of reference.scores_and_lengths at width 1M).
    import ml_dtypes
    import reference
    kf, ks = reference.unpack_sal(case["cache_kv"])
    page_size = ks.shape[1]
    kf, ks = kf.reshape(-1, kf.shape[-1]), ks.reshape(-1)
    table = np.asarray(case["page_indices"], np.int64).reshape(case["seq_lens"].shape[0], -1)
    lens = inputs.visible_lengths(case)
    qf = np.asarray(case["q"]).astype(np.float64)
    wf = np.asarray(case["weights"], np.float64)
    res = []
    out = np.asarray(out)
    for r in rows:
        n = int(lens[r])
        j = np.arange(n)
        slots = table[0, j // page_size] * page_size + j % page_size
        dots = (qf[r] @ kf[slots].T).astype(np.float32).astype(ml_dtypes.bfloat16)
        sc = (np.maximum(dots.astype(np.float64), 0) * wf[r][:, None]).sum(0) * ks[slots]
        best = np.argsort(-sc, kind="stable")[: min(arm0_mod.TOPK, n)]
        got = out[r][out[r] >= 0]
        kth = sc[best[-1]]
        res.append(dict(row=int(r), visible=n, recall=float(np.isin(got, best).mean()),
                        min_selected_minus_kth_rel=float(
                            (sc[got].min() - kth) / np.abs(sc).max()),
                        frac_top_in_last_4096=float((best >= n - 4096).mean()),
                        frac_top_in_first_16=float((best < 16).mean()),
                        frac_top_in_last_8192_blocks=float((best >= n - 8192).mean())))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = jax.devices()[0]
    result = dict(device=str(dev), device_kind=dev.device_kind, platform=dev.platform,
                  num_devices=len(jax.devices()), jax=jax.__version__,
                  libtpu_init_args=os.environ.get("LIBTPU_INIT_ARGS", ""),
                  chunk_tokens=arm0_mod.chunk_tokens(),
                  config=dict(MS=MS, N_SAMPLES=N_SAMPLES, WARMUP=WARMUP,
                              SWEEPS_PRIMARY=SWEEPS_PRIMARY, SWEEPS_DIST=SWEEPS_DIST,
                              STABILITY_THRESHOLD=STABILITY_THRESHOLD,
                              PRIMARY_CASE=PRIMARY_CASE, DIST_CASES=DIST_CASES))
    print(json.dumps(result, indent=1), flush=True)

    cases, args, progs, comp = {}, {}, {}, {}
    for name in (PRIMARY_CASE,) + DIST_CASES:
        cases[name] = inputs.make_inputs(name)
        args[name] = device_args(cases[name], dev)
        c = cases[name]
        q_dev = lax.bitcast_convert_type(args[name][0], jnp.float8_e4m3fn)
        sup = arm0_mod.supported(q_dev, args[name][2], args[name][4], args[name][3])
        assert sup, f"supports_glm52_dense_indexer is False for {name}"
    result["inputs"] = {n: inputs.describe(c) for n, c in cases.items()}

    plan = [("A", PRIMARY_CASE, False), ("A2", PRIMARY_CASE, False),
            ("EMPTY", PRIMARY_CASE, True)] + [(f"D:{n}", n, False) for n in DIST_CASES]
    for tag, name, empty in plan:
        progs[tag], comp[tag] = {}, {"case": name}
        for m in MS:
            fn = make_chain(m, empty=empty)  # fresh jit wrapper per (arm, M)
            progs[tag][m], comp[tag][str(m)] = compile_program(
                fn, args[name], out_dir, f"{tag.replace(':', '_')}_M{m}")
            print(tag, m, json.dumps(comp[tag][str(m)]), flush=True)
            # Call-count self-check (fail fast, before any timing): the compiled HLO
            # of M must hold M x the custom calls of M=1 (v2 bug: 8 for every M).
            if not empty:
                n1, nm = n_custom_calls(comp[tag][str(MS[0])]), n_custom_calls(comp[tag][str(m)])
                assert n1 > 0 and nm == n1 * m // MS[0], f"{tag} M={m}: {nm} custom calls, M=1 has {n1}"
    result["compile"] = comp

    for tag, name, _ in plan:
        for m in MS:
            for _ in range(WARMUP):
                timed(progs[tag], m, args[name])

    raw, fits = sweep({"A": progs["A"], "A2": progs["A2"], "EMPTY": progs["EMPTY"]},
                      {"A": args[PRIMARY_CASE], "A2": args[PRIMARY_CASE],
                       "EMPTY": args[PRIMARY_CASE]}, SWEEPS_PRIMARY, seed=0)
    pa, pa2 = per_call(raw["A"]), per_call(raw["A2"])
    spread = slope_spread([fits["A"], fits["A2"]])
    aa = abs(pa["median_us"] - pa2["median_us"]) / pa["median_us"]
    noise = max(aa, spread["rel_range"])
    result["primary"] = dict(case=PRIMARY_CASE, per_call_A=pa, per_call_A2=pa2,
                             fits_A=fits["A"], fits_A2=fits["A2"], fits_EMPTY=fits["EMPTY"],
                             empty_slope_us=float(np.median([f["t1_us"] for f in fits["EMPTY"]])),
                             aa_rel_median_diff=aa, slope_spread=spread, noise=noise,
                             stable=noise <= STABILITY_THRESHOLD)
    print("PRIMARY", json.dumps({k: v for k, v in result["primary"].items()
                                 if not k.startswith("fits")}), flush=True)
    raw_all = dict(primary=raw)

    dist = {}
    for i, name in enumerate(DIST_CASES):
        tag = f"D:{name}"
        r, f = sweep({tag: progs[tag], "A": progs["A"]},
                     {tag: args[name], "A": args[PRIMARY_CASE]}, SWEEPS_DIST, seed=100 + i)
        dist[name] = dict(per_call=per_call(r[tag]), per_call_primary_interleaved=per_call(r["A"]),
                          fits=f[tag], slope_median_us=float(np.median([x["t1_us"] for x in f[tag]])))
        raw_all[tag] = r
        print("DIST", name, json.dumps(dist[name]["per_call"]), flush=True)
    result["distribution_sweep"] = dist

    checks = {}
    for name in (PRIMARY_CASE,) + DIST_CASES:
        tag = "A" if name == PRIMARY_CASE else f"D:{name}"
        _, out = timed(progs[tag], 1, args[name])
        checks[name] = output_check(cases[name], out)
        rows = [0, 511, 1023]
        checks[name]["oracle_rows"] = oracle_check(cases[name], out, rows)
        print("CHECK", name, json.dumps(checks[name]), flush=True)
    result["output_checks"] = checks

    if a.profile:
        pdir = out_dir / "xprof"
        jax.profiler.start_trace(str(pdir))
        for _ in range(3):
            timed(progs["A"], 2, args[PRIMARY_CASE])
        jax.profiler.stop_trace()
        result["xprof_dir"] = "xprof"

    (out_dir / "raw_samples.json").write_text(json.dumps(raw_all))
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
