"""Frozen benchmark for dsa_indexer_topk / decode, Arm 0 (glm52_dense_indexer_dcp).

Run inside the Falcon job (TPU v7x, >= 2 JAX devices):
  python bench.py --out <dir>

Measurement protocol (M1-M4, M6; fixed before the baseline job):
  * Timed region: one whole `glm52_dense_indexer_dcp` call on a 2-device (dcp_lane=1,
    dcp=2) mesh, including cp_rank_as_data all_to_all, scoring, block_topk, the
    all_gather of [T, k] scores and sparsecore_topk_dcp_merge. Reported per call and per
    rank (both ranks run concurrently).
  * M1: every (arm, M) loop is compiled ahead (jit.lower().compile()); compile time is
    recorded separately. Each compiled loop gets WARMUP untimed runs; rep 0 of every
    sweep is discarded.
  * M2: `lax.fori_loop` of M calls. The carry is (weights, out). The next call's weights
    pass through `lax.optimization_barrier((weights, out))` together with the previous
    output, so call i+1 is scheduled after call i and the call is not loop invariant;
    no `.at[].set`, no reduction, no extra collective, weights unchanged (production
    work per call is identical). Empty-kernel loop (same carry, kernel removed) gives
    the instrument slope self-check.
  * M3: wall clock around a compiled loop call + block_until_ready on the carried output.
    Per-call estimator = slope of T(M) = t0 + t1*M (least squares over M_SWEEP).
  * Samples: per repetition, a paired sample (T(M_hi) - T(M_lo)) / (M_hi - M_lo).
    median / p90 over samples; reps 0 excluded.
  * A/A: two independently jitted copies of Arm 0 measured interleaved (A, B, A, B...).
    noise = max(|med_A - med_B| / med_A, (max - min) / median of per-sweep slopes over
    >= 3 repeated full sweeps). Stability threshold: noise <= 0.05.
  * M6: score distributions (inputs.DISTRIBUTIONS) and a context sweep, same compiled
    executable (only array values change).
  * Env: TPU_DCP_INDEXER_LOCAL_WINDOW=49152 (production). Its effect on this path is
    checked by re-lowering with the env unset and comparing HLO text hashes.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

M_SWEEP = (4, 8, 16, 32)
WARMUP = 3
REPS = 12          # rep 0 dropped -> 11 samples per arm per sweep
SWEEPS = 3         # repeated full sweeps (slope dispersion)
STABLE_THRESHOLD = 0.05


def log(*a):
    print("[bench]", *a, flush=True)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="smoke: fewer reps")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reps = 4 if args.quick else REPS
    sweeps = 1 if args.quick else SWEEPS

    os.environ.setdefault("TPU_DCP_INDEXER_LOCAL_WINDOW", "49152")
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import NamedSharding, PartitionSpec as P

    import arm0
    import inputs
    import spec

    result = {"schema": "dsa_indexer_topk.decode.freeze.v1", "env": {}, "errors": []}
    env_keys = ["TPU_DCP_INDEXER_LOCAL_WINDOW", "TPU_GLM_DENSE_INDEXER_V2",
                "TPU_STREAMIDX_CHUNK_TOKENS", "TPU_DCP_INDEXER_A2A_MERGE",
                "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH", "LIBTPU_INIT_ARGS", "XLA_FLAGS"]
    result["env"] = {k: os.environ.get(k) for k in env_keys}

    devs = jax.devices()
    log("devices", len(devs), devs[0].device_kind)
    result["devices"] = [dict(id=d.id, kind=d.device_kind,
                              coords=list(getattr(d, "coords", []) or []),
                              core=getattr(d, "core_on_chip", None)) for d in devs]
    assert len(devs) >= 2, "need >= 2 devices for DCP2"
    pair = devs[:2]
    result["mesh_devices"] = [d.id for d in pair]
    mesh = arm0.make_mesh(pair)
    rep_sh = NamedSharding(mesh, P())
    dcp_sh = NamedSharding(mesh, P(arm0.DCP_AXIS))

    def put(case):
        q, w, cache, sl, pi, cu, dist = inputs.global_arrays(case)
        q = jnp.asarray(q)  # fp8
        return (jax.device_put(q, rep_sh), jax.device_put(jnp.asarray(w), rep_sh),
                jax.device_put(jnp.asarray(cache), dcp_sh),
                jax.device_put(jnp.asarray(sl), rep_sh), jax.device_put(jnp.asarray(pi), rep_sh),
                jax.device_put(jnp.asarray(cu), rep_sh), jax.device_put(jnp.asarray(dist), rep_sh))

    base_case = inputs.make("gaussian")
    T = base_case["q"].shape[0]
    arrs = put(base_case)
    local_cache_shape = base_case["cache_kv"].shape[1:]

    # Production dispatch predicate on per-rank arrays (numpy: shape/ndim/size/dtype).
    pred = arm0.production_predicate(base_case["q"], base_case["cache_kv"][0],
                                      base_case["page_indices"], base_case["seq_lens"])
    result["production_predicate_glm52_dense"] = bool(pred)
    log("production predicate", pred)
    assert pred, "production would not dispatch glm52_dense_indexer_dcp for this shape"

    f, kw = arm0.arm0(mesh, T)
    result["arm0_kwargs"] = {k: v for k, v in kw.items()}

    # ---- loop builders ------------------------------------------------------------
    def make_loop(fn, m):
        def run(q, w, cache, sl, pi, cu, dist):
            out0 = fn(q, w, cache, sl, pi, cu, dist)

            def body(_, carry):
                w_c, o_c = carry
                w_c, o_c = lax.optimization_barrier((w_c, o_c))
                return (w_c, fn(q, w_c, cache, sl, pi, cu, dist))
            return lax.fori_loop(0, m - 1, body, (w, out0))[1]
        return jax.jit(run)

    def empty_fn(q, w, cache, sl, pi, cu, dist):
        # Same carry/barrier skeleton; kernel removed. Output keeps the same sharding.
        return jax.lax.with_sharding_constraint(
            jnp.zeros((arm0.DCP_SIZE * T, arm0.K), jnp.int32), dcp_sh)

    def compile_loop(fn, m):
        t0 = time.perf_counter()
        lowered = make_loop(fn, m).lower(*arrs)
        compiled = lowered.compile()
        return compiled, time.perf_counter() - t0, lowered

    def time_call(compiled, a):
        t0 = time.perf_counter()
        o = compiled(*a)
        o.block_until_ready()
        return time.perf_counter() - t0

    # ---- M1: precompile everything -----------------------------------------------
    arms = {}
    compile_s = {}
    for arm_name in ("A", "B"):
        fn_arm, _ = arm0.arm0(mesh, T)  # independent python fn -> independent jit
        arms[arm_name] = {}
        for m in M_SWEEP:
            c, s, lw = compile_loop(fn_arm, m)
            arms[arm_name][m] = c
            compile_s[f"{arm_name}_M{m}"] = s
            log("compiled", arm_name, m, f"{s:.1f}s")
    empty = {}
    for m in M_SWEEP:
        c, s, _ = compile_loop(empty_fn, m)
        empty[m] = c
        compile_s[f"empty_M{m}"] = s
    result["compile_seconds"] = compile_s

    # ---- HLO / op inventory for a single Arm 0 call -------------------------------
    single = jax.jit(f).lower(*arrs)
    single_c = single.compile()
    hlo_opt = single_c.as_text()
    (out / "arm0_single_call.optimized_hlo.txt").write_text(hlo_opt)
    loop_hlo = arms["A"][M_SWEEP[1]].as_text()
    (out / f"arm0_loop_M{M_SWEEP[1]}.optimized_hlo.txt").write_text(loop_hlo)
    empty_hlo = empty[M_SWEEP[1]].as_text()
    (out / f"empty_loop_M{M_SWEEP[1]}.optimized_hlo.txt").write_text(empty_hlo)

    def inventory(txt):
        ops = {}
        for m_ in re.finditer(r"=\s*[^=]*?\s([a-z][a-z0-9\-]*)\(", txt):
            ops[m_.group(1)] = ops.get(m_.group(1), 0) + 1
        names = sorted(set(re.findall(r'(?:kernel_name|"name")\s*[=:]\s*\\?"([A-Za-z0-9_\.\-]+)', txt)))
        cc_targets = sorted(set(re.findall(r'custom_call_target="([^"]+)"', txt)))
        return {"op_counts": dict(sorted(ops.items())), "custom_call_targets": cc_targets,
                "kernel_names": names,
                "collectives": {k: len(re.findall(rf"\b{k}(?:-start)?\(", txt))
                                for k in ("all-gather", "all-to-all", "all-reduce",
                                          "collective-permute", "reduce-scatter")},
                "while_loops": len(re.findall(r"\bwhile\(", txt)),
                "dynamic_update_slice": len(re.findall(r"dynamic-update-slice\(", txt))}

    inv = {"single_call": inventory(hlo_opt), "loop": inventory(loop_hlo),
           "empty_loop": inventory(empty_hlo)}
    result["hlo_inventory"] = inv
    result["hlo_sha256"] = {"single_call": sha256_bytes(hlo_opt.encode())}
    tokens = ("block_topk", "sc_topk_direct", "glm52_dense_score", "glm52_dense_topk",
              "glm52_dcp_merge", "fp8_paged_mqa_logits", "tpu_custom_call",
              "sparsecore", "mosaic")
    result["hlo_token_counts"] = {t: hlo_opt.count(t) for t in tokens}
    result["hit"] = {
        "block_topk": hlo_opt.count("block_topk") > 0,
        "sc_topk_direct": hlo_opt.count("sc_topk_direct") > 0,
        "dense_score": hlo_opt.count("glm52_dense_score") > 0,
        "dcp_merge": hlo_opt.count("glm52_dcp_merge") > 0,
    }
    result["sc_topk_direct_names"] = sorted(set(re.findall(r"sc_topk_direct[A-Za-z0-9_]*", hlo_opt)))
    result["block_topk_names"] = sorted(set(re.findall(r"block_topk[A-Za-z0-9_]*", hlo_opt)))
    log("kernel names", inv["single_call"]["kernel_names"])
    log("collectives single", inv["single_call"]["collectives"],
        "empty loop", inv["empty_loop"]["collectives"])

    # ---- LOCAL_WINDOW effect: re-lower with env unset ----------------------------
    try:
        saved = os.environ.pop("TPU_DCP_INDEXER_LOCAL_WINDOW", None)
        f2, _ = arm0.arm0(mesh, T)
        hlo_nowin = jax.jit(f2).lower(*arrs).compile().as_text()
        os.environ["TPU_DCP_INDEXER_LOCAL_WINDOW"] = saved or "49152"
        f3, _ = arm0.arm0(mesh, T)
        hlo_win = jax.jit(f3).lower(*arrs).compile().as_text()
        strip = lambda s: re.sub(r"^HloModule [^\n]*\n", "", s)
        result["local_window_check"] = {
            "hlo_sha256_window_49152": sha256_bytes(strip(hlo_win).encode()),
            "hlo_sha256_window_unset": sha256_bytes(strip(hlo_nowin).encode()),
            "identical": strip(hlo_win) == strip(hlo_nowin),
        }
        log("local window check", result["local_window_check"])
    except Exception as e:  # recorded, not fatal
        result["errors"].append(f"local_window_check: {e!r}")

    # ---- light output sanity (not a numeric acceptance) ---------------------------
    def sanity(case, a):
        o = np.asarray(jax.jit(f)(*a))
        vis = inputs.visible_lengths(case)
        per = o.reshape(arm0.DCP_SIZE, T, arm0.K)
        cnt = (per >= 0).sum(-1).sum(0)
        exp_cnt = np.minimum(arm0.K, vis)
        return {"count_ok_rows": int((cnt == exp_cnt).sum()), "rows": int(T),
                "max_local_index": int(per.max()),
                "rank_counts_row0": [int((per[r, 0] >= 0).sum()) for r in range(arm0.DCP_SIZE)]}

    result["sanity_gaussian"] = sanity(base_case, arrs)
    log("sanity", result["sanity_gaussian"])

    # ---- warmup -------------------------------------------------------------------
    for d in (arms["A"], arms["B"], empty):
        for m in M_SWEEP:
            for _ in range(WARMUP):
                time_call(d[m], arrs)

    def fit(ms, ts):
        A = np.vstack([np.ones(len(ms)), np.asarray(ms, float)]).T
        coef, *_ = np.linalg.lstsq(A, np.asarray(ts, float), rcond=None)
        resid = np.asarray(ts) - A @ coef
        return float(coef[0]), float(coef[1]), float(np.sqrt(np.mean(resid ** 2)))

    def sweep(arm_dicts, a, n_reps):
        """Interleaved reps over arms and M. Returns raw seconds[arm][M] lists."""
        raw = {k: {m: [] for m in M_SWEEP} for k in arm_dicts}
        for r in range(n_reps):
            for m in M_SWEEP:
                for k, d in arm_dicts.items():
                    raw[k][m].append(time_call(d[m], a))
        return raw

    def summarize(raw_arm):
        ms = list(M_SWEEP)
        med = [float(np.median(raw_arm[m][1:])) for m in ms]
        t0, t1, rms = fit(ms, med)
        lo, hi = ms[0], ms[-1]
        samples = [(raw_arm[hi][i] - raw_arm[lo][i]) / (hi - lo)
                   for i in range(1, len(raw_arm[hi]))]
        s_us = np.asarray(samples) * 1e6
        return {"t0_us": t0 * 1e6, "slope_us": t1 * 1e6, "fit_rms_us": rms * 1e6,
                "median_T_us_by_M": {str(m): v * 1e6 for m, v in zip(ms, med)},
                "paired_samples_us": [float(x) for x in s_us],
                "median_us": float(np.median(s_us)), "p90_us": float(np.percentile(s_us, 90)),
                "n_samples": int(len(s_us))}

    # ---- main baseline: repeated sweeps with A/A + empty --------------------------
    sweeps_out = []
    raw_all = []
    for s in range(sweeps):
        raw = sweep({"A": arms["A"], "B": arms["B"], "empty": empty}, arrs, reps)
        raw_all.append({k: {str(m): v for m, v in d.items()} for k, d in raw.items()})
        summ = {k: summarize(raw[k]) for k in raw}
        sweeps_out.append(summ)
        log(f"sweep {s}: A slope {summ['A']['slope_us']:.2f} med {summ['A']['median_us']:.2f} "
            f"B slope {summ['B']['slope_us']:.2f} med {summ['B']['median_us']:.2f} "
            f"empty slope {summ['empty']['slope_us']:.3f}")
    result["sweeps"] = sweeps_out
    (out / "raw_samples_main.json").write_text(json.dumps(raw_all))

    a_samples = sum((sw["A"]["paired_samples_us"] for sw in sweeps_out), [])
    b_samples = sum((sw["B"]["paired_samples_us"] for sw in sweeps_out), [])
    slopes = [sw[k]["slope_us"] for sw in sweeps_out for k in ("A", "B")]
    med_a, med_b = float(np.median(a_samples)), float(np.median(b_samples))
    aa_rel = abs(med_a - med_b) / med_a
    slope_rel = (max(slopes) - min(slopes)) / float(np.median(slopes))
    noise = max(aa_rel, slope_rel)
    result["baseline"] = {
        "arm0_median_us": med_a, "arm0_p90_us": float(np.percentile(a_samples, 90)),
        "arm0_slope_us_median": float(np.median([sw["A"]["slope_us"] for sw in sweeps_out])),
        "armB_median_us": med_b, "aa_rel_median_diff": aa_rel,
        "slope_rel_range": slope_rel, "noise_floor_relative": noise,
        "stable": noise <= STABLE_THRESHOLD, "stable_threshold": STABLE_THRESHOLD,
        "empty_slope_us": [sw["empty"]["slope_us"] for sw in sweeps_out],
        "n_samples_A": len(a_samples),
    }
    log("baseline", result["baseline"])

    # ---- M6: distribution sweep (same executables) -------------------------------
    dist_out = {}
    for name in inputs.DISTRIBUTIONS:
        case = base_case if name == "gaussian" else inputs.make(name)
        a = arrs if name == "gaussian" else put(case)
        try:
            san = sanity(case, a)
            for m in M_SWEEP:
                time_call(arms["A"][m], a)
            raw = sweep({"A": arms["A"]}, a, max(4, reps // 2))
            sm = summarize(raw["A"])
            dist_out[name] = {"median_us": sm["median_us"], "p90_us": sm["p90_us"],
                              "slope_us": sm["slope_us"], "fit_rms_us": sm["fit_rms_us"],
                              "samples_us": sm["paired_samples_us"], "sanity": san}
            log("dist", name, sm["median_us"], sm["slope_us"], san)
        except Exception as e:
            result["errors"].append(f"dist {name}: {e!r}")
        if name != "gaussian":
            del a
    result["distribution_sweep"] = dist_out

    # ---- M6: context sweep (gaussian keys, same executable) ----------------------
    ctx_out = {}
    for ctx in inputs.CONTEXT_SWEEP:
        case = inputs.make("gaussian", context=ctx)
        a = put(case)
        try:
            for m in M_SWEEP:
                time_call(arms["A"][m], a)
            raw = sweep({"A": arms["A"]}, a, max(4, reps // 2))
            sm = summarize(raw["A"])
            ctx_out[str(ctx)] = {"median_us": sm["median_us"], "p90_us": sm["p90_us"],
                                 "slope_us": sm["slope_us"], "samples_us": sm["paired_samples_us"]}
            log("ctx", ctx, sm["median_us"], sm["slope_us"])
        except Exception as e:
            result["errors"].append(f"ctx {ctx}: {e!r}")
    result["context_sweep"] = ctx_out

    # ---- device pair probe: second device pair (other chip) ----------------------
    try:
        if len(devs) >= 4:
            alt = [devs[0], devs[2]]
            result["alt_pair_devices"] = [d.id for d in alt]
            mesh2 = arm0.make_mesh(alt)
            rs2, ds2 = NamedSharding(mesh2, P()), NamedSharding(mesh2, P(arm0.DCP_AXIS))
            hq = inputs.global_arrays(base_case)
            a2 = tuple(jax.device_put(jnp.asarray(x), ds2 if i == 2 else rs2)
                       for i, x in enumerate(hq))
            f_alt, _ = arm0.arm0(mesh2, T)
            loops = {m: make_loop(f_alt, m).lower(*a2).compile() for m in M_SWEEP}
            for m in M_SWEEP:
                for _ in range(WARMUP):
                    time_call(loops[m], a2)
            raw = sweep({"A": loops}, a2, max(4, reps // 2))
            sm = summarize(raw["A"])
            result["alt_pair"] = {"median_us": sm["median_us"], "p90_us": sm["p90_us"],
                                  "slope_us": sm["slope_us"]}
            log("alt pair", result["alt_pair"])
    except Exception as e:
        result["errors"].append(f"alt_pair: {e!r}")

    # ---- profile (separate from timed samples) -----------------------------------
    try:
        prof_dir = out / "xprof"
        jax.profiler.start_trace(str(prof_dir))
        for _ in range(3):
            time_call(arms["A"][M_SWEEP[1]], arrs)
        jax.profiler.stop_trace()
        result["xprof_dir"] = "xprof"
    except Exception as e:
        result["errors"].append(f"profile: {e!r}")

    result["python"] = platform.python_version()
    result["jax"] = jax.__version__
    (out / "result.json").write_text(json.dumps(result, indent=1))
    log("done; errors:", result["errors"])


if __name__ == "__main__":
    main()
