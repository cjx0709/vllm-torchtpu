"""kernel-perf-diagnosis round 0 for dsa_indexer_topk/decode (one TPU job, v7x 2x2x1, devs[:2]).

  python3 perf_job.py --out DIR

Phases (each timed phase re-carries Arm 0 and has <= 4 arms):
  main    A = Arm 0, B = Arm 0 copy (A/A), C = cand_prod (rank as an i32[2] P(dcp) operand),
          empty. Loop / timing / summary code is the frozen bench.py protocol
          (bench.py:124-279, copied verbatim; bench.py itself is hash-checked, not modified).
          Every arm takes the same 8 operands (A ignores the rank operand).
  r1      removal arms on the rank-local pipeline: S = score only (row lengths + dense_logits_v2),
          K = top-k only on precomputed scores/maxima (row lengths + block_topk + all_gather +
          sc_topk_direct merge), G = merge only (all_gather + sc_topk_direct on precomputed
          block_topk output).
  r2      D2 = local score + block_topk on both TCs, no all_gather / merge;
          D1 = the same per-rank program on one TC (devs[0] alone, rank 0).
  r3      score-width sweep: Arm 0 with the page table cut to 256 / 128 / 64 pages per sequence
          (score width 262144 / 131072 / 65536 per rank; visible keys unchanged).
  r4      ties: Arm 0 on the ties distribution vs gaussian (same executable), plus K on ties scores.
  The removal phases use an all-operand barrier loop (every operand passes through
  lax.optimization_barrier each iteration) so that arms which ignore `w` cannot be hoisted;
  Arm 0 is measured under both loops in the same job.
  prof    xprof traces (separate from timing): plain trace of every arm (one M=8 call each,
          distinct jit names) and a kernel-profiling (24-counter) trace of A and C.
"""
import argparse
import hashlib
import json
import os
import re
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M_SWEEP = (4, 8, 16, 32)
WARMUP = 3
REPS = 12
SWEEPS = 3


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prof-dir", default="/tmp/tpu_logs/profile")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reps = 4 if args.quick else REPS
    sweeps = 1 if args.quick else SWEEPS

    import vllm_torchtpu  # noqa: F401  (libtpu flag defaults before backend init)
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import NamedSharding, PartitionSpec as P

    import arm0
    import inputs
    from kernels.dsa_indexer_topk.decode import solution
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import sparsecore_topk_dcp_merge
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
        _effective_row_lengths)
    from vllm_torchtpu.kernels.deepseek_v41.index_selection import block_topk as bt
    from vllm_torchtpu.kernels.deepseek_v41.index_selection import glm52_dense as g52
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import PackedFP8Layout

    res = {"schema": "dsa_indexer_topk.decode.perf_diagnosis.v1", "errors": [],
           "env": {k: os.environ.get(k) for k in (
               "TPU_DCP_INDEXER_LOCAL_WINDOW", "TPU_GLM_DENSE_INDEXER_V2",
               "TPU_STREAMIDX_CHUNK_TOKENS", "TPU_DCP_INDEXER_A2A_MERGE",
               "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH", "LIBTPU_INIT_ARGS", "XLA_FLAGS")},
           "jax": jax.__version__}

    def save():
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))

    devs = jax.devices()
    res["devices"] = [dict(id=d.id, kind=d.device_kind, coords=list(getattr(d, "coords", []) or []),
                           core=getattr(d, "core_on_chip", None)) for d in devs]
    pair = devs[:2]
    mesh = arm0.make_mesh(pair)
    ax = arm0.DCP_AXIS
    R, K = arm0.DCP_SIZE, arm0.K
    rep_sh, dcp_sh = NamedSharding(mesh, P()), NamedSharding(mesh, P(ax))

    def put(case, pps=None):
        q, w, cache, sl, pi, cu, dist = inputs.global_arrays(case)
        if pps is not None:
            pi = pi.reshape(sl.shape[0], -1)[:, :pps].reshape(-1)
        a = (jax.device_put(jnp.asarray(q), rep_sh), jax.device_put(jnp.asarray(w), rep_sh),
             jax.device_put(jnp.asarray(cache), dcp_sh), jax.device_put(jnp.asarray(sl), rep_sh),
             jax.device_put(jnp.asarray(pi), rep_sh), jax.device_put(jnp.asarray(cu), rep_sh),
             jax.device_put(jnp.asarray(dist), rep_sh),
             jax.device_put(jnp.arange(R, dtype=jnp.int32), dcp_sh))
        return a

    base_case = inputs.make("gaussian")
    T = base_case["q"].shape[0]
    arrs = put(base_case)

    # ---------------------------------------------------------------- arm functions
    f0, kw0 = arm0.arm0(mesh, T)
    res["arm0_kwargs"] = {k: v for k, v in kw0.items()}

    def arm_a(q, w, cache, sl, pi, cu, dist, rank):
        return f0(q, w, cache, sl, pi, cu, dist)

    def arm0_fresh():
        f, _ = arm0.arm0(mesh, T)

        def g(q, w, cache, sl, pi, cu, dist, rank):
            return f(q, w, cache, sl, pi, cu, dist)
        return g

    ckw = dict(k=K, dcp_size=R, interleave_size=arm0.INTERLEAVE, dcp_axis_name=ax)
    use = {}

    def cand_body(q, w, cache, sl, pi, cu, dist, rank):
        use["use_incumbent"] = bool(solution.use_incumbent(q, cache, pi, sl, k=K, dcp_size=R))
        return solution.dsa_indexer_topk(q, w, cache, sl, pi, cu, dist, rank[0], **ckw)

    SPECS8 = (P(), P(), P(ax), P(), P(), P(), P(), P(ax))
    arm_c = jax.shard_map(cand_body, mesh=mesh, in_specs=SPECS8, out_specs=P(ax), check_vma=False)

    # rank-local pieces, copied from glm52_dense.py @5d6a8c6e (_local / glm52_dense_indexer_local)
    def local_table(cache, pi, sl):
        n = jnp.int32(cache.shape[0])
        return jnp.where(pi >= 0, jnp.mod(pi, n), -1).reshape(sl.shape[0], -1)

    def row_lengths_of(q, cache, sl, table, cu, dist, rank, cp_size):
        page_size = cache.shape[3]
        return _effective_row_lengths(
            seq_lens=sl, cu_q_lens=cu, distribution=dist, num_tokens=q.shape[0],
            num_positions=table.shape[1] * page_size, compression_ratio=1, cp_rank=rank,
            cp_size=cp_size, interleave_c=arm0.INTERLEAVE)

    def score_local(q, w, cache, sl, table, cu, dist, rows):
        tokens = q.shape[0]
        num_pages, _, _, page_size = cache.shape
        width = table.shape[1] * page_size
        active = cu[dist[2]].astype(jnp.int32)
        offs = jnp.minimum(jnp.minimum(cu.astype(jnp.int32), active), tokens).at[-1].set(tokens)
        wf = w.astype(jnp.float32)
        scorer = __import__("inspect").unwrap(g52.dense_logits_v2)
        with jax.named_scope("glm52_dense_score"):
            return scorer(q, cache, wf, rows, table, query_start_loc=offs, max_model_len=width,
                          q_scale=jnp.ones_like(wf), query_size=g52._DEFAULT_QUERY_SIZE,
                          cache_layout=PackedFP8Layout(num_pages, page_size=page_size),
                          query_start=jnp.int32(0), query_count=tokens, reuse_keys=False,
                          block_maxima=g52._DEFAULT_BLOCK_SIZE, visible_only=True,
                          ue8m0_scale=True, issue_depth=envs.TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH)

    def s_body(q, w, cache, sl, pi, cu, dist, rank):
        r = rank[0]
        table = local_table(cache, pi, sl)
        rows = row_lengths_of(q, cache, sl, table, cu, dist, r, R)
        scores, maxima = score_local(q, w, cache, sl, table, cu, dist, rows)
        return scores, maxima

    arm_s_full = jax.shard_map(s_body, mesh=mesh, in_specs=SPECS8, out_specs=(P(ax), P(ax)),
                               check_vma=False)

    def arm_s(*a):
        scores, maxima = arm_s_full(*a)
        return lax.bitcast_convert_type(scores[:, :K], jnp.int32)

    def topk_merge(scores, maxima, rows, rank):
        with jax.named_scope("glm52_dense_topk"):
            idxs, sc = bt.block_topk(scores, rows, k=K, block_size=g52._DEFAULT_BLOCK_SIZE,
                                     maxima=maxima, maxima_block=g52._DEFAULT_BLOCK_SIZE,
                                     return_scores=True)
        with jax.named_scope("glm52_dcp_merge"):
            sc = lax.all_gather(sc, ax, axis=1, tiled=True)
            return sparsecore_topk_dcp_merge(sc, idxs, K, dcp_rank=rank, dcp_size=R)

    # K and G take (scores, maxima) / (idxs, local_scores) through the `cache` / `pi` slots.
    def k_body(q, w, scores, sl, maxima, cu, dist, rank, pps_width):
        r = rank[0]
        rows = row_lengths_of(q, jnp.zeros((1, 1, 1, 1024), jnp.uint8), sl,
                              jnp.zeros((sl.shape[0], pps_width), jnp.int32), cu, dist, r, R)
        return topk_merge(scores, maxima, rows, r)

    def make_k(pps_width):
        def body(q, w, scores, sl, maxima, cu, dist, rank):
            return k_body(q, w, scores, sl, maxima, cu, dist, rank, pps_width)
        return jax.shard_map(body, mesh=mesh,
                             in_specs=(P(), P(), P(ax), P(), P(ax), P(), P(), P(ax)),
                             out_specs=P(ax), check_vma=False)

    def g_body(q, w, idxs, sl, lsc, cu, dist, rank):
        with jax.named_scope("glm52_dcp_merge"):
            sc = lax.all_gather(lsc, ax, axis=1, tiled=True)
            return sparsecore_topk_dcp_merge(sc, idxs, K, dcp_rank=rank[0], dcp_size=R)

    arm_g = jax.shard_map(g_body, mesh=mesh, in_specs=(P(), P(), P(ax), P(), P(ax), P(), P(), P(ax)),
                          out_specs=P(ax), check_vma=False)

    def local_no_merge(q, w, cache, sl, pi, cu, dist, rank):
        r = rank[0]
        table = local_table(cache, pi, sl)
        idxs, _ = g52.glm52_dense_indexer_local(
            q, w, cache, sl, table, cu, dist, k=K, cp_rank=r, cp_size=R,
            interleave_size=arm0.INTERLEAVE, query_size=6, chunk_rows=None, selector="auto",
            block_size=8, return_scores=True, scheduling_group_slot=None)
        return idxs

    arm_d2 = jax.shard_map(local_no_merge, mesh=mesh, in_specs=SPECS8, out_specs=P(ax),
                           check_vma=False)

    # ---------------------------------------------------------------- loop builders
    def make_loop(fn, m, name):
        """Frozen bench.py:124-133 loop (carry w through optimization_barrier), 8 operands."""
        def run(q, w, cache, sl, pi, cu, dist, rank):
            out0 = fn(q, w, cache, sl, pi, cu, dist, rank)

            def body(_, carry):
                w_c, o_c = carry
                w_c, o_c = lax.optimization_barrier((w_c, o_c))
                return (w_c, fn(q, w_c, cache, sl, pi, cu, dist, rank))
            return lax.fori_loop(0, m - 1, body, (w, out0))[1]
        run.__name__ = run.__qualname__ = f"run_{name}_M{m}"
        return jax.jit(run)

    def make_loop_all(fn, m, name):
        """Removal-phase loop: every operand goes through the barrier each iteration."""
        def run(*a):
            out0 = fn(*a)

            def body(_, carry):
                a_c, o_c = carry
                a_c, o_c = lax.optimization_barrier((a_c, o_c))
                return (a_c, fn(*a_c))
            return lax.fori_loop(0, m - 1, body, (tuple(a), out0))[1]
        run.__name__ = run.__qualname__ = f"run_{name}_M{m}"
        return jax.jit(run)

    def empty_fn(q, w, cache, sl, pi, cu, dist, rank):
        return jax.lax.with_sharding_constraint(jnp.zeros((R * T, K), jnp.int32), dcp_sh)

    compile_s = {}

    def compile_arm(fn, name, a, loop=make_loop):
        d = {}
        for m in M_SWEEP:
            t0 = time.perf_counter()
            d[m] = loop(fn, m, name).lower(*a).compile()
            compile_s[f"{name}_M{m}"] = time.perf_counter() - t0
        log("compiled", name, {m: round(compile_s[f"{name}_M{m}"], 1) for m in M_SWEEP})
        return d

    def time_call(compiled, a):
        t0 = time.perf_counter()
        o = compiled(*a)
        jax.block_until_ready(o)
        return time.perf_counter() - t0

    def fit(ms, ts):
        A = np.vstack([np.ones(len(ms)), np.asarray(ms, float)]).T
        coef, *_ = np.linalg.lstsq(A, np.asarray(ts, float), rcond=None)
        resid = np.asarray(ts) - A @ coef
        return float(coef[0]), float(coef[1]), float(np.sqrt(np.mean(resid ** 2)))

    def sweep(arm_dicts, n_reps):
        """arm_dicts: name -> (executables by M, operands)."""
        raw = {k: {m: [] for m in M_SWEEP} for k in arm_dicts}
        for _ in range(n_reps):
            for m in M_SWEEP:
                for k, (d, a) in arm_dicts.items():
                    raw[k][m].append(time_call(d[m], a))
        return raw

    def summarize(raw_arm):
        ms = list(M_SWEEP)
        med = [float(np.median(raw_arm[m][1:])) for m in ms]
        t0, t1, rms = fit(ms, med)
        lo, hi = ms[0], ms[-1]
        s_us = np.asarray([(raw_arm[hi][i] - raw_arm[lo][i]) / (hi - lo)
                           for i in range(1, len(raw_arm[hi]))]) * 1e6
        return {"t0_us": t0 * 1e6, "slope_us": t1 * 1e6, "fit_rms_us": rms * 1e6,
                "median_T_us_by_M": {str(m): v * 1e6 for m, v in zip(ms, med)},
                "paired_samples_us": [float(x) for x in s_us],
                "median_us": float(np.median(s_us)), "p90_us": float(np.percentile(s_us, 90)),
                "n_samples": int(len(s_us))}

    def run_phase(name, arm_dicts, n_sweeps, n_reps):
        for k, (d, a) in arm_dicts.items():
            for m in M_SWEEP:
                for _ in range(WARMUP):
                    time_call(d[m], a)
        sw_out, raw_all = [], []
        for s in range(n_sweeps):
            raw = sweep(arm_dicts, n_reps)
            raw_all.append({k: {str(m): v for m, v in r.items()} for k, r in raw.items()})
            summ = {k: summarize(raw[k]) for k in raw}
            sw_out.append(summ)
            log(name, f"sweep {s}", {k: (round(v["median_us"], 2), round(v["slope_us"], 2))
                                     for k, v in summ.items()})
        (out / f"raw_{name}.json").write_text(json.dumps(raw_all))
        agg = {}
        for k in arm_dicts:
            samples = sum((sw[k]["paired_samples_us"] for sw in sw_out), [])
            slopes = [sw[k]["slope_us"] for sw in sw_out]
            agg[k] = {"median_us": float(np.median(samples)),
                      "p90_us": float(np.percentile(samples, 90)),
                      "slope_us_by_sweep": slopes,
                      "t0_us_by_sweep": [sw[k]["t0_us"] for sw in sw_out],
                      "fit_rms_us_by_sweep": [sw[k]["fit_rms_us"] for sw in sw_out],
                      "median_by_sweep": [sw[k]["median_us"] for sw in sw_out],
                      "n_samples": len(samples)}
        return {"sweeps": sw_out, "agg": agg}

    def outputs_equal(fa, fb, a):
        oa, ob = np.asarray(jax.jit(fa)(*a)), np.asarray(jax.jit(fb)(*a))
        return {"shape": list(oa.shape), "bitwise_equal": bool(np.array_equal(oa, ob)),
                "rows_equal": int((oa == ob).all(-1).sum())}

    # ---------------------------------------------------------------- main phase
    try:
        main_arms = {"A": (compile_arm(arm_a, "A", arrs), arrs),
                     "B": (compile_arm(arm0_fresh(), "B", arrs), arrs),
                     "C": (compile_arm(arm_c, "C", arrs), arrs),
                     "empty": (compile_arm(empty_fn, "empty", arrs), arrs)}
        res["use"] = dict(use)
        res["hlo_sha256"] = {
            n: hashlib.sha256(re.sub(r"^HloModule [^\n]*\n", "", main_arms[n][0][8].as_text())
                              .encode()).hexdigest() for n in ("A", "B", "C")}
        single = {n: jax.jit(f).lower(*arrs).compile().as_text() for n, f in
                  (("A", arm_a), ("C", arm_c))}
        for n, txt in single.items():
            (out / f"{n}_single.optimized_hlo.txt").write_text(txt)
        res["collectives_single"] = {
            n: {k: len(re.findall(rf"\b{k}(?:-start)?\(", txt))
                for k in ("all-gather", "all-to-all", "all-reduce", "collective-permute")}
            for n, txt in single.items()}
        res["eq_A_C_gaussian"] = outputs_equal(arm_a, arm_c, arrs)
        log("eq A/C", res["eq_A_C_gaussian"], res["collectives_single"])
        ph = run_phase("main", main_arms, sweeps, reps)
        res["main"] = ph
        agg = ph["agg"]
        slopes = [s for k in ("A", "B") for s in agg[k]["slope_us_by_sweep"]]
        aa = abs(agg["A"]["median_us"] - agg["B"]["median_us"]) / agg["A"]["median_us"]
        sr = (max(slopes) - min(slopes)) / float(np.median(slopes))
        res["main_summary"] = {
            "arm0_median_us": agg["A"]["median_us"], "arm0_p90_us": agg["A"]["p90_us"],
            "armB_median_us": agg["B"]["median_us"], "cand_median_us": agg["C"]["median_us"],
            "cand_p90_us": agg["C"]["p90_us"], "aa_rel": aa, "slope_rel_range": sr,
            "noise_floor_rel": max(aa, sr),
            "rank_operand_delta_us": agg["C"]["median_us"] - agg["A"]["median_us"],
            "rank_operand_delta_rel": (agg["C"]["median_us"] - agg["A"]["median_us"])
            / agg["A"]["median_us"],
            "cand_slope_range_rel": (max(agg["C"]["slope_us_by_sweep"])
                                     - min(agg["C"]["slope_us_by_sweep"]))
            / float(np.median(agg["C"]["slope_us_by_sweep"])),
            "empty_slope_us": agg["empty"]["slope_us_by_sweep"]}
        log("main summary", res["main_summary"])
    except Exception:
        res["errors"].append("main: " + traceback.format_exc())
    res["compile_seconds"] = compile_s
    save()

    # precomputed operands for K / G
    pre = {}
    try:
        scores, maxima = jax.jit(arm_s_full)(*arrs)
        jax.block_until_ready(scores)
        rows_arr = None

        def b_body(q, w, cache, sl, pi, cu, dist, rank):
            r = rank[0]
            table = local_table(cache, pi, sl)
            rows = row_lengths_of(q, cache, sl, table, cu, dist, r, R)
            s, mx = score_local(q, w, cache, sl, table, cu, dist, rows)
            idxs, sc = bt.block_topk(s, rows, k=K, block_size=8, maxima=mx, maxima_block=8,
                                     return_scores=True)
            return idxs, sc
        idxs, lsc = jax.jit(jax.shard_map(b_body, mesh=mesh, in_specs=SPECS8,
                                          out_specs=(P(ax), P(ax)), check_vma=False))(*arrs)
        jax.block_until_ready(idxs)
        q, w, cache, sl, pi, cu, dist, rank = arrs
        pre["K"] = (q, w, scores, sl, maxima, cu, dist, rank)
        pre["G"] = (q, w, idxs, sl, lsc, cu, dist, rank)
        res["precomputed_shapes"] = {"scores": list(scores.shape), "maxima": list(maxima.shape),
                                     "idxs": list(idxs.shape), "local_scores": list(lsc.shape)}
        # K / G reproduce Arm 0's output (same pieces, same inputs)
        ka = np.asarray(jax.jit(make_k(pi.shape[0] // sl.shape[0]))(*pre["K"]))
        ga = np.asarray(jax.jit(arm_g)(*pre["G"]))
        a0 = np.asarray(jax.jit(arm_a)(*arrs))
        res["eq_pieces_vs_A"] = {"K": bool(np.array_equal(ka, a0)), "G": bool(np.array_equal(ga, a0))}
        log("pieces eq", res["eq_pieces_vs_A"])
    except Exception:
        res["errors"].append("precompute: " + traceback.format_exc())
    save()

    pps_full = int(arrs[4].shape[0] // arrs[3].shape[0])

    # ---------------------------------------------------------------- r1: removal arms
    try:
        r1 = {"A": (compile_arm(arm_a, "rA1", arrs, make_loop_all), arrs),
              "S": (compile_arm(arm_s, "S", arrs, make_loop_all), arrs)}
        if "K" in pre:
            r1["K"] = (compile_arm(make_k(pps_full), "K", pre["K"], make_loop_all), pre["K"])
            r1["G"] = (compile_arm(arm_g, "G", pre["G"], make_loop_all), pre["G"])
        res["r1"] = run_phase("r1", r1, 2 if not args.quick else 1, reps)
    except Exception:
        res["errors"].append("r1: " + traceback.format_exc())
    save()

    # ---------------------------------------------------------------- r2: no merge / one TC
    d1_arms = None
    try:
        # D1: the same rank-0 program (cp_size=2, rank 0 shard) on devs[0] alone, under a
        # 1-device shard_map so the SparseCore kernels run as in production.
        mesh1 = jax.sharding.Mesh(np.array([pair[0]]).reshape(1, 1), (arm0.LANE_AXIS, ax))
        r1s, d1s = NamedSharding(mesh1, P()), NamedSharding(mesh1, P(ax))
        case_np = inputs.global_arrays(base_case)
        npl = base_case["cache_kv"].shape[1]
        a1 = tuple(jax.device_put(jnp.asarray(x), d1s if i == 2 else r1s) for i, x in enumerate((
            case_np[0], case_np[1], case_np[2][:npl], case_np[3], case_np[4], case_np[5],
            case_np[6]))) + (jax.device_put(jnp.zeros((1,), jnp.int32), d1s),)
        d1_arms = a1
        arm_d1 = jax.shard_map(local_no_merge, mesh=mesh1, in_specs=SPECS8, out_specs=P(ax),
                               check_vma=False)
        r2 = {"A": (compile_arm(arm_a, "rA2", arrs, make_loop_all), arrs),
              "D2": (compile_arm(arm_d2, "D2", arrs, make_loop_all), arrs),
              "D1": (compile_arm(arm_d1, "D1", a1, make_loop_all), a1)}
        res["eq_D1_vs_D2_rank0"] = bool(np.array_equal(
            np.asarray(jax.jit(arm_d1)(*a1)), np.asarray(jax.jit(arm_d2)(*arrs))[:T]))
        res["r2"] = run_phase("r2", r2, 2 if not args.quick else 1, reps)
    except Exception:
        res["errors"].append("r2: " + traceback.format_exc())
    save()

    # ---------------------------------------------------------------- r3: score width
    try:
        r3 = {"A": (compile_arm(arm_a, "rA3", arrs, make_loop_all), arrs)}
        res["r3_plans"] = {}
        for pps in (256, 128, 64):
            a_w = put(base_case, pps=pps)
            fw, _ = arm0.arm0(mesh, T)

            def gw(q, w, cache, sl, pi, cu, dist, rank, fw=fw):
                return fw(q, w, cache, sl, pi, cu, dist)
            name = f"W{pps}"
            r3[name] = (compile_arm(gw, name, a_w, make_loop_all), a_w)
            try:
                plan = bt._selection_plan(T, pps * 1024, K, 8, 8, 0, forced=False, publish=0,
                                          return_scores=True)
                res["r3_plans"][name] = None if plan is None else [
                    bool(x) if isinstance(x, bool) else int(x) for x in plan]
            except Exception as e:
                res["r3_plans"][name] = repr(e)
            eq = np.array_equal(np.asarray(jax.jit(gw)(*a_w)), np.asarray(jax.jit(arm_a)(*arrs)))
            res.setdefault("r3_eq_vs_A", {})[name] = bool(eq)
        res["r3_plans"]["W512"] = [bool(x) if isinstance(x, bool) else int(x) for x in
                                   bt._selection_plan(T, 512 * 1024, K, 8, 8, 0, forced=False,
                                                      publish=0, return_scores=True)]
        res["r3"] = run_phase("r3", r3, 2 if not args.quick else 1, reps)
    except Exception:
        res["errors"].append("r3: " + traceback.format_exc())
    save()

    # ---------------------------------------------------------------- r4: ties
    ties_arrs = None
    try:
        ties_case = inputs.make("ties")
        ties_arrs = put(ties_case)
        ex_a = compile_arm(arm_a, "rA4", arrs, make_loop_all)
        r4 = {"A_gauss": (ex_a, arrs), "A_ties": (ex_a, ties_arrs)}
        if "K" in pre:
            ts, tm = jax.jit(arm_s_full)(*ties_arrs)
            q, w, cache, sl, pi, cu, dist, rank = ties_arrs
            kt = (q, w, ts, sl, tm, cu, dist, rank)
            ex_k = compile_arm(make_k(pps_full), "rK4", pre["K"], make_loop_all)
            r4["K_gauss"] = (ex_k, pre["K"])
            r4["K_ties"] = (ex_k, kt)
            pre["K_ties"] = kt
        o = np.asarray(jax.jit(arm_a)(*ties_arrs)).reshape(R, T, K)
        res["ties_rank_counts_row0"] = [int((o[r, 0] >= 0).sum()) for r in range(R)]
        res["r4"] = run_phase("r4", r4, 2 if not args.quick else 1, reps)
    except Exception:
        res["errors"].append("r4: " + traceback.format_exc())
    save()

    # ---------------------------------------------------------------- profiles
    prof = Path(args.prof_dir)
    prof.mkdir(parents=True, exist_ok=True)
    res["profiles"] = {}
    m_prof = 8
    jobs = [("A", arm_a, arrs, make_loop), ("C", arm_c, arrs, make_loop)]
    if ties_arrs is not None:
        jobs.append(("Aties", arm_a, ties_arrs, make_loop))
    jobs += [("S", arm_s, arrs, make_loop_all), ("D2", arm_d2, arrs, make_loop_all)]
    if "K" in pre:
        jobs += [("K", make_k(pps_full), pre["K"], make_loop_all),
                 ("G", arm_g, pre["G"], make_loop_all)]
    if "K_ties" in pre:
        jobs.append(("Kties", make_k(pps_full), pre["K_ties"], make_loop_all))
    if d1_arms is not None:
        jobs.append(("D1", arm_d1, d1_arms, make_loop_all))
    try:
        exe = {}
        for name, fn, a, loop in jobs:
            exe[name] = (loop(fn, m_prof, f"P{name}").lower(*a).compile(), a)
            for _ in range(2):
                time_call(*exe[name])
        tdir = prof / "plain"
        jax.profiler.start_trace(str(tdir))
        for name, (c, a) in exe.items():
            time_call(c, a)
        jax.profiler.stop_trace()
        res["profiles"]["plain"] = {"dir": "profile/plain", "order": list(exe), "M": m_prof}
        log("plain trace done")
    except Exception:
        res["errors"].append("profile plain: " + traceback.format_exc())
    save()
    try:
        opts = jax.profiler.ProfileOptions()
        adv = dict(getattr(opts, "advanced_configuration", {}) or {})
        adv["tpu_enable_kernel_profiling"] = True
        opts.advanced_configuration = adv
        tdir = prof / "counters"
        with jax.profiler.trace(str(tdir), profiler_options=opts):
            for name in ("A", "C"):
                time_call(*exe[name])
        res["profiles"]["counters"] = {"dir": "profile/counters", "order": ["A", "C"],
                                       "M": m_prof, "advanced_configuration": adv}
        log("counter trace done")
    except Exception:
        res["errors"].append("profile counters: " + traceback.format_exc())
    res["compile_seconds"] = compile_s
    save()
    log("done; errors:", len(res["errors"]))


if __name__ == "__main__":
    main()
