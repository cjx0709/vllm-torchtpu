"""Compile (never execute) one (variant, shape) of dsa_indexer_topk/decode on the TPU target.

  python3 aot_one.py --variant arm0|cand_pack|cand_prod --shape S0|S1|S2 --out DIR

Run in a fresh process per call: LIBTPU_INIT_ARGS (LLO/SC bundle dump dirs) are read once at
backend init. vllm_torchtpu is imported before jax initializes a backend so env_override
appends the framework's libtpu defaults exactly as in Arm 0 / kernel-initial.

Variants
  arm0       frozen Arm 0: glm52_dense_indexer_dcp on mesh (dcp_lane=1, dcp=2), kwargs from
             kernel-eval-freeze arm0.production_kwargs (rank from cp_rank_as_data, 1 all-to-all).
  cand_pack  candidate as the task pack calls it (test_target): jit(shard_map(per_rank)) on a
             1-D ("dcp",) mesh, every operand stacked [2, ...] and sharded P("dcp").
  cand_prod  candidate as a drop-in replacement of `_local` at the production call site: same
             mesh / in_specs as arm0 (replicated operands P(), cache P(dcp)), plus a rank operand
             i32[2] sharded P(dcp) (rank as a real operand, like fused_moe_ep's _RANK_BUFFER).
Shapes (per rank; k=2048, pages_per_seq=512, page_size=1024, score width 524288)
  S0  target: T=48, 8 requests x 6 tokens, context 89984, num_pages_local=352
  S1  short context 22496: same structure, num_pages_local=88 (8 x ceil(11248/1024))
  S2  small decode bucket: T=12 (2 requests x 6 tokens), num_pages_local=352
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

SHAPES = {
    "S0": dict(tokens=48, max_num_seqs=8, pages_per_seq=512, page_size=1024,
               num_pages_local=352, k=2048, context=89984),
    "S1": dict(tokens=48, max_num_seqs=8, pages_per_seq=512, page_size=1024,
               num_pages_local=88, k=2048, context=22496),
    "S2": dict(tokens=12, max_num_seqs=8, pages_per_seq=512, page_size=1024,
               num_pages_local=352, k=2048, context=89984),
}
COLLECTIVES = ("all-gather", "all-to-all", "all-reduce", "collective-permute",
               "reduce-scatter", "partition-id", "replica-id")
GLUE = ("copy", "transpose", "convert", "bitcast-convert", "reshape", "broadcast",
        "dynamic-slice", "dynamic-update-slice", "slice", "concatenate", "pad", "fusion",
        "custom-call", "while", "conditional")


def computations(txt):
    """Split optimized HLO text into {name: body}; ENTRY is keyed 'ENTRY'."""
    out, name, buf = {}, None, []
    for line in txt.splitlines():
        m = re.match(r"^(ENTRY\s+)?(%?[\w.\-]+)\s.*\{\s*$", line)
        if m and not line.startswith(" "):
            name, buf = ("ENTRY" if m.group(1) else m.group(2)), []
            continue
        if line.startswith("}") and name is not None:
            out[name] = "\n".join(buf)
            name = None
            continue
        if name is not None:
            buf.append(line)
    return out


def op_counts(body):
    ops = {}
    for m in re.finditer(r"=\s*(?:\([^=]*?\)|[^\s=]+)\s+([a-z][a-z0-9\-]*)\(", body):
        ops[m.group(1)] = ops.get(m.group(1), 0) + 1
    return ops


def audit_hlo(txt):
    comps = computations(txt)
    entry = comps.get("ENTRY", "")
    eops = op_counts(entry)
    allops = op_counts(txt)
    cc = re.findall(r'custom_call_target="([^"]+)"', txt)
    names = re.findall(r'kernel_name\\?"?\s*[:=]\s*\\?"([A-Za-z0-9_.\-]+)', txt)
    entry_lines = [l.strip() for l in entry.splitlines() if l.strip()]
    return {
        "entry_op_counts": dict(sorted(eops.items())),
        "entry_glue": {g: eops.get(g, 0) for g in GLUE},
        "entry_collectives": {c: eops.get(c, 0) + eops.get(c + "-start", 0) for c in COLLECTIVES},
        "all_op_counts": {g: allops.get(g, 0) for g in GLUE + COLLECTIVES},
        "all_collectives": {c: len(re.findall(rf"\b{c}(?:-start)?\(", txt)) for c in COLLECTIVES},
        "custom_call_targets": {t: cc.count(t) for t in sorted(set(cc))},
        "kernel_names": sorted(set(names)),
        "sc_topk_direct_names": sorted(set(re.findall(r"sc_topk_direct_[A-Za-z0-9_]+", txt))),
        "token_counts": {t: txt.count(t) for t in (
            "block_topk", "sc_topk_direct", "fp8_paged_mqa_logits", "glm52_dcp_merge",
            "glm52_dense_score", "glm52_dense_topk")},
        "entry_params": [l for l in entry_lines if " parameter(" in l],
        "entry_root": [l for l in entry_lines if l.startswith("ROOT")],
        "num_computations": len(comps),
        "vmem_limit_bytes_in_backend_config": sorted(set(int(x) for x in re.findall(
            r'vmem_limit_bytes\\?"?\s*[:=]\s*\\?"?(\d+)', txt))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=("arm0", "cand_pack", "cand_prod"))
    ap.add_argument("--shape", required=True, choices=tuple(SHAPES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(variant=a.variant, shape=a.shape, shape_cfg=SHAPES[a.shape], tag=a.tag,
               env_local_window=os.environ.get("TPU_DCP_INDEXER_LOCAL_WINDOW"),
               libtpu_init_args_before_import=os.environ.get("LIBTPU_INIT_ARGS", ""))

    import vllm_torchtpu  # noqa: F401  (env_override before backend init)
    from kernels.dsa_indexer_topk.decode import solution
    import arm0 as arm0_mod
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    res["libtpu_init_args_effective"] = os.environ.get("LIBTPU_INIT_ARGS", "")
    res["jax"] = jax.__version__
    res["backend"] = jax.default_backend()
    devs = jax.devices()
    res["devices_used"] = [dict(id=d.id, kind=d.device_kind, coords=list(getattr(d, "coords", [])),
                                core_on_chip=getattr(d, "core_on_chip", None)) for d in devs[:2]]
    info = pltpu.get_tpu_info()
    res["tpu_info"] = dict(generation=info.generation,
                           vmem_capacity_bytes=getattr(info, "vmem_capacity_bytes", None),
                           sc_vmem_capacity_bytes=getattr(info.sparse_core, "vmem_capacity_bytes", None)
                           if info.sparse_core else None,
                           sc_num_lanes=getattr(info.sparse_core, "num_lanes", None)
                           if info.sparse_core else None)

    c = SHAPES[a.shape]
    T, S, pps, ps, npl, k = (c["tokens"], c["max_num_seqs"], c["pages_per_seq"], c["page_size"],
                             c["num_pages_local"], c["k"])
    R = 2
    per_rank = {
        "q": ((T, 32, 128), jnp.float8_e4m3fn), "weights": ((T, 32), jnp.float32),
        "cache_kv": ((npl, 33, 4, ps), jnp.uint8), "seq_lens": ((S,), jnp.int32),
        "page_indices": ((S * pps,), jnp.int32), "cu_q_lens": ((S + 1,), jnp.int32),
        "distribution": ((3,), jnp.int32),
    }
    names = list(per_rank)

    # Selection plan / SC VMEM budget of the incumbent's block_topk at this shape (derived).
    try:
        from vllm_torchtpu.kernels.deepseek_v41.index_selection import block_topk as bt
        width = pps * ps
        plan = bt._selection_plan(T, width, k, 8, 8, 0, forced=False, publish=0,
                                  return_scores=True)
        res["block_topk_plan"] = None if plan is None else dict(zip(
            ("block_width", "blocks", "fetch_limit", "fetch_block", "resident", "buffers"),
            [bool(x) if isinstance(x, bool) else int(x) for x in plan]))
        if plan is not None:
            from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streaming_topk import (
                RADIX_BUCKETS)
            block_width, blocks, fetch_limit, fetch_block, resident, buffers = plan
            lanes = info.sparse_core.num_lanes
            candidates = fetch_limit * fetch_block
            fetched = max(candidates, blocks * (8 // fetch_block))
            fixed = (RADIX_BUCKETS + blocks + max(blocks, candidates, 0) + k + k
                     + bt._length_words(T))
            chunk = bt._chunk_size(width)
            score_words = buffers * width if resident else 2 * chunk + fetched
            words = fixed + buffers * block_width + score_words
            res["block_topk_sc_vmem"] = dict(bytes=4 * words,
                                             capacity=info.sparse_core.vmem_capacity_bytes,
                                             lanes=lanes, source="derived from _selection_plan")
    except Exception as e:  # recorded only
        res["block_topk_plan_error"] = repr(e)

    use = {}
    if a.variant == "arm0":
        mesh = arm0_mod.make_mesh(devs[:R])
        f, kw = arm0_mod.arm0(mesh, T)
        res["arm0_kwargs"] = {kk: (v if isinstance(v, (int, bool, type(None))) else str(v))
                              for kk, v in kw.items()}
        rep, sh = NamedSharding(mesh, P()), NamedSharding(mesh, P(arm0_mod.DCP_AXIS))
        args = []
        for n in names:
            shape, dt = per_rank[n]
            if n == "cache_kv":
                shape = (R * shape[0],) + shape[1:]
            args.append(jax.ShapeDtypeStruct(shape, dt, sharding=sh if n == "cache_kv" else rep))
        fn = jax.jit(f)
    elif a.variant == "cand_pack":
        mesh = Mesh(np.array(devs[:R]), ("dcp",))
        sh = NamedSharding(mesh, P("dcp"))
        kwargs = dict(k=k, dcp_size=R, interleave_size=4, dcp_axis_name="dcp")

        def body(*xs):
            x = [v[0] for v in xs]
            use["use_incumbent"] = bool(solution.use_incumbent(
                x[0], x[2], x[4], x[3], k=k, dcp_size=R))
            return solution.dsa_indexer_topk(*x, **kwargs)[None]
        fn = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("dcp"),) * 8,
                                   out_specs=P("dcp"), check_vma=False))
        args = [jax.ShapeDtypeStruct((R,) + per_rank[n][0], per_rank[n][1], sharding=sh)
                for n in names]
        args.append(jax.ShapeDtypeStruct((R,), jnp.int32, sharding=sh))
    else:  # cand_prod
        mesh = arm0_mod.make_mesh(devs[:R])
        ax = arm0_mod.DCP_AXIS
        rep, sh = NamedSharding(mesh, P()), NamedSharding(mesh, P(ax))
        kwargs = dict(k=k, dcp_size=R, interleave_size=4, dcp_axis_name=ax)

        def body(q, w, cache, sl, pi, cu, dist, rank):
            use["use_incumbent"] = bool(solution.use_incumbent(q, cache, pi, sl, k=k, dcp_size=R))
            return solution.dsa_indexer_topk(q, w, cache, sl, pi, cu, dist, rank[0], **kwargs)
        fn = jax.jit(jax.shard_map(body, mesh=mesh,
                                   in_specs=(P(), P(), P(ax), P(), P(), P(), P(), P(ax)),
                                   out_specs=P(ax), check_vma=False))
        args = []
        for n in names:
            shape, dt = per_rank[n]
            if n == "cache_kv":
                shape = (R * shape[0],) + shape[1:]
            args.append(jax.ShapeDtypeStruct(shape, dt, sharding=sh if n == "cache_kv" else rep))
        args.append(jax.ShapeDtypeStruct((R,), jnp.int32, sharding=sh))

    t0 = time.perf_counter()
    lowered = fn.lower(*args)
    res["lower_s"] = time.perf_counter() - t0
    stable = lowered.as_text()
    t0 = time.perf_counter()
    compiled = lowered.compile()
    res["compile_s"] = time.perf_counter() - t0
    hlo = compiled.as_text()
    res.update(use)
    stem = f"{a.variant}_{a.shape}{('_' + a.tag) if a.tag else ''}"
    (out / f"{stem}.optimized_hlo.txt").write_text(hlo)
    (out / f"{stem}.stablehlo.mlir.txt").write_text(stable)
    res["optimized_hlo_sha256"] = hashlib.sha256(hlo.encode()).hexdigest()
    body_only = re.sub(r"^HloModule [^\n]*\n", "", hlo)
    res["optimized_hlo_sha256_no_header"] = hashlib.sha256(body_only.encode()).hexdigest()
    res["stablehlo_sha256"] = hashlib.sha256(stable.encode()).hexdigest()
    oi = compiled.out_info if hasattr(compiled, "out_info") else None
    try:
        sds = jax.eval_shape(fn, *args)
        res["out"] = dict(shape=list(sds.shape), dtype=str(sds.dtype))
    except Exception as e:
        res["out_error"] = repr(e)
    try:
        ma = compiled.memory_analysis()
        res["memory_analysis"] = {kk: int(getattr(ma, kk)) for kk in dir(ma)
                                  if kk.endswith("_in_bytes") and not kk.startswith("_")}
    except Exception as e:
        res["memory_analysis_error"] = repr(e)
    res["hlo_audit"] = audit_hlo(hlo)
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({kk: res[kk] for kk in ("variant", "shape", "lower_s", "compile_s", "out",
                                            "optimized_hlo_sha256")}, default=str), flush=True)


if __name__ == "__main__":
    sys.exit(main())
