"""Compile (never execute) one (variant, shape) of dsa_indexer_topk/prefill on the TPU target.

  python3 aot_one.py --variant arm0|cand --shape P0|S49|S61|B512|B128|B1000 --out DIR [--tag T]

Run in a fresh process per call: LIBTPU_INIT_ARGS (LLO/SC bundle dump dirs) are read once at
backend init. vllm_torchtpu is imported before jax initializes a backend so env_override
appends the framework's libtpu defaults exactly as in Arm 0 / kernel-initial.

Variants (both jitted, inputs are ShapeDtypeStructs on jax.devices()[0], single TC)
  arm0  frozen Arm 0 (kernel-eval-freeze arm0.py): q as uint8 bytes, bitcast to fp8 inside,
        glm52_dense_indexer(chunk_rows=envs.TPU_STREAMIDX_CHUNK_TOKENS, slot=42).
  cand  candidate kernels.dsa_indexer_topk.prefill.solution.dsa_indexer_topk (commit 2dec7c6):
        q already float8_e4m3fn (task ABI).
Shapes (k=2048, page_size=1024)
  P0     frozen primary case prod_1m_local_skew: T=1024, max_num_seqs=8, pages_per_seq=1024
         (score width 1048576), num_pages=128 -- production page table width
  S49    spec prefill_dsa_indexer_49k_t1024_k2048: T=1024, 1 seq, pages_per_seq=64 (width 65536),
         num_pages=64
  S61    spec prefill_dsa_indexer_61k_tail_t1024_k2048: same shapes as S49 (only data differs);
         compiled again in its own process to confirm the identical program
  B512   boundary: T=512 at production width (2 tiles of 256)
  B128   boundary: T=128 at production width (unchunked single tile -> different selector branch)
  B1000  boundary: T=1000 at production width (T not a multiple of 256 -> 4 tiles of 250 rows)
Visible length (e.g. 54785..55808, not a multiple of the 1024 key tile) is data, not a static
shape: it does not change the compiled program (dense_logits_v2 visible_only reads it at run time).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

PROD = dict(max_num_seqs=8, pages_per_seq=1024, num_pages=128)
SPEC = dict(max_num_seqs=1, pages_per_seq=64, num_pages=64)
SHAPES = {
    "P0": dict(tokens=1024, **PROD),
    "S49": dict(tokens=1024, **SPEC),
    "S61": dict(tokens=1024, **SPEC),
    "B512": dict(tokens=512, **PROD),
    "B128": dict(tokens=128, **PROD),
    "B1000": dict(tokens=1000, **PROD),
}
PAGE_SIZE, K = 1024, 2048
COLLECTIVES = ("all-gather", "all-to-all", "all-reduce", "collective-permute",
               "reduce-scatter")
GLUE = ("copy", "transpose", "convert", "bitcast-convert", "bitcast", "reshape", "broadcast",
        "dynamic-slice", "dynamic-update-slice", "slice", "concatenate", "pad", "fusion",
        "custom-call", "while", "conditional", "sort", "async-start", "async-done")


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


def custom_calls(txt):
    calls = []
    for line in txt.splitlines():
        if "custom_call_target=" not in line:
            continue
        m = re.match(r"\s*(?:ROOT\s+)?(%?[\w.\-]+)\s*=\s*(.*?)\s+custom-call\(", line)
        tgt = re.search(r'custom_call_target="([^"]+)"', line)
        kn = re.search(r'kernel_name\\?"?\s*[:=]\s*\\?"([A-Za-z0-9_.\-]+)', line)
        vm = re.search(r'vmem_limit_bytes\\?"?\s*[:=]\s*\\?"?(\d+)', line)
        sg = re.search(r"_scheduling_group_id=\"?(\d+)", line)
        operands = re.search(r"custom-call\((.*?)\)(?:,|$)", line)
        calls.append(dict(
            name=m.group(1) if m else None, result=(m.group(2)[:300] if m else None),
            target=tgt.group(1) if tgt else None, kernel_name=kn.group(1) if kn else None,
            vmem_limit_bytes=int(vm.group(1)) if vm else None,
            scheduling_group=int(sg.group(1)) if sg else None,
            operands=(operands.group(1)[:600] if operands else None), line_bytes=len(line)))
    return calls


def audit_hlo(txt):
    comps = computations(txt)
    entry = comps.get("ENTRY", "")
    eops = op_counts(entry)
    allops = op_counts(txt)
    entry_lines = [l.strip() for l in entry.splitlines() if l.strip()]
    return {
        "entry_op_counts": dict(sorted(eops.items())),
        "entry_glue": {g: eops.get(g, 0) for g in GLUE},
        "entry_collectives": {c: eops.get(c, 0) + eops.get(c + "-start", 0) for c in COLLECTIVES},
        "all_op_counts": {g: allops.get(g, 0) for g in GLUE + COLLECTIVES},
        "all_collectives": {c: len(re.findall(rf"\b{c}(?:-start)?\(", txt)) for c in COLLECTIVES},
        "custom_calls": custom_calls(txt),
        "token_counts": {t: txt.count(t) for t in (
            "streaming_topk", "block_topk", "sparsecore_topk", "paged_mqa_logits",
            "glm52_dense_score", "glm52_dense_topk", "_scheduling_group_id")},
        "entry_params": [l[:400] for l in entry_lines if " parameter(" in l],
        "entry_root": [l[:400] for l in entry_lines if l.startswith("ROOT")],
        "entry_lines": [l[:240] for l in entry_lines][:200],
        "num_computations": len(comps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=("arm0", "cand"))
    ap.add_argument("--shape", required=True, choices=tuple(SHAPES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.variant}_{a.shape}{('_' + a.tag) if a.tag else ''}"
    c = SHAPES[a.shape]
    res = dict(variant=a.variant, shape=a.shape, shape_cfg=c, tag=a.tag, k=K, page_size=PAGE_SIZE,
               libtpu_init_args_before_import=os.environ.get("LIBTPU_INIT_ARGS", ""))

    import vllm_torchtpu  # noqa: F401  (env_override before backend init)
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    import arm0 as arm0_mod
    from kernels.dsa_indexer_topk.prefill import solution
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.deepseek_v41.index_selection import glm52_dense as gd

    res["libtpu_init_args_effective"] = os.environ.get("LIBTPU_INIT_ARGS", "")
    res["jax"] = jax.__version__
    res["backend"] = jax.default_backend()
    dev = jax.devices()[0]
    res["device"] = dict(id=dev.id, kind=dev.device_kind, coords=list(getattr(dev, "coords", [])),
                         core_on_chip=getattr(dev, "core_on_chip", None))
    info = pltpu.get_tpu_info()
    res["tpu_info"] = dict(
        generation=info.generation,
        vmem_capacity_bytes=getattr(info, "vmem_capacity_bytes", None),
        sc_vmem_capacity_bytes=getattr(info.sparse_core, "vmem_capacity_bytes", None)
        if info.sparse_core else None,
        sc_num_lanes=getattr(info.sparse_core, "num_lanes", None) if info.sparse_core else None)

    T, S, pps, npg = c["tokens"], c["max_num_seqs"], c["pages_per_seq"], c["num_pages"]
    width = pps * PAGE_SIZE
    chunk = envs.TPU_STREAMIDX_CHUNK_TOKENS
    tile = gd._resolve_chunk_rows(T, width, chunk)
    res["plan"] = dict(score_width=width, chunk_rows_env=chunk, tile_rows=tile,
                       num_tiles=T // tile, pipelined=T // tile > 1,
                       selector=gd._choose_selector(tile, width, K, return_scores=False,
                                                    pipelined=T // tile > 1),
                       score_buffer_f32_bytes_per_tile=4 * tile * width,
                       source="derived from glm52_dense._resolve_chunk_rows/_choose_selector")
    sh = jax.sharding.SingleDeviceSharding(dev)
    sds = lambda shape, dt: jax.ShapeDtypeStruct(shape, dt, sharding=sh)
    q_dt = jnp.uint8 if a.variant == "arm0" else jnp.float8_e4m3fn
    args = [sds((T, 32, 128), q_dt), sds((T, 32), jnp.float32),
            sds((npg, 33, 4, PAGE_SIZE), jnp.uint8), sds((S,), jnp.int32),
            sds((S * pps,), jnp.int32), sds((S + 1,), jnp.int32), sds((3,), jnp.int32)]
    res["inputs"] = [[list(x.shape), str(x.dtype)] for x in args]
    q_fp8 = jax.ShapeDtypeStruct((T, 32, 128), jnp.float8_e4m3fn)
    res["supported"] = bool(arm0_mod.supported(q_fp8, args[2], args[4], args[3], k=K))
    # v2: the model-repo solution.py at 5c8ce79 is a stub without use_incumbent; the candidate
    # lives in the framework and is compiled through the frozen arm0 entry.
    res["use_incumbent"] = (bool(solution.use_incumbent(q_fp8, args[2], args[4], args[3], k=K))
                            if hasattr(solution, "use_incumbent") else None)

    if a.variant == "arm0":
        fn = jax.jit(lambda *x: arm0_mod.arm0(*x, k=K))
    else:
        fn = solution.dsa_indexer_topk  # already jax.jit(static k)
    call = (lambda *x: fn(*x)) if a.variant == "arm0" else (lambda *x: fn(*x, k=K))
    try:
        t0 = time.perf_counter()
        lowered = fn.lower(*args) if a.variant == "arm0" else fn.lower(*args, k=K)
        res["lower_s"] = time.perf_counter() - t0
        stable = lowered.as_text()
        (out / f"{stem}.stablehlo.mlir.txt").write_text(stable)
        res["stablehlo_sha256"] = hashlib.sha256(stable.encode()).hexdigest()
        t0 = time.perf_counter()
        compiled = lowered.compile()
        res["compile_s"] = time.perf_counter() - t0
    except Exception as e:  # recorded; the gate decides
        res["error"] = "".join(traceback.format_exception_only(type(e), e))[-4000:]
        res["traceback"] = traceback.format_exc()[-8000:]
        (out / f"{stem}.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(dict(variant=a.variant, shape=a.shape, error=res["error"][-600:])),
              flush=True)
        return 3
    hlo = compiled.as_text()
    (out / f"{stem}.optimized_hlo.txt").write_text(hlo)
    res["optimized_hlo_sha256"] = hashlib.sha256(hlo.encode()).hexdigest()
    body_only = re.sub(r"^HloModule [^\n]*\n", "", hlo)
    res["optimized_hlo_sha256_no_header"] = hashlib.sha256(body_only.encode()).hexdigest()
    abstract = jax.eval_shape(call, *args)
    res["out"] = dict(shape=list(abstract.shape), dtype=str(abstract.dtype))
    try:
        ma = compiled.memory_analysis()
        res["memory_analysis"] = {kk: int(getattr(ma, kk)) for kk in dir(ma)
                                  if kk.endswith("_in_bytes") and not kk.startswith("_")}
    except Exception as e:
        res["memory_analysis_error"] = repr(e)
    res["hlo_audit"] = audit_hlo(hlo)
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({kk: res.get(kk) for kk in ("variant", "shape", "lower_s", "compile_s", "out",
                                                 "use_incumbent", "plan", "optimized_hlo_sha256")},
                     default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
