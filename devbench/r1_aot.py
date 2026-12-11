"""Compile-only (never execute) evidence for round 1 on the TPU target, one process per run.

  LIBTPU_INIT_ARGS=<dump flags> python3 r1_aot.py --tag TAG --out DIR [--tokens T]

The trace-time env (TPU_STREAMIDX_CHUNK_TOKENS / TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH) and
the framework source on PYTHONPATH (pristine 5d6a8c6e or the candidate overlay) are set by
the worker. Compiles the frozen Arm 0 call (M=1) at the primary shape P0
(T=1024, 8 seqs x 1024 pages, page_size 1024, k=2048; --tokens 128 gives the unchunked
B128 boundary used to show the decode-style single tile is unchanged) and records the tile plan, the
effective score issue depth, optimized-HLO hash (header stripped), memory_analysis and
the score-kernel custom-call scoped-memory configs.
"""
import argparse
import hashlib
import json
import os
import re
import time
import traceback
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import vllm_torchtpu  # noqa: F401  (env_override before backend init)
    import jax
    import jax.numpy as jnp

    import arm0 as arm0_mod
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.deepseek_v41.index_selection import glm52_dense as gd

    res = dict(tag=a.tag, tokens=a.tokens, jax=jax.__version__, backend=jax.default_backend(),
               glm52_dense_file=gd.__file__,
               glm52_dense_sha256=hashlib.sha256(Path(gd.__file__).read_bytes()).hexdigest(),
               env={k: os.environ.get(k) for k in (
                   "TPU_STREAMIDX_CHUNK_TOKENS", "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH",
                   "LIBTPU_INIT_ARGS")})
    T, S, pps, ps, npg, k = a.tokens, 8, 1024, 1024, 128, 2048
    width = pps * ps
    tile = gd._resolve_chunk_rows(T, width, envs.TPU_STREAMIDX_CHUNK_TOKENS)
    res["plan"] = dict(tile_rows=tile, num_tiles=T // tile,
                       env_issue_depth=envs.TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH,
                       prefill_issue_depth_default=getattr(gd, "_PREFILL_ISSUE_DEPTH", None))
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)

    def sds(shape, dt):
        return jax.ShapeDtypeStruct(shape, dt, sharding=sh)

    args = [sds((T, 32, 128), jnp.uint8), sds((T, 32), jnp.float32),
            sds((npg, 33, 4, ps), jnp.uint8), sds((S,), jnp.int32),
            sds((S * pps,), jnp.int32), sds((S + 1,), jnp.int32), sds((3,), jnp.int32)]
    fn = jax.jit(lambda *x: arm0_mod.arm0(*x, k=k))
    try:
        t0 = time.perf_counter()
        compiled = fn.lower(*args).compile()
        res["compile_s"] = time.perf_counter() - t0
    except Exception as e:
        res["error"] = "".join(traceback.format_exception_only(type(e), e))[-4000:]
        (out / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res)[-2000:], flush=True)
        return 3
    hlo = compiled.as_text()
    (out / f"{a.tag}.optimized_hlo.txt").write_text(hlo)
    body = re.sub(r"^HloModule [^\n]*\n", "", hlo)
    res["optimized_hlo_sha256_no_header"] = hashlib.sha256(body.encode()).hexdigest()
    res["custom_call_targets"] = {t: len(re.findall(rf'custom_call_target="{t}"', hlo))
                                  for t in set(re.findall(r'custom_call_target="([^"]+)"', hlo))}
    res["score_kernel_calls"] = hlo.count("fp8_paged_mqa_logits_dense_v2")
    res["scoped_memory_configs"] = sorted(set(re.findall(
        r"used_scoped_memory_configs[^\]]{0,400}\]", hlo)))[:8]
    try:
        ma = compiled.memory_analysis()
        res["memory_analysis"] = {kk: int(getattr(ma, kk)) for kk in dir(ma)
                                  if kk.endswith("_in_bytes") and not kk.startswith("_")}
    except Exception as e:
        res["memory_analysis_error"] = repr(e)
    (out / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({kk: res.get(kk) for kk in ("tag", "plan", "compile_s", "score_kernel_calls",
                                                 "optimized_hlo_sha256_no_header")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
