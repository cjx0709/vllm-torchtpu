"""CPU-backend probe: can the incumbent path lower/compile without a TPU device? (minimal cost)

  JAX_PLATFORMS=cpu python3 cpu_probe.py OUT_JSON

Records, at the target per-rank shapes: (1) supports_glm52_dense_indexer on CPU, (2) the
candidate entry's static path decision, (3) jit(glm52_dense_indexer_local).lower on CPU,
(4) cross-platform lowering of the same function for "tpu" from the CPU backend, and
(5) compile of (4) if it lowered.
"""
import json
import sys
import traceback

res = {}
import vllm_torchtpu  # noqa: F401
import jax
import jax.numpy as jnp
from kernels.dsa_indexer_topk.decode import solution

res["backend"] = jax.default_backend()
res["jax"] = jax.__version__
T, S, pps, ps, npl, k = 48, 8, 512, 1024, 352, 2048
sds = [jax.ShapeDtypeStruct((T, 32, 128), jnp.float8_e4m3fn),
       jax.ShapeDtypeStruct((T, 32), jnp.float32),
       jax.ShapeDtypeStruct((npl, 33, 4, ps), jnp.uint8),
       jax.ShapeDtypeStruct((S,), jnp.int32),
       jax.ShapeDtypeStruct((S, pps), jnp.int32),
       jax.ShapeDtypeStruct((S + 1,), jnp.int32),
       jax.ShapeDtypeStruct((3,), jnp.int32)]


def short(e):
    return "".join(traceback.format_exception_only(type(e), e)).strip()[-1500:]


try:
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense import (
        glm52_dense_indexer_local, supports_glm52_dense_indexer)
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout
    q = jnp.zeros(sds[0].shape, sds[0].dtype)
    c = jnp.zeros(sds[2].shape, sds[2].dtype)
    pi = jnp.zeros((S * pps,), jnp.int32)
    sl = jnp.zeros((S,), jnp.int32)
    res["supports_on_cpu"] = bool(supports_glm52_dense_indexer(
        q, c, pi, sl, k=k, kv_layout=KVLayout.SEQ_ALONG_LANE, dcp_size=2))
    res["solution_use_incumbent_on_cpu"] = bool(solution.use_incumbent(q, c, pi, sl, k=k, dcp_size=2))
except Exception as e:
    res["supports_error"] = short(e)


def local(q, w, c, sl, table, cu, dist):
    return glm52_dense_indexer_local(q, w, c, sl, table, cu, dist, k=k, cp_rank=jnp.int32(0),
                                     cp_size=2, interleave_size=4, return_scores=True)


try:
    jax.jit(local).lower(*sds)
    res["cpu_lower"] = "ok"
except Exception as e:
    res["cpu_lower"] = short(e)
try:
    low = jax.jit(local).trace(*sds).lower(lowering_platforms=("tpu",))
    res["cross_lower_tpu"] = "ok"
    try:
        low.compile()
        res["cross_compile_tpu_on_cpu"] = "ok"
    except Exception as e:
        res["cross_compile_tpu_on_cpu"] = short(e)
except Exception as e:
    res["cross_lower_tpu"] = short(e)
open(sys.argv[1], "w").write(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
