"""CPU-backend probe: can the incumbent path lower/compile without a TPU device? (minimal cost)

  JAX_PLATFORMS=cpu python3 cpu_probe.py OUT_JSON

At the frozen primary shape (prod_1m_local_skew: T=1024, 8 seqs x 1024 pages, page_size 1024,
k=2048) records: (1) supports_glm52_dense_indexer on CPU, (2) the candidate entry's static path
decision, (3) jit(glm52_dense_indexer) lower on CPU, (4) cross-platform lowering of the same
function for "tpu" from the CPU backend, and (5) compile of (4) if it lowered.
"""
import json
import sys
import traceback

res = {}
import vllm_torchtpu  # noqa: F401
import jax
import jax.numpy as jnp
from kernels.dsa_indexer_topk.prefill import solution

res["backend"] = jax.default_backend()
res["jax"] = jax.__version__
T, S, pps, ps, npg, k = 1024, 8, 1024, 1024, 128, 2048
sds = [jax.ShapeDtypeStruct((T, 32, 128), jnp.float8_e4m3fn),
       jax.ShapeDtypeStruct((T, 32), jnp.float32),
       jax.ShapeDtypeStruct((npg, 33, 4, ps), jnp.uint8),
       jax.ShapeDtypeStruct((S,), jnp.int32),
       jax.ShapeDtypeStruct((S * pps,), jnp.int32),
       jax.ShapeDtypeStruct((S + 1,), jnp.int32),
       jax.ShapeDtypeStruct((3,), jnp.int32)]


def short(e):
    return "".join(traceback.format_exception_only(type(e), e)).strip()[-1500:]


try:
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense import (
        glm52_dense_indexer, supports_glm52_dense_indexer)
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout
    res["supports_on_cpu"] = bool(supports_glm52_dense_indexer(
        sds[0], sds[2], sds[4], sds[3], k=k, kv_layout=KVLayout.SEQ_ALONG_LANE, dcp_size=1))
    res["solution_use_incumbent_on_cpu"] = bool(solution.use_incumbent(
        sds[0], sds[2], sds[4], sds[3], k=k))
except Exception as e:
    res["supports_error"] = short(e)


def inc(q, w, c, sl, pi, cu, dist):
    return glm52_dense_indexer(q, w, c, sl, pi, cu, dist, k=k, scheduling_group_slot=42)


try:
    jax.jit(inc).lower(*sds)
    res["cpu_lower"] = "ok"
except Exception as e:
    res["cpu_lower"] = short(e)
try:
    low = jax.jit(inc).trace(*sds).lower(lowering_platforms=("tpu",))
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
