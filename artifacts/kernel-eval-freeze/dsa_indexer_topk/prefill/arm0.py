"""Arm 0: framework incumbent `glm52_dense_indexer`, called exactly like production.

Production call site (vllm-torchtpu 5d6a8c6e,
src/vllm_torchtpu/layers/adapter/custom_ops/mla_attention_op.py:540-575):

    q = jax.lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
    if glm_dense_v2 and supports_glm52_dense_indexer(q, cache_kv, page_indices,
            seq_lens, k=topk, kv_layout=kv_layout, dcp_size=1, chunk_rows=chunk_tokens):
        topk_indices = glm52_dense_indexer(q, weights, cache_kv, seq_lens, page_indices,
            cu_q_lens, distribution, k=topk, chunk_rows=chunk_tokens,
            scheduling_group_slot=scheduling_group_slot)

`glm_dense_v2` = TPU_GLM_DENSE_INDEXER_V2 (default True, production sets 1). This branch
returns before `select_with_glm52_prefill_window`, so production passes the full page
table (pages_per_seq = max_model_len / 1024 = 1024, score width 1048576). The 64-page
window only applies to the non-v2 `streamindex_topk` fallback.

The K append (`indexer_k_append`) that precedes the call is outside the timed region.
No framework code is modified.
"""
import jax
import jax.numpy as jnp

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout
from vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense import (
    glm52_dense_indexer,
    supports_glm52_dense_indexer,
)

# Layer 42 is the first full-indexer layer of PP4 stage 2; production derives the slot
# from the layer prefix via streamidx_config.layer_scheduling_group_slot.
SCHEDULING_GROUP_SLOT = 42
TOPK = 2048


def chunk_tokens():
    return envs.TPU_STREAMIDX_CHUNK_TOKENS


def supported(q, cache_kv, page_indices, seq_lens, k=TOPK):
    return supports_glm52_dense_indexer(
        q, cache_kv, page_indices, seq_lens, k=k,
        kv_layout=KVLayout.SEQ_ALONG_LANE, dcp_size=1, chunk_rows=chunk_tokens())


def arm0(q_bytes, weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution,
         *, k=TOPK, scheduling_group_slot=SCHEDULING_GROUP_SLOT):
    """Same arguments as the production op: q arrives as uint8 bytes of fp8."""
    q = jax.lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
    return glm52_dense_indexer(
        q, weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution,
        k=k, chunk_rows=chunk_tokens(), scheduling_group_slot=scheduling_group_slot)
