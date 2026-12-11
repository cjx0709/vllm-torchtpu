"""Arm 0 wrapper for dsa_indexer_topk / decode (frozen, never replaced).

Calls the unmodified public entry of vllm-torchtpu develop/glm52-serving @ 5d6a8c6e:
  vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense.glm52_dense_indexer_dcp
with the keyword arguments the production call site passes
(src/vllm_torchtpu/layers/adapter/custom_ops/mla_attention_op.py:700-745):

  mesh                  -> (dcp_lane=1, dcp=2) mesh, same axis names as
                           distributed/dcp.py get_or_create_dcp_mesh
  k                     -> 2048 (topk_tokens)
  dcp_size              -> 2
  interleave_size       -> 4  (--cp-kv-cache-interleave-size 4)
  chunk_rows            -> envs.TPU_STREAMIDX_CHUNK_TOKENS (unset in production -> None)
  a2a_merge             -> _dcp_indexer_a2a_for_bucket(48, TPU_DCP_INDEXER_A2A_MERGE=False, 64)
                           = False (all_gather merge)
  scheduling_group_slot -> layer index in production; unused when num_tiles == 1
                           (decode T=48 is one tile), so it is passed as None here.

The timed region is the whole glm52_dense_indexer_dcp call (shard_map body incl.
cp_rank_as_data all_to_all, dense_logits_v2 scoring, block_topk, all_gather merge and
sparsecore_topk_dcp_merge).
"""
import numpy as np

ENTRY = ("vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense."
         "glm52_dense_indexer_dcp")
FRAMEWORK_COMMIT = "5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
# SHA-256 of framework files on the Arm 0 path at FRAMEWORK_COMMIT (git show 5d6a8c6e:<path>).
FRAMEWORK_FILES_SHA256 = {
    "src/vllm_torchtpu/kernels/deepseek_v41/index_selection/glm52_dense.py":
        "d44c886b093b7fa71be4d2fe68453f8526074360a77791facb9d0250a188cfde",
    "src/vllm_torchtpu/kernels/deepseek_v41/index_selection/block_topk.py":
        "9dd782c0bb16e8c469e8851ea93c8b00fb745d52a020f25c8aad0284a50c33bd",
    "src/vllm_torchtpu/kernels/deepseek_v4/sparsecore_topk.py":
        "5329def90dda7aa4223794c2fd0f669fe69a24350bdd3a282d2281c2c8d63390",
    "src/vllm_torchtpu/kernels/deepseek_v41/index_selection/fp8/dense_logits_v2.py":
        "f3849c3153ee2c296662bb7353712a714b81c110143e71ff8110412955c5d294",
    "src/vllm_torchtpu/layers/adapter/custom_ops/mla_attention_op.py":
        "eb4bc70cb9ff49ab36f4109ebdeaa4f900cebae676c148de73314077af1e0d6a",
}

K = 2048
DCP_SIZE = 2
INTERLEAVE = 4
DCP_AXIS = "dcp"
LANE_AXIS = "dcp_lane"


def make_mesh(devices):
    import jax
    assert len(devices) == DCP_SIZE
    return jax.sharding.Mesh(np.array(devices).reshape(1, DCP_SIZE), (LANE_AXIS, DCP_AXIS))


def production_kwargs(num_tokens):
    """Static kwargs exactly as mla_attention_op.py:700-745 derives them for this bucket.

    `_dcp_indexer_a2a_for_bucket` (mla_attention_op.py:273) is `enabled and num_tokens >=
    min_tokens`; it is restated here instead of imported because importing
    mla_attention_op pulls in torch / torch_tpu, which would claim the TPU before JAX.
    """
    from vllm_torchtpu import envs
    a2a = bool(envs.TPU_DCP_INDEXER_A2A_MERGE) and num_tokens >= int(
        envs.TPU_DCP_INDEXER_A2A_MIN_TOKENS)
    return dict(k=K, dcp_size=DCP_SIZE, interleave_size=INTERLEAVE,
                chunk_rows=envs.TPU_STREAMIDX_CHUNK_TOKENS, a2a_merge=a2a,
                scheduling_group_slot=None)


def production_predicate(q, cache_local, page_indices, seq_lens):
    """The production dispatch predicate (supports_glm52_dense_indexer) on per-rank shapes."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense import (
        supports_glm52_dense_indexer)
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import KVLayout
    return bool(envs.TPU_GLM_DENSE_INDEXER_V2) and supports_glm52_dense_indexer(
        q, cache_local, page_indices, seq_lens, k=K, kv_layout=KVLayout.SEQ_ALONG_LANE,
        dcp_size=DCP_SIZE, chunk_rows=envs.TPU_STREAMIDX_CHUNK_TOKENS)


def arm0(mesh, num_tokens):
    """Return f(q, w, cache_global, seq_lens, page_indices, cu_q_lens, distribution).

    cache_global is uint8[dcp*num_pages_local, 33, 4, page_size] sharded P(dcp) on dim 0;
    the result is int32[dcp*T, k] sharded P(dcp) (rank r owns rows [r*T, (r+1)*T)).
    """
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense import (
        glm52_dense_indexer_dcp)
    kw = production_kwargs(num_tokens)

    def f(q, w, cache, seq_lens, page_indices, cu_q_lens, distribution):
        return glm52_dense_indexer_dcp(q, w, cache, seq_lens, page_indices, cu_q_lens,
                                       distribution, mesh=mesh, dcp_axis_name=DCP_AXIS, **kw)
    return f, kw
