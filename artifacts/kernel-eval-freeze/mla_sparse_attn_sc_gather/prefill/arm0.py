"""Arm 0: the framework's existing sparse MLA prefill path, unmodified.

Calls the public entry
`vllm_torchtpu.layers.core.attention_interface.sparse_mla_attention`
(vllm-torchtpu 5d6a8c6e, attention_interface.py:1023) with the arguments the
production call site passes (`layers/adapter/attention.py:2389
_build_sparse_mla_op`):

- `nope_spec`, `rope_spec` from `PallasMLAttentionBackend.get_sparse_kv_cache_specs`
  (the factory `runner/kv_cache_manager.py` uses), kv-cache dtype fp8, layouts
  from `TPU_SPARSE_MLA_{NOPE,ROPE}_LAYOUT` (default sparsecore);
- `sm_scale=layer.scale`, `k_scale` = checkpoint per-tensor scale (static
  floats; values do not change the work);
- `allow_masked_dense=False` (`TPU_MLA_MASKED_DENSE_ENABLED` unset in the
  production prefill job, so `admit_layer` never admits a layer);
- `sparsecore_gather_ring=True` (`additional_config` has no
  `tpu_sparse_mla_sc_gather_ring`, so `sparse_mla_sc_gather_ring` returns True).

Inside, the entry writes this step's KV (`scatter_{nope,rope}_sparsecore_cache`)
and runs `sparse_ragged_paged_attention`, which statically unrolls
`cdiv(T, 64) = 16` chunks of SparseCore gather (`sc_native_sc_gather_*`) +
TensorCore attention (`MLA-sparsecore-*`). One entry call therefore equals the
16 x (gather + MLA) per layer seen in the production XPlane.
"""

import numpy as np

NUM_PAGES = 240
PAGE_SIZE = 1024
HEAD_SIZE = 512 + 64  # kv_lora_rank + qk_rope_head_dim (MLAAttentionSpec.head_size)
KV_CACHE_DTYPE = "fp8"

ENTRY = "vllm_torchtpu.layers.core.attention_interface.sparse_mla_attention"
SPARSECORE_GATHER_RING = True
ALLOW_MASKED_DENSE = False


def cache_specs(num_pages=NUM_PAGES, page_size=PAGE_SIZE):
    """(nope_spec, rope_spec) exactly as the production allocator builds them."""
    from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend

    return PallasMLAttentionBackend.get_sparse_kv_cache_specs(
        num_pages, page_size, HEAD_SIZE, KV_CACHE_DTYPE
    )


def make_mesh(device):
    import jax

    return jax.sharding.Mesh(np.array([device]), ("x",))


def make_arm0(mesh, nope_spec, rope_spec, sm_scale, k_scale):
    """`f(ql_nope, q_pe, kv_c_normed, k_pe, nope, rope, topk, seq_lens,
    block_tables, query_start_loc, request_distribution) -> (nope, rope, out)`.
    """
    from vllm_torchtpu.layers.core.attention_interface import sparse_mla_attention

    def arm0(ql_nope, q_pe, kv_c_normed, k_pe, kv_cache_nope, kv_cache_rope,
             topk_indices, seq_lens, block_tables, query_start_loc,
             request_distribution):
        return sparse_mla_attention(
            ql_nope, q_pe, kv_c_normed, k_pe, kv_cache_nope, kv_cache_rope,
            topk_indices, seq_lens, block_tables, query_start_loc,
            request_distribution, mesh, nope_spec, rope_spec,
            sm_scale=sm_scale, k_scale=k_scale,
            allow_masked_dense=ALLOW_MASKED_DENSE,
            sparsecore_gather_ring=SPARSECORE_GATHER_RING,
        )

    return arm0
