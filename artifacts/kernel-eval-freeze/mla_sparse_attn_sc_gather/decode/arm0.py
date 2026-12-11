"""Arm 0: the framework's DCP sparse MLA entry, called unchanged.

Arm 0 = vllm-torchtpu 5d6a8c6e
`vllm_torchtpu.layers.core.attention_interface.sparse_mla_attention_dcp`
with the arguments the production call site passes
(`layers/adapter/attention.py:2498 _build_sparse_mla_dcp_op`):

    sparse_mla_attention_dcp(ql_nope, q_pe, kv_c_normed, k_pe, kv_cache_nope,
        kv_cache_rope, local_topk_indices, seq_lens, block_tables,
        query_start_loc, request_distribution, mesh, nope_spec, rope_spec,
        sm_scale=layer.scale, k_scale=k_scale, dcp_size=2, interleave_size=4,
        sparsecore_gather_ring=True)

- `mesh`: production uses `get_or_create_dcp_mesh()` = axes ("dcp_lane",
  "dcp"), shape (world // dcp, dcp). The benchmark builds the same two axes
  over one DCP group, shape (1, 2), on the two TensorCores of one v7x chip
  (production DCP replica groups are {0,1},{2,3},... i.e. adjacent devices).
- `nope_spec` / `rope_spec`: `PallasMLAttentionBackend.get_sparse_kv_cache_specs`
  semantics, i.e. `SparseMLAKVCacheSpec.create(..., KVCacheLayout(envs.
  TPU_SPARSE_MLA_{NOPE,ROPE}_LAYOUT))` with the env defaults "sparsecore",
  kv_packing 4 (fp8). Caches are uint32 SparseCore words.
- `sparsecore_gather_ring=True`: `sparse_mla_sc_gather_ring` default.
- All other knobs (TPU_MLA_SPARSE_SPLIT_Q=0, TPU_DCP_MLA_TOPK_CAP=0,
  TPU_SPARSE_MLA_CHUNK_TOKENS unset) keep framework defaults; the production
  decode job (exp-baxuyt6ftv) sets none of them.
"""

import numpy as np

import inputs as _inputs

ENTRY = "vllm_torchtpu.layers.core.attention_interface.sparse_mla_attention_dcp"


def pick_dcp_devices():
    """Two TensorCores of one chip (same coords), else the first two devices."""
    import jax

    devs = jax.devices()
    by_chip = {}
    for d in devs:
        key = tuple(getattr(d, "coords", (d.id,)))
        by_chip.setdefault(key, []).append(d)
    for key in sorted(by_chip):
        group = sorted(by_chip[key], key=lambda d: getattr(d, "core_on_chip", 0))
        if len(group) >= 2:
            return group[:2]
    return devs[:2]


def make_mesh(devices):
    from jax.sharding import Mesh
    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, DCP_LANE_AXIS_NAME

    assert DCP_AXIS_NAME == "dcp"
    return Mesh(np.array(devices).reshape(1, _inputs.DCP_SIZE),
                (DCP_LANE_AXIS_NAME, DCP_AXIS_NAME))


def cache_specs():
    import jax.numpy as jnp
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.mla.kv_cache_utils import (
        KVCacheLayout, KVCacheType, SparseMLAKVCacheSpec, get_dtype_packing)

    packing = get_dtype_packing(jnp.float8_e4m3fn)
    nope = SparseMLAKVCacheSpec.create(
        KVCacheType.NOPE, KVCacheLayout(envs.TPU_SPARSE_MLA_NOPE_LAYOUT),
        _inputs.NUM_PAGES, _inputs.PAGE_SIZE, _inputs.LKV, packing)
    rope = SparseMLAKVCacheSpec.create(
        KVCacheType.ROPE, KVCacheLayout(envs.TPU_SPARSE_MLA_ROPE_LAYOUT),
        _inputs.NUM_PAGES, _inputs.PAGE_SIZE, _inputs.ROPE, packing)
    return nope, rope


def make_arm0(mesh, nope_spec, rope_spec, sm_scale, k_scale):
    """Callable in the entry's array-argument order; returns
    (kv_cache_nope, kv_cache_rope, out, lse) exactly as the entry does."""
    from vllm_torchtpu.layers.core.attention_interface import sparse_mla_attention_dcp

    def arm0(ql_nope, q_pe, kv_c_normed, k_pe, kv_cache_nope, kv_cache_rope,
             local_topk_indices, seq_lens, block_tables, query_start_loc,
             request_distribution):
        return sparse_mla_attention_dcp(
            ql_nope, q_pe, kv_c_normed, k_pe, kv_cache_nope, kv_cache_rope,
            local_topk_indices, seq_lens, block_tables, query_start_loc,
            request_distribution, mesh, nope_spec, rope_spec,
            sm_scale=sm_scale, k_scale=k_scale,
            dcp_size=_inputs.DCP_SIZE, interleave_size=_inputs.INTERLEAVE,
            sparsecore_gather_ring=True)

    return arm0
