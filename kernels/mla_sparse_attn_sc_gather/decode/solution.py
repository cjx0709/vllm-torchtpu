"""Solution entrypoint stub for mla_sparse_attn_sc_gather (decode).
Incumbent implementation lives in vllm-torchtpu:
  vllm_torchtpu.kernels.mla.sparse.native_sc_gather + mla_sparsecore (TP2xDCP2)
Optimization implementation is deferred to single-kernel-opt after owner review.
"""


def mla_sparse_attn_sc_gather_decode(*args, **kwargs):
    raise NotImplementedError("Task contract scaffolded by target-breakdown; implement in single-kernel-opt.")
