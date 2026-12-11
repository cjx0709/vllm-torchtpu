"""Solution entrypoint stub for dsa_indexer_topk (prefill).
Incumbent implementation lives in vllm-torchtpu:
  vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense.glm52_dense_indexer (+ streaming_topk)
Optimization implementation is deferred to single-kernel-opt after owner review.
"""


def dsa_indexer_topk_prefill(*args, **kwargs):
    raise NotImplementedError("Task contract scaffolded by target-breakdown; implement in single-kernel-opt.")
