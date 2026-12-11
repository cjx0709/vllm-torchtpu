"""Reference contract placeholder for dsa_indexer_topk (decode).
Downstream kernel-optimization will populate CPU/TPU numerical reference against incumbent:
  vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense.glm52_dense_indexer_dcp (+ block_topk + sc_topk_direct)
"""

from .spec import ENTRYPOINT, ROOFLINE_US, TARGET_US


def reference_contract_info() -> dict:
    return {
        "entrypoint": ENTRYPOINT,
        "roofline_us": ROOFLINE_US,
        "target_us": TARGET_US,
    }
