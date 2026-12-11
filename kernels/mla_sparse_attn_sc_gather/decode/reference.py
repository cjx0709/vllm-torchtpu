"""Reference contract placeholder for mla_sparse_attn_sc_gather (decode).
Downstream kernel-optimization will populate CPU/TPU numerical reference against incumbent:
  vllm_torchtpu.kernels.mla.sparse.native_sc_gather + mla_sparsecore (TP2xDCP2)
"""

from .spec import ENTRYPOINT, ROOFLINE_US, TARGET_US


def reference_contract_info() -> dict:
    return {
        "entrypoint": ENTRYPOINT,
        "roofline_us": ROOFLINE_US,
        "target_us": TARGET_US,
    }
