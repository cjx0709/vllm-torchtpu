"""Contract smoke test for dsa_indexer_topk (prefill)."""
from . import reference, spec


def test_contract_metadata():
    assert spec.KERNEL_NAME == "dsa_indexer_topk"
    assert spec.PHASE == "prefill"
    assert abs(spec.TARGET_US - spec.ROOFLINE_US * 1.2) < 1e-3
    info = reference.reference_contract_info()
    assert info["entrypoint"] == spec.ENTRYPOINT
