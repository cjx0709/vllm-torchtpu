"""Task contract specification for dsa_indexer_topk (prefill)."""

KERNEL_NAME = "dsa_indexer_topk"
PHASE = "prefill"
SCENARIO_ID = "prefill-49k-ext12k-c16"
CASE_ID = "prefill_dsa_indexer_49k_t1024_k2048"
CALLS_PER_STEP = 6
ROOFLINE_US = 618.36
TARGET_US = 742.032
ENTRYPOINT = "dsa_indexer_topk_prefill"
TOL = {'recall_at_2048': 0.995}
INPUTS = [{'name': 'q_idx', 'shape': '[T=1024, H_idx=32, D_idx=128]', 'dtype': 'float8_e4m3fn', 'description': 'Indexer query 张量与权重系数'}, {'name': 'k_idx_pool', 'shape': '[NumPages, PageSize, D_idx=128]', 'dtype': 'float8_e4m3fn', 'description': '分页 FP8 Indexer K 缓存池（49K+12K）'}, {'name': 'seq_lens', 'shape': '[B]', 'dtype': 'int32', 'description': '各请求有效上下文长度'}]
OUTPUTS = [{'name': 'topk_indices', 'shape': '[T=1024, K=2048]', 'dtype': 'int32', 'description': '每 query token 选出的 Top-2048 稀疏索引'}]
