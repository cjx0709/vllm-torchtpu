"""Task contract specification for dsa_indexer_topk (decode)."""

KERNEL_NAME = "dsa_indexer_topk"
PHASE = "decode"
SCENARIO_ID = "decode-90k-c128-mtp5"
CASE_ID = "decode_dsa_indexer_90k_t48_k2048"
CALLS_PER_STEP = 21
ROOFLINE_US = 28.76
TARGET_US = 34.512
ENTRYPOINT = "dsa_indexer_topk_decode"
TOL = {'recall_at_2048': 0.995}
INPUTS = [{'name': 'q_idx', 'shape': '[T=48, H_idx=32, D_idx=128]', 'dtype': 'float8_e4m3fn', 'description': 'Decode Indexer query 张量（T=48 含 MTP5 verify tokens）'}, {'name': 'k_idx_pool', 'shape': '[NumPages, PageSize, D_idx=128]', 'dtype': 'float8_e4m3fn', 'description': 'DCP2 分片分页 FP8 Indexer K 缓存池（90K）'}, {'name': 'seq_lens', 'shape': '[B=8]', 'dtype': 'int32', 'description': '每 DP rank 8 条请求的有效上下文长度'}]
OUTPUTS = [{'name': 'topk_indices', 'shape': '[T=48, K=2048]', 'dtype': 'int32', 'description': 'DCP2 归并后的全局 Top-2048 稀疏索引'}]
