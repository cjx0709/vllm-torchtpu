"""Task contract specification for mla_sparse_attn_sc_gather (decode)."""

KERNEL_NAME = "mla_sparse_attn_sc_gather"
PHASE = "decode"
SCENARIO_ID = "decode-90k-c128-mtp5"
CASE_ID = "decode_mla_sc_gather_t48_k2048"
CALLS_PER_STEP = 78
ROOFLINE_US = 32.95
TARGET_US = 39.54
ENTRYPOINT = "mla_sparse_attn_sc_gather_decode"
TOL = {'rtol': 0.02, 'atol': 0.02}
INPUTS = [{'name': 'q_nope_rope', 'shape': '[T=48, H_local=32, D=576]', 'dtype': 'bfloat16', 'description': 'TP2 切分后每 TC 32 heads query（T=48 含 MTP5 6 verify tokens/req）'}, {'name': 'kv_cache_pool', 'shape': '[NumPages, PageSize, D_kv=576]', 'dtype': 'float8_e4m3fn', 'description': 'DCP2 分片分页 FP8 KV Cache 常驻池（90K 上下文）'}, {'name': 'topk_indices', 'shape': '[T=48, K=2048]', 'dtype': 'int32', 'description': 'DSA Indexer 选出的 Top-2048 物理页/槽索引'}]
OUTPUTS = [{'name': 'attn_out', 'shape': '[T=48, H_local=32, D_v=512]', 'dtype': 'bfloat16', 'description': 'DCP2 LSE 合并后的本地 Sparse MLA 输出'}]
