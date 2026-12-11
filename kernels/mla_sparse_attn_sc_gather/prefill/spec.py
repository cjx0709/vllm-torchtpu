"""Task contract specification for mla_sparse_attn_sc_gather (prefill)."""

KERNEL_NAME = "mla_sparse_attn_sc_gather"
PHASE = "prefill"
SCENARIO_ID = "prefill-49k-ext12k-c16"
CASE_ID = "prefill_mla_sc_gather_t1024_k2048"
CALLS_PER_STEP = 20
ROOFLINE_US = 1265.2
TARGET_US = 1518.24
ENTRYPOINT = "mla_sparse_attn_sc_gather_prefill"
TOL = {'rtol': 0.02, 'atol': 0.02}
INPUTS = [{'name': 'q_nope_rope', 'shape': '[T=1024, H=64, D=576]', 'dtype': 'bfloat16', 'description': 'MLA 吸收后的 query（512 nope + 64 rope）'}, {'name': 'kv_cache_pool', 'shape': '[NumPages, PageSize, D_kv=576]', 'dtype': 'float8_e4m3fn', 'description': '分页 FP8 KV Cache 常驻池（49K+12K 上下文）'}, {'name': 'topk_indices', 'shape': '[T=1024, K=2048]', 'dtype': 'int32', 'description': 'DSA Indexer 选出的每 token Top-2048 KV 索引'}]
OUTPUTS = [{'name': 'attn_out', 'shape': '[T=1024, H=64, D_v=512]', 'dtype': 'bfloat16', 'description': 'Sparse MLA 注意力输出'}]
