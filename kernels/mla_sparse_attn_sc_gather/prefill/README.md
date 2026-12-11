# `mla_sparse_attn_sc_gather` (prefill)

- **说明**：GLM-5.2 Sparse MLA Attention + SparseCore Native KV Gather（`prefill` 阶段）
- **目标场景**：`prefill-49k-ext12k-c16`（`case_id=prefill_mla_sc_gather_t1024_k2048`，`calls_per_step=20`）
- **单次 Roofline 下界**：`1265.2 µs` → **单次验收目标（1.2×）**：`1518.24 µs`
- **当前框架 Incumbent 实现**：`vllm_torchtpu.kernels.mla.sparse.native_sc_gather + mla_sparsecore`
- **护栏约束**：重点优化 TC MLA 与 SC KV Gather 重叠、降低 staging HBM 放大；兼容 90K/256K 长上下文分页 KV。

## 输入

| 参数名 | Shape | Dtype | 含义与布局约束 |
|---|---|---|---|
| `q_nope_rope` | `[T=1024, H=64, D=576]` | `bfloat16` | MLA 吸收后的 query（512 nope + 64 rope） |
| `kv_cache_pool` | `[NumPages, PageSize, D_kv=576]` | `float8_e4m3fn` | 分页 FP8 KV Cache 常驻池（49K+12K 上下文） |
| `topk_indices` | `[T=1024, K=2048]` | `int32` | DSA Indexer 选出的每 token Top-2048 KV 索引 |

## 返回值

| 返回名 | Shape | Dtype | 含义与布局约束 |
|---|---|---|---|
| `attn_out` | `[T=1024, H=64, D_v=512]` | `bfloat16` | Sparse MLA 注意力输出 |
