# `dsa_indexer_topk` (prefill)

- **说明**：GLM-5.2 DSA Indexer Score (dense_v2) + SparseCore Top-2048（`prefill` 阶段）
- **目标场景**：`prefill-49k-ext12k-c16`（`case_id=prefill_dsa_indexer_49k_t1024_k2048`，`calls_per_step=6`）
- **单次 Roofline 下界**：`618.36 µs` → **单次验收目标（1.2×）**：`742.032 µs`
- **当前框架 Incumbent 实现**：`vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense.glm52_dense_indexer (+ streaming_topk)`
- **护栏约束**：强护栏：prefill-90k-ext12k-c16 与 prefill-256k-ext12k-c16 下 Indexer 占比成倍增长，TC-SC Overlap 必须随序列长度稳定扩展。

## 输入

| 参数名 | Shape | Dtype | 含义与布局约束 |
|---|---|---|---|
| `q_idx` | `[T=1024, H_idx=32, D_idx=128]` | `float8_e4m3fn` | Indexer query 张量与权重系数 |
| `k_idx_pool` | `[NumPages, PageSize, D_idx=128]` | `float8_e4m3fn` | 分页 FP8 Indexer K 缓存池（49K+12K） |
| `seq_lens` | `[B]` | `int32` | 各请求有效上下文长度 |

## 返回值

| 返回名 | Shape | Dtype | 含义与布局约束 |
|---|---|---|---|
| `topk_indices` | `[T=1024, K=2048]` | `int32` | 每 query token 选出的 Top-2048 稀疏索引 |
