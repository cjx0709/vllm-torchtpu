# `dsa_indexer_topk` (decode)

- **说明**：GLM-5.2 DSA Indexer Score (dense_v2) + SparseCore Top-2048（`decode` 阶段）
- **目标场景**：`decode-90k-c128-mtp5`（`case_id=decode_dsa_indexer_90k_t48_k2048`，`calls_per_step=21`）
- **单次 Roofline 下界**：`28.76 µs` → **单次验收目标（1.2×）**：`34.512 µs`
- **当前框架 Incumbent 实现**：`vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense.glm52_dense_indexer_dcp (+ block_topk + sc_topk_direct)`
- **护栏约束**：强护栏：decode-512k-c48-mtp5 (512K, T=32) 下 Indexer HBM/VALU 均显著放大，需保证 T=16/32/48 与 512K 全覆盖。

## 输入

| 参数名 | Shape | Dtype | 含义与布局约束 |
|---|---|---|---|
| `q_idx` | `[T=48, H_idx=32, D_idx=128]` | `float8_e4m3fn` | Decode Indexer query 张量（T=48 含 MTP5 verify tokens） |
| `k_idx_pool` | `[NumPages, PageSize, D_idx=128]` | `float8_e4m3fn` | DCP2 分片分页 FP8 Indexer K 缓存池（90K） |
| `seq_lens` | `[B=8]` | `int32` | 每 DP rank 8 条请求的有效上下文长度 |

## 返回值

| 返回名 | Shape | Dtype | 含义与布局约束 |
|---|---|---|---|
| `topk_indices` | `[T=48, K=2048]` | `int32` | DCP2 归并后的全局 Top-2048 稀疏索引 |
