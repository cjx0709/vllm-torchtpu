# `mla_sparse_attn_sc_gather` (decode)

- **说明**：GLM-5.2 Sparse MLA Attention + SparseCore Native KV Gather（`decode` 阶段）
- **目标场景**：`decode-90k-c128-mtp5`（`case_id=decode_mla_sc_gather_t48_k2048`，`calls_per_step=78`）
- **单次 Roofline 下界**：`32.95 µs` → **单次验收目标（1.2×）**：`39.54 µs`
- **当前框架 Incumbent 实现**：`vllm_torchtpu.kernels.mla.sparse.native_sc_gather + mla_sparsecore (TP2xDCP2)`
- **护栏约束**：需兼容 decode-512k-c48-mtp5 (T=32, 512K KV) 及 MTP5 Draft (T=16)。

## 输入

| 参数名 | Shape | Dtype | 含义与布局约束 |
|---|---|---|---|
| `q_nope_rope` | `[T=48, H_local=32, D=576]` | `bfloat16` | TP2 切分后每 TC 32 heads query（T=48 含 MTP5 6 verify tokens/req） |
| `kv_cache_pool` | `[NumPages, PageSize, D_kv=576]` | `float8_e4m3fn` | DCP2 分片分页 FP8 KV Cache 常驻池（90K 上下文） |
| `topk_indices` | `[T=48, K=2048]` | `int32` | DSA Indexer 选出的 Top-2048 物理页/槽索引 |

## 返回值

| 返回名 | Shape | Dtype | 含义与布局约束 |
|---|---|---|---|
| `attn_out` | `[T=48, H_local=32, D_v=512]` | `bfloat16` | DCP2 LSE 合并后的本地 Sparse MLA 输出 |
