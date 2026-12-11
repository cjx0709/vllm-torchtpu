# kernel-aot-gate：dsa_indexer_topk / decode

候选 commit `e7e7a41565f7e14cd967211f84e04c4782c3b836`（`kernel-initial`）。候选原样复用 incumbent `glm52_dense_indexer_dcp` 的每 rank 函数体（vllm-torchtpu `5d6a8c6e`），唯一改动是 rank 由 ABI 参数 `dcp_rank` 传入，不再用 `cp_rank_as_data` 的 all-to-all 求 rank。

**结论：门禁通过（`gate_passed=true`）。** 3 个 shape × 3 种调用方式全部编译成功。候选没有确定性硬红线。相对 Arm 0，ENTRY 只少了 1 个 all-to-all 和它后面的 1 个 slice，多了 1 个 rank 参数的 copy，这些差异都有解释。数值验收不属于本门禁，性能交给 `kernel-perf-diagnosis` 实测。

## 证据

| 项 | 值 |
|---|---|
| Falcon exp / artifact | `exp-8piwf7ru12` / `art-np2r8upw9a`（SUCCEEDED，cluster `gke-tpu-train-us-central1-2-prod`，v7x 2x2x1，只用同一 chip 的 2 个 TC：device 0、1，`core_on_chip` 0/1） |
| 结果导出 | analysis `an-atqr8iyacs`：按 `SHA256SUMS.json` 重算 57 个文件，0 不一致、0 缺失 |
| 汇总 | [aot_summary.json](aot_summary.json)（由导出的 summary 提取，每个 run 的 lower/compile 时间、HLO SHA-256、ENTRY 计数、HBM memory_analysis、LLO 画像） |
| 执行范围 | 只做 lower + compile，没有在设备上执行任何计算 |
| 版本 | 镜像 `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`；jax/jaxlib 0.12.0，libtpu 0.0.50，torch-tpu 0.2.0，numpy 2.3.5，ml-dtypes 0.7.0；框架 vllm-torchtpu `5d6a8c6e7ac05334acb87df40d0d639b050dfef5`（job 内从 GitHub tarball 获取并校验 7 个文件哈希） |
| env | `TPU_DCP_INDEXER_LOCAL_WINDOW=49152`、`TPU_GLM_DENSE_INDEXER_V2=1`、`TPU_SKIP_MDS_QUERY=1` |
| 实际 libtpu flags | `import vllm_torchtpu` 追加的默认值 `--xla_tpu_use_dynamic_smem_negotiation=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=67108864 --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=67108864 --xla_tpu_use_enhanced_launch_barrier=true`；S0 另加 dump flags `--xla_jf_dump_to=<dir>/llo --xla_jf_dump_llo_text=true --xla_sc_dump_bundles_to=<dir>/sc`（`--xla_jf_*` 只放 `LIBTPU_INIT_ARGS`） |
| LLO 审计工具 | TIL repo `tools/kernel_aot_gate/llo_audit.py`（TIL commit `08b6846`，SHA-256 `342c4c2e…f613f108`），在 job 内对每个 `*final_bundles.txt` / `*packed-bundles-post-ra.txt` 运行，候选文件按归一化文件名与 Arm 0 同名文件配对后加 `--baseline` 语义再跑一次 |
| BundleHop | 未使用（静态排程与动态回放不属于必过门禁） |

## 身份核对

本地重算与 job 内重算结果一致，也与 `kernel-initial` 报告的哈希表一致。

| 文件 | SHA-256 | 对照 |
|---|---|---|
| `solution.py`（候选，commit `e7e7a41` 中的版本与工作区相同） | `cf72addc2bfc0d38d9fb5353d1d44e5ef3bfa351d2987a9611a6edcf4c24ea00` | 与 kernel-initial 报告一致 |
| 任务包 `spec.py` | `4a5c5ed8fb2cc3b5f73e77923da7e6edb362698fb4d67824a41061f7a45ef706` | 一致，也与冻结包副本一致 |
| 任务包 `reference.py` | `af71585d94d035ca81d1dd51a5d3319228f46d9b885f7661389662d682c390c1` | 一致 |
| 任务包 `baseline_jnp.py` | `1922b770ad9ccacce6811419aceff8df70db4d532d82bbc817a5393d08a96743` | 一致 |
| 任务包 `test_dsa_indexer_topk.py` | `0ae8e8291372ebef96072a49149d57f836964e96ccc4a3be974091ffe7f16d0e` | 一致 |
| 冻结 `arm0.py` | `be8b476494c525a601b8063a61a98e37c4a351334997f05c2d30af3748ab75d5` | 与 FREEZE.md 一致 |
| 冻结 `bench.py` | `f39a4e72c8e63006678b6f8796d42debfde447cc2475609d4b1902e3157900d1` | 与 FREEZE.md 一致 |
| 冻结 `inputs.py` | `3133cfbe690755394f1aacaef225c9b42593421da56c90015a0d5da3edf93f5c` | 与 FREEZE.md 一致 |
| 冻结 `render.py` | `419c1c3a61ff618b1d3cf8f396a9291896a3bf0b279a69237080aa46587eee46` | 与 FREEZE.md v1.1 一致 |
| 冻结 `freeze_manifest.py` | `526f2fd190447ffe75993cd11b72f5945b993fdba25c7002f8b9648ef9fedc2a` | 与 FREEZE.md 一致 |
| 框架 7 个文件（`glm52_dense.py`、`block_topk.py`、`sparsecore_topk.py`、`fp8/dense_logits_v2.py`、`fp8/cache.py`、`streamindex_topk.py`、`mla_attention_op.py`） | 见 [render.py](render.py) 的 `FW` | job 内全部一致（Arm 0 锁定的 5 个加 kernel-initial 新锁定的 2 个） |

本门禁新增文件：

| 文件 | SHA-256 | 作用 |
|---|---|---|
| [aot_one.py](aot_one.py) | `7cc402e7a50903f2dcb2aa3001da786b8f8439a37161051d0e2e09f95f1f51d3` | 单个 (调用方式, shape) 的 lower+compile 与 HLO 计数，每次一个独立进程 |
| [cpu_probe.py](cpu_probe.py) | `1ed3134116695260b102671f891f734480597ec63fd55f3e08bab7951349aba8` | `JAX_PLATFORMS=cpu` 下的最小编译探针 |
| [lw_check.py](lw_check.py) | `3344ef0fc02a35b4bfe771a642bd13cef8ed4d2f9cdf52f12be0fcd21423210f` | LOCAL_WINDOW 开/关的 Arm 0 HLO 哈希复核 |
| [audit_dumps.py](audit_dumps.py) | `12eb82d9f353b22c41a5d9392817c70195b7aaed880be75fdc5616588b01a95e` | dump 清单与 llo_audit 配对 |
| [render.py](render.py) | `30446331872b38d1dd2a6c747cbdf0122501a113ebda431c6df5dfad72f97a55` | manifest 生成；TIL 路径改从 `TIL_REPO` 读取（提交时用的版本 `feebeb60…a38d246` 把路径写死，其余相同；嵌入文件的哈希由 job 内的 `runtime.json` 记录） |

## 编译的 shape 与调用方式

每 rank：k=2048，pages_per_seq=512，page_size=1024，score 宽度 524288，dcp=2，interleave 4。

| shape | 说明 |
|---|---|
| S0（目标） | T=48，8 个请求各 6 token，context 89984，num_pages_local=352 |
| S1（短 context 边界） | 同结构，context 22496，num_pages_local=88 |
| S2（小 decode bucket） | T=12（2 个请求 × 6 token），num_pages_local=352 |

| 调用方式 | 说明 |
|---|---|
| `arm0` | 冻结 Arm 0：`glm52_dense_indexer_dcp`，mesh `(dcp_lane=1, dcp=2)`，参数为 `arm0.production_kwargs` |
| `cand_pack` | 候选按任务包 `test_target` 的方式调用：1-D `("dcp",)` mesh，所有输入堆叠成 `[2, ...]` 后按 `P("dcp")` 切分 |
| `cand_prod` | 候选替换生产调用点的 `_local`：与 Arm 0 相同的 mesh 和 in_specs（输入复制，cache 按 `P(dcp)` 切分），另加一个 `int32[2]` 按 `P(dcp)` 切分的 rank 操作数 |

小 case（page_size 8–32）走 `baseline_jnp` 回退路径，不经过 incumbent，本门禁没有单独编译。它们在 `kernel-initial` 的 `exp-mx9d3ywu9a` 中已在 TPU 上编译并执行（unittest 8 passed + 1 skipped）。

## 门禁表

| shape/config | lower | ENTRY/glue 与基线差异 | VMEM/spill/bundle | LLO 硬红线/advisory | 编译覆盖与限制 | 结论 |
|---|---|---|---|---|---|---|
| S0 arm0（基线） | 11.7 s lower / 40.3 s compile；输出 `int32[96,2048]` | copy 4、reshape 4、slice 4、pad 3、fusion 13、custom-call 1；all-gather 1、all-to-all 1 | TC：`fp8_paged_mqa_logits` scoped VMEM 45,277,184 B / 64 MiB；spill 57,065；TC final bundles 合计 36,121 | 硬红线 `VMEM_TO_VMEM_DMA` ×1，位于 `all_to_all.4`（Arm 0 自身）；advisory 见下 | HLO + TC LLO + SC bundle 全有 | 基线 |
| S0 cand_pack | 11.5 s / 39.8 s；`int32[2,48,2048]`；`use_incumbent=True` | copy 5、reshape 6、slice 2、fusion 14；all-gather 1、all-to-all 0 | 同上：45,277,184 B，spill 57,065；bundles 36,251 | 无硬红线 | HLO + LLO + SC 全有 | 通过 |
| S0 cand_prod | 11.7 s / 40.4 s；`int32[96,2048]`；`use_incumbent=True` | copy 5（+1）、reshape 4、slice 3（−1）、fusion 13；all-gather 1、all-to-all 0（−1） | 同上：45,277,184 B，spill 57,065；bundles 35,991 | 无硬红线 | HLO + LLO + SC 全有 | 通过 |
| S1 arm0 | 11.5 s / 8.2 s | 与 S0 arm0 相同 | HBM peak 126,558,208 B | 未 dump LLO | 只有 HLO | 基线 |
| S1 cand_pack | 11.7 s / 8.2 s | 与 S0 cand_pack 相同 | HBM peak 126,558,720 B | 未 dump LLO | 只有 HLO | 通过 |
| S1 cand_prod | 11.6 s / 8.2 s | 与 S0 cand_prod 相同（copy +1、slice −1、all-to-all −1） | HBM peak 126,558,720 B | 未 dump LLO | 只有 HLO | 通过 |
| S2 arm0 | 11.5 s / 8.0 s；`int32[24,2048]` | copy 3、dynamic-slice 1、slice 4、fusion 19；all-gather 1、all-to-all 1；`AssumeGatherIndicesInBound` ×3 | HBM peak 85,800,960 B | 未 dump LLO | 只有 HLO | 基线 |
| S2 cand_pack | 11.6 s / 8.1 s | copy 5、reshape 5、slice 2、fusion 21；all-to-all 0 | HBM peak 85,766,656 B | 未 dump LLO | 只有 HLO | 通过 |
| S2 cand_prod | 11.8 s / 8.0 s | copy 4（+1）、slice 3（−1）、all-to-all 0（−1），其余同 arm0 | HBM peak 85,801,472 B | 未 dump LLO | 只有 HLO | 通过 |
| CPU（`JAX_PLATFORMS=cpu`） | 失败 | — | — | — | 见下 | 符合预期，改用 TPU 目标编译 |

三种调用方式在每个 shape 上都有相同的 custom call：`tpu_custom_call` ×3（`fp8_paged_mqa_logits_dense_v2`、`block_topk`、`sc_topk_direct_b48_n4096_k2048_p1`，S2 为 `sc_topk_direct_b12_n4096_k2048_p1`）。HBM `temp_size_in_bytes` 在 arm0 与 cand_prod 之间完全相同（S0/S1 为 115,338,272 B，S2 为 38,696,000 B）。

### CPU 编译确认

`cpu_probe.py` 在同一 job 内以 `JAX_PLATFORMS=cpu` 单独运行：

- `supports_glm52_dense_indexer` 返回 False，`solution.use_incumbent` 返回 False。所以在 CPU 上直接调用候选会走 `baseline_jnp` 回退，编出的不是 incumbent。
- 直接 lower incumbent 的 `glm52_dense_indexer_local`（CPU 平台，以及在 CPU 后端上指定 `lowering_platforms=("tpu",)`）都失败：`ValueError: No supported SparseCore selector for tile_rows=48, score_width=524288, k=2048, return_scores=True`。原因是 `_choose_selector` 需要从当前后端读取 SparseCore 信息，CPU 后端没有 SparseCore。
- 结论：incumbent 路径在 CPU 上无法 AOT，本门禁的编译在 v7x 上执行（只编译，不执行）。

## ENTRY 差异解释

以 cand_prod 对 arm0 为准，因为它对应生产调用点：

1. **all-to-all −1，slice −1。** Arm 0 的 `cp_rank_as_data` 对 `iota(2)` 做 `all-to-all`（`s32[2,1,1]`，replica group `{'dcp'}`），再用 slice 取第 0 个元素作为本 rank 序号。候选的 rank 是输入参数，这两个 op 不再出现。
2. **copy +1。** 新的 rank 参数 `s32[1]` 有一次 copy（layout 调整，4 字节）。
3. 其余 op（score kernel、block_topk、all-gather、sc_topk_direct、合并后的 slice/reshape）的形状、layout 和 metadata 都相同，只有 op 名前缀 `jit(f)` 变成 `jit(body)`、参数编号向后移一位。
4. **LLO 副作用。** Arm 0 唯一的 `VMEM_TO_VMEM_DMA` 硬红线就在 `all_to_all.4` 内（2 TC 在同 chip 上，这个 all-to-all 被编成一次 VMEM→VMEM 的 DMA）。去掉 all-to-all 后，候选的这项为 0。

cand_pack 与 arm0 的额外差异（reshape 4→6、slice 4→2、fusion 13→14、多一个 `xs[1]` 形状的 w copy）来自任务包测试用的堆叠输入：每个输入是 `[2, ...]`，per-rank 函数里取 `x[0]`，输出再加回前导维。这是评测调用方式带来的，不属于 kernel 本身，也不会出现在生产调用点。

### 生产调用路径能否也去掉这次 all-to-all

可以，但需要框架改动，本门禁只验证了 JAX 原生 `jax.jit` 下的编译。

- 生产调用点 `mla_attention_op.py`（690–745 行）直接调用 `glm52_dense_indexer_dcp`，内部仍用 `cp_rank_as_data`，所以目前生产路径上仍有这次 all-to-all。
- 不能改成 `lax.axis_index`：框架多处注释（`fused_moe/v2/kernel.py`、`fused_moe/v2/layer.py`、`fused_moe_ep.py`、`gdn_attention.py`）说明 `axis_index` 会 lower 成 `partition-id`，而 torch_tpu 的 `jax.export` 桥接在重新编译时报 "partitionId instruction is not supported for SPMD partitioning"。这正是 `cp_rank_as_data` 用 all-to-all 求 rank 的原因。
- 在 jit 内部构造 `arange` 再按 mesh 切分也不行：它是 traced 函数里的常量，会编成 `dynamic-slice(constant, partition-id)`（`fused_moe/v2/layer.py` 的注释）。
- 可行写法是 `fused_moe_ep.py` 的 `_RANK_BUFFER`：在 jit 外部建一个 `int32[dcp]` 的设备张量，作为真实操作数按 `P(dcp)` 切分传入。cand_prod 就是这种写法，在 jax.jit 下编译通过，ENTRY 中没有 `partition-id`、`replica-id`，也没有 all-to-all。
- **未验证**：经 torch_tpu `jax.export` 桥接重新编译后是否同样成立；这个 rank 操作数如何从 attention metadata 传到 `mla_attention_op`。这些属于框架接入，留给后续节点。

## LLO / SC 静态画像（S0）

| 指标 | arm0 | cand_pack | cand_prod |
|---|---|---|---|
| TC final bundle 文件数 | 38 | 37 | 35 |
| TC final bundles 合计 | 36,121 | 36,251 | 35,991 |
| 其中 `fp8_paged_mqa_logits_dense_v2` | 32,228（steady 31,931） | 32,228 | 32,228 |
| 其中 TLP（顶层程序） | 1,657 | 1,665 | 1,620 |
| 静态 VREG spill/fill | 57,065（vld 35,663 / vst 21,402，949 个 spill 分配，全在 score kernel 的 steady 循环） | 相同 | 相同 |
| score kernel max_loop_depth / MXU-VALU 共发比 | 3 / 0.9037 | 相同 | 相同 |
| `VMEM_TO_VMEM_DMA` | 1（`all_to_all.4`） | 0 | 0 |
| SC bundle dump | 4 个文件，461,566 B | 4 个文件，461,566 B | 4 个文件，461,566 B |
| TC scoped VMEM（score kernel） | 45,277,184 B / 67,108,864 B | 相同 | 相同 |
| SC VMEM（block_topk，按 `_selection_plan` 的容量检查公式推算） | 484,864 B / 524,288 B | 相同 | 相同 |

- score kernel 的 bundle 画像在三者之间逐项相同，SC dump 的总字节数也相同。这说明候选没有改变 kernel 本身的编译结果，bundle 数的差异全部来自 ENTRY 层的小 op（all-to-all、slice、rank copy、堆叠输入的 reshape）。
- block_topk 的 plan：block_width 65536，2048 个 block，fetch_limit 2048，fetch_block 8，非 resident，1 个 buffer。SC VMEM 用量是按框架 `_selection_plan` 的容量检查公式在 job 内推算的，不是从编译器读出的分配值。
- 每个 shape 的 HBM 用量（memory_analysis）见 [aot_summary.json](aot_summary.json)。

llo_audit 结果：

- **hard_redlines**：候选（cand_pack、cand_prod）为空。Arm 0 的 `VMEM_TO_VMEM_DMA` 由 all-to-all 引起，候选已去掉。
- **advisories**（非阻断，arm0 与候选都有，且来自未改动的 incumbent kernel）：
  - `VREG_SPILL_PRESENT`：score kernel 57,065 次 spill/fill。
  - `SERIAL_DMA_WAIT_PATTERN`：score kernel 2 处、TLP 10 处，`dma.done.wait` 距离 DMA 发起不超过 12 个 bundle。
  - `STEADY_BOUNDS_CHECK_TRAP`：TLP 循环内 7 个 `shalt.err`。
  - `HIGH_RELAYOUT_OVERHEAD`：小型 slice/copy op 中 relayout 占比高（例如 `slice.35` 有 386 个 relayout op，steady 为 0）。
- 与 Arm 0 同名文件配对的 `--baseline` 审计（63 个配对文件）中，没有 `VREG_SPILL_INTRODUCED`、`NON_ISOMORPHIC_LOOP_STRUCTURE`、`OVERLAP_DEGRADATION`、`STEADY_STATE_BRANCH_INCREASE`。另有 36 个文件因 op 编号变化没有配上，这些是 ENTRY 小 op，不涉及 score kernel。

## LOCAL_WINDOW 开/关的 HLO 哈希

冻结节点记录过 "LOCAL_WINDOW 两种设置下 HLO 哈希不同，原因未定位"。本 job 用 `lw_check.py` 在同一进程内依次编译 Arm 0（S0）三次：env 不设置、设为 49152、再设为 49152。框架 `envs.TPU_DCP_INDEXER_LOCAL_WINDOW` 确实读到 0 和 49152。

结果：三份优化后 HLO（去掉 `HloModule` 首行）的 SHA-256 都是 `2487602ea8cd290fdc21c86e222260f09b04563c8a7ce3fcfc163ee84e40e267`，逐行 diff 为 0 行。

结论：LOCAL_WINDOW 不影响 Arm 0 这条路径的 HLO。这与代码一致：框架里只有 `mla_attention_op.py:742` 读取它，用在 `streamindex_topk_dcp` 回退分支，`glm52_dense_indexer_dcp` 不读。冻结 job 里出现的哈希差异本次没有复现。两次运行的区别是冻结 job 用已放置的实际数组，并且在同一进程里先编了多组循环，而本次用 `ShapeDtypeStruct`。冻结 job 没有保存两份 HLO，所以差异来源仍是**未验证**。

## 预取检查

- 候选没有使用跨调用预取（Chained Prefetch），也不依赖跨调用的 VMEM 驻留。每次调用都从 HBM 读 cache（S0 每 rank 的 cache 为 `uint8[352,33,4,1024]`，47,579,136 B），输出写回 HBM。
- 没有融合下游 op，也没有引入新的通信窗口假设。去掉 all-to-all 后，score kernel 之前少了一个 collective。
- 去掉 all-to-all 能否缩短设备时间，需要真机 trace 确认（**未验证**）。

## 12 项 Implementation Affordances 审计

候选没有新写 kernel，12 项都继承 incumbent。依据是：score kernel、block_topk、sc_topk_direct 的 HLO 调用相同，score kernel 的 LLO 画像逐项相同，SC dump 的字节数相同。

| # | 项 | 状态与证据 |
|---|---|---|
| 1 | 数据流轴与 tiling 对齐，填充计入成本 | 继承。T=48 ≤128 时按一个 tile 处理（`_resolve_chunk_rows`）；score 宽度 524288 与 block 宽度 65536 对齐 lane；S2 的 T=12 编出 `sc_topk_direct_b12_…`，未出现额外 pad op（三种调用方式的 pad 都是 3） |
| 2 | 输入多缓冲 | 继承 incumbent 的 Pallas pipeline，候选未改。score kernel 有 `SERIAL_DMA_WAIT_PATTERN` advisory（2 处），与 Arm 0 相同 |
| 3 | 输出多缓冲与 drain | 继承，未改。输出形状与 Arm 0 相同 |
| 4 | 异步早提交、晚等待；信号量配对 | 继承。`block_topk` / `sc_topk_direct` 以 `call-start`/`call-done` 异步调用，与 Arm 0 的 ENTRY 位置相同 |
| 5 | steady 块不被分支或内层回边打断 | 继承。score kernel steady bundles 31,931，max_loop_depth 3，与 Arm 0 相同；配对审计没有 `NON_ISOMORPHIC_LOOP_STRUCTURE` 或 `STEADY_STATE_BRANCH_INCREASE` |
| 6 | 短循环展开与代码膨胀、spill 同时计价 | 继承。spill 57,065 与 Arm 0 相同，没有 `VREG_SPILL_INTRODUCED`；降 spill 属于优化阶段，不在本候选范围 |
| 7 | 独立 MXU 累加器 | 继承。MXU-VALU 共发比 0.9037，与 Arm 0 相同 |
| 8 | VPU/EUP/XLU 与 MXU 重叠 | 继承，静态画像与 Arm 0 相同；动态重叠需要真机确认（未验证） |
| 9 | layout、跨 lane、pack/unpack、常量构造计价 | 新增的只有 rank 参数 1 次 `s32[1]` copy；`HIGH_RELAYOUT_OVERHEAD` 在 Arm 0 和候选中都有，来自小 slice/copy op |
| 10 | VMEM/SMEM、寄存器峰值与余量 | TC score kernel 45,277,184 B / 64 MiB（余量约 21.8 MB）；SC block_topk 推算 484,864 B / 524,288 B（余量 39,424 B）；HBM temp 与 Arm 0 相同 |
| 11 | 源码期望在 LLO 中成立；硬红线清零 | 候选硬红线为 0，ENTRY 差异已逐项解释；advisory 已列出，交给诊断节点 |
| 12 | 跨调用预取、下游 prefetch、通信 overlap 与生产一致 | 不适用：没有跨调用预取或融合。生产路径若要同样去掉 all-to-all，需要按 `_RANK_BUFFER` 的方式传 rank，经 torch_tpu export 桥接是否成立未验证 |

## 复现命令

在模型仓库根目录执行：

```bash
cd artifacts/kernel-aot-gate/dsa_indexer_topk/decode
TIL_REPO=<TIL repo checkout> python3 render.py > manifest.json
falcon workflow exp submit -f manifest.json --output json
falcon workflow exp wait <exp_id> --timeout 120m --output json
```

worker 用 POSIX sh 执行：获取框架 tarball 并校验哈希，然后依次运行 `cpu_probe.py`（`JAX_PLATFORMS=cpu`）、9 次 `aot_one.py`（每次一个进程，S0 带 dump flags）、`lw_check.py`、`audit_dumps.py`，最后写 `SHA256SUMS.json`。单次 LLO 审计也可以在本地运行：

```bash
python3 <TIL repo>/tools/kernel_aot_gate/llo_audit.py <cand>-final_bundles.txt \
  --baseline <arm0>-final_bundles.txt --output llo-audit.json
```

## 未验证项

- 经 torch_tpu `jax.export` 桥接重新编译时，以操作数传 rank 的写法是否可行；rank 张量如何接入 `mla_attention_op`。
- 去掉 all-to-all 带来的设备时间变化（交给 `kernel-perf-diagnosis`）。
- 冻结 job 中 LOCAL_WINDOW 哈希差异的来源（本次三次编译完全相同，未复现）。
- S1、S2 只有 HLO，没有 LLO dump。
- SC VMEM 用量是按框架公式推算的，不是编译器读出的分配值。
