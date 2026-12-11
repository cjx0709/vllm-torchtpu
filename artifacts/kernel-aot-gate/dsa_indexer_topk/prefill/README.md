# kernel-aot-gate：dsa_indexer_topk / prefill（sub-7f70723d-6b6）

## 结论

**门禁通过（gate_passed = true）**，可以进入 `kernel-perf-diagnosis`。

- 候选：commit `2dec7c628edce8f80239d0e54e1ed80e50a21d17`。`solution.py` 原样复用 incumbent `glm52_dense_indexer`。
- 6 个 shape 在 v7x 上都对 Arm 0 和候选各编译一次，共 12 次，全部成功，只编译不执行。6 个 shape 是：冻结主用例（生产宽度 1M）、spec 49k、spec 61k_tail、3 个边界 shape。
- 每个 shape 上，候选与 Arm 0 的 ENTRY 只差 1 个 `bitcast-convert`：候选少 1 个。原因是 ABI 的 q 已经是 fp8，Arm 0 收 uint8 后要先 bitcast。custom-call、copy、transpose、convert、collective 的数量都相同。
- LLO：两边的硬红线都是 0，包括 `VMEM_TO_VMEM_DMA`。score kernel 的 LLO 画像逐项相同。候选与 Arm 0 同名配对的 `--baseline` 审计全部配上：P0 60/60，S49 38/38。配对审计没有新增 advisory，也没有 `VREG_SPILL_INTRODUCED` 或 `NON_ISOMORPHIC_LOOP_STRUCTURE`。
- CPU 上无法 AOT。最小探针确认 `JAX_PLATFORMS=cpu` 时 SparseCore selector 不可用，详见“CPU 编译确认”一节。

Falcon：exp-ajekm7eltf / art-9ovns5k52l。集群 cluster-2（`gke-tpu-train-us-central1-2-prod`），节点池 `tpu-4chips-pool-10-2x2x1`，v7x 2x2x1。状态 SUCCEEDED，运行时间 16:48:48–17:02:32Z（2026-12-10）。

## 门禁表

ENTRY 计数来自优化后 HLO 的 ENTRY computation；“Δ”表示候选减 Arm 0。

| shape/config | lower | ENTRY/glue 与基线差异 | VMEM/spill/bundle | LLO 硬红线/advisory | 编译覆盖与限制 | 结论 |
|---|---|---|---|---|---|---|
| **P0** `prod_1m_local_skew`：T=1024，8 seq × 1024 页，宽 1,048,576；4 tile × 256 行，`streaming_topk` | arm0 42.0 s / 55.3 s；cand 40.4 s / 55.2 s（两边都带 dump）；输出 `int32[1024,2048]` | Arm 0：copy 5、bitcast-convert 1、bitcast 24、reshape 2、slice 2、pad 2、fusion 16、custom-call 4，transpose/convert/collective 都是 0。候选：bitcast-convert Δ−1，其余相同 | score kernel scoped VMEM 44,449,792 B / limit 67,043,328 B；score kernel spill 38,165；TC final bundles：arm0 32,971，cand 31,859 | 硬红线 0；advisory 与 Arm 0 相同（见下） | HLO、TC LLO、SC bundle 都有 | 通过 |
| **S49** spec `prefill_dsa_indexer_49k_t1024_k2048`：T=1024，1 seq × 64 页，宽 65,536；4 tile × 256 行 | arm0 39.4 s / 51.7 s；cand 47.9 s / 51.7 s（带 dump）；输出 `int32[1024,2048]` | Arm 0：copy 6、bitcast-convert 1、bitcast 9、slice 1、pad 2、fusion 10、custom-call 4。候选：bitcast-convert Δ−1，其余相同 | scoped VMEM 44,445,696 B / 67,043,328 B；spill 38,133；bundles：arm0 31,962，cand 30,854 | 硬红线 0；advisory 与 Arm 0 相同 | HLO、TC LLO、SC bundle 都有 | 通过 |
| **S61** spec `prefill_dsa_indexer_61k_tail_t1024_k2048`：shape 与 S49 相同 | arm0 40.4 s / 6.6 s；cand 47.5 s / 6.3 s | 与 S49 相同。优化后 HLO SHA-256 与 S49 一致（arm0 `8e61e52d…`，cand `226b8b9f…`），说明编出的是同一个程序 | 同 S49 | 未 dump LLO（程序与 S49 相同） | 只有 HLO | 通过 |
| **B512** 边界：T=512，生产宽度，2 tile × 256 行 | arm0 20.6 s / 6.3 s；cand 19.7 s / 6.3 s；输出 `int32[512,2048]` | Arm 0：copy 3、bitcast-convert 1、pad 1、fusion 14、custom-call 2。候选：bitcast-convert Δ−1，其余相同 | HBM temp：arm0 2,153,179,104 B，cand 2,151,049,216 B | 未 dump LLO | 只有 HLO | 通过 |
| **B128** 边界：T=128，生产宽度，1 个 tile，不走流水，`tile_rows=128` | arm0 10.5 s / 6.1 s；cand 10.6 s / 6.2 s；输出 `int32[128,2048]` | Arm 0：copy 2、bitcast-convert 1、pad 1、fusion 9、custom-call 1，共 2 个 tpu_custom_call（单 tile 的 score 和 topk 各 1 个）。候选：bitcast-convert Δ−1 | HBM temp：arm0 538,474,752 B，cand 537,950,464 B | 未 dump LLO | 只有 HLO | 通过 |
| **B1000** 边界：T=1000，不是 256 的倍数，生产宽度，4 tile × 250 行 | arm0 40.3 s / 6.7 s；cand 40.5 s / 6.5 s；输出 `int32[1000,2048]` | Arm 0：copy 5、bitcast-convert 1、pad 6、fusion 13、custom-call 4。候选：bitcast-convert Δ−1。pad 6 比 P0 多 4 个，这是 incumbent 自己处理 250 行 tile 时生成的，两边相同 | HBM temp：arm0 4,299,099,776 B，cand 4,294,971,040 B | 未 dump LLO | 只有 HLO | 通过 |
| CPU（`JAX_PLATFORMS=cpu`），P0 shape | 失败 | — | — | — | 见“CPU 编译确认” | 符合预期，改在 TPU 上编译 |

“可见长度不是 key tile 整数倍”的情况不对应静态 shape。`seq_lens` 是运行时数据，`dense_logits_v2` 的 visible_only 在运行时读取它，编出的程序不变。这种情况由 kernel-initial 的设备运行覆盖：spec 49k 的 seq_len 是 55808，即 54.5 × 1024，那次输出与 Arm 0 逐位相同（exp-wmoat02ljx）。

### LLO advisory（P0 与 S49 中候选和 Arm 0 相同）

| code | 位置 | 内容 |
|---|---|---|
| `VREG_SPILL_PRESENT` | `fp8_paged_mqa_logits_dense_v2` | P0 为 38,165 次 spill/fill（vld 25,903，vst 12,262），647 个 spill 分配，全部在 steady 循环内；S49 为 38,133 次 |
| `SERIAL_DMA_WAIT_PATTERN` | score kernel 2 处、TLP 10 处 | `dma.done.wait` 距离 DMA 发起不超过 12 个 bundle |
| `STEADY_BOUNDS_CHECK_TRAP` | TLP | 循环体内有 10 个 `shalt.err`，共 14 个 |
| `HIGH_RELAYOUT_OVERHEAD` | ENTRY 小 op：P0 有 `convert_reduce_fusion`、`copy.8.inputs_1_`、`compare_reduce_fusion.2`、`reshape.84`；S49 有 2 处 | 每个文件的 relayout op 在 24–96 个之间，都不在 steady 循环内 |

## ENTRY 差异逐条解释

逐行 diff P0 的 Arm 0 与候选 ENTRY（参数名不计），只有下面三处差异，S49 和三个边界 shape 的结构相同：

1. **`bitcast-convert` −1。** Arm 0 的参数 0 是 `u8[1024,32,128]`，要先 `bitcast_convert_type` 转成 `f8e4m3fn`，与生产调用点一致：`mla_attention_op.py` 收到的 q 是字节。候选按任务包 ABI 直接收 fp8，省掉这一步。在 LLO 里，这一步对应 1 个 1,086 bundle 的独立 kernel（`bitcast_convert_type.inputs_0_`）。候选少这个文件，这是 TC final bundles 少 1,112 的主要来源，其余是 TLP 少 31 个 bundle、copy 多 5 个。这是 kernel-initial 已报告的初版 glue，作用方向是减少 op。
2. **weights 的 `copy-start`/`copy-done` −1 对。** Arm 0 的 MSA 把 weights `f32[1024,32]`（128 KiB）异步预取到 VMEM（`S(1)`），再做 layout copy。候选直接从参数 copy。两边都有 `copy.8.inputs_1_`（layout {0,1}→{1,0}），所以 ENTRY 的 `copy` 数都是 5。这一处差异是编译器内存分配的不同决策，源码里没有对应改动，同步 copy 和异步 copy 的耗时差异要在设备上确认（**未验证**）。
3. **参数名不同**（`x_N_` 对应 `page_indices`/`seq_lens`/…）。这只影响 HLO 文本，不改变计算。

score kernel 的 4 个 `fp8_paged_mqa_logits_dense_v2` custom-call 以及 `streaming_topk` 的 call-start/call-done，在两边的结果 shape、`scoped_memory_configs` 和 operand 顺序上都相同，只是 q operand 从 `%bitcast_convert_type.inputs_0_` 变成了 `%inputs_0_`。

## spec 64 页与生产 1M 宽度的 HLO 差异（供决定是否修 spec）

下表对比同一个候选在两种页表下的编译结果（S49 对 P0）：

| 项 | spec 64 页（S49/S61） | 生产 1M（P0） | 说明 |
|---|---|---|---|
| 页表 | `i32[64]`，1 seq | `i32[8192]`，8 seq × 1024 页 | 生产是每个 seq 一张完整页表 |
| score 宽度 | 65,536 | 1,048,576 | 相差 16 倍 |
| tile 数 / tile_rows / selector | 4 / 256 / `streaming_topk`（流水） | 4 / 256 / `streaming_topk`（流水） | 相同 |
| 每 tile 的 score 中间量 | `f32[256,65536]`，64 MiB | `f32[256,1048576]`，1 GiB | TC 写出、SC 读入，HBM 流量相差 16 倍 |
| HBM temp / peak | 268,066,016 B / 162,413,568 B | 4,294,958,752 B / 2,184,427,008 B | 相差约 16 倍 |
| argument bytes | 12,978,176 | 21,661,184 | cache 分别为 64 页和 128 页 |
| ENTRY | copy 6、bitcast 9、slice 1、fusion 10、pad 2（`s32[1,1,128]`） | copy 5、bitcast 24、reshape 2、slice 2、fusion 16、pad 2（`s32[8,16,128]`） | 差别来自 seq 数（1 对 8）和页表 reshape `[8192]→[8,16,64]`，都是小 op |
| custom-call | 8 个（4 score + 4 topk） | 8 个 | 相同 |
| score kernel LLO | 26,796 bundles，spill 38,133 | 26,835 bundles，spill 38,165 | 几乎相同：宽度只进入循环次数，不改变 kernel 代码 |
| SC bundle dump | 576,012 B | 576,168 B | 几乎相同 |
| 优化后 HLO SHA-256（cand） | `226b8b9f…` | `1cfb7c64…` | 不同 |

结论：两种页表编出的 kernel 代码基本一样，差别在于运行时的工作量。spec 64 页时 score 中间量和 SC topk 的扫描宽度都只有生产的 1/16，设备时间不能代表生产。冻结基线的 2069.8 µs 是在生产宽度（local_skew）上测的。建议 spec 的目标用例改用生产完整页表（每个 seq 1024 页），或者至少把 P0 列为性能主用例。是否修改由主 agent 决定。

## 身份核对

本地重算的值、`git show 2dec7c6:<path>` 的值，以及 job 内 `runtime.json` 记录的 `embedded_files_sha256`，三者一致：

| 文件 | SHA-256 | 对照 |
|---|---|---|
| `solution.py`（候选，commit 2dec7c6） | `00317811971bf73ca58ae059de5a3ded22fb530c91a20e195790c8ca97770c9e` | 与 kernel-initial 报告一致 |
| 任务包 `spec.py` | `9e81619e7d4dab528b6411857a49f77686162147842d9c54a6536dbae3a5d4bd` | FREEZE.md 一致 |
| 任务包 `reference.py` | `efe5620668306458c862e70faa729bc14dd07ede71d0d61f37dbe8f0b26f310f` | FREEZE.md 一致 |
| 任务包 `baseline_jnp.py` | `47ce4d064f65589cb5d7d91b51c4248c3c8d457d9eb2e3317983385676e3bcee` | 与 kernel-initial 报告一致 |
| 任务包 `test_dsa_indexer_topk.py` | `f8c415bccc9f3b957110de56feb24d9171daa935ea3b862f6ecc6f672899eae2` | 与 kernel-initial 报告一致 |
| 冻结 `inputs.py` | `88cef42eeb4c59baf3f37251158b048f7f8952c46143eabaecc849b5057a3d88` | FREEZE.md 一致 |
| 冻结 `arm0.py` | `42c07b251b3d6c3a51f79fb6bf7747d8ee6cfa59fb1f00fc2a820a675f126110` | FREEZE.md 一致 |
| 冻结 `bench.py` | `0fe5bd4b9e37feb42b15ae2762773aeb9ccd30d0635fef4be3fab9b995a36e9e` | FREEZE.md 一致（v3） |
| 冻结 `run_job.sh` | `1763b67c5ac999e7cbaee50e45da3b424a31e630e65806b347e4c3baf7525254` | FREEZE.md 一致 |
| 冻结 `render.py` | `b968b3cdfe52ffc6cdacb7927bc0fbf1ea6e9b827694ba4f427642736b732f2c` | FREEZE.md 一致 |
| 框架 5d6a8c6e，11 个文件 | 与 kernel-initial 报告一致：`glm52_dense.py` `d44c886b…`、`dense_logits_v2.py` `f3849c31…`、`cache.py` `bc84d23a…`、`tuned.py` `6498def3…`、`block_topk.py` `9dd782c0…`、`indexer.py` `5d2515d6…`、`streaming_topk.py` `3006b3f9…`、`streamindex_topk.py` `58fbe8e4…`、`sparsecore_topk.py` `5329def9…`、`mla_attention_op.py` `eb4bc70c…`、`envs.py` `8e66085f…` | job 内逐文件断言通过 |

`vllm_torchtpu` 从下载的 5d6a8c6e 源码导入（`runtime.json` 的 `vllm_torchtpu_imported_from` 指向 job 内的下载目录），不是镜像自带的版本。

## CPU 编译确认

`cpu_probe.py` 在同一个 job 里以 `JAX_PLATFORMS=cpu` 单独运行，使用 P0 shape：

- `supports_glm52_dense_indexer` 返回 False，`solution.use_incumbent` 也返回 False。所以在 CPU 上调用候选会走 `baseline_jnp`，编出的不是 incumbent。
- 直接 lower `glm52_dense_indexer`（CPU 平台，以及在 CPU 后端上指定 `lowering_platforms=("tpu",)`）都失败：`ValueError: No supported SparseCore selector for tile_rows=256, score_width=1048576, k=2048, return_scores=False`。原因是 `_choose_selector` 需要从当前后端读取 SparseCore 信息，CPU 后端没有。
- 因此本门禁改为在 v7x 上只编译。所有 aot 进程都只调用 `lower()`、`compile()`、`eval_shape()`，不分配也不执行设备数组。

## 版本与编译参数

| 项 | 值 |
|---|---|
| 镜像 | `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0` |
| 框架 | vllm-torchtpu `5d6a8c6e7ac05334acb87df40d0d639b050dfef5`（job 内从 GitHub tarball 下载，并核对哈希） |
| 包版本 | jax 0.12.0、jaxlib 0.12.0、libtpu 0.0.50、torch-tpu 0.2.0、numpy 2.3.5、ml-dtypes 0.7.0 |
| 目标 | TPU7x（generation 7），device 0（单 TC）；TC VMEM 容量 67,108,864 B，SC VMEM 容量 524,288 B，SC 16 lanes |
| env | `TPU_GLM_DENSE_INDEXER_V2=1`、`TPU_SKIP_MDS_QUERY=1`；`TPU_STREAMIDX_CHUNK_TOKENS` 不设，与生产一致 |
| libtpu flags | `import vllm_torchtpu` 追加 `--xla_tpu_use_dynamic_smem_negotiation=true --xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes=67108864 --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=67108864 --xla_tpu_use_enhanced_launch_barrier=true`；P0/S49 另加 `--xla_jf_dump_to=<dir>/llo --xla_jf_dump_llo_text=true --xla_sc_dump_bundles_to=<dir>/sc` |
| 调用参数 | `k=2048`，`scheduling_group_slot=42`，`chunk_rows=None`（T=1024 对应 4 × 256 行，T=1000 对应 4 × 250 行，T=128 对应 1 个 tile） |
| LLO 审计工具 | TIL repo `tools/kernel_aot_gate/llo_audit.py`（TIL commit `08b6846`，SHA-256 `342c4c2eaa880fec9d9ef1e60f28cc53683162b723ea588b3f8878849613f108`）。job 内对每个 `*final_bundles.txt` 运行；候选文件按归一化名称与 Arm 0 配对，再按 `--baseline` 语义运行一次 |
| BundleHop | 未使用。静态排程和动态回放不属于必过门禁 |

本目录的 job 脚本（job 内也核对了哈希）：

| 文件 | SHA-256 | 作用 |
|---|---|---|
| [aot_one.py](aot_one.py) | `37ae4ecd1f4042f579e68fb3be1a6d3b2de5c222aa9b6ef3c870059b277c0ac2` | 单个 (variant, shape) 只编译：保存 HLO 审计、memory_analysis、tile 计划和 HLO 文件 |
| [cpu_probe.py](cpu_probe.py) | `ca5c712571351de9b52dde2e8c61b49a44778f7ab7f811f00c70949b962d99d3` | `JAX_PLATFORMS=cpu` 下的最小编译探针 |
| [audit_dumps.py](audit_dumps.py) | `b3a788a2937e3f6d1f47fd763afb16300cf5b5408b5873848903abae9f399b46` | dump 清单统计和 llo_audit 配对 |
| [render.py](render.py) | `425214a2a0e147b9eef70ae5bdcabf86c91c26405e81ecfa6667c899f368780e` | Falcon manifest（POSIX sh worker） |

## VMEM、spill、bundle（P0；S49 括号内）

| 项 | Arm 0 | 候选 |
|---|---|---|
| TC final bundle 文件数 | 62（40） | 60（38） |
| TC final bundles 合计 | 32,971（31,962） | 31,859（30,854） |
| score kernel bundles / steady / max_loop_depth | 26,835 / 26,560 / 3 | 相同 |
| score kernel MXU bundles / steady MXU-VALU 共发比 | 12,175 / 0.9217 | 相同 |
| 静态 VREG spill/fill | 38,165（38,133），全部在 score kernel | 相同 |
| `VMEM_TO_VMEM_DMA` | 0 | 0 |
| `shalt.err` 合计 | 30 | 30 |
| score kernel scoped VMEM（HLO `used_scoped_memory_configs`） | 44,449,792 B（44,445,696），limit 67,043,328 B | 相同 |
| SC bundle dump | 6 个文件，576,169 B（576,015） | 6 个文件，576,168 B（576,012） |
| HBM temp（memory_analysis） | 4,299,185,792 B | 4,294,958,752 B（少 4 MiB，即 bitcast 后的 q 副本） |

- score kernel 的 VMEM 余量约 22.6 MB。SC `streaming_topk` 的 VMEM 用量编译器没有给出，本次没有推算（**未验证**）。
- SC dump 字节数相差 1–3 B，原因是文件名中的编号位数不同。

## 预取检查

- 候选没有使用跨调用预取（Chained Prefetch），也不依赖跨调用的 VMEM 驻留。每次调用都从 HBM 读 cache 和 q，score 中间量经 HBM 传给 SC，输出写回 HBM。
- 没有融合下游 op，也没有新的通信窗口假设：两边的 collective 都是 0。
- 唯一与 prefetch 有关的差异是：Arm 0 把 weights 异步预取到 VMEM，候选没有这样做（见 ENTRY 差异第 2 条）。这对设备时间的影响需要真机 trace 确认（**未验证**）。

## 12 项 Implementation Affordances 审计

候选没有新写 kernel，12 项都继承 incumbent。依据是：score kernel 和 `streaming_topk` 的 HLO 调用相同，score kernel 的 LLO 画像逐项相同，SC dump 的字节数相同。

| # | 项 | 状态与证据 |
|---|---|---|
| 1 | 数据流轴与 tiling 对齐，填充计入成本 | 继承。`_resolve_chunk_rows`：T=1024 时 4 × 256 行，T=1000 时 4 × 250 行（ENTRY pad 6，两边相同），T=128 时 1 个 tile。score 宽度为 1024 的整数倍 |
| 2 | 输入多缓冲 | 继承 incumbent 的 Pallas pipeline，候选未改；score kernel 有 `SERIAL_DMA_WAIT_PATTERN` 2 处，与 Arm 0 相同 |
| 3 | 输出多缓冲与 drain | 继承，未改；每个 tile 的 topk 输出经 `copy-start` 写入 `[1024,2048]`，与 Arm 0 相同 |
| 4 | 异步早提交、晚等待；信号量配对 | 继承。`streaming_topk` 以 `call-start`/`call-done` 异步调用，`_scheduling_group_id` 12 个，两边相同 |
| 5 | steady 块不被分支或内层回边打断 | 继承。steady bundles 26,560，max_loop_depth 3；配对审计没有 `NON_ISOMORPHIC_LOOP_STRUCTURE` 或 `STEADY_STATE_BRANCH_INCREASE` |
| 6 | 短循环展开与代码膨胀、spill 同时计价 | 继承。spill 38,165 与 Arm 0 相同，没有 `VREG_SPILL_INTRODUCED`；降 spill 属于优化阶段 |
| 7 | 独立 MXU 累加器 | 继承。MXU-VALU 共发比 0.9217，与 Arm 0 相同 |
| 8 | VPU/EUP/XLU 与 MXU 重叠 | 继承，静态画像与 Arm 0 相同；动态重叠需要真机确认（未验证） |
| 9 | layout、跨 lane、pack/unpack、常量构造计价 | 候选去掉了 q 的 bitcast kernel（1,086 bundles），没有新增 layout op；`HIGH_RELAYOUT_OVERHEAD` 两边相同，来自 ENTRY 小 op |
| 10 | VMEM/SMEM、寄存器峰值与余量 | TC score kernel 44,449,792 B / 67,043,328 B；SC VMEM 未验证；HBM temp 比 Arm 0 少 4 MiB |
| 11 | 源码期望在 LLO 中成立；硬红线清零 | 硬红线为 0；ENTRY 差异已逐条解释；advisory 已列出，交给诊断节点 |
| 12 | 跨调用预取、下游 prefetch、通信 overlap 与生产一致 | 不适用：没有跨调用预取、融合或 collective。生产调用点传入的 q 是 uint8，要接到生产，需要在 `mla_attention_op` 中保留 bitcast，那就等于 Arm 0 |

## 复现命令

在模型仓库根目录执行：

```bash
cd artifacts/kernel-aot-gate/dsa_indexer_topk/prefill
TIL_REPO=<TIL repo checkout> python3 render.py > manifest.json
falcon workflow exp submit -f manifest.json --output json
falcon workflow exp wait <exp_id> --timeout 120m --output json
```

worker 用 POSIX sh 执行。它先获取框架 tarball 并校验哈希，然后依次运行：

1. `cpu_probe.py`（`JAX_PLATFORMS=cpu`）；
2. 12 次 `aot_one.py`，每次一个进程，P0 和 S49 带 dump flags；
3. `audit_dumps.py`；
4. 写 `SHA256SUMS.json`。

art-9ovns5k52l 内的主要证据：

- `aot/<variant>_<shape>.json`
- `aot/*.optimized_hlo.txt`
- `llo_audit.json`
- `cpu_probe.json`
- `runtime.json`
- `exit_codes.txt`
- `bundles/bundles.tgz`
- `bundles/sc_dumps.tgz`

单次 LLO 审计也可以在本地运行：

```bash
python3 <TIL repo>/tools/kernel_aot_gate/llo_audit.py <cand>-final_bundles.txt \
  --baseline <arm0>-final_bundles.txt --output llo-audit.json
```

## 未验证项

- SC `streaming_topk` 的 VMEM 用量：编译器没有给出，本次也没有推算。
- B512、B128、B1000、S61 只有 HLO，没有 LLO dump。S61 的 HLO 与 S49 相同。
- Arm 0 的 weights 异步预取到 VMEM、候选改为同步 copy，这对设备时间的影响交给 `kernel-perf-diagnosis`。
- advisory 中 spill、串行 DMA wait、bounds check 的实际代价都来自 incumbent，需要真机 XProf 确认。
- 本地只下载了部分 artifact。`cand_S49.optimized_hlo.txt` 下载时被截断（helper 报 EOF），但它的 SHA-256 已由 job 内 `aot/cand_S49.json` 和 `SHA256SUMS.json` 记录，其余引用文件都已在本地对 SHA256SUMS 核对一致。
