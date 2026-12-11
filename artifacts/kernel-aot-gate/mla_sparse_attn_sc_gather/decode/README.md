# kernel-aot-gate：mla_sparse_attn_sc_gather / decode（sub-35020351-f27）

## 结论

**门禁通过**，候选 `d03b4c9f1c451351de6efd98369124579a980ca0` 可以交给设备性能测量。

- **编译**：冻结评测 shape、任务包目标 shape 和 T=12 边界 shape，候选和 Arm 0 都能 lower 和 compile。topk=1024 边界两边都编不过，报的是框架 SC gather 的同一个错误。这是框架限制，按边界记录，不阻塞门禁。
- **硬红线**：候选为 0。Arm 0 每个 shape 有 2 个 `VMEM_TO_VMEM_DMA`，都在 `all_to_all.4` 程序里，这个程序就是 `cp_rank_as_data` 的 all-to-all。候选没有这个程序。
- **ENTRY 差异**：都能对应到"单 rank 入口、`dcp_rank` 显式传入"这个初版 glue，见“ENTRY 差异”一节。
- **kernel 程序**：MLA-sparsecore kernel 的 LLO 两边完全相同。bundles 一致（packed 27,655，final 27,286），spill 都是 34,308，scoped VMEM 也一致（52,023,296 B，上限 67,043,328 B）。
- **计时范围**：候选少掉的 all-to-all 和 shard_map 属于计时范围的变化，**不算 kernel 收益**。下游 kernel-perf-diagnosis 要在**同一个 DCP mesh** 上比较候选的生产调用形态和 Arm 0：两边都包在 `jit(shard_map(...))` 里，rank 来源相同（`cp_rank_as_data` 或 axis_index 两边一致）。不能拿单 TC 的候选耗时直接和 mesh 上的 Arm 0 比。
- **补测**（不属于门禁，结果见“kernel-initial 补测”）：
  - 冻结评测输入上，候选与 Arm 0 逐位相同；
  - k_scale=0.5 时 incumbent 路径的输出在 TOL 内。

| 用途 | ID | 状态 |
|---|---|---|
| AOT 编译、LLO 审计和补测 | exp-6grqvfmz1b / art-luo0gwy6ab / job-sya1wqelkl，cluster-2 节点池 `tpu-4chips-pool-11-2x2x1`，v7x 2x2x1，2026-12-10 18:05–18:11Z | SUCCEEDED |
| 结果导出（只读 CPU analysis，`python:3.12-slim`） | an-v3gf57ujpy：按 `SHA256SUMS.artifact` 重算 49 个文件的哈希，0 不一致、0 缺失、0 多余 | SUCCEEDED（已结束，不需要 abort） |

本节点没有 abort 任何实验。

## 门禁表

| shape/config | lower | ENTRY/glue 与基线差异 | VMEM/spill/bundle | LLO 硬红线/advisory | 编译覆盖与限制 | 结论 |
|---|---|---|---|---|---|---|
| **F** 冻结评测 shape：T=48（8 seq × MTP5 6），K=2048，H=64，每 rank 1060 页，PPS=512，原生 u32 cache 布局 | arm0 0.97 s / 11.0 s；cand 4.3 s / 11.1 s。cand 输出 `u32[1060,1024,128]`、`u32[1060,128,128]`、`bf16[48,64,512]`、`f32[48,64]` | all-to-all −1、iota −1、slice −1、bitcast −1、parameter +1、copy +1（`dcp_rank` 标量 copy 到 SMEM `S(6)`）；transpose 0/0，convert 1/1，custom-call 4/4，copy-start/done 10/10 | MLA kernel scoped VMEM 52,023,296 / 67,043,328 B（两边相同）；MLA spill 34,308（相同）；全部 dump 合计 bundles 84,606 → 83,615，spill 68,652 → 68,652，程序 284 → 272 | cand 硬红线 0。Arm 0 有 2 个 V2V，在 `all_to_all.4`。配对 248 个程序，新增 1 个 `NON_ISOMORPHIC_LOOP_STRUCTURE`（小 fusion，见下）。其余 advisory 与 Arm 0 同类同数 | HLO、TC LLO、SC bundle 都有 | 通过 |
| **TP** 任务包目标：T=48，K=2048，每 rank 352 页，PPS=44 | arm0 0.87 s / 11.0 s；cand 3.9 s / 11.2 s，输出同上（页数 352） | 与 F 相同（copy-start/done 6/6，pad 5/5） | MLA 与 F 相同；bundles 83,328 → 82,339；spill 不变 | 同 F | HLO、TC LLO、SC bundle 都有 | 通过 |
| **B12** 边界 decode bucket：T=12，K=2048，冻结页面几何 | arm0 0.81 s / 1.7 s；cand 3.8 s / 1.7 s，输出 `bf16[12,64,512]`、`f32[12,64]` 及 cache | 与 F 同类：all-to-all −1、iota −1、slice −1、bitcast −1、parameter +1、copy +1 | MLA kernel（`bz_1-gcz_12`）scoped VMEM 4,747,264 B，两边相同，spill 1,560；bundles 27,113 → 26,124 | cand 硬红线 0，advisory 与 Arm 0 同类同数 | HLO、TC LLO、SC bundle 都有 | 通过 |
| **K1024** 边界 topk 宽度：T=48，K=1024 | 两边都失败：`ValueError: out_size (49152) must be divisible by num_owners * occurrences_per_batch (32768)`（`native_sc_gather.py`） | — | — | — | 框架 SC gather 要求 out_size=T·K 是 32768 的倍数，候选与 Arm 0 都不支持。按边界记录 | 不阻塞 |
| candabi TP（ABI 入口，带 pack/unpack，仅用于计价） | 8.4 s / 4.0 s，走 incumbent | 比 cand_TP 多：copy +11、copy-start/done +8、fusion +10、reshape +5、slice-start/done +6、custom-call +1（sparse-core-data-format） | HBM temp 1,663,432,672 B（cand_TP 为 70,513,632 B） | — | 只有 HLO | 记录，不参与门禁 |

## 身份核对

- 候选 `solution.py` @ d03b4c9：SHA-256 `5fadb67d479ff5d0032d1d18e2cc5903a0c5a61cd445f18c48f0baa1dc1990b1`。本地 `git show d03b4c9:…` 和 job 内 `sha256sum -c` 的结果都与 kernel-initial 报告一致。
- 冻结评测文件：本地重算结果与 FREEZE.md 一致。
  - `arm0.py`：`fff7ebb8…44a5`
  - `inputs.py`：`3779b3c0…e542`
  - `bench.py`：`7a91cb40…c5f3`
  - `render_manifest.py`：`f35469a8…0850321`
- job 内嵌的 13 个文件 `sha256sum -c` 全部 OK，包括 spec、reference、baseline_jnp、solution、arm0、inputs、llo_audit 和本目录的脚本。
- 框架 vllm-torchtpu `5d6a8c6e7ac05334acb87df40d0d639b050dfef5`：job 内下载源码 tarball，对 FREEZE.md 列出的 11 个文件 `sha256sum -c` 全部 OK。本地 `git show 5d6a8c6e:…` 的结果也一致。

## ENTRY 差异

以 F 为例，TP 和 B12 的差异相同：

| 项 | Arm 0 | cand | 原因 |
|---|---|---|---|
| all-to-all | 1 | 0 | Arm 0 的 `cp_rank_as_data` 用 `iota[2,1,1]` 经 all-to-all 取 rank。候选把 rank 作为 `dcp_rank` 参数传入 |
| iota | 2 | 1 | 上面那个 all-to-all 的输入 iota |
| slice | 4 | 3 | all-to-all 结果的 `dynamic_slice.9` |
| bitcast | 52 | 51 | rank 标量的 reshape/bitcast |
| parameter | 11 | 12 | 多一个 `dcp_rank` 参数 |
| copy | 15 | 16 | 新增 1 个 `s32[]` 拷到 `S(6)`（SMEM）：`dcp_rank` 标量参数进入标量内存。另外 Arm 0 的 `copy(reshape.59) s32[48,1]` 和候选的同型 copy 只是 metadata 不同 |
| transpose、convert、bitcast-convert、custom-call、copy-start/done、fusion、pad | 相同 | 相同 | — |
| collective（all-gather、all-reduce、collective-permute、reduce-scatter） | 0 | 0 | — |

ENTRY 中 custom-call 共 4 个，两边相同：GatherScatterIndicesBitpacked、AssumeGatherIndicesInBound 和 2 个 AllocateBuffer。kernel 由 `tpu_custom_call` 和 SC call-start 调用，在两边的整个 module 中一一对应：

- `scatter_nope_sparsecore_cache`
- `scatter_rope_sparsecore_cache`
- `sc_native_sc_gather_a16_rw16_ring4_live`
- `gather_page_ids`
- `MLA-sparsecore-p_512-bz_16-gcz_48`

这些差异都来自初版 glue："单 rank 入口，`dcp_rank` 显式传入，取代 shard_map 内的 all-to-all"。kernel-initial README 已列出这一项。

## LLO 审计

审计方式：job 内对所有 `*-final_bundles.txt` 和 `*-packed-bundles-post-ra.txt` 跑 `llo_audit.audit_llo_files`。候选再按名字归一后与同 shape 的 Arm 0 配对，用 `baseline_path` 跑一遍，等价于 CLI 的 `--baseline`。工具是 TIL `tools/kernel_aot_gate/llo_audit.py`（TIL commit `8912562`，SHA-256 `342c4c2e…3f108`）。

- **`VMEM_TO_VMEM_DMA`**：Arm 0 每个 shape 有 2 个，分别在同一个程序的两个阶段 dump 中：
  - `arm0_<shape>/llo/<id>-all_to_all.4-59-packed-bundles-post-ra.txt` 有 1 个；
  - `arm0_<shape>/llo/<id>-all_to_all.4-66-final_bundles.txt` 有 1 个。

  这个程序就是 `cp_rank_as_data` 的 `all_to_all.4`，输入和输出都是 `S(1)` 中 2 个 s32 的小 buffer。它属于冻结的 Arm 0 本身，不是候选引入的，候选里也没有它。工具记录的 dma 行不含两个 `vmem:` 地址（`vmem_to_vmem_examples` 为空），所以命中依据是 `dma.vmem_to_vmem` 操作名或注释。
- **候选硬红线**：F、TP、B12 都是 0。
- **配对**：每个 shape 有 248 个候选程序配上 Arm 0。未配上的候选程序 F 有 24 个、TP 和 B12 各 28 个，都是 fusion 和 copy 等编号漂移造成的小程序。
- **配对 advisory**：F 和 TP 各新增 1 个 `NON_ISOMORPHIC_LOOP_STRUCTURE`。命中的是候选 `compare_reduce_fusion.2` 与 Arm 0 `compare_reduce_fusion` 这一对：名字归一时去掉了 `.2` 后缀，配上的很可能不是同一个 fusion。`max_loop_depth` 从 0 变成 1，spill 差为 0。这只是提示。
- **其余 advisory**：与 Arm 0 同类同数，包括 `HIGH_RELAYOUT_OVERHEAD`（F/TP 6，B12 8）、`VREG_SPILL_PRESENT`（F/TP 4，B12 2）、`SERIAL_DMA_WAIT_PATTERN` 4、`STEADY_BOUNDS_CHECK_TRAP` 2。
- **MLA-sparsecore kernel**：

  | 项 | Arm 0 = 候选 |
  |---|---|
  | packed bundles | 27,655 |
  | final bundles | 27,286 |
  | spill | 34,308 |
  | shalt.err | 10 |
  | advisory | `VREG_SPILL_PRESENT`、`SERIAL_DMA_WAIT_PATTERN` |

  这是冻结 incumbent 的已知画像，留给诊断节点处理。
- **TLP（top-level program）**：packed bundles 从 7,023 降到 6,476，shalt.err 从 13 降到 12，原因是少了 rank 的 all-to-all。
- **SC bundle dump**：两边都是 5 个 SC 程序（scatter nope、scatter rope、native_sc_gather ring4 live 和 sc-start），dump 字节数相同（F 为 118,306 B）。
- **VMEM**：

  | 项 | 数值 |
  |---|---|
  | TC VMEM 容量 | 67,108,864 B |
  | MLA kernel scoped limit | 67,043,328 B |
  | MLA kernel used scoped，F/TP | 52,023,296 B（limit 的 77.6%） |
  | MLA kernel used scoped，B12 | 4,747,264 B |
  | SC kernel scoped | 33,554,432 B，两边相同 |
  | SC VMEM 容量 | 524,288 B |

  候选的 VMEM 与 Arm 0 完全一致，没有超预算。
- **HBM（memory_analysis）**：F 的 temp 两边都是 70,644,576 B，alias 都是 625,213,440 B（cache donate 原地更新）。peak 为 701,191,200 B 对 701,191,712 B，多出的 512 B 是 `dcp_rank` 参数。

## 12 项能力审计

候选原样复用 incumbent，没有改 kernel，所以 kernel 内部各项的编译证据就是与 Arm 0 相同的 LLO 画像。

| # | 项 | 结论与证据 |
|---|---|---|
| 1 | 数据流轴与 tiling | 沿用 incumbent：MLA `p_512-bz_16-gcz_48`，gather ring4，与 Arm 0 相同。B12 时为 `bz_1-gcz_12`。K1024 不满足 SC gather 的 32768 对齐，两边都编不过 |
| 2 | 输入多缓冲 | 沿用 incumbent 的 gather ring 4 槽，两边 SC bundle 相同 |
| 3 | 输出多缓冲和 drain | 沿用 incumbent。冻结评测输入上两个 rank 的输出逐位相同 |
| 4 | 异步操作早提交、晚等待 | 沿用。ENTRY 的 copy-start/done 两边相同（F 10/10）；dma_wait 278 对 302，差值来自少掉的 all-to-all 程序 |
| 5 | steady 块不被打断 | MLA kernel 的 LLO 两边相同 |
| 6 | 循环展开与 spill | 沿用。MLA spill 34,308 两边相同，交诊断节点 |
| 7 | 独立 MXU 累加器 | 沿用 incumbent，没有改动 |
| 8 | VPU/EUP/XLU 与 MXU 重叠 | 沿用，静态画像相同。没有回放，留给设备复核 |
| 9 | layout 与 pack/unpack 计价 | 生产路径用原生 u32 cache，没有 pack/unpack。ABI 入口的 pack/unpack 另行计价（candabi：copy +11，fusion +10，HBM temp +1.59 GB），不在计时范围内 |
| 10 | VMEM 和寄存器余量 | MLA scoped VMEM 52.0 MB / 67.0 MB，SC 32 MiB，两边相同 |
| 11 | 源码期望的调度在 LLO 中成立 | 候选硬红线 0。ENTRY 差异已逐条解释。NON_ISOMORPHIC 只出现在一个小 fusion 上，spill 差 0 |
| 12 | 跨调用预取和通信重叠 | 静态信息无法判断，交设备复核。诊断节点要在同一个 mesh 上比较两边，包括 all-to-all 和 shard_map 的放置 |

## kernel-initial 补测（同一个 job 执行，不属于门禁）

- **(a) 冻结评测输入**：`inputs.TARGET`，seed 7，每 rank 1060 页，sm_scale=1/16，k_scale=1.0。每个 rank 平均有效 topk 为 1022.0 和 1026.0。
  - 做法：Arm 0 在 mesh 上运行；候选用的 cache 和 topk 先取到 host，再放到单个设备上。
  - ABI 入口（走 incumbent）和原生 u32 `_local` 路径都比了，两个 rank 的 out、lse、nope 和 rope cache 全部逐位相同，最大差 0，-inf 位置一致。
- **(b) incumbent 路径的 scale 对拍**：任务包目标 shape，seed 21，k_scale=0.5，sm_scale=1/24，与 float64 reference 比较，token 为 0、5、6、23、41、47。

  | rank | 路径 | out 最大绝对误差 | lse 最大绝对误差 | 是否在 TOL 内 | cache 字节 |
  |---|---|---|---|---|---|
  | 0 | incumbent | 3.15e-4 | 1.02e-6 | 是 | 一致 |
  | 1 | incumbent | 3.06e-4 | 9.45e-7 | 是 | 一致 |

## 命令与版本

- 镜像 `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`。
- 软件版本：jax 0.12.0，jaxlib 0.12.0，libtpu 0.0.50，torch-tpu 0.2.0，numpy 2.3.5，ml_dtypes 0.7.0。
- 目标：TPU7x（generation 7）。
  - Arm 0 跑在 chip (0,0,0) 的 TC0 和 TC1 上，mesh 为 `("dcp_lane","dcp")`，shape (1,2)。
  - 候选跑在 device 0 上。
- 编译方式：每个配置在独立子进程中编译。`vllm_torchtpu` 先于 jax 后端 import，让 env_override 追加框架默认的 libtpu flags。另设 `JAX_ENABLE_COMPILATION_CACHE=false`。带 dump 的运行使用：

```sh
LIBTPU_INIT_ARGS="--xla_jf_dump_to=$DUMP_ROOT/<run>/llo --xla_jf_dump_llo_text=true \
  --xla_sc_dump_bundles_to=$DUMP_ROOT/<run>/sc"
```

- 复现：

```sh
TIL_REPO=<til repo> python3 render.py > manifest.json
falcon workflow exp submit -f manifest.json --output json
falcon workflow exp wait <exp_id> --timeout 120m --output json
falcon workflow analysis create -f analysis.yaml --output json
falcon workflow analysis cat <an_id> summary.json --output json
```

- BundleHop：没有使用，不做动态回放。

本目录的脚本：

| 文件 | 用途 | SHA-256 |
|---|---|---|
| [render.py](render.py) | 生成 Falcon manifest，内嵌并校验文件，job 脚本为 POSIX sh | `d743b12a2f7a1fd5647198bcff96c5d80af29ded356f85d736674407822b960a` |
| [aot_one.py](aot_one.py) | 编译单个 variant×shape，生成 HLO 审计 | `cb208c435c4a713790153955e225b15c2f65e2c957d4901169d139f496c23683` |
| [audit_dumps.py](audit_dumps.py) | dump 清单，llo_audit 全量审计和 baseline 配对 | `902571688b619b71d988204e24f57177a23bf53ce12e24eb80ca634b022a324f` |
| [exec_checks.py](exec_checks.py) | 补测 (a) 和 (b) | `49eeb8567dd3b2190dad782181dfd662d6b0c1f9d3fd49e720d10e74bc7fd72f` |
| [export_analysis.py](export_analysis.py) | analysis 导出：哈希复核，ENTRY、VMEM、V2V 定位 | `393269ae2dd248210c39de5e94313e7fc277134091fb43122a203b2fd24d3e23` |
| [analysis.yaml](analysis.yaml) | analysis manifest | `07ea9e34726259b2f7c7a4a0f9c6b78c5b0935a2399cdc3302f7464ec65c19e6` |

各 variant 的说明：

- **cand**：等于 `solution._incumbent`，即生产 `_local` 路径，用原生 u32 cache。`_pack` 和 `_unpack` 换成恒等，spec 直接给定，cache donate。
- **arm0**：等于冻结的 `arm0.make_arm0`，cache donate。
- **candabi**：原样调用 ABI 入口，不 donate。

## 未验证项

- 设备耗时：两边要在同一个 mesh 上对比生产调用形态，交 kernel-perf-diagnosis。
- 跨调用预取和通信重叠（第 12 项）：静态信息无法判断，同样交 kernel-perf-diagnosis。
- 不支持的 topk 宽度：K=1024 两边都编不过，属于框架 SC gather 的限制。所有 T·K 不是 32768 倍数的 topk 宽度都不支持。
- `NON_ISOMORPHIC_LOOP_STRUCTURE`：候选 `compare_reduce_fusion.2` 和 Arm 0 `compare_reduce_fusion` 是否为同一个 fusion，没有逐行打开 dump 确认。
- 没有使用 BundleHop 回放。静态 bundle 数不代表耗时。
- 数值验收：由正确性节点负责。
