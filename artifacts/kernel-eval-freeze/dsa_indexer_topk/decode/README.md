# kernel-eval-freeze：dsa_indexer_topk / decode（Arm 0 基线）

子图 `sub-bb71fc3a-cf1`，run `run-154ed6a6-ead`。本目录固定 decode indexer 的工作点、Arm 0、输入和计时方法。
文件哈希见 [FREEZE.md](FREEZE.md)。

## Arm 0

- 入口：`vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense.glm52_dense_indexer_dcp`
  （vllm-torchtpu `develop/glm52-serving` @ `5d6a8c6e7ac05334acb87df40d0d639b050dfef5`，`glm52_dense.py:436`），不改代码。
- 参数按生产调用点 `mla_attention_op.py:700-745` 取：`k=2048, dcp_size=2, interleave_size=4,
  chunk_rows=TPU_STREAMIDX_CHUNK_TOKENS(未设→None), a2a_merge=False`（`TPU_DCP_INDEXER_A2A_MERGE` 默认关），
  `scheduling_group_slot=None`（T=48 只有 1 个 tile，不用该参数）。
- mesh：`(dcp_lane=1, dcp=2)`，轴名与 `distributed/dcp.py` 相同。job 内会断言生产分发谓词
  `supports_glm52_dense_indexer` 为真。
- 计时范围：一次完整 `glm52_dense_indexer_dcp` 调用，包含 `cp_rank_as_data` 的 all_to_all、`dense_logits_v2` 打分、
  `block_topk`、score all_gather 和 `sparsecore_topk_dcp_merge`（`sc_topk_direct`）。两 rank 并行，报告单次单 rank 耗时。

## 工作点与输入

- T=48（8 请求 × 6 MTP token），上下文 89984，q `fp8[48,32,128]`，weights `f32[48,32]`。每 rank cache 为
  SAL `uint8[352,33,4,1024]`（8 请求 × 44 页），页表 `[4096]`（每请求 512 项，score 宽度 524288），k=2048。
- 输入：确定性合成输入，`spec.make_case`（任务包 spec 的逐字节副本），物理页打乱，并给虚拟页号加上 `num_pages_local` 的随机倍数。
  未采集真实输入快照。
- M6 分布扫描（`inputs.py`）：`gaussian`（默认）、`hot_tail`（1% 的 key scale 放大 16×）、`recency`（越新的页 scale 越大）、
  `ties`（所有 key 相同，分数全部打平）。另做上下文扫描：22496 / 44992 / 89984。shape 不变，复用同一个可执行文件。
- env：`TPU_DCP_INDEXER_LOCAL_WINDOW=49152`（生产值）。job 内分别在设置和不设置时 lower 一次，比较优化后 HLO 的哈希。

## 测量方法（M1–M4、M6）

- M1：A、B 两个 arm 和空核的每个 M 都先 `lower().compile()`，编译时间单独记录。每个可执行文件先做 3 次 warmup，每轮 sweep 丢弃 rep 0。
- M2：`fori_loop` 里连续调用 M 次。carry 为 `(weights, out)`，每次迭代先对其做 `optimization_barrier`，再进行下一次调用，
  使第 i+1 次调用排在第 i 次之后。carry 不用 `.at[].set`，没有规约，也不加额外 collective，weights 的值不变。
  另跑同一骨架的空核循环做斜率自检。
- M3：墙钟计时覆盖整次已编译循环调用，最后对输出 `block_until_ready`。
- 估计量：M ∈ {4, 8, 16, 32}，每次重复取配对样本 `(T(32) − T(4)) / 28`，报告 median 和 p90；另做最小二乘拟合 `T(M)=t0+t1·M`。
- A/A：同一 Arm 0 分别 jit 成 A、B，在每次重复内交替测量。共 3 轮完整 sweep，每轮 12 次重复。
- 噪声：`max(|med_A − med_B| / med_A, (max − min) / median(6 个 sweep 斜率))`，稳定阈值 0.05。
- 输出内容：每次调用的原始墙钟时间（`raw_samples_main.json`）、`result.json`、优化后 HLO（单次调用、M=8 循环、空核循环）、
  HLO op 和 collective 清单、xprof trace（单独采集，不参与计时）。
- M5、M8、M9：基线阶段不适用。M7：数值验收由独立节点负责，这里只做输出计数的健全性检查，标记为 not_checked。

## 复现

```bash
cd artifacts/kernel-eval-freeze/dsa_indexer_topk/decode
python3 render.py --name kef-dsa-indexer-decode-arm0-v1-c2 > manifest.json   # v1.1：cluster-2
falcon workflow exp submit -f manifest.json --output json
falcon workflow exp wait <exp_id> --timeout 120m --output json
python3 freeze_manifest.py < /dev/null > FREEZE.md   # 只在评测版本变更时重新生成
```

硬件：v7x `2x2x1`（Falcon 可用的最小 v7x 规格），bench 使用其中前 2 个 JAX device（同一 chip 的 2 个 TC）。
若有 4 个以上 device，再测一组 `[dev0, dev2]` 跨 chip 组合作为参考。不挂载模型权重。

## Falcon 记录

| 用途 | exp | artifact | 状态 |
|---|---|---|---|
| smoke（排队期间 bench 已改，作废） | exp-m190y1uu4q | art-5arv9rxuns | ABORTED，未启动 |
| v1 基线（cluster-1） | exp-khqx96f2cx | art-c3q4a2k7qt | ABORTED：排队 3 小时多一直没启动，改投 cluster-2 后 abort |
| **v1 基线（cluster-2，正式）** | **exp-lueftrskgq** | **art-zoxgc87gw4** | **SUCCEEDED**（13:22–13:31Z，v7x 2x2x1，node pool tpu-4chips-pool-3-2x2x1） |
| artifact 下载 helper | exp-t9jfnm9kbx | — | ABORTED：cluster-2 上一直没调度，脚本超时后自动 abort，没有下载到文件 |
| 分析：xprof-summary | an-1ywus65uv1 | — | SUCCEEDED |
| 分析：artifact 核对（自定义） | an-dny6b07ckj | — | SUCCEEDED：重算哈希，导出 result/runtime/raw/log |
| 分析：trace 逐 op 拆分（自定义） | an-0r6qowie1i | — | SUCCEEDED |
| 分析：生产 trace 拆分（exp-baxuyt6ftv） | an-bfq82gjycv | — | FAILED（Job has reached the specified backoff limit） |
| 分析：内置 text/evidence export | an-7gj5df7w5d、an-ut49hehvom | — | FAILED（plugin not in catalog），没有产出 |

v1.1 只把调度集群改成 cluster-2，测量文件没变，见 FREEZE.md 的变更记录。

## 结果（exp-lueftrskgq / art-zoxgc87gw4）

### 完整性

- artifact 核对（an-dny6b07ckj）：在 job 内对 `SHA256SUMS.json` 记录的 14 个文件逐一重算哈希，0 个不一致，0 个缺失。
  多出的一个文件是 profiler 写的 `ALL_HOSTS.op_stats.pb`，它在 SHA256SUMS 生成之后才写入。
- `runtime.json`：job 内打包的 bench/arm0/inputs/spec 哈希与 FREEZE.md 一致。
  实际 import 的 5 个框架文件哈希与 `arm0.FRAMEWORK_FILES_SHA256` 一致，job 内断言通过。
- 软件版本：jax 0.12.0、jaxlib 0.12.0、libtpu 0.0.50、torch-tpu 0.2.0、numpy 2.3.5，Python 3.12.16。
  设备是 8 个 TPU7x device，mesh 取 device 0 和 1，即同一 chip 的 2 个 TC。
- `result.json` 的 `errors` 为空。`result.json` 的 SHA-256 是 `a77fb9c6bfbb556cd8b8110470be60b25ed725379857531593351fec7bd3b300`，
  `raw_samples_main.json` 是 `80b34ffae0ead045eeef1719e668282fcaa92177b249e3e63c358f278b1a02d4`。
- 日志里有一行 `sh: 28: [[: not found`：worker 用 sh 运行，替换镜像内 `vllm_torchtpu` 的那一步没有执行。
  这不影响结果，因为 PYTHONPATH 把下载的源码放在最前面，`runtime.json` 显示 import 的就是下载源码，且哈希断言通过。

### 命中证据（M1/M7 前置）

- 生产分发谓词 `supports_glm52_dense_indexer` 为 True。参数：k=2048、dcp_size=2、interleave=4、chunk_rows=None、a2a_merge=False。
- 优化后 HLO（单次调用）里能看到 `fp8_paged_mqa_logits_dense_v2`、`block_topk`、`sc_topk_direct_b48_n4096_k2048_p1`，
  与生产 XPlane 的 kernel 名和 shape 一致。collective 有 1 个 all-to-all（`cp_rank_as_data`）和 1 个 all-gather（score merge）。
- 空核循环的 HLO 没有 collective，也没有 kernel。三轮空核斜率为 0.79、0.72、0.97 µs/次，不到信号的 0.6%。
- 编译时间：每个 M 的 loop 约 31.5–34.8 s，空核约 0.04 s。

### Arm 0 基线（gaussian，上下文 89984，T=48）

| 指标 | 值 |
|---|---|
| 中位数（配对斜率，3 轮 × 11 个样本） | **164.66 µs/次** |
| p90 | **165.40 µs/次** |
| 3 轮线性拟合斜率（A） | 164.86 / 164.69 / 164.57 µs |
| A/A：B 的中位数 | 164.84 µs，相对差 0.11% |
| 斜率相对极差（6 个斜率） | 0.35% |
| **噪声 = max(0.11%, 0.35%)** | **0.347%**（阈值 5%，稳定） |
| 截距 t0 | 254–295 µs/次 loop（dispatch 和同步开销，不计入每次调用） |

### 与生产 140.5 µs/次对比（慢 17.2%）

生产数字来自 exp-baxuyt6ftv 的模块归因：每步 2.95 ms ÷ 21 次。其中 SC `block_topk` 1.00 ms、`sc_topk_direct` 0.20 ms，
其余为 TC 打分和 glue，数据见 `target-breakdown/diagnosis_and_split_proposal.md`。
本 bench 的拆分来自本 job 的 trace：3 次 M=8 loop，共 24 次调用，下表取 TC0 的 `XLA Ops`（an-0r6qowie1i）。

| 组成 | bench（µs/次） | 生产（µs/次） | 说明 |
|---|---:|---:|---|
| dense score `fp8_paged_mqa_logits_dense_v2` | 76.5 | ┐ | 单次 76.5–76.7 µs |
| glue `broadcast_clamp_fusion` | 12.0 | ┘ 83.3（TC 打分加其他） | |
| `block_topk`（TC 等 SC call-done） | 45.5 | 47.6 | SC0 忙 46.8 µs，SC1 忙 26.8 µs |
| `sc_topk_direct` DCP merge | 9.3 | 9.5 | |
| **TC op 时间合计** | **143.3** | **140.5** | 只差 2% |
| TC 空闲 / 间隙（墙钟斜率 − op 合计） | 21.4 | 无数据 | 含 all-to-all、all-gather 和 TC↔SC 依赖等待 |
| 墙钟斜率 | 164.7 | — | |

结论：差距是口径造成的，不是 kernel 或输入不一致。

- 各 kernel 的单次耗时与生产相差都在 5% 以内，op 时间合计 143.3 µs 对 140.5 µs。
- 多出的 21 µs 是一次调用里 TC 没有 op 在跑的时间。墙钟斜率把它算进去，生产的模块归因（按 op 累计）不计这段。
- trace 里 all-to-all 和 all-gather 没有作为单独的 TC op 出现，所以无法把这 21 µs 再细分到每个 collective。
- 跨 chip 设备对 `[0,2]` 测得 173.4 µs，比同 chip 慢 5.3%，说明 collective 在关键路径上，会随链路变化。

其余口径都核对过：

- 上下文 89984，每 rank 44 个有效页，页表 512 项，score 宽度 524288，与生产 XPlane 的 `f32[48,524288]` 相同。
- gaussian 分布下每行合法计数正确，没有触发 ties 那种分支。
- 本 bench 每次调用前用 optimization_barrier 串行，所以不会和其他层的计算重叠。生产里 indexer 前后是否有 op 与这段间隙重叠，
  需要拆分生产 trace 才能确认，但那个分析失败了（an-bfq82gjycv）。

因此保留 v1 口径，不作为仪器 bug 修改。冻结的估计量是墙钟斜率（M3），候选与 Arm 0 都用同一个仪器比较。
`result.json` 里的 trace 拆分可以作为次级指标，对齐生产的 op 时间。

### M6 分布扫描（上下文 89984，复用同一个可执行文件）

| 分布 | 中位数 µs | p90 µs | 斜率 µs | 相对 gaussian | 计数检查 |
|---|---:|---:|---:|---:|---|
| gaussian | 164.35 | 164.73 | 164.51 | — | 48/48 |
| hot_tail | 165.58 | 166.08 | 165.41 | +0.7% | 48/48 |
| recency | 165.11 | 165.64 | 165.20 | +0.5% | 48/48 |
| ties | 172.86 | 173.61 | 173.27 | **+5.2%** | 48/48（全部 2048 个都来自 rank0） |

gaussian、hot_tail、recency 三种分布之间的差距不到 1%，在噪声 0.35% 的约 2 倍以内。全部分数打平时慢 5.2%，
而且 merge 后所有位置都落在 rank0，说明打平时 topk/merge 的执行路径会变。候选需要在 ties 下也不回退。

### 上下文扫描（gaussian）

| 上下文 | 中位数 µs | p90 µs | 斜率 µs |
|---:|---:|---:|---:|
| 22496 | 106.95 | 107.35 | 107.15 |
| 44992 | 128.80 | 129.43 | 128.89 |
| 89984 | 164.73 | 164.99 | 164.63 |

按两端点拟合，耗时约为 88 + 0.00086 × ctx µs（中间点 44992 实测 128.8，拟合值 126.2）。上下文为 0 时外推约 88 µs，这部分和上下文无关。这一项与固定宽度 `block_topk`（score 宽度 524288）
以及 merge/collective 的固定开销相符。

### TPU_DCP_INDEXER_LOCAL_WINDOW=49152

- 读代码：这个 env 只在 `streamindex_topk_dcp` 回退分支读取（`mla_attention_op.py:742`），`glm52_dense.py` 不读。
- 设备 HLO 对比：设置为 49152 时哈希为 `da5e4211…12a6`，不设置时为 `dc71421e…c4d4`，两者**不同**（`identical=false`）。
  bench 只保存了设置时的 HLO 文本，所以无法确认差异出在哪一行。可能是同一进程内两次编译带来的非语义差异，
  比如 kernel 名序号或 backend_config，但这没有核实。
- 结论：代码层面不影响本路径，HLO 文本不完全相同，原因未解释。基线和所有扫描都在 49152 下测量，与生产一致。

## 未验证项

- LOCAL_WINDOW 两种设置下的 HLO 哈希不同，原因没有定位。要定位，需要同时保存两份 HLO 再 diff。
- 生产 trace 的逐 op 拆分失败（an-bfq82gjycv），生产里每次调用的 TC 间隙和 collective 位置没有直接对照。
  生产各组成数字取自 target-breakdown 的模块归因。
- 没有采集真实输入快照，使用合成输入。
- 没有做 CPU AOT 画像（本节点没有可用的 jax/libtpu CPU AOT 环境）。
- SAL 布局只按读代码重建，没有与框架 kernel 对拍（任务包 README 已注明）。job 内只检查输出计数，属于健全性检查，不算数值验收。
