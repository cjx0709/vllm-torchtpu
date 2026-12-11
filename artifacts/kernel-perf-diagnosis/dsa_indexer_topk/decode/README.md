# kernel-perf-diagnosis 第 0 轮：dsa_indexer_topk / decode

- case `decode_dsa_indexer_90k_t48_k2048`，scenario `decode`。roofline 28.76 µs，target 34.512 µs（`target_breakdown_1.2x`），每步调用 21 次。
- 现任候选是 kernel-initial 的 e7e7a41（solution.py `cf72addc…ea00`），即 rank 作为操作数传入的 cand_prod。
- 测量 job：exp-zcmpkt95nl / art-2ul4kqtrb4 / job-674g33n0qx，导出分析 an-mr2dc2rpyf，SHA256SUMS 30/30 一致。
- 硬件和软件：cluster-2，v7x 2x2x1，使用 devs[:2]（同一芯片上的两个 TC）。jax 0.12.0，libtpu 0.0.50，框架 5d6a8c6e。
- 结论：**未达标（161.99 µs，目标 34.512 µs），decision CONTINUE**。需要反馈给 target-breakdown：与上下文无关的固定部分约 88 µs，已是目标的 2.5 倍。

## 文件

| 文件 | 内容 |
|---|---|
| [perf_job.py](perf_job.py) | job 驱动。主相位沿用冻结 bench v1 协议（循环、计时、统计逐行照搬 bench.py:124-279，bench 本身只做哈希核对，没有改动）；另含删除臂相位和 xprof 相位 |
| [render.py](render.py) | 生成 Falcon manifest：`TIL_REPO=<til> python3 render.py > manifest.json`。会核对冻结文件、候选和 7 个框架文件的 SHA-256 |
| [trace_split.py](trace_split.py) | 纯 Python 解析 xplane：逐 arm 的 op 拆分、TC/SC 忙闲和稳态时间线 |
| [summary.json](summary.json) | 聚合结果：各相位 median/p90/斜率/t0/残差、HLO 哈希、等价性检查、block_topk 计划、trace 拆分、score kernel 计数器 |
| [xprof_l1_score.md](xprof_l1_score.md) | kernel_xprof_report L1，score kernel 窗口（16 个窗口匹配） |
| [xprof_l1_dominant.md](xprof_l1_dominant.md) | L1 报告，整段 while 窗口，仅作参考 |
| [ledger.jsonl](ledger.jsonl) | 台账：round-0 基线一行，rank operand 一行 |

原始样本（raw_*.json）、job.log 和 xplane（1.36 GB）留在 artifact 里，没有入库。

## 1. 同 job 对照

主相位：3 轮 sweep × M=(4,8,16,32) × 11 个样本，同一 M 内各 arm 交错执行。estimator 是成对斜率中位数（M=32 对 M=4）。

| arm/角色 | 源码 SHA-256 | 耗时 µs（median / p90） | 相对 Arm 0 | 相对当前最佳 | 有效 job 数 |
|---|---|---|---|---|---|
| A = Arm 0（框架 glm52_dense_indexer_dcp） | arm0.py `be8b4764…75d5` | 164.662 / 165.589 | 0 | +1.65% | 1 |
| B = Arm 0 副本（A/A） | 同上 | 164.955 / 165.89 | +0.18% | | 1 |
| C = cand_prod（e7e7a41） | solution.py `cf72addc…ea00` | **161.987 / 163.156** | **−1.62%（−2.675 µs）** | 0 | 1 |
| empty（同一循环骨架） | | 0.92（斜率 0.71–1.08） | | | 1 |

- **噪声**：A/A 差 0.178%，斜率极差 0.375%，噪声底取二者较大值 0.375%（0.62 µs）。Arm 0 与冻结值 164.662 的跨 job 漂移是 0.0%。
- **rank operand 差值**：C − A = **−2.675 µs**，单独列出，**不算 kernel 收益**。
  - 这是通信层面的消除：HLO 中的 all-to-all 从 1 个降到 0 个。稳态时间线上 all_to_all 2.37 µs 加 dynamic_slice 0.48 µs，合计 2.85 µs，与实测差值一致。
  - C 和 A 的输出在 gaussian 输入上逐位相等（96×2048）。
  - 只有 1 个干净 job，按 M 规则不能接受；需要第二个 job 复现。
- **编译时间**：每个 M 约 32–38 s。删除臂 K 和 G 只有 0.6–1.7 s，因为它们不含 score kernel。

## 2. M1–M9 与删除臂

M1–M4 的证据如下：冻结协议没有改动，bench、arm0、inputs、spec 都核对了哈希；同 job 内有 A/A 和 3 轮 sweep，残差 1.6–5.9 µs；实际命中由 `use_incumbent=True` 和 HLO 集合通信计数确认。M5、M8、M9 在首轮基线阶段不适用（还没有候选设计，也没有预测可核对）。删除臂只做因果诊断，numerics 标为 `not_checked`。

删除臂相位使用全操作数 barrier 循环：每次迭代所有操作数都过 optimization_barrier，防止 arm 被提升出循环。在这个循环下 Arm 0 读数是 168.8–169.3 µs，比主循环高约 4.4 µs，所以**只在同一相位内比较**。每个相位都重测 Arm 0，跑 2 轮 sweep。

| 相位 | arm | 定义 | µs | 与同相位 Arm 0 的差值 | 结论 |
|---|---|---|---|---|---|
| r1 | A | Arm 0 | 169.21 | | |
| r1 | S（只打分） | row lengths + dense_logits_v2（block_maxima=8），不做 top-k | 102.05 | −67.2 | top-k 加 merge 约占 67 µs |
| r1 | K（只做 top-k） | row lengths + block_topk + all_gather + sc_topk_direct，输入是预算好的 scores/maxima（输出与 A 逐位相等） | 81.95 | | top-k 链本身约 82 µs |
| r1 | G（只做 merge） | all_gather + sc_topk_direct，输入是预算好的 block_topk 输出（与 A 逐位相等） | 17.60 | | merge 约 17.6 µs |
| r2 | A | Arm 0 | 168.82 | | |
| r2 | D2 | 两个 TC 上都只算本地 score + block_topk，不做 all_gather 和 merge | 143.84 | −25.0 | merge 及其尾部 glue 约 25 µs |
| r2 | D1 | 与 D2 相同的 rank-0 程序，只放在一个 TC 上（1 设备 shard_map，输出与 D2 的 rank0 逐位相等） | 144.66 | | 比 D2 慢 0.8 µs，跨 TC 运行本身不增加成本 |
| r3 | A | Arm 0（页表宽 512 页，score 宽 524288） | 169.06 | | |
| r3 | W256 / W128 / W64 | 页表截到 256 / 128 / 64 页，可见 key 不变（输出与 A 逐位相等） | 167.07 / 167.20 / 167.30 | −2.0 / −1.9 / −1.8 | 宽度缩小 8 倍只省约 2 µs，而且不随宽度单调变化。宽度杠杆基本耗尽 |
| r4 | A_gauss / A_ties | 同一个 Arm 0 可执行文件 | 168.98 / 177.61 | +8.63（+5.1%） | 复现了冻结时 ties 的 +5.2% |
| r4 | K_gauss / K_ties | 只做 top-k，输入是对应分布的 scores | 81.87 / 90.66 | +8.79 | ties 的代价全部落在 top-k 和 merge 上，打分不受影响 |

S + K − A = 14.8 µs。这部分是两个 arm 都包含的行长度 clamp（约 12 µs）和循环固定开销。

## 3. TC/SC 时间线（xprof）

使用两条 trace，都设置了 Mechanism A（`--xla_xprof_register_llo_debug_info=true`），没有启用 Mechanism B：

- plain trace：每个 arm 跑一次 M=8。
- 计数器 trace（`tpu_enable_kernel_profiling`）：只跑 A 和 C。

gaussian 下 A 和 C 的拆分取自计数器 trace。plain trace 里 A 与 Aties、K 与 Kties 编译成同一个可执行文件、模块名相同，trace_split 保留的是最后一个窗口，也就是 ties 窗口。summary.json 中已标为 `*_last_window_ties`。

**Arm 0 稳态迭代**（dev0，周期 164.17 µs，TC 忙 163.47 µs，迭代内只有一个 0.56 µs 的空隙）：

| 偏移 µs | TC 上的 op | µs | 同时段 SC 状态 |
|---|---|---|---|
| 0 | fp8_paged_mqa_logits_dense_v2（score） | 76.27 | SC 空闲 |
| 76.4 | sc_topk/block_topk call-start、broadcast、reshape | 1.4 | |
| 77.8 | **block_topk.call-done（TC 等 SC）** | **45.56** | SC0 call-done 46.75（TEC 实算 40.39）；SC1 call-done 26.79（TEC 实算 20.40） |
| 123.3 | all_gather | 2.71 | |
| 126.1 | pad_bitcast、copy 重排 | 3.32 | |
| 129.4 | **sc_topk_direct.call-done（TC 等 SC）** | **9.30** | SC0 9.06（TEC 6.59）；SC1 7.45（TEC 5.02） |
| 138.7 | slice×2，以及下一迭代前导的 fusion/slice/iota | 5.7 | |
| 144.4 | all_to_all + dynamic_slice（rank 作为数据） | 2.85 | |
| 147.3 | minimum_minimum、select_reduce、pad | 2.6 | |
| 150.5 | **broadcast_clamp_fusion（`glm52_dense_topk/jit(clip)/min`，`_effective_row_lengths` 链，输出只有 s32[48]）** | **11.89** | SC 空闲 |
| 162.4 | pad、constant_dynamic-update-slice | 1.75 | |

按类别汇总：score 76.27，block_topk 等待 45.56，merge 17.29（all_gather 2.71 + 重排 5.28 + sc_topk_direct 9.30），row-length clamp 11.89，其余 glue 9.45，rank a2a 2.85，空隙 0.86。合计 164.17 µs，与周期完全对上。

C 的周期是 161.59 µs，拆分相同，只是少了 a2a 那一行。

TC 和 SC 之间完全串行：SC 工作时 TC 在等它，TC 打分时 SC 空闲。decode 时 T=48，不切块（`_resolve_chunk_rows`：tokens≤128 时不分块），所以没有 TC/SC 重叠。

### 约 88 µs 的固定开销

冻结时的上下文 sweep 是 22496→106.95、44992→128.8、89984→164.73 µs。线性拟合斜率 0.856 µs/1k token，截距 87.7 µs。

本 job 的时间线可以对上这个截距：

- 与上下文无关的部分是 block_topk 等待 45.56 + merge 17.29 + clamp 11.89 + glue 9.45 + a2a 2.85 + 空隙 0.86，合计 **87.9 µs**。
- score kernel 76.27 µs 正好等于 0.856 × 89.984k 的上下文部分（77.0）。

所以 88 µs ≈ block_topk 45.6（k=2048 固定，计划里 fetch_limit 2048 块，与宽度无关，r3 已证实）+ merge 17.3 + 行长 clamp 11.9 + glue 9.5 + a2a 2.9。这个分解基于冻结 sweep 与本 job 时间线的数值吻合，本 job 没有重做上下文 sweep。

### 约 21 µs 的 TC 空闲

这段时间 TC 并非空闲，而是被 block_topk.call-done 阻塞，在等 **SC0 算完第二行**。

- block_topk 的 SC mesh 有 2 个 core × 16 个 subcore，共 32 个 worker，按 stride 32 分配 48 行。core0 的 16 个 subcore 每个处理 2 行（row w 和 w+32），core1 的每个只处理 1 行。
- TEC 实测：SC0 40.39 µs，SC1 20.40 µs，即每行约 20 µs。SC1 在 26.8 µs 时完成，SC0 要到 46.75 µs。
- TC 的等待 45.56 µs 中，约 19–20 µs 属于这种 core 间 2:1 不均衡。
- 早先“SC 已算完、TC 仍在等完成信号”的假设被推翻：SC0 在整段等待里一直在计算。
- ties 分布下 SC0 的 TEC 时间涨到 47.47 µs（+7.1），sc_topk_direct 涨 +1.0 µs。row0 的赢家全部落在 rank0，计数为 [2048, 0]。

### score kernel 计数器（L1）

| 指标 | 值 |
|---|---|
| 匹配窗口 | 16 个（p50 76.36 µs） |
| MXU active | 42.3%（dual-busy 16.9%） |
| SYNC_WAIT | 7.8% |
| SCALAR_ISSUE | 75.8% |
| VALU 合计 | 155.6% |
| VLD | 42.7% |
| VST | 9.7% |

分类为 `non_mxu_bottleneck`：瓶颈不在 HBM 或同步，而在 VALU、VLD、spill 和标量发射。这与 aot-gate 的 LLO 一致：vld 槽占用 79.8%，valu 63.8%，mxu 25.8%；vld 中 35,663 次是 spill（占 70%），vst 中 21,402 次是 spill（占 90%）。

## 4. 差距分解

**roofline 参考与覆盖**：

- 28.76 µs 来自 exp-9rvk8a0cz3 / art-dorih5974g（A 口径，按模块 603.9/21）。`coverage.complete = true`，`coverage.missing_costs = []`，unknown_op_count 0。
- 这个下界**包含 wq/wk 投影**。按 kernel 边界复核是 23.22 µs，差的 5.54 µs 就是投影。
- 因此下表以实测时间线为准，并同时对照 28.76 和 23.22 两个下界。

| 资源 | 差距 µs | 原因 | 证据 |
|---|---|---|---|
| TC score kernel（VALU/VLD/spill 发射受限） | 76.27 − 23.22 = **53.05**（按 28.76 算是 47.51） | 不受 HBM 限制（SYNC_WAIT 7.8%），MXU active 只有 42%；vld 槽 79.8%，其中 70% 是 spill | 计数器 L1、aot-gate LLO、S 臂 102.05 |
| SC block_topk（TC 串行等待） | **45.56** | 每行约 20 µs，与宽度无关；48 行分到 32 个 subcore 时 core0 承担 2 行，造成约 20 µs 不均衡；与 score 串行，没有重叠 | TEC SC0 40.39 / SC1 20.40，r3 宽度臂，K 臂 81.95 |
| DCP merge（all_gather + 重排 + sc_topk_direct） | **17.29**（删除臂测得 25.0） | 4096 宽的二次 top-k、5.3 µs 的 pad/copy 重排、2.7 µs all_gather；跨 TC 运行本身几乎无成本（D1 与 D2 只差 0.8） | G 臂 17.60，D2 −25.0，时间线 |
| TC row-length clamp | **11.89** | `_effective_row_lengths` 的 seq_ids gather/compare 链融合进 clip/min，产出 48 个整数却花 12 µs；每层每次调用都重算一遍 | 时间线，HLO 中 broadcast_clamp_fusion s32[48] |
| TC glue（slice/pad/DUS/小 fusion） | **9.45** | 循环前导和 merge 前后的布局胶水 | 时间线 |
| 通信：rank all-to-all | **2.85**（候选已消除，实测 −2.675） | rank 作为数据走 all_to_all | C − A，HLO a2a 1→0 |
| 迭代内空隙 | 0.86 | | 时间线 |
| 投影（只在 28.76 中，不在 kernel 内） | −5.54 | 两个下界的边界不同 | target-breakdown README |
| **合计（相对 23.22）** | **140.95 = 164.17 − 23.22，残差 0** | | |
| 分布相关：ties | +8.6 | block_topk +7.1（SC0），merge +1.0 | r4，ties trace |
| 宽度填充（512 页对可见 44 页） | ≈2 | visible_only 已经跳过不可见块 | r3 |

总差距：Arm 0 比 roofline 28.76 慢 135.9 µs，比目标慢 130.15 µs；候选比目标慢 127.47 µs。

**score kernel spill 的时间影响（推导，未经实测证实）**：

- 稳态 31,931 个 bundle，vld 槽是最忙的单元（79.8%）。
- 去掉 35,663 次 spill vld 后，vld 需求降到约 7.6k bundle。届时 valu 槽（约 20.4k bundle 当量）成为瓶颈，bundle 数降到约 64%，可省约 **27 µs**。
- 上限估计是只受 vld 约束时可省 56%，约 **42 µs**。
- 所以 spill 约占 score kernel 时间的 27–42 µs，需要 BundleHop 或无 spill 变体实测确认。

## 5. 预测核对

| 预测 | 预计 | 实测 | 结论 |
|---|---|---|---|
| rank operand 去掉 a2a | −2 到 −3 µs | −2.675 µs | 成立（1 个 job） |
| 约 21 µs 的 TC 空闲是 SC→TC 完成延迟 | SC 先算完，TC 后返回 | SC0 一直计算到 46.75 µs（2 行/subcore） | 推翻：原因是 core 间行数不均衡 |
| score_width 是主要的工作宽度杠杆 | 宽度 11.6 倍冗余 | 宽度缩小 8 倍只省约 2 µs | 推翻 |
| ties 的 +5.2% 来自 merge | merge 偏斜 | block_topk +7.1、merge +1.0 | 部分成立，主要来自 block_topk |

## 6. 修改建议（按成本阶梯）

八类 Cost Class 与阶梯层级分开记录。预估收益都是推导值，没有实测。

| 层级 | 动作 | Cost Class | 预估收益 µs | 依据 |
|---|---|---|---|---|
| 1 flag | 没有找到能改变 kernel 的 flag；Mechanism A 只用于观测 | | 0 | |
| 2 env/开关 | `TPU_STREAMIDX_CHUNK_TOKENS=24`（生产中通过 chunk_rows 传入）：T=48 切成 2 个 tile，开启 TC score 与 SC top-k 的流水重叠；每个 tile 24 行，不超过 32 个 subcore，也消除 2:1 不均衡。需先确认 `_choose_selector` 在 pipelined 下仍选 block_topk | 流水/驻留 | 20–35 | 时间线串行，SC0/SC1 2:1 |
| 2 env/开关 | `TPU_DCP_INDEXER_A2A_MERGE=1` 且 A2A_MIN_TOKENS≤48：用 a2a merge 代替 all_gather + sc_topk_direct | 单元置换 | 0–10 | merge 17.3 |
| 2 env/开关 | `TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH` 扫 4/12/16 | 流水/驻留 | ≤2 | SYNC_WAIT 只有 7.8%，score 不受 DMA 限制 |
| 3 调参 | block_topk 的 block_size（8）或 fetch 计划：每行约 20 µs 与宽度无关，主要来自 k=2048 的 fetch（2048 块×8）和选择 | 工作分块 | 5–10 | r3 平坦，计划 [65536,2048,2048,8] |
| 3 调参 | score 的 query_size（默认 6）：影响寄存器压力和 spill | 工作分块 | 未知 | LLO spill |
| 3 调参 | score_width / 页表宽度 | 工作分块 | ≈2，**基本耗尽** | r3 |
| 4 框架代码 | 行长度计算移出 kernel，每步算一次供 21 层共用，或去掉 seq_ids gather 链 | 融合/边界 | 约 11 | clamp 11.89 |
| 4 框架代码 | block_topk 按 core 均衡分配行（每 core 24 行，或把行切成宽度段增加工作单元） | 工作分块 | 10–20 | TEC 40.4 对 20.4 |
| 4 框架代码 | merge：直接产出 merge 需要的布局，省掉 5.3 µs 重排；用两路有序归并代替 4096 宽的二次 top-k | 布局/寻址、结构/算法 | 5–10 | G 臂 17.6 |
| 4 框架代码 | rank 作为操作数（候选已做） | 编译/控制 | −2.675（通信，不算 kernel 收益） | C − A |
| 5 改写/融合 | score kernel 去 spill，重排寄存器分块（MXU active 只有 42%，vld 槽 79.8%） | 精度/表示、工作分块 | 27–42 | 计数器、LLO |
| 5 改写/融合 | 融合 score、块最大值和候选阈值预筛，让 SC 只处理少量块，并与 TC 流水执行 | 结构/算法 | 结构性收益，不单独估值 | 固定部分 88 µs |

目标 34.5 µs 意味着 score 要压到 20 µs 左右，top-k 加 merge 要压到 12 µs 左右，第 2–4 层的改动加起来也到不了，必须由 pipeline-design 做结构性重设计。同时建议 target-breakdown 复核：28.76 的下界几乎没有给 top-k 和 merge 留出时间。

## 7. 未验证项

- 88 µs 的分解依据是冻结的上下文 sweep 与本 job 时间线数值吻合，本 job 没有重做上下文 sweep。
- spill 影响 27–42 µs 是静态推导。
- 第 2–5 层的建议都没有实测。
- rank operand 只有 1 个干净 job。
- A/B 的 HLO 哈希不同（B 是重新构建的 Arm 0），但两者计时一致，原因没有追查。
- 冻结时已发现 LOCAL_WINDOW 设与不设时 HLO 哈希不同，原因仍未定位。
