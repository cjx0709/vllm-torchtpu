# kernel-perf-diagnosis round 0：dsa_indexer_topk / prefill

诊断对象是候选 2dec7c6 的 incumbent。[solution.py](../../../target-breakdown/kernels/dsa_indexer_topk/prefill/solution.py) 原样调用框架 `glm52_dense_indexer`（vllm-torchtpu 5d6a8c6e），链路是 TC 上的 `fp8_paged_mqa_logits_dense_v2` 打分加 SC 上的 `streaming_topk`，按 4 个 256 行 tile 做 TC/SC 乒乓。主 case 为冻结 bench v3 的 `prod_1m_local_skew`：页表宽 1048576，seq_len 61440，可见长度 60417..61440，T=1024，k=2048。

- 本轮唯一 job：`exp-xka9hs9zwr` / `art-npr10msdmd`（cluster-2，v7x 2x2x1，单 TC 计时，全部 14 步 rc=0）。只读导出为 `an-quj9sck8io` 和 `an-akcjqpa9r7`，后者补齐了时间线文件。
- 引用的已有证据：freeze `exp-f7rchk00jq` / `art-uwxqs9lxsh`，AOT gate `exp-ajekm7eltf` / `art-9ovns5k52l`，roofline `exp-9rvk8a0cz3` / `art-dorih5974g`。
- 原始样本（`raw_samples.json`）、xplane、HLO 和 `job.log` 都在 Falcon artifact `art-npr10msdmd` 里，不入库。本目录只放脚本、[results/summary.json](<results/summary.json>)（精简结果）、L1 报告和 SHA256 清单。

## 结论

1. 关键路径是 TC 上的 score kernel：每 tile 432 µs，4 个 tile 共 1729 µs/call，占 Arm 0 的 84%。最后一个 tile 的 SC topk 没有被遮住，又占 326 µs。其余小算子和空隙约 15 µs。
2. 不可见列不花时间。宽度 1M、256k、64k 的耗时分别为 2066.8、2070.1、2066.5 µs，差别在噪声 0.3% 以内。`visible_only` 不写不可见列，`streaming_topk` 只扫可见块，所以按 seq_lens 截断 score 宽度预期收益为 0。
3. score 和 topk 是跨 tile 流水的：topk(t) 与 score(t+1) 同时开始。SC topk 每 tile 约 335 µs，比 score 的 432 µs 短，所以 SC 每 tile 空闲约 97 µs，只有最后一个 tile 的 topk 串行暴露。TC 与 SC 都空闲的时间约 9 µs/call。
4. 只优化 score 达不到目标。topk_only 臂（score 换成预算好的分数 tile）单独就要 1355.7 µs，高于目标 742.032 µs。达标需要 score kernel 和 SC topk 都提速：在 4 tile 流水下，每 tile 的 max(score, topk) 要压到约 150 µs，也就是 score 约快 2.9 倍，topk 约快 2.2 倍。
5. 环境变量 `TPU_STREAMIDX_CHUNK_TOKENS=128` 实测快 89 µs（2071.9 → 1979.9 µs，−4.3%），原因是尾部 topk 从 326 µs 缩到 167 µs。代价是 score 总时间多了 61 µs（1730 → 1791）。512 行慢 315 µs。
6. 候选少掉的那一次 weights 同步 copy 不影响耗时：cand 2067.7 µs，arm0 2068.9 µs，相差 −1.3 µs，在噪声内。
7. meets_target = false（2069.8 µs，目标 742.032 µs）。

## 同 job 对照

estimator 是冻结 bench v3 的 M-sweep 斜率：M=1/2/4 静态展开，每个 M 取 10 个样本，3 次 sweep 共 30 个样本；freeze 步为 5 次 sweep 共 50 个样本。每组都重新带一个 Arm 0。“相对原始 Arm 0”取同组 Arm 0 的差值。本轮没有候选胜出，“相对当前最佳”统一按 Arm 0 计。

| arm/角色 | 源码/helper SHA-256 | estimator/耗时 µs（median / p90） | 相对原始 Arm 0 | 相对当前最佳 | 有效 job 数 |
|---|---|---|---|---|---|
| Arm 0（freeze 步，A） | arm0.py `42c07b25…` + bench.py `0fe5bd4b…` | 2068.4 / 2080.2 | 0 | 0 | 1 |
| Arm 0（freeze 步，A′） | 同上 | 2067.8 / 2075.2（A/A 0.03%） | −0.6 | — | 1 |
| cand（2dec7c6，诊断用） | solution.py `00317811…` | 2067.7 / 2074.1 | −1.3（噪声内） | — | 1 |
| score_only（删除臂，不交付） | diag.py `f24a413b…` | 1755.0 / 1764.7 | −313.9 | — | 1 |
| topk_only（删除臂，不交付） | diag.py | 1355.7 / 1359.8 | −713.2 | — | 1 |
| w256k（宽 262144，诊断） | diag.py | 2070.1 / 2077.5 | +3.3 | — | 1 |
| w64k（宽 65536，诊断） | diag.py | 2066.5 / 2073.9 | −0.3 | — | 1 |
| v32k（可见 31745..32768，诊断） | diag.py | 1189.9 / 1199.3 | −879.7 | — | 1 |
| v16k（可见 15361..16384，诊断） | diag.py | 904.4 / 914.0 | −1165.2 | — | 1 |
| chunk128（env，诊断） | diag.py + `TPU_STREAMIDX_CHUNK_TOKENS=128` | 1979.9 / 2065.8 | −92.0 | — | 1 |
| chunk512（env，诊断） | diag.py + `TPU_STREAMIDX_CHUNK_TOKENS=512` | 2386.5 / 2486.7 | +314.6 | — | 1 |
| 分布：random / rising / spec_64p_random | bench.py | 2046.7 / 2087.5 / 1823.7 | −21.7 / +19.1 / −244.7 | — | 1 |

- 噪声：freeze 步为 0.32%（10 条斜率的极差除以中位数），A/A 为 0.03%，空核斜率为 −0.93 µs。各组 slope 的相对极差在 0.03%–0.83% 之间，chunk512 最大。
- 与 freeze 冻结值 2069.8 µs（`exp-f7rchk00jq`）跨 job 漂移 −0.07%。
- spec_64p_random 快的 244.7 µs 来自可见长度更短（55808 对 61440），不来自宽度。可见长度扫描的 score 每 tile 耗时是 128.6、230、432 µs（16k、32k、61k），与可见长度近似线性。

## M1–M9

| 项 | 证据 / 说明 |
|---|---|
| M1 预编译 | 每个 arm 的 M=1/2/4 都先编译再计时。编译耗时：arm0 约 48/92/177 s；topk_only 不含 score kernel，约 0.8–1.3 s。warmup 3 次不计入样本。 |
| M2 防 hoist | 静态展开 M 次，第 i 次用 slot 42+i，第 i+1 次读 `where(out_i[:, :1] < -1, 0, w_i)`。每个 (arm, M) 都断言 custom call 数随 M 线性增长：arm0/cand/宽度/可见长度臂为 8·M，score_only/topk_only/chunk512 为 4·M，chunk128 为 16·M。拟合残差见 `results/summary.json`，空核斜率 −0.93 µs。 |
| M3 异步边界 | 计时从提交一个 M 链开始，到对真实输出 `block_until_ready` 结束，采用设备侧斜率，不含 host 开销。 |
| M4 公平范围 | 同 job 同组交错计时，输入相同。cand 用 fp8 q，arm0 用 uint8 q 再 bitcast，两者 ENTRY 只差 bitcast 和一次 weights copy。 |
| M5 预测先行 | 基线阶段不适用。 |
| M6 工作量校验 | 两个工作量扫描：宽度（可见长度不变）结果平坦；可见长度 16k/32k/61k 对应 904/1190/2069 µs，score 每 tile 约 7 µs/1k keys，topk 每 tile 为 187/232/335 µs，截距较大。 |
| M7 正确性 | 由独立节点 kernel-numeric-compare 负责，这里记 not_checked。各臂都输出了 rows_count_ok 和 max_id_lt_visible；score_only 的输出按设计为 −1。 |
| M8 删除臂 | 基线阶段不适用于候选判定。score_only/topk_only 只用于归因，有语义破坏，不能交付。 |
| M9 组合交互 | 基线阶段不适用。 |

## TC/SC 时间线（deep timeline，Mechanism A，M=2 窗口，第 1 次调用）

| tile | TC score kernel（µs，相对模块起点） | SC0 streaming_topk |
|---|---|---|
| 0 | 41.3 → 475.6（434） | 485.5 → 822.7（337，与 score 1 并行） |
| 1 | 485.5 → 917.5（432） | 917.7 → 1252.3（335，与 score 2 并行） |
| 2 | 917.7 → 1352.1（434） | 1352.3 → 1685.4（333，与 score 3 并行） |
| 3 | 1352.3 → 1783.0（431） | 1783.2 → 2109.1（326，暴露，TC 上是 `streaming_topk.call-done`） |

- 每次调用的 TC 时间：score kernel 1729–1731 µs，`streaming_topk.call-done` 等待 326 µs，其他算子共约 25 µs（copy 5.5、compare_select 4.3、copy-done 3.4、bitcast 2.9、DUS 2.2 等）。
- 每次调用的 SC 时间：两个 SparseCore 各忙约 1335 µs。TC 与 SC 重叠 1338 µs，两者都空闲约 9 µs。
- 空隙：tile0 与 tile1 之间约 10 µs，其余 tile 之间约 0.2 µs，相邻两次调用之间约 7.5 µs。没有发现大的流水气泡。
- 其余各组的 profile 结果与上表一致，宽度改变时每 tile 的时间不变。chunk128 有 8 个 tile，score 约 224 µs/tile，topk 约 172 µs/tile，尾部 167 µs。chunk512 有 2 个 tile，score 约 858 µs/tile，topk 约 650 µs/tile，尾部 649 µs。
- 冻结 bench 自带的 xprof 窗口没有被 `trace_timeline.py` 识别（模块名是 `jit_run(<hash>)`，正则没匹配上），这一份记为 xprof_window_valid=false。deep 和各组的窗口都有效。

## L1 / LLO 结论

- score kernel 的 L1 计数器（[l1_fp8_paged_mqa_logits.md](<results/l1_fp8_paged_mqa_logits.md>)，deep_counters 窗口，匹配到 8 个窗口）判为 `non_mxu_bottleneck`。MXU 活跃 57.4%，双 MXU 同时忙 21.2%，sync wait 1.8%，scalar issue 79.7%，VALU 合计 187%，VLD 48%，VST 8.7%。瓶颈不在 HBM/DMA，在 VALU、scalar 发射和 VREG 溢出。这与 roofline 给出的 `VALU_EUP_SHARED` 一致。工具建议做 L2 BundleHop。
- 该窗口的 op p50 是 214.76 µs，p90 是 433.37 µs，原因是计数器模式把部分 tile 事件拆成了两段。这里只用计数器的百分比，不用这个时延。
- AOT gate 静态数据：score kernel spill 38,165 条（vld 25,903 / vst 12,262），bundles 26,835，coissue 0.9217，advisory 有 SERIAL_DMA_WAIT_PATTERN、STEADY_BOUNDS_CHECK_TRAP、HIGH_RELAYOUT_OVERHEAD。spill 的数量级与 VLD 48% 相符，但本 job 没有做 bundle 级动态归因，spill 占多少 µs **未验证**。
- streaming_topk 的 L1 报告（[l1_streaming_topk.md](<results/l1_streaming_topk.md>)）测到的是 TC 上的 call-done 等待（sync wait 99.6%），不是 SC 内部的计数器。SC 内部瓶颈 **未验证**。

## 差距分解

参考 roofline `exp-9rvk8a0cz3`：618.36 µs（A 口径，含 wq/wk 投影），coverage.complete = true，missing_costs = []，unknown_op_count = 0。kernel 边界的复核值是 603.48 µs。实测 2069.8 µs，比 roofline 多 1451.4 µs，比目标 742.032 µs 多 1327.8 µs。

| 资源 | 差距 µs | 原因 | 证据 |
|---|---|---|---|
| TC score kernel（VALU/scalar/spill） | +1125.8 | 4 个 tile 共 1729.3 µs，kernel 边界 roofline 是 603.48 µs。MXU 活跃只有 57%，scalar issue 80%，静态 spill 38,165 条。 | deep timeline；L1 counters；AOT gate spill；score_only 1755.0 µs |
| A 口径与 kernel 边界的差 | −14.9 | roofline 618.36 含 wq/wk 投影，本 kernel 不含这部分。 | target-breakdown README |
| SC topk 尾部暴露 | +326.0 | 最后一个 tile 的 topk 后面没有 score 可以重叠，TC 只能等 call-done。 | deep timeline tile 3；chunk128 把尾部降到 167 µs |
| 小算子与空隙 | +14.5 | copy、compare_select、DUS、bitcast，加 tile 0→1 约 10 µs 的空隙和调用间约 7.5 µs 的空隙，扣掉与 SC 重叠的部分后剩下的量。 | timeline top ops |
| 不可见列（宽度 1M） | 0（±7） | `visible_only` 加上按长度跳块，不可见列不产生工作。 | width 组：2066.8 / 2070.1 / 2066.5 µs |
| 合计 | 1451.4 | 等于 2069.8 − 618.36 | |

- 隐性下界：SC topk 4 个 tile 串行要 1355.7 µs（topk_only 臂），本身已经超过目标。score 降到 0 时，这一项就成为关键路径。
- 生产环境每次调用约 1974 µs（9.87 ms/步 ÷ 5），比本 bench 快约 4.6%。本节点不解释这个差。

## 预测核对

| 预测 | 预计 | 实测 | 成立/推翻/无法判定 |
|---|---|---|---|
| 不可见列是第一大杠杆 | 宽度 1M→64k 时明显变快 | 2066.8 → 2066.5 µs | 推翻 |
| score 和 topk 跨 tile 流水 | topk(t) 与 score(t+1) 重叠 | 重叠 1338 µs/call，只有尾部暴露 | 成立 |
| 候选去掉 weights 同步 copy 会变快 | 若干 µs | −1.3 µs，噪声为 6.6 µs | 推翻（无可测收益） |
| 38,165 条 spill 是主要成本 | 占 score kernel 的很大一部分 | VLD 48%，scalar 80%，但没有动态归因 | 无法判定 |
| 更小的 chunk 能缩短尾部 | 128 行变快，512 行变慢 | −92 / +315 µs | 成立 |

## 修改建议（按成本阶梯）

| 阶梯 | 动作 | Cost Class | 预期收益 | 证据 |
|---|---|---|---|---|
| 1 flag | 没有找到可用的 flag。sync wait 只有 1.8%，DMA 和调度类 flag 预期接近 0。 | 编译/控制 | ≈0 | L1 |
| 2 环境变量 | `TPU_STREAMIDX_CHUNK_TOKENS=128`（生产默认是 256）。还要做数值核对和 e2e 确认；chunk64 没有测过。 | 工作分块 | −89 µs（实测） | chunk 组 |
| 3 调参 | `TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH`（默认 0，即 8/12）。sync wait 低，预期收益小。 | 流水/驻留 | ≤10 µs（未验证） | L1 |
| 3 调参 | 为 k=2048 调 streaming_topk 的配置（loop_unroll、bootstrap_multiplier、bitonic_ids）；当前只有 k=512 有调好的配置。直接收益是尾部，后续 score 变快后 topk 会成为关键路径。 | 工作分块 | 尾部最多 −326 µs，暴露部分按比例下降（未验证） | topk_only 1355.7 µs |
| 4 框架代码 | 按 seq_lens 截断 score 宽度：**不建议做**。 | 布局/寻址 | 0（实测） | width 组 |
| 4 框架代码 | 非均匀 tile：最后一个 tile 用更少的行，缩短尾部 topk，前面的 tile 保持 256 行，避免 chunk128 那样 score 多出 61 µs。 | 流水/驻留 | −100 至 −200 µs（推断） | chunk 组 tile 数据 |
| 5 重写 kernel | 重写 score kernel：减少 VALU/scalar 指令，消除 spill，处理 relayout 和 bounds check，把 1729 µs 压向 603 µs。这是主杠杆。 | 单元置换 / 布局/寻址 | 最多约 −1126 µs | 差距表；L1；AOT gate |
| 5 重写 kernel | 改 SC 选择算法：例如在 TC 上用 block_maxima 预筛，减少 SC 要扫的块；或者换成更快的 SC topk。因为 topk_only 是 1355.7 µs，高于目标，不做这一项就达不到 742 µs。 | 结构/算法 | 使达标成为可能；收益取决于设计 | topk_only；可见长度扫描中 topk 截距大 |

- 已经排除的杠杆：宽度截断（0 µs），去掉 weights 同步 copy（−1.3 µs，噪声内），chunk512（+315 µs）。
- 设计与实现对比：本轮没有设计，不适用。

## 未验证项

- spill 和 relayout 各占 score kernel 多少 µs（需要 L2 BundleHop 或 LLO 动态归因）。
- SC streaming_topk 内部瓶颈（本 job 没有 SC 计数器）。
- chunk128 的数值和 e2e 表现，以及 chunk64 的效果。
- 本 bench（2069.8 µs）与生产（约 1974 µs/call）的差异原因。
- topk_only 用的是合成的 N(0,1) 分数，真实分数的分布可能改变 SC 的 bootstrap 和重建开销。

## 复现

```
python3 render_manifest.py --run-id v1 --out "$OUT_DIR"   # 校验 FREEZE.md 哈希并打包
falcon workflow exp submit -f "$OUT_DIR"/manifest.json --output json
falcon workflow analysis create -f analysis.yaml --output json        # 只读导出
```

[manifest_v1.json](<manifest_v1.json>) 是本次提交的 manifest。[results/bundle_SHA256SUMS](<results/bundle_SHA256SUMS>) 是 job 内打包的文件清单。[SHA256SUMS](<SHA256SUMS>) 是本目录文件的清单。artifact 的哈希自检有 129 个文件，只有 `job.log` 不一致，原因是校验和写完之后 tee 还在追加日志。
