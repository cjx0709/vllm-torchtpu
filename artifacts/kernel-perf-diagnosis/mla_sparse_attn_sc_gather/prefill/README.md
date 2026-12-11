# mla_sparse_attn_sc_gather / prefill 性能诊断（round 0 基线）

节点 `kernel-perf-diagnosis`，子图 `sub-654d994a-e9b`。首轮没有 pipeline 设计，被测对象是 incumbent `vllm-torchtpu@5d6a8c6e`（kernel-initial d6f8488 原样复用）。目的是把 2549.6 µs 拆成 pipeline-design 能直接动手的瓶颈。

- Falcon：`exp-ulsej6otkv` / `art-ur8pyam41d` / `job-jfcevondii`（cluster `gke-tpu-train-us-central1-2-prod`，v7x 2x2x1，单 TC，15 个步骤 rc=0，`KPD_JOB_COMPLETE`）
- 作业脚本：[diag.py](diag.py)（SHA-256 `269f5aa3…9bd4`），manifest 渲染器 [render_manifest.py](render_manifest.py)（`4a174253…d6c8b`），提交件 [manifest_v1.json](manifest_v1.json)（`7896bdf1…d7e2`）
- 仓库只提交 results/ 下的 `*.md` 和 SHA256 清单。`*_result.json`（含原始样本）与 `job.log` 按仓库约定不入库，原件在 Falcon artifact `art-ur8pyam41d`，可按 `results/bundle_SHA256SUMS.local` 核对。
- 结果原件在 [results/](results/)：冻结 bench 的 [freeze_bench_result.json](results/freeze_bench_result.json)，时间线 [deep_result.json](results/deep_result.json)，各臂 `*_result.json`，L1 计数器报告 [l1_MLA-sparsecore.md](results/l1_MLA-sparsecore.md)，完整日志 [job.log](results/job.log)。XPlane 和 perfetto trace 留在 Falcon artifact 的 `freeze_bench/xprof`、`deep/profile`、`arms/profile` 下。

## 4. 流水分析与差距

### 4.1 测量身份

| 项 | 值 |
|---|---|
| 冻结评测 | bench v1：`bench.py f2d7b362…43ba`、`inputs.py 12706ab1…896a`、`arm0.py 5e6f9fe1…c67a`，作业内 `sha256sum -c` 通过，未改动 |
| 框架 | GitHub tarball `5d6a8c6e`，FREEZE.md 所列 11 个文件在作业内 `sha256sum -c` 通过；kernel 清单哈希 `caf55f71…5f49`，评测清单哈希 `e19bc243…8d77` |
| 镜像 / 运行时 | `vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`，jax 0.12.0，libtpu 0.0.50 |
| 计时域 | 一次完整 `sparse_mla_attention` 调用（KV 写入 + 16×SC gather + 16×TC MLA），word cache 布局；pack/unpack glue 不计入，单列见 4.7 |
| 剖析 | L1：perfetto trace（XLA Ops / SC Ops 行）+ 机制 A（`--xla_xprof_register_llo_debug_info=true`）+ 机制 C（1 µs TC 计数器 1/10/11/56/57/58）。未用机制 B |
| 数值 | `not_checked`（本节点不验收数值） |

### 4.2 同 job 对照

estimator 统一为 M=16 时每次调用的 median（样本数 / 16，3 次重复 × 30 样本）。冻结 bench 是 scenario 计时源；diag 各臂单独起进程、沿用同一 fori_loop 仪器，顺序执行（arm0 在首尾各跑一次），不做 A/B 交错。

| arm / 角色 | 干预 | median µs | p90 µs | 斜率 t1 µs | 相对 Arm 0 | 有效 job |
|---|---|---:|---:|---:|---:|---:|
| 冻结 bench Arm 0（A） | 无 | **2549.57** | 2568.94 | 2523.74 | — | 1 |
| 冻结 bench Arm 0（B，A/A） | 同上 | 2542.85 | 2561.32 | — | −0.26% | 1 |
| diag arm0（开头） | 无 | 2560.80 | 2573.05 | 2534.84 | 基准 | 1 |
| diag arm0_end（结尾） | 无 | 2560.70 | 2576.90 | 2533.0 | −0.004% | 1 |
| (a) kvlen1 | topk 只留第 0 列，其余 −1 | 2565.15 | 2583.63 | 2532.05 | +0.17% | 1 |
| (a') same_page | 每行 topk = j mod 1024（全落在同一页） | 2904.4 | 2919.0 | 2874.1 | +13.4% | 1 |
| (b) topk1024 | topk 宽度 2048 → 1024 | 1446.66 | 1468.26 | 1434.86 | −43.5% | 1 |
| (c) mla_only | 只有 chunk 0 做 gather，chunk 1–15 复用它的 buffer | 1726.12 | 1745.89 | 1711.57 | −32.6% | 1 |
| (d) gather_only | MLA pallas_call 换成 optimization_barrier | 198.0 | 199.0 | 173.6 | **void** | — |
| 开关 chunk128 | `TPU_SPARSE_MLA_CHUNK_TOKENS=128` | 2577.1 | 2591.3 | 2549.4 | +0.64% | 1 |
| 开关 chunk256 | `TPU_SPARSE_MLA_CHUNK_TOKENS=256` | 2654.4 | 2667.1 | 2627.5 | +3.65% | 1 |
| 开关 split_q | `TPU_MLA_SPARSE_SPLIT_Q=1` | **2476.02** | 2490.10 | 2452.30 | **−3.31%** | 1 |
| glue（任务 ABI） | solution.py：pack + pad + incumbent + unpack | 5217.14 | 5230.43 | 5125.7（2 点） | +103.7% | 1 |

噪声：冻结 bench 本 job 的 A/A 差为 0.26%，斜率极差 0.45%，`stable=true`。与 freeze（`exp-kwhb1inifw`，2541.09）相比 +0.33%，在噪声底以内。diag arm0 首尾相差 0.004%，说明 job 内没有漂移。

(d) 作废的原因：MLA 被替换后，gather 结果不再被使用，XLA 把 16 个 gather 全部删掉了（HLO gather 0 处），198 µs 只剩 glue。gather 单独的耗时改用时间线的 SC 忙碌时间（2103.3 µs/调用）和 (c) 的差值（arm0 − mla_only = 834.7 µs 暴露 gather）给出。

本 job 跑了 10 个诊断臂，超过"每 job 最多四臂"的对照规则。它们都是因果诊断臂，不参与胜负判定。split_q 是唯一可能交付的开关，还需要在 ≤4 臂、两个干净 job 中复现。

### 4.3 op 拆分（每次调用，`exp-ulsej6otkv` deep 窗口，3 次执行 × 16 次调用）

| 类别 | TC 时间 µs | 说明 |
|---|---:|---|
| MLA-sparsecore（16 个 custom-call） | 1303.3 | 每 chunk 81.4 µs（80.9–82.8） |
| SC gather 在 TC 上的 call-done 等待 | 856.9 | TC 等 gather 完成；第 0 个 43 µs，其余每个约 53 µs |
| SC gather（SC0 轨道实际执行） | 2103.3（SC 侧） | 第 0 个 151.9 µs，其余 median 130.0 µs；16 个 gather 首尾相接 |
| scatter（KV 写入） | 0.95（TC）+ 约 9.2（SC） | 可忽略 |
| glue（while 体内） | 290.0 | 主要是 `fusion.71.q_hbm_ref`（q 拼接 nope+pe → 640 宽）64.7，`fusion.79`×5 共 51.1，`slice.1109`（输出 640→512 切片）44.2，`fusion.68` 21.7，`gather_page_ids` 14.5，`fusion.75` 12.9，`fusion.74` 6.7，其余 select/compare/copy 各几 µs |
| while 之外 | 8.2 | 每个可执行体约 131 µs，按 16 次分摊 |
| 设备模块合计 | 2462.8 | TC 空闲 1.75 µs/调用，TC 和 SC 同时空闲 0.78 µs/调用 |

**17 对 16 的问题已查清**。真实的 MLA custom-call 只有 16 个（`.28`–`.43`；前 15 个带 `.q_hbm_ref` 后缀，`.43` 不带）。冻结 bench 按子串计数，`slice.1109` 的 long_name 里含操作数名 `MLA-sparsecore-p_512-bz_16-gcz_64.43`，所以多算了一次。因此 freeze 报告的 "MLA 1350 µs" 其实是 MLA 1303.3 加上 slice 44.2 再加少量零头。MLA 本身是 1303 µs。

### 4.4 TC/SC 时间线结论

一次调用的时间线（单位 µs，以 while 开始为 0）：

```
TC  0 ────── 138 index-prep glue ───┬ q concat 65 ┬ wait g0 43 ┬ MLA0 82.6 ┬ wait g1 52 ┬ MLA1 81 ┬ … ┬ MLA15 81 ┬ slice 44 + glue ┤2453
SC                                   └ g0 151.9 ──┴────────────┴ g1 131 ──┴──────────── g2 130 ┴ … ┴ g15 ┤2316.5
```

- **gather 和 MLA 是重叠的，并不串行**。MLA_i 和 gather_{i+1} 并行执行：15 个 MLA 中每个有 94–96% 的时间被 SC gather 覆盖；只有最后一个 MLA（.43）没有被覆盖。`mla_sc_overlap` 为 1154.6 µs/调用。
- **关键路径在 SC gather 链上**。16 个 gather 从 138.2 µs 首尾相接跑到 2316.5 µs（链长 2178.3），SC 忙碌 2103.3 µs。每个 chunk 周期约 135 µs，等于 gather 130 µs 加约 5 µs 间隔。TC 每个 chunk 有约 53 µs 在 `call-done` 上等 gather，MLA 81 µs 完全藏在 gather 后面。
- **chunk 之间没有 TC 气泡**：TC 空闲合计 1.75 µs/调用。SC 上相邻 gather 之间有 3.8–6.2 µs 的间隔，15 个合计 75.0 µs。
- **串行暴露段**：开头 138.2 µs 的 index-prep glue（这时 SC 闲着），结尾 136.4 µs（最后一个 MLA 81.1 + slice 44.4 + glue 约 11）。

### 4.5 删除臂结论

- (a) **−1 槽位照样 gather 并付费，已确认**。kvlen1 把每行 2047 个槽设为 −1，耗时 2565.2，与 arm0 相差 +0.17%，在噪声内。SC 忙碌 2141 vs 2127，基本不变。原因在源码：`prepare_gather_indices`（kernel.py:1421）把 −1 改写成按 `flat_index*104729 % pages` 散开的随机行，而 `num_valid_indices` 按 token 数计、不按槽数计，所以 live gather 只裁掉 padding token，不裁 −1 槽。freeze 的 fresh_chunk 探针（75% 槽为 −1）为 2676.3，同样没有变快。在目标 shape（全部 2048 个槽有效）下，跳过 −1 的收益为 0。
- (a') 全部落在同一页时反而慢了 13.4%（SC 忙碌 2481）。可见 gather 不能靠行局部性提速，集中访问会在 HBM 上形成热点；源码里把 −1 打散正是为了避免这一点。
- (b) **gather 和 MLA 都随 topk 线性变化**。topk 从 2048 减到 1024：总耗时 −43.5%，SC 忙碌 1095（52%），MLA 716.8（55%），glue 262。成本随 T×topk 槽位数增长。
- (c) **MLA 单独串行时是 1302 µs**。mla_only 只保留 1 个 gather（HLO 6 行 vs 96 行），MLA 1302.3 不变，gather 等待 81.9，SC 忙碌 164，总耗时 1726.1。也就是说，gather 降到零后，关键路径变成 MLA 1302 + glue 约 262 + 首个 gather 约 82。
- (d) 作废，原因见 4.2。

### 4.6 小 M 时 t0 偏高

冻结 bench 的每次重复 t0 为 368–524 µs，空循环自检 t0 为 214 µs。M=2 的 profile 显示，每个可执行体在 while 之外有约 131 µs 设备工作：`copy.29`（q_pe 拷贝）25 µs，`fusion.77`×5 约 51 µs（while 体里 `fusion.79` 的首轮版本），`select_select_fusion.5/.6` 21 µs，`gather_fusion.1` 6.6 µs，`convert_reduce_fusion` 6.1 µs。M=2 时 `pre_while` 为 76 µs/调用，M=16 时为 9.5 µs/调用。

所以 t0 ≈ 214（harness/host）+ 约 131（while 外设备工作）+ 拟合残差。拟合残差偏大，最大绝对残差 124–294 µs，因为 M=4 的每次调用耗时（2708.9）高于 M=2（2668.8），曲线不是线性的。M=16 时 t0 只分摊 25.8 µs/调用。生产中每层只调用一次，while 外的约 131 µs 里有一部分（q_pe 拷贝、index 首轮）在模型里也会出现，需要在 E2E 中核对。

### 4.7 glue（不计入）

任务 ABI 包装（solution.py，SHA-256 `adab859d…d312`）实测 5217.14 µs/调用，比 incumbent 多 **2656.3 µs**。多出的部分来自逻辑 fp8 cache 与 SparseCore word cache 之间的整 cache pack/unpack（240 页 × 1024 × (512+64)），以及 topk pad/DUS 和输出 select。生产路径不跑这些，只在初版 ABI 中出现；如果交付形态保留这层 ABI，它会是比 kernel 本身更大的成本。

### 4.8 L1 计数器 / LLO

MLA-sparsecore（272 个窗口，p50 81.28 µs）的计数器：`COUNT_MXU_BUSY_0` 均值 59.5%（MXU 活跃 40.5%），双 MXU 同时忙 27.1%，scalar issue 67.9%。kernel_xprof_report 判为象限 3（非 MXU，VALU/XLU/spill/scalar），置信度 low，因为 `COUNT_SYNC_WAIT` 不在这 6 个计数器里。kernel-aot-gate 的静态 LLO 显示 MLA 有 27208 bundle、34066 spill，并命中 SERIAL_DMA_WAIT_PATTERN 和 VREG_SPILL_PRESENT。这两条都是**推导**，还要用 24 计数器窗口或 L2 BundleHop 证实。本轮没有跑 BundleHop。

### 4.9 差距分解

参考值：`roofline_us = 1265.2`，即 sc_kv_gather 842.6 + mla_sparse_attention 422.6 的串行和（`exp-9rvk8a0cz3` / `art-dorih5974g`，tpu-hlo-roofline + MR !7）。整图 `coverage.complete = true`，`unknown_op_count = 0`，`coverage.missing_costs = []`（取自 [roofline README](../../../roofline/README.md) 第 6 行，本节点没有重新下载 JSON）。

边界说明：roofline 只给两个 op 计价，没有计入 sparse_mla 入口内的 index-prep 和 q/输出 glue（约 290 µs 设备时间）。这部分算作"实现多出的工作"，单独成行，不当作 roofline 漏计。

`实测 − roofline = 2549.57 − 1265.2 = 1284.37 µs`

| 资源 | 差距 µs | 原因 | 证据 |
|---|---:|---|---|
| SC gather（HBM 间接读，关键路径） | +1260.82 | 16 个 gather 实际忙碌 2103.3，roofline 842.6，效率 40%；每个 gather 130 µs vs 52.7 µs 下界 | deep 时间线 SC0 轨道；(b) 线性；(c) 差值 834.7 |
| SC gather 之间的间隔 | +74.97 | 相邻 gather 之间 3.8–6.2 µs 的 issue 间隔 | SC0 轨道 15 个间隔 |
| MLA 被 gather 遮蔽（负项） | −341.49 | roofline 串行计入 MLA 422.6，实际只有最后一个 MLA（81.1）暴露 | 每个 MLA 被 SC 覆盖 94–96% |
| 开头 index-prep glue（TC 串行，SC 闲） | +138.21 | 第一个 gather 前的 `fusion.79`×5、`fusion.68`、`gather_page_ids`、`fusion.75`、`fusion.74`、select 等 | 时间线 0–138.2 µs |
| 结尾 glue | +55.25 | `slice.1109` 输出 640→512 切片 44.4 + 零散 glue | 时间线 2397.9–2452.8 |
| while 之外 | +10.03 | q_pe copy、index 首轮（每个可执行体约 131 µs ÷ 16） | M=2 / M=16 profile |
| t0 分摊 | +25.84 | median（M=16）减去斜率 t1 | 冻结 bench 斜率 |
| 不可解释 | +60.74 | 墙钟斜率比设备模块时间多约 2.4%（2523.7 vs 2462.8）；diag 同进程内也有相同偏差（2534.8 vs 2464.9） | 计时与 trace 对比 |
| **合计** | **1284.37** | | |

潜在差距（目前被 gather 遮蔽，不计入合计）：MLA 1303.3 vs 422.6，多出 880.7 µs，每 chunk 81.4 vs 26.4，是 roofline 的 3.08×。gather 一旦降到 MLA 之下，这部分就会成为关键路径。

### 4.10 预测核对

首轮基线没有候选设计，预注册预测不适用。下表核对 parent 提出的假设：

| 假设 | 预计 | 实测 | 判定 |
|---|---|---|---|
| gather 和 MLA 串行 | 2205 ≈ 1350 + 855 + 气泡 | MLA 与下一个 gather 重叠 94–96% | 推翻 |
| chunk 之间有气泡 | 16 段之间 TC 有空闲 | TC 空闲 1.75 µs/调用；SC 间隔 75 µs | 推翻（TC），SC 有小间隔 |
| −1 槽也被 gather | kvlen1 不变快 | +0.17% | 成立 |
| gather 成本 ∝ T×topk | topk 减半耗时约减半 | −43.5% | 成立 |
| MLA 有 17 个 op | 17 | 16 个 custom-call，第 17 个是 slice.1109 | 推翻 |

### 4.11 修改建议（成本阶梯）

1. **flag**：没有可用项。本轮只开了观测 flag，没有发现影响调度的 XLA flag 候选。
2. **环境变量 / 开关**
   - `TPU_MLA_SPARSE_SPLIT_Q=1`：实测 −84.8 µs（−3.31%，单 job）。去掉 `fusion.71` 的 q 拼接和 640→512 输出切片，glue 从 290 降到 181。Cost Class：融合/边界。需要两个干净 job（≤4 臂）复现后才能接受。
   - `TPU_SPARSE_MLA_CHUNK_TOKENS=128/256`：+0.64% / +3.65%，已耗尽。
3. **调参**（gather 的 ring 和 atoms 宽度不经 env 暴露，需要传 kwargs）
   - `sparsecore_gather_ring_slots` 4→8/16、`sparsecore_atoms_per_batch`：目标是把每个 gather 的 130 µs 压向 52.7 µs，并消除 SC 上约 5 µs 的间隔。Cost Class：流水/驻留。可能收益上限是 gather 链的 1260 + 75 µs，未验证。
   - 跳过 −1：`topk_cap` 或按槽计数的 live window 已有机制，但只走 DCP 路径。在目标 shape 下收益为 0（没有 −1）；在短上下文的 prefill（fresh_chunk 75% 为 −1）下，gather 可以按 live 比例缩减。Cost Class：结构/算法。
4. **框架代码**
   - 开头 138 µs 的 index-prep（`prepare_gather_indices` 只依赖 indexer 输出和页表）：把 chunk 0 的索引先单独算，让 gather 0 尽早发出，或者把这段移到 SC 上、和上一层重叠。预计节省 ≤138 µs。Cost Class：流水/驻留。
   - 让 −1 槽在 live gather 中按槽计数（改 `num_valid_indices`），在 prefill 路径接入 `topk_cap`。Cost Class：结构/算法。
5. **改写 / 融合**
   - 重写 SC gather 的数据通路：rope 输出从 128 B 填充改为 64 B，加宽 DMA 行，增加在途请求数。这是最大的杠杆，差距 1260 µs。Cost Class：布局/寻址。
   - MLA kernel（81.4 vs 26.4 µs/chunk；MXU 活跃 40%，34066 spill，SERIAL_DMA_WAIT）：减少 spill，把 DMA wait 改成双缓冲异步。Cost Class：工作分块 / 流水/驻留。当前收益为 0，因为 MLA 被 gather 遮蔽；gather 提速后就会变成关键路径。
   - 估算：即使 gather 到达 roofline，关键路径也会变成 MLA 1303 + index-prep 138 + 结尾 55 + while 外 10 ≈ 1506，再加上墙钟偏差约 60，约 1566 µs，仍高于 target 1518.24。**达标需要 gather 和 MLA 两个 kernel 都改进。**

### 4.12 结论

meets_target = false：2549.57 > 1518.24（roofline 1265.2，1.2×）。不设 proceed_to_integration。

未验证项：
1. 墙钟和设备时间之间约 60 µs/调用的差，原因不明。
2. MLA 的 sync-wait 占比没有采到，需要 24 计数器窗口或 L2 BundleHop。
3. split_q 只跑了 1 个 job。
4. gather ring/atoms 调参没有实测。
5. roofline 的 coverage 字段取自 README，没有重新下载 JSON 核对。
6. 下载用的 helper `exp-aqfkurgk9y` 和 `exp-4i6k095f3y` 在数据库里已是 aborted，但脚本报告它们的 pod/lease 仍然存在，未删除，交给 Falcon 管理员处理。

## 6. 实验台账

| 轮次 | 设计版本 | 杠杆 | 改动 | 耗时 µs | 相对 Arm 0 | 有效 job | 结论 | 证据 |
|---|---|---|---|---:|---:|---:|---|---|
| 0 | 无（incumbent） | baseline | 无 | 2549.57（median，M=16） | 0 | 1 | void（基线，不参与接受判定） | `exp-ulsej6otkv` / `art-ur8pyam41d` |

台账原件：[ledger.jsonl](ledger.jsonl)。
