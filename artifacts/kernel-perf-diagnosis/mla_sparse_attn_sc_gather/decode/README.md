# mla_sparse_attn_sc_gather / decode 性能诊断（round 0 基线）

节点 `kernel-perf-diagnosis`，子图 `sub-35020351-f27`。首轮没有 pipeline 设计，被测对象是 incumbent `vllm-torchtpu@5d6a8c6e` 的 `sparse_mla_attention_dcp`（Arm 0）和 kernel-initial 候选 `d03b4c9` 的 `solution.py`（生产调用形态，AOT gate 已在 `b13c070` 放行）。目的是把冻结 bench v4 的 174.8 µs 拆成 pipeline-design 能直接动手的瓶颈，对照 roofline 32.95 µs / 目标 39.54 µs。

- Falcon：`exp-bc0asxz2pp` / `art-evas9f85ma` / `job-k0k20yx9t5`（cluster `gke-tpu-train-us-central1-2-prod`，v7x 2x2x1，DCP2 网格用同一芯片的 2 个 TC，22 个步骤全部 rc=0，`KPD_JOB_COMPLETE`）。导出用只读 analysis `an-236pqcv0ww`、`an-ufxu5n9a8q`。
- 作业脚本：[diag.py](diag.py)（SHA-256 `243491f5…0626`），manifest 渲染器 [render_manifest.py](render_manifest.py)（`db52562d…c8c9`），提交件 [manifest_v1.json](manifest_v1.json)（`247ef04b…bfe5`），导出脚本 [export_analysis.py](export_analysis.py)（`d0496528…1311`）+ [analysis.yaml](analysis.yaml)。
- 仓库只放 `*.md`、SHA256 清单和小结果文件：[results/summary_compact.json](results/summary_compact.json)（各臂统计 + 每次调用的 TC/SC 拆分 + 一次调用的时间线片段）、[results/report.md](results/report.md)、[results/steps.tsv](results/steps.tsv)、L1 报告 [l1_MLA-sparsecore.md](results/l1_MLA-sparsecore.md) / [l1_sc_native_sc_gather.md](results/l1_sc_native_sc_gather.md)、artifact 清单 [SHA256SUMS.artifact.txt](results/SHA256SUMS.artifact.txt)（134 个文件）。
- **原始样本 JSON（`arms/*_raw.json`、`arms/*_result.json`、`freeze_bench/result.json`、`deep/deep_result.json`）、`job.log`、HLO dump、perfetto trace 和 XPlane 均不入库，原件在 Falcon artifact `art-evas9f85ma`**，可按 `results/SHA256SUMS.artifact.txt` 核对。导出 analysis 复核了 134 个文件的哈希：只有 `job.log` 不一致，原因是清单写完后 `tee` 又追加了最后两行。

## 4. 流水分析与差距

### 4.1 测量身份

| 项 | 值 |
|---|---|
| 冻结评测 | bench v4：`bench.py 7a91cb40…c5f3`、`inputs.py 3779b3c0…e542`、`arm0.py fff7ebb8…a5`，作业内 `sha256sum -c` 通过，未改动；评测清单哈希 `f9fcace8…38cd` |
| 框架 | GitHub tarball `5d6a8c6e`，FREEZE.md 所列 11 个文件在作业内 `sha256sum -c` 通过（清单 `bdf5a177…e14e`） |
| 候选 | `solution.py 5fadb67d…90b1`（= d03b4c9）；kernel 清单哈希（solution + 11 个框架文件）`8646a56c…7f4b` |
| 镜像 / 运行时 | `vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`，jax 0.12.0，libtpu 0.0.50 |
| 工作点 | `decode_mla_sc_gather_t48_k2048`：T=48，H=64，top-k 宽 2048（每 rank 有效 1022/1026，min 949），page 1024，DCP2 / interleave 4，seed 7 |
| 计时域 | 一次完整入口调用：KV 写入（2 个 scatter）+ gather_page_ids + 2 个 SC gather start（每 TC 一个 SC 各一）+ 1 个 TC MLA + lse merge 小 op |
| estimator | M=16 静态展开、每次调用前过 `optimization_barrier`，`(sample − t0)/16`，t0 取该 rep 的 T(M) 截距；3 rep × 30 样本 = 90 |
| 剖析 | L1：perfetto trace（XLA Ops / Sparse Core Ops 行）、机制 A（`--xla_xprof_register_llo_debug_info=true`）、机制 C（1 µs TC 计数器 1/10/11/56/57/58）。未用机制 B |
| 数值 | `not_checked`（本节点不验收数值） |

### 4.2 同 job 对照

冻结 bench v4 是 scenario 计时源。diag 各臂单独起进程，用与 bench v4 相同的静态展开仪器（代码照抄 `build_loop`），按顺序执行，arm0 在首尾各跑一次，不做 A/B 交错。所有臂都在同一 (1,2) DCP 网格上。

| arm / 角色 | 源码 / 干预 | median µs | p90 µs | 斜率 t1 µs | 相对 Arm 0 | 有效 job |
|---|---|---:|---:|---:|---:|---:|
| 冻结 bench Arm 0（A） | `arm0.py fff7ebb8` | **174.02** | 176.48 | 173.67 | — | 1 |
| 冻结 bench Arm 0（B，A/A） | 同上 | 173.11 | 174.52 | — | −0.52% | 1 |
| diag arm0（开头） | `arm0.make_arm0` | 173.55 | 175.65 | 173.50 | 基准 | 1 |
| diag arm0_end（结尾） | 同上 | 174.82 | 177.03 | 175.31 | +0.73% | 1 |
| **cand（生产形态）** | `solution.py 5fadb67d` 套 shard_map，dcp_rank 用 P("dcp") iota 常量，无 all-to-all | **173.76** | 175.26 | 174.19 | +0.12% | 1 |
| cand_a2a | 同上，dcp_rank 用 `cp_rank_as_data`（Arm 0 的 all-to-all） | 174.45 | 176.18 | 174.41 | +0.52% | 1 |

上一轮 freeze 作业 `exp-o5x7nm9laz` 测得 174.80 µs，本作业冻结 bench 测得 174.02 µs，跨 job 漂移 −0.45%。噪声底取冻结 bench 的斜率极差 4.24%（`stable=false`，原因是 rep0 的 t0 偏高：470 µs 对 425–446 µs）。A/A 差 0.52%，diag 首尾 arm0 差 0.73%。

### 4.3 op 拆分（每次调用，Arm 0，TPU:0；TPU:1 差 <1 µs）

数据来自 deep 窗口（机制 A，3 次执行 × 16 次调用）和 arm0 轻量 profile，两者一致。

| op | TC 上耗时 µs/调用 | 次数/调用 | 说明 |
|---|---:|---:|---|
| `sc_native_sc_gather_a16_rw16_ring4_live` SC 侧 | SC0 89.6 / SC1 88.8（union 90.35） | 2 start（每 SC 一个） | TC 侧对应 `call-done` 等待 88.86 µs |
| `MLA-sparsecore-p_512-bz_16-gcz_48` | **63.59** | 1 | p50 63.45 / p90 63.73（16 窗口） |
| `gather_page_ids` | 1.49 | 1 | |
| scatter nope + rope（SC 侧各 ~2.7–3.1 µs） | TC 0.60 | 6 个 TC op | SC 上 scatter 合计 11.25 µs（2 SC 求和） |
| all-to-all（`cp_rank_as_data`） | 0.26 | 1/16（整个 M=16 循环只 1 个，被 CSE） | |
| 其它小 op（copy-done、fusion、slice_add、reduce、while、pad、lse merge 等） | 23.5 | ~54 | 最大的单项 copy-done 4.1、fusion 3.1、slice_add 2.4、reduce 1.9 |
| **TC 实际工作（不含 gather 等待）** | **88.09** | | |
| TC 忙（含 gather 等待） | 176.95 | | 模块 183.8 µs/调用（含 trace 开销） |
| TC/SC 都空闲 | 6.8 | | |

### 4.4 TC/SC 时间线结论

一次调用的 TC0 时间线（deep 窗口第 2 次调用，相对模块起点，µs）：

```
513.4  reduce / slice_add / select_max / pad          (上一层 lse merge 与本层准备, TC)
519.5  SC0/SC1 scatter_nope  2.8–3.1                   (KV 写入, SC)
524.4  gather_page_ids 1.49                            (TC)
525.8  SC0/SC1 scatter_rope  2.7                       (SC)
530.9  fusion.q_hbm_ref 2.23 (q concat)                (TC)
531.6  SC1 / 531.95 SC0  sc_native_sc_gather call-done 88.8 / 89.6   (SC)
533.1  TC  sc_native_sc_gather call-done 88.58         (TC 空等)
621.7  broadcast 1.35
623.0  MLA-sparsecore 63.54                            (TC, SC 空闲)
```

- 关键路径完全串行：scatter → gather（SC，~90 µs）→ MLA（TC，~64 µs）→ merge。`mla_sc_overlap_us = 0.0`：MLA 跑的时候两个 SC 都空闲；gather 跑的时候 TC 只在等 `call-done`。TC 实际工作和 SC 的重叠只有 7.3 µs（小 op 与 scatter）。
- SC 忙（任一 SC）96.2 µs/调用，TC 实际工作 88.1 µs/调用，两者相加 184 µs，超过 174 µs 的部分正好是那 7 µs 重叠。所以 decode 的 174 µs ≈ SC 时间 + TC 时间，两边谁也没藏住谁。
- 原因在结构：decode 一次调用只有一个 gather 和一个 MLA（T=48 一个 chunk，gcz_48），MLA 依赖本层 gather 的全部输出。prefill 每层有 16 个 chunk，可以 gather(i+1) ‖ MLA(i)；decode 没有这条流水。

### 4.5 两个关键问题

**问题 1：gather 的 89 µs 由 2048 容量决定，还是由有效条数决定？** 答：由容量（top-k 宽度）决定，与有效条数无关（confirmed）。

| 臂 | top-k 宽 | 每 rank 有效 | median µs | SC gather busy µs | MLA µs |
|---|---:|---:|---:|---:|---:|
| live512 | 2048 | 512 | 172.43 | 90.42 | 62.51 |
| live1024 | 2048 | 1024 | 175.22 | 90.23 | 63.55 |
| arm0（target） | 2048 | ~1024 | 173.55 | 90.35 | 63.59 |
| live2048 | 2048 | 2048 | 174.09 | 90.29 | 64.15 |
| k1024_a8 | **1024**（前 1024 列，atoms 8） | ≤1024（截断后） | **101.61** | **46.34** | **35.16** |
| arm0_a8 对照 = atoms8 | 2048，atoms 8 | ~1024 | 174.30 | 90.41 | 63.57 |

- 有效条数从 512 变到 2048（4×），gather 时间不变（90.2–90.4 µs），MLA 只变 1.6 µs。冻结 bench 的 probe 也一致：live512×512 201.56 / live1536×512 204.05 / live2048×2048 203.26（sample/M 口径）。
- 宽度减半时 gather 时间减半（90.35 → 46.34，×0.513），MLA 也几乎减半（63.59 → 35.16，×0.553），整次调用 −72 µs（−41.5%）。atoms 8 本身不改变时间（atoms8 174.30），所以这 −72 µs 全部来自宽度。
- 机制（代码）：`prepare_gather_indices` 把 −1 槽位映射到伪随机页（`*104729 % total_num_pages`）后照样 gather；gather 的 `num_live_indices = (batch_end−start)·topk` 只按 token 行数截断，不看行内有效数。所以 gather 实际搬 48 × 2048 行 × 576 B = 56.6 MB（每 rank），90.35 µs 对应 **627 GB/s**；宽度 1024 时 611 GB/s。这就是该 SC 随机行读的稳态带宽，搬多少字节决定耗时。
- roofline 的 gather 段 19.88 µs 按每 rank ~1024 条有效计；按 2048 槽计、627 GB/s 计应为 90 µs。差距的主体是 2× 的死槽（−1 填充）和随机行读带宽，与流水调度无关。

**问题 2：MLA 的 64 µs 为什么是 roofline 的 ~2×（实际 4.9×）？** 答：主要是两个原因，各自有证据。

1. **MLA 也按 2048 槽计算**（confirmed）。`_attention_kernel` 的 `bkv_sz` 取 cache 第 1 维（2048），尾部用 `kv_span < kv_len` 掩掉，不跳过。有效条数 512 → 2048，MLA 只变 62.5 → 64.2 µs；宽度 2048 → 1024，MLA 63.6 → 35.2 µs。按 2048 槽算，FLOPs = 48×64×2048×(576+512)×2 = 13.7 GFLOP，63.6 µs 对应 215 TFLOP/s。
2. **MXU 利用率低**（L1 计数器，inferred）。16 个窗口 MXU_BUSY_0（双 MXU 都空闲）60.1%，BUSY_2（两个都忙）26.4%，`mxu_active` 39.9%；SCALAR_ISSUE 67.5%。xprof 报告的象限是 `non_mxu_bottleneck`（low confidence，没采 SYNC_WAIT/VALU/VLD）。T=48 加 bz_16 意味着每批只有 16 token × 64 head = 1024 行 q，K 方向 2048 槽一次走完，softmax / 掩码 / scalar 地址计算占大头。
3. **MLA 的 roofline 13.07 µs 是 network-bound 口径**（来源 target-breakdown README）：它包含 DCP2 的 q all_gather 和 lse a2a，这两个 collective 不在本 kernel 内。把它当单核 MLA 下界偏松，实际单核计算下界要另算。这一点不改变"2048 槽 → 1024 槽"能拿到的 ~28 µs。

### 4.6 删除臂与调参臂

| 臂 | 干预 | median µs | 相对 arm0 | 关键 profile 变化 | 结论 |
|---|---|---:|---:|---|---|
| (b) mla_only | `dsa_gather_native_sc(num_live_indices=0)`：gather 照常启动但不搬行，MLA 用真实 kv_lens 读未写的 buffer | 83.17 | −52.1% | SC gather 90.35 → 2.74；MLA 63.59 → 60.45 | 删掉 gather 搬运省 90.4 µs，等于 SC gather busy，说明 gather 全在关键路径上。`output_finite=False`（读到未初始化数据），只能作删除臂，不可交付 |
| (c) gather_only | MLA pallas_call 换成 `optimization_barrier(q,nope,rope,lse)`，并取 gathered nope/rope 最后一个 word ×0 加到 q[0,0,0] 防 DCE | 112.53 | −35.2% | HLO 仍有 32 个 gather start，SC gather 90.22；TC 实际工作 21.4 | 防 DCE 有效（gather 未被删，与 prefill 的 void 臂不同）。删掉 MLA 省 61.0 µs ≈ MLA 63.6 µs |
| (d) split_q | `TPU_MLA_SPARSE_SPLIT_Q=1`（H=64） | 172.42 | −0.65% | MLA 63.47（不变），小 op −1.7 µs（不再 concat q） | 在噪声底以内，不值 |
| (e1) ring2 | `sparsecore_gather_ring_slots=2` | 201.05 | **+15.8%** | SC gather 117.2 | 更差 |
| (e2) ring8 | ring_slots=8 | 173.04 | −0.29% | SC gather 90.05 | 无收益，ring 4 已饱和 |
| (e3) ring0 | ring_slots=0（`emit_pipeline` 路径，`tpu_sparse_mla_sc_gather_ring=False`） | 166.42 | −4.1% | TPU:0 的 trace 只抓到 0.41 个 gather done/调用，TPU:1 SC gather 58.1 µs、TC 空闲 40 µs | trace 不完整（每调用 MLA 只 0.44 个），profile 结论不可信；时间 −7 µs 在噪声底 4.24% 附近，**未确认**，需单独复测 |
| (e4) atoms8 | `sparsecore_atoms_per_batch=8` | 174.30 | +0.43% | 无 | 无收益 |
| (e5) bz8 | `attention_kernel_batch_size=8` | 170.67 | −1.66% | MLA 63.59 → 60.24（−3.35 µs） | 在噪声底以内；MLA 自身 −5% 方向成立，是小调参候选 |
| (f1) topkcap1024 | `TPU_DCP_MLA_TOPK_CAP=1024`（chunk 256） | 209.49 | **+20.7%** | gather 不变（90.6），MLA 97.6（p_256-gcz_96-capw_2） | 更差：gather 仍按 2048 搬，MLA 拆成 2 个窗口还多了开销 |
| (f2) topkcap512 | `TPU_DCP_MLA_TOPK_CAP=512` | 249.32 | **+43.7%** | MLA 142.2（capw_4） | 更差 |

TOPK_CAP 的注释写的是"rows hold far fewer than topk live entries 时有利"。这里每 rank 有效 ~1024 > cap 1024 的 rows 有一半走溢出窗口，gather 也没缩短，所以变慢。

### 4.7 all-to-all 删除 delta（不计作 kernel 收益）

| 臂 | dcp_rank 来源 | HLO all-to-all（M=16） | median µs | p90 µs |
|---|---|---:|---:|---:|
| cand_a2a | `cp_rank_as_data`（与 Arm 0 同） | 1 | 174.45 | 176.18 |
| cand | P("dcp") iota 常量 | 0 | 173.76 | 175.26 |
| **delta** | | | **−0.69 µs（−0.39%）** | |

trace 里 all-to-all 本身只有 0.26 µs/调用：整个 16 次展开循环只有 1 个 all-to-all，被 XLA CSE 合并了。−0.69 µs 在噪声底（4.24% ≈ 7.4 µs）以内，判为无法区分。这一行单独列出，不计入 kernel 收益。

另外，cand 和 Arm 0 的总时间相同（173.76 / 173.55），但 TC 的拆分不同：cand 的小 op 是 77.1 µs，arm0 是 23.5 µs；cand 的 gather done 等待是 60.2 µs，arm0 是 88.9 µs。cand 的 `fusion` 26.4 µs 和 `while` 24.8 µs 在 gather 期间与 SC 重叠（重叠 36.3 µs），所以总时间没有变。来源推测是 `update_sparse_mla_kv_cache_dcp` 直接调用路径展开的写入准备（inferred，未逐 op 定位）。这部分在关键路径之外，但如果 gather 缩短，它会暴露出来。

### 4.8 L1 计数器 / LLO

- MLA（16 窗口，`matched_windows=16`，窗口有效）：MXU_BUSY_0 60.13%、BUSY_1 7.52%、BUSY_2 26.35%，SCALAR_ISSUE 67.47%。象限 `non_mxu_bottleneck`，置信度 low，因为 SYNC_WAIT/VALU/VLD/XLU 不在采样的 6 个索引里。
- gather pattern 匹配到 48 个 TC 侧窗口，其中 start op 0.08 µs、done 89.7 µs，TC 计数器全空闲（MXU_BUSY_0 100%），符合"TC 在等 SC"。SC 自身没有硬件计数器通道。
- 未做 LLO 静态审计和 L2 BundleHop：首轮，而且 L1 加删除臂已经解释了主要瓶颈（死槽 2× 加串行），按节点规则跳过。

### 4.9 差距分解（对 roofline 32.95 µs，measured 174.02 µs，delta 141.07 µs）

| 资源 | 差距 µs | 原因 | 证据 |
|---|---:|---|---|
| SC gather 超出 roofline 段（90.35 − 19.88） | **70.47** | ① 按 2048 槽搬而不是 ~1024 有效（−1 槽映射到伪随机页照样搬），约 45 µs；② 627 GB/s 随机行读，对比 roofline 假设的带宽还差约 25 µs | confirmed：live sweep 不变、k1024 时间减半、mla_only −90.4 µs |
| TC MLA 超出 roofline 段（63.59 − 13.07） | **50.52** | ① 按 2048 槽计算，约 28 µs；② MXU active 仅 40%、scalar issue 67%，约 22 µs；③ roofline 段为 network-bound 口径，偏松 | confirmed：k1024 MLA 35.2、gather_only −61.0；inferred：L1 计数器 |
| TC 串行 prologue/epilogue（不与 SC 重叠的 TC 小 op：88.09 − 63.59 − 7.30） | **17.21** | gather_page_ids 1.49、q concat 2.23、lse merge / reduce / slice_add / select / pad / copy-done 等 ~54 个小 op 串在 gather 前后 | confirmed：trace 时间线 |
| all-to-all | 0.26 | `cp_rank_as_data`，被 CSE 为每 16 调用 1 个 | confirmed：trace + HLO；删除 delta −0.69 µs 在噪声内 |
| TC/SC 同时空闲 + 未解释 | 2.61 | launch / trace 间隙，残差 | 174.02 − 32.95 − 上述各项 |
| **合计** | **141.07** | | = 174.02 − 32.95 |

- `coverage.complete = false`：roofline 来自 target-breakdown 的 module_budgets（`exp-9rvk8a0cz3`），只有 gather 19.88 + MLA 13.07 两段。`coverage.missing_costs` 是 KV 写入 scatter（cross check 中 0.02 µs/层）、gather_page_ids、lse merge 和 q concat 等 glue，以及 MLA 段里不属于本 kernel 的 q all_gather / lse a2a。所以 32.95 不是本 kernel 的完整下界，不能作停止依据。
- 无法在 roofline 段之下合并：gather（SC）和 MLA（TC）串行，`roofline_serial_us` 就是 32.95（两段相加），目标 39.54 只留 6.6 µs 给 glue，而当前 glue 已经是 17.2 µs。

### 4.10 预测核对

首轮没有设计、没有预注册预测，M5 和 M9 不适用。下表核对的是派单时提出的假设。

| 假设 | 预计 | 实测 | 判定 |
|---|---|---|---|
| gather 由容量决定，与有效条数无关 | live 改变不动 gather | live512/1024/2048：90.42/90.23/90.29 | 成立 |
| MLA 也按 2048 计算 | 宽度减半 MLA 减半 | 63.59 → 35.16 | 成立 |
| SC gather 在关键路径上，与 MLA 串行 | mla_sc_overlap ≈ 0 | 0.0 µs；mla_only −90.4 | 成立 |
| split_q 在 H=64 有收益 | prefill 为 −3.3% | −0.65%，噪声内 | 无法判定（无收益） |
| TOPK_CAP=1024 能去掉死窗口 | 变快 | +20.7%（gather 不缩短） | 推翻 |
| 去掉 all-to-all 有可测收益 | ~0.3 µs | −0.69 µs，噪声内 | 无法判定 |

### 4.11 M1–M9

| 项 | 证据 / 不适用原因 |
|---|---|
| M1 预编译 | 每臂 4 个 M 全部预编译（编译 4.3–8.8 s，单列在 `*_result.json.compile_s`），每 (rep, M) 先 warmup 3 次 |
| M2 防 hoist | 静态展开加 `optimization_barrier(per_layer, caches, acc)`；HLO 计数：每臂 M=16 时 MLA 16、gather start 32、cache copy 0（gather_only 臂 MLA 0 符合干预）。冻结 bench 空循环 t1 = −0.94 µs（PASS） |
| M3 异步边界 | 每次执行后 `block_until_ready(caches, acc)`，计时含一次 host 往返，用 t0 截距扣除 |
| M4 公平范围 | 所有臂在同一 DCP 网格、同一输入和 shardings 上运行。cand 与 Arm 0 都包含 KV 写入、gather、MLA 和 merge，cand 不调用 pack/unpack（native u32 cache） |
| M5 预测先行 | 基线阶段不适用（无设计） |
| M6 工作量校验 | live sweep 512/1024/2048 与 top-k 宽度 2048/1024，结果见 4.5 |
| M7 正确性 | `not_checked`；mla_only 输出非有限值，只作删除臂 |
| M8 删除臂 | 基线阶段没有设计杠杆。诊断用的删除臂 mla_only / gather_only / all-to-all 已做，见 4.6、4.7 |
| M9 组合交互 | 基线阶段不适用 |

### 4.12 修改建议（成本阶梯）

| 级 | 动作 | 预计收益 µs | 证据 | 状态 |
|---|---|---:|---|---|
| 1 flag | 无可用 flag | — | — | — |
| 2 env/开关 | `TPU_MLA_SPARSE_SPLIT_Q`、`TPU_DCP_MLA_TOPK_CAP`（1024/512）：都不采用 | 0 / +36 / +76（变差） | 4.6 | **已耗尽** |
| 2 env/开关 | `tpu_sparse_mla_sc_gather_ring=False`（ring0）：−7 µs，但 trace 不完整 | 0–7（未确认） | 4.6 | 需单独复测（≥2 job） |
| 3 调参 | `attention_kernel_batch_size=8`：MLA −3.35 µs，总时间 −1.7%（噪声内） | ~3 | 4.6 | 小候选，需复测 |
| 3 调参 | ring_slots 2/8、atoms 8：不采用 | 0 / +27 | 4.6 | **已耗尽** |
| 4 框架代码 | **让 gather 和 MLA 按每 rank 有效条数（或 DCP 后的静态宽度 ~topk/dcp + 溢出）工作，而不是按 2048 槽**：gather 跳过 −1 槽（不再映射到伪随机页），MLA 的 KV 维按 kv_len 截断循环 | ~70（按 k1024 实测 −72 µs 上限） | 4.5：k1024_a8 101.6 µs | 最高优先级。要确保 overflow 行正确：每 rank 有效数 min 949、max 1099，略超 1024 |
| 4 框架代码 | 把 T=48 拆成 ≥2 个 chunk，让 gather(i+1) 与 MLA(i) 流水（prefill 已经是这种结构） | ≤ min(gather, MLA) ≈ 35（宽度 1024 后） | 4.4：mla_sc_overlap 0 | 次优先；chunk 变小后 MLA 效率会下降，需实测 |
| 4 框架代码 | 收拢 glue：lse merge / owns mask / q concat 等 ~54 个小 op 共 17.2 µs，融进 MLA epilogue 或与 gather 重叠 | ~10–15 | 4.3 | 要在 39.54 目标内必须做 |
| 5 改写/融合 | MLA kernel 改写提高 MXU 占用（当前 active 40%）；下一层 gather 与本层 MLA 跨层重叠（受层依赖限制，需上游配合） | ~20 | 4.8 | 先采集完整计数器（SYNC_WAIT/VALU）再决定 |

估算（未验证，inferred）：第 4 级的宽度修正可以把调用降到 ~100 µs；加上 chunk 流水和 glue 收拢后约 55–65 µs。要到 39.54 还需要 gather 带宽达到 roofline 假设（~19.9 µs 搬 ~1024 行），并且 MLA 计算降到 ~15 µs。所以 39.54 目标在当前 SC gather 带宽（~620 GB/s）下大概率达不到。建议同时回流 target-breakdown，核对 gather roofline 所用的随机行带宽假设（`upstream_contract_proposal`）。

### 4.13 结论

- `meets_target = false`：174.02 µs ≫ 39.54 µs（4.4×）。不设 `proceed_to_integration`。
- 候选生产形态与 Arm 0 等速（173.76 vs 173.55 µs，噪声内），首轮无 kernel 收益。
- 主瓶颈（confirmed）：gather 和 MLA 都按 2048 槽工作，而有效条数只有 ~1024；SC gather（90 µs）和 TC MLA（64 µs）串行、零重叠。env 开关全部已试，没有可用的；有效杠杆在框架代码层（第 4 级）。

### 4.14 未验证项

- ring0 的 −7 µs：trace 只抓到部分调用，需要单独复测。
- bz8 的 −3.35 µs（MLA）：单 job、在噪声内。
- 候选小 op 增加的 53.6 µs（fusion/while）：来源未逐 op 定位，目前被 gather 遮住。
- MLA 的 non-MXU 象限置信度 low：缺 SYNC_WAIT/VALU/VLD 计数器。
- k1024 截断改变了语义（丢掉每 rank 超过 1024 列的有效条目），只能作工作量臂。宽度修正的真实收益要等框架实现后再测。
- roofline 覆盖不完整（见 4.9），39.54 目标是否可达需要上游核对。

## 6. 实验台账

| 轮次 | 设计版本 | 杠杆 | 改动 | 耗时 µs | 相对 Arm 0 | 有效 job | 结论 | 证据 |
|---|---|---|---|---:|---:|---:|---|---|
| 0 | — | baseline | 无（incumbent / 候选 d03b4c9 生产形态） | 174.02（候选 173.76） | 0.0% / −0.12% | 1 | void（首轮基线，无设计） | `exp-bc0asxz2pp` / `art-evas9f85ma` |
| 0 | — | all-to-all 删除 | dcp_rank 改为 iota 常量 | 173.76 vs 174.45 | −0.39% | 1 | void（噪声内，不计 kernel 收益） | `exp-bc0asxz2pp` / `art-evas9f85ma` |

台账原件：[ledger.jsonl](ledger.jsonl)。
