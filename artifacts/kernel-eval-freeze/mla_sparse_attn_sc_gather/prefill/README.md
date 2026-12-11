# kernel-eval-freeze：mla_sparse_attn_sc_gather / prefill

子图 `sub-654d994a-e9b`，评测版本 v1。冻结 Arm 0（框架现有实现）的性能仪器、输入和设备基线。数值正确性不在本节点范围，由 `kernel-numeric-compare` 等节点负责。

## 工作点

| 项 | 值 |
|---|---|
| 场景 | `prefill`（来源 `prefill-49k-ext12k-c16`），PP4×DP4+EP4，瓶颈在 PP4 stage 2（pp_rank=2，第 39–58 层），每步 20 次调用 |
| 形状 | T=1024，H=64，lkv=512，rope=64，topk=2048，page 1024，max_num_seqs=16 |
| 请求 | 49152 cached + 12288 new 的最后一个 1024 token chunk（位置 60416–61439），每 DP rank 4 条常驻请求，cache 240 页，物理页随机置换 |
| topk | 每行 2048 个有效项（位置 ≥ 60416，无 -1 补齐），含自身位置 |
| cache 布局 | 框架真实 SparseCore uint32 word 布局，`get_sparse_kv_cache_specs(240, 1024, 576, "fp8")`：nope `u32[240,1024,128]`，rope `u32[240,64,128]`（每 token 16 word，8 token 一行） |
| 目标 | target_us=1518.24，roofline 1265.2（单次调用） |

输入由 [inputs.py](inputs.py) 确定性生成，逻辑值与任务包 `artifacts/target-breakdown/kernels/mla_sparse_attn_sc_gather/prefill/spec.py` 的 `make_case(target_case())` 逐字节相同（同 seed、同抽样顺序），再在设备上用框架的 `kv_cache_utils.pack_tokens` 打包成 word 布局。未采集真实输入快照。

## Arm 0 与计时范围

[arm0.py](arm0.py) 经公共入口 `vllm_torchtpu.layers.core.attention_interface.sparse_mla_attention`（5d6a8c6e:`attention_interface.py:1023`）调用，参数取生产调用点 `layers/adapter/attention.py:2389 _build_sparse_mla_op`：`allow_masked_dense=False`、`sparsecore_gather_ring=True`、cache spec 由生产分配器同一工厂函数构造。

计时范围是一次完整入口调用：KV 写入（`scatter_nope/rope_sparsecore_cache`）+ gather + MLA。入口内部 `sparse_ragged_paged_attention` 用 Python `for` 按 `gather_and_attention_chunk_size=64` 静态展开 `cdiv(1024,64)=16` 个 chunk（`kernels/mla/sparse/kernel.py:1302,1368`），每个 chunk 是一次 `sc_native_sc_gather_*` + 一次 `MLA-sparsecore-*`。所以一次入口调用就对应生产 XPlane 每层的 16×(gather+MLA)，可直接与 2580 µs/层对比。

## 测量方法（M1–M9）

见 [bench.py](bench.py) 文件头。要点：

- M1：所有 (arm, M) 循环先 AOT 编译，编译时间单列；每个 (arm, M, rep) 先 3 次 warmup 不计入，再取 30 个样本。
- M2：`lax.fori_loop` 执行 M 次入口调用。carry 为 (nope cache, rope cache, ql_nope)，下一次的 ql_nope 是上一次的输出，cache 是上一次写后的 cache，形成真实依赖；不用 `.at[].set`，不做标量规约，单设备。M ∈ {2,4,8,16}，拟合 T(M)=t0+t1·M。空循环自检（body 只有 `optimization_barrier`）斜率须 < 1 µs。HLO 里检查 while body 内 16 个 gather、16 个 MLA、2 个 scatter。
- M3：每次执行循环后对真实输出 `block_until_ready`，wall clock。
- A/A：同一 Arm 0 独立编译两份（A、B），每个 repeat 内交替执行，共 3 次完整 sweep。
- 噪声：max(|med_A−med_B| / mean(med_A, med_B)，每 repeat 斜率 t1 的 (max−min)/median)。稳定阈值 0.03。只排除 warmup，不剔除离群值。
- Estimator：M=16 时 样本/16 = 单次入口调用耗时，跨 repeat 合并取中位数和 p90。
- M4：Arm 0 唯一一臂，范围即整个入口。M5/M8/M9：基线阶段不适用。M7：数值验收交给独立节点，本节点 `numerics: not_checked`。
- M6：两个探针（新请求第一个 chunk，kv_len 从 1 到 1024；只有 512 个真实 token），同一仪器，M=8。
- 设备时间：M=16 循环执行 3 次，xprof trace 按 kernel 名汇总每次入口调用的 gather / MLA / scatter 设备时间。

## 复现

```bash
cd artifacts/kernel-eval-freeze/mla_sparse_attn_sc_gather/prefill
python3 render_manifest.py --run-id v1 > /tmp/kef_mla_prefill_v1.json   # 先按 FREEZE.md 校验文件哈希
falcon workflow exp submit -f /tmp/kef_mla_prefill_v1.json --output json
falcon workflow exp wait <exp_id> --timeout 120m --output json
```

job 内：下载 5d6a8c6e tarball 替换镜像里的 `vllm_torchtpu`，`sha256sum -c` 校验 bench 文件，跑 `bench.py --out $ARTIFACT_LOCAL_DIR`，最后写 `SHA256SUMS.artifact`。

## Falcon 实验与 artifact

| 用途 | exp | artifact | 状态 |
|---|---|---|---|
| Arm 0 基线 + A/A + M6（v1，cluster-2） | `exp-kwhb1inifw` | `art-fi2mtxykaq` | SUCCEEDED，本 README 结果来源 |
| 同上（v1，cluster-1，已作废） | `exp-i5wpj7k762` | `art-ivt96a5vgr` | cluster-1 排队 4 小时未调度，改投 cluster-2 后 aborted，无数据 |

artifact 内容（相对路径）：`result.json`（汇总）、`raw_samples_target.json`（全部原始样本）、`runtime.json`（包版本、实际加载的 Arm 0 源码哈希）、`target_M16_compiled_hlo.txt`（HLO/op 清单）、`xprof/`（trace）、`job.log`、`pip-freeze.txt`、`bench_SHA256SUMS`、`SHA256SUMS.artifact`。这些文件不进 git。

## 结果

exp-kwhb1inifw / art-fi2mtxykaq（cluster-2，v7x 2x2x1，TPU7x，单 TC），2026-12-10 21:18–21:21 运行，SUCCEEDED。

| 指标 | 值 |
|---|---|
| Arm 0 中位数（M=16，样本/16，3 repeat × 30 样本，n=90） | **2541.09 µs** |
| Arm 0 p10 / p90 | 2526.9 / 2557.88 µs |
| A/A：B 臂中位数 / p90 | 2539.8 / 2553.4 µs |
| A/A 相对中位数差 | 0.050% |
| 6 条 sweep 斜率 t1（A/B × 3 repeat） | 2512.6, 2508.9, 2518.1, 2518.4, 2518.6, 2512.2 µs，中位数 2515.3 µs，相对离散范围 0.38% |
| 噪声底 noise_floor_relative | **0.00385**（取斜率离散项；低于阈值 0.03，stable=true） |
| 空循环自检 | 斜率 0.078 µs/迭代，通过；每次执行固定开销约 184 µs |
| 输出有限性 | 通过（只查 finite，不是数值验收） |
| 编译 | 8 个循环可执行文件 AOT 编译，各 5.5–6.7 s；rolled `fori_loop` 包住 SparseCore 入口能正常编译，没有触发 RET_CHECK |
| 设备时间（xprof，M=16 执行 3 次 = 48 次调用） | TC 上 while 循环每次调用 2453.1 µs；其中 TC `XLA Ops` 线上 `MLA-sparsecore-*` 每次调用 1350.0 µs，`sc_native_sc_gather_*` 相关 op（等待/收尾）855.3 µs，scatter 0.9 µs |
| HLO | 编译后 while body 内 `MLA-sparsecore-*` 定义 16 个，`sc_native_sc_gather_a16_rw16_ring4_live` call-done 32 个（每个 chunk 一对 nope/rope 输出的异步完成），`scatter_{nope,rope}_sparsecore_cache` 都存在；gather 实际走 DMA ring（`ring4_live`） |

M6 探针（同一仪器，M=8，20 样本，A 臂）：

| 探针 | 有效 topk 项 | 中位数 | p90 |
|---|---|---|---|
| 目标（对照，M=8 时） | 2,097,152 | 约 2585 µs | — |
| 新请求第一个 chunk（kv_len 1–1024） | 524,800（目标的 25%） | 2644.7 µs | 2688.8 µs |
| 只有 512 个真实 token | 1,048,576（50%） | 1571.8 µs | 1601.0 µs |

有效项减到 25% 时耗时反而略高于目标。原因是 `prepare_gather_indices` 把 -1 补齐项打散到整个 cache 再照常 gather（源码注释 `TODO: skip gather for padding tokens`），所以 gather 量只取决于 T×topk，不取决于有效项数。半批 token 时耗时按比例下降，因为补齐 token 的 chunk 被跳过。

### 与生产 2580 µs/层对比

生产值是 exp-0ej3rdt64w XPlane 中 pp_rank=2 每层 16×(gather+MLA) 的设备时间（51.59 ms ÷ 20 层）。本基线：

- wall-clock 中位数 2541.09 µs，比生产低 1.5%；
- M-sweep 斜率 2515.3 µs，低 2.5%；
- xprof 设备时间 2453.1 µs，低 4.9%。

三个口径都和生产相差 5% 以内，说明这个独立 bench 复现了生产里该算子的代价，形状和布局都对上了。剩下的差距来自以下几处：

- 生产里同一层还有 indexer、MoE 等算子并发，会争 HBM 带宽和 SparseCore；
- 生产 topk 由 Indexer 选出，本 bench 是均匀随机；
- 生产 cache 页数更多；
- 生产 job 用 max-num-seqs=8，spec 是 16，这只改变 query_start_loc 的长度，不改变 gather 量。

wall-clock 比设备时间多约 88 µs/调用，是每次执行的 host 同步开销（空循环约 184 µs）摊到 16 次调用上，再加上首个迭代的启动差异。

离 target_us=1518.24 还差 1.67 倍，离 roofline 1265.2 差 2.0 倍。

## 未核实项

- 未采集真实输入快照，使用合成输入；合成 topk 在 [0,pos] 内均匀随机，生产 Indexer 选出的位置分布可能更集中，gather 的 HBM 局部性会不同。
- M-sweep 不完全线性：每次调用耗时 M=2/4 约 2655–2700 µs，M=16 约 2540 µs；拟合 t0≈420–550 µs，大于空循环的 184 µs，最大残差约 280 µs（rel_rmse ≤1%）。推测是循环首个迭代的启动差异，未单独核实；中位数取 M=16，受影响最小。
- xprof 汇总只保留了前 60 行 op；TC 上 MLA 每次调用 1350 µs、gather 相关 855 µs 是按 op 名子串在 `XLA Ops` 线上汇总的结果，MLA 计数为每次调用 17 个（预期 16），多出的那 1 个没逐个核对。完整 xplane 在 artifact 的 xprof/ 下，没有下载到本地。
- bench.py 里 `hlo_ops` 的 kernel_name_hits 是对 HLO 文本做子串计数（256/64/62），不是 op 个数；op 个数是本地按定义行另算的（MLA 16、gather call-done 32）。
- CPU AOT 画像未做：SparseCore gather 需要 TPU 编译器，CPU 侧无法 lower。
- cache 用 240 页（4 条常驻请求 × 60 页），生产按显存分配的页数更多；读取的字节数不变，地址分布不同。
- sm_scale=1/sqrt(256)、k_scale=1.0 未按 checkpoint 核实，不影响耗时。
- artifact 的 SHA256SUMS.artifact 生成时 job.log 还没写入最后一行 FREEZE_BENCH_COMPLETE，所以 job.log 的哈希对不上；去掉最后一行后一致。其余文件哈希全部一致。
- 数值正确性（M7）不在本节点范围，只检查了输出是 finite。
