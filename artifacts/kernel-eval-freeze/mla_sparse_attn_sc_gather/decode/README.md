# kernel-eval-freeze：mla_sparse_attn_sc_gather / decode（子图 sub-35020351-f27）

冻结 Arm 0（框架现有实现）的设备基线、A/A 噪声和计时口径，供后续节点只读使用。逐文件哈希见 [FREEZE.md](FREEZE.md)。

## Arm 0

- 入口：vllm-torchtpu `develop/glm52-serving` @ `5d6a8c6e7ac05334acb87df40d0d639b050dfef5` 的 `vllm_torchtpu.layers.core.attention_interface.sparse_mla_attention_dcp`（`attention_interface.py:1233`）。框架代码不做任何修改。
- 参数与生产调用点 `layers/adapter/attention.py:2498 _build_sparse_mla_dcp_op` 一致：`dcp_size=2`、`interleave_size=4`、`sparsecore_gather_ring=True`、`sm_scale=1/sqrt(256)`、`k_scale=1.0`。nope/rope cache 都用 SparseCore uint32 布局（`SparseMLAKVCacheSpec`，`TPU_SPARSE_MLA_{NOPE,ROPE}_LAYOUT` 取默认值 `sparsecore`）。
- 环境开关：`TPU_MLA_SPARSE_SPLIT_Q=0`、`TPU_DCP_MLA_TOPK_CAP=0`、`TPU_SPARSE_MLA_CHUNK_TOKENS` 未设置，都是框架默认值。生产 decode job exp-baxuyt6ftv 也没有设置这些开关。
- mesh：与 `get_or_create_dcp_mesh` 一样使用 `("dcp_lane","dcp")` 两个轴，shape (1,2)，放在同一颗 v7x chip 的 2 个 TensorCore 上。生产环境的 DCP replica group 是相邻 device {0,1},{2,3},…。

## 工作点（decode-90k-c128-mtp5，TP2×DCP2（interleave 4）×DP16/EP32 + MTP5）

- T=48（8 条请求 × 6 个 token），上下文 89984 cached + 6 new，topk 2048，page 1024。
- 入口收到的 head 数是 64（见下文核对）。`ql_nope [48,64,512]`、`q_pe [48,64,64]` 均为 bf16，`kv_c_normed [48,512]`、`k_pe [48,64]` 均为 fp8。
- 每个 rank 的 cache：nope 为 `u32[1060,1024,128]`，rope 为 `u32[1060,…,128]`（SparseCore 布局）。每个 rank 1060 页、每条请求 512 个页表项，都取自生产 XPlane：nope cache 是 `u32[1085440,128]` = 1060×1024，每个 token 的页行是 `s32[48,512]`。
- `local_topk_indices [96,2048]` 沿 `dcp` 分片，每个 rank 48 行。每行在 `[0,pos]` 内均匀抽 2048 个不同位置，并且一定包含当前位置 `pos`。按 DCP 归属拆分后，每个 rank 平均约 1024 个有效项（实测 rank0 为 1022.0，rank1 为 1026.0，范围 949–1099），行尾用 -1 补齐。
- 物理页随机打乱，虚拟页序号 = 物理页 + 1060×r（r∈{0,1,2}），覆盖框架里 `mod num_pages` 的换算。
- 输入是确定性合成数据，没有采集真实输入快照。

## 计时范围

一次完整的 `sparse_mla_attention_dcp` 调用，两个 rank 并行执行，内容包括：

- DCP KV 写入：nope 和 rope 各一个 SparseCore scatter kernel；
- 入口内部的 `cp_rank_as_data`：在 `dcp` 轴上做一次很小的 all-to-all，**计入计时**；
- `owns` 计算和 dummy key 修正；
- q 拼接 `[48,64,512]+[48,64,64] → [48,64,640]`；
- `gather_page_ids` 和 SparseCore top-k gather；
- `MLA-sparsecore` TensorCore kernel；
- lse mask。

入口前的 q head all-gather 和入口后的 lse 合并（`merge_lse_partials_scatter_heads`）在入口之外，**不计入**计时。

## 测量方法（M1–M9）

- **M1**：所有 (arm, M) 组合都在计时前做 AOT 编译，编译耗时单独记录。每个 (rep, M, arm) 先跑 3 次 warmup 并丢弃，再计时 30 个样本。
- **M2**：用 `fori_loop` 连续执行 M 次入口调用，M∈{4,8,16,32}，拟合 T(M)=t0+t1·M。
  - loop carry 是真实依赖：本次写入的 cache 就是下次读取的 cache；输入每轮经过 `optimization_barrier`，防止被 hoist。
  - 输出在每个分片本地消费：`acc_out += out[...,:128]`，`acc_lse = max(acc_lse, lse)`，结果仍沿 `dcp` 分片。carry 内不使用 `.at[].set`，不做标量规约，也不引入额外 collective。
  - 空核对照：loop body 只有 `optimization_barrier(carry)`，要求斜率低于 1 µs。
  - 检查编译后 HLO 里的 kernel 名称、collective 数量和 q 的 shape。
- **M3**：每个样本（一次执行 M 次调用的循环）只做一次 `block_until_ready`，同步对象是 carry 中的真实输出，用 wall clock 计时。
- **A/A**：A、B 两个 arm 是同一个 Arm 0 分别独立 trace 和编译的两份副本，各自持有 buffer，按 (rep, M) 交替执行，完整 sweep 重复 3 次。
- **Estimator**：取 M=32 时每个样本的 sample/M，汇总所有重复后报告中位数和 p90。
- **噪声**：max(|med_A−med_B|/mean, 各 (rep, arm) 斜率 t1 的 (max−min)/median)。稳定阈值 0.03。只排除 warmup 样本，不剔除离群值。
- **M6**：探针强制指定每个 rank 的有效 top-k 数量，测 (512,512)、(1536,512)、(2048,2048) 三组。
- **设备时间**：对 M=32 的循环抓一次 profiler trace，统计每个 TPU 进程的各个 op 耗时。
- **M5/M8/M9**：本次是纯基线采集，不适用。
- **M7**：交给正确性节点，本节点标为 not_checked。

## 复现

```bash
cd artifacts/kernel-eval-freeze/mla_sparse_attn_sc_gather/decode
python3 render_manifest.py --run-id v4 > mla_decode_freeze.json   # 先核对 FREEZE.md
falcon workflow exp submit -f mla_decode_freeze.json --output json
falcon workflow exp wait <exp_id> --timeout 120m --output json
```

资源：集群 `gke-tpu-train-us-central1-2-prod`（2026-12-10 用户同意从 cluster-1 改投），group `infra/falcon-ai-infra`，v7x `2x2x1`（v7x-8，Falcon 上可调度的最小单元；只用其中一颗 chip 的 2 个 TC）。镜像 `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`。job 内会下载 5d6a8c6e 的源码 tarball 替换框架代码，并在运行前用 `sha256sum -c` 核对评测文件。

## Falcon 记录

| 用途 | exp | artifact | 状态 |
|---|---|---|---|
| **冻结基线 v4（基线取值）** | exp-o5x7nm9laz | art-fgn0zkg491 | SUCCEEDED |
| v3（M=32 时出现整块 cache copy，不可用） | exp-72wd7s6pue | art-kqsfherd9r | SUCCEEDED |
| v2（对照，元数据每次调用都重算） | exp-2hhj5dun55 | art-c7v1858a4h | SUCCEEDED |
| 冻结基线 v1（被 v2 取代，trace 用于 op 拆分） | exp-gv36tr622y | art-6du7m58nl3 | SUCCEEDED |
| v1 投 cluster-1（从未调度） | exp-kz65xcxlkn | art-segvw707rq | 已 abort |
| 开发 session（未使用） | exp-d9dfll0hnw | art-6a75nbttx3 | 已 abort |

artifact 内容：`result.json`、`raw_samples_target.json`、`runtime.json`、`target_M4_compiled_hlo.txt`、`xprof/`、`job.log`、`pip-freeze.txt`、`bench_SHA256SUMS`、`SHA256SUMS.artifact`。这些文件都不提交到 git。

## Head 数核对

生产 decode XPlane（exp-baxuyt6ftv / art-xtb62djuoc）中，`MLA-sparsecore-p_512-bz_16-gcz_48` custom call 的 q 操作数是 `bf16[48,64,640]`，输出是 `(bf16[48,64,640], f32[48,64,1])`；前面的 fusion 把 `bf16[48,64,512]` 和 `bf16[48,64,64]` 拼接成这个 q。所以入口收到的是 64 个 head，不是 32 个，生产没有开 split_q（lse 不是 lane-dense）。bench v1/v2 编译后的 HLO 中 q 同样是 `bf16[48,64,640]`。

## 结果（v4，exp-o5x7nm9laz）

### 结论
- Arm 0（vllm-torchtpu 5d6a8c6e 的 `sparse_mla_attention_dcp`，框架代码未改）在 v7x DCP2（同一颗 chip 的 2 个 TC）上，按生产一步内的层间串行方式连续调用，**每次调用中位数 174.8 µs，p90 176.34 µs，噪声 2.34%**（阈值 3%，判为稳定）。实验 exp-o5x7nm9laz / art-fgn0zkg491（cluster-2）。
- 与生产每层 146.8 µs 相比多 28.0 µs（+19%）。MLA 基本相同；差距主要来自 SC gather 的等待时间多约 23 µs：生产中 gather 和同层其他 TC 工作重叠，入口单独连续调用时没有这部分重叠。
- **未通过的自检**：空循环斜率为 -1.61 µs，冻结规则要求绝对值 < 1 µs，结果 `pass=false`。原因是 v4 把 M 上限从 32 降到 16，host 截距的抖动（最大残差 24 µs）对斜率的影响变大。这个偏差约占基线的 0.9%，小于噪声 2.34%。是否接受由上游决定。

### 测量口径（v4）
- 计时范围：一次完整的入口调用（2 个 rank 并行），包括 KV 写入、`cp_rank_as_data` all-to-all、owns/topk 修正、q 拼接、`gather_page_ids`、SC top-k gather、MLA-sparsecore、lse mask。不包括入口前的 q all-gather 和入口后的 lse 合并。
- M 次调用在同一个 jit 里静态展开，和生产一步里的 78 层一样。每层输入、cache 和上一次调用的输出（acc）一起经过 optimization_barrier，第 i+1 次调用必须等第 i 次调用完成。每步不变的 4 个输入作为共享参数，由它们派生的 searchsorted 和 all-to-all 每个 executable 只算一次（生产每步也只算几次）。
- 计时前断言（所有 executable，包括 A/B 两组、每个 M 和探针）：整块 cache copy 为 0；MLA 调用数 = M；SC gather 启动数 = 2M；searchsorted 不随 M 变化；all-to-all 每个 executable 1 次（constant 模式）。全部通过。
- M∈{2,4,8,16}，3 次重复 × A/A 交替，每档 30 个样本，3 次 warmup 丢弃。估计量为 (sample − t0)/16，t0 是同一个 (rep, arm) 线性拟合的截距。
- 噪声 = max(A/A 中位数相对差 0.50%, 斜率相对极差 2.34%)。斜率中位数 174.44 µs，与估计量一致。

### 每次调用拆分（v4 profile，M=16，TC0，48 次调用平均，µs）与生产每层对比
| 部分 | bench v4 | 生产 decode XPlane exp-baxuyt6ftv |
|---|---|---|
| MLA-sparsecore | 64.3 | 63.7（p50） |
| 等 SC gather（call-done） | 89.2 | 66.0（p50） |
| all-to-all（cp_rank_as_data） | 0.25（每 16 次调用 1 次，已摊薄） | 每步 6 次，约 0.13/层 |
| gather_page_ids + KV scatter | 2.4 | 约 1.5 + 5.4 |
| 元数据与其他小算子 | 23.4（searchsorted 已摊薄，剩下的是每层的 owns/topk、q 拼接、lse mask 和 acc 累加） | — |
| 合计（TC 上 op 时间之和） | 179.6 | — |

- MLA 和生产一致（64.3 对 63.7），说明 shape、数据规模和 kernel 配置对齐。
- gather 等待 89.2 µs，比生产多约 23 µs。生产中 gather 在 scatter 之后立刻启动，和同层入口外的其他 TC 工作重叠约 25–30 µs。v1 trace 中 SC 上 gather 本身约 91 µs，生产的 66 µs 加上重叠部分也在这个水平。这是单独调用测不到重叠造成的真实差距，不是仪器 bug。
- 生产对照中 63.7 + 66.0 = 129.7 µs。146.8 µs 来自之前报告里按类别统计的 MLA 80.0 + gather 66.8，MLA 类别里还算进了一些其他算子。两种口径都列出，以免混用。
- 和 v1/v2 相比：元数据每次调用的开销从约 70 µs 降到 23 µs（其中 searchsorted 已摊薄到每个 executable 1 次）。

### 评测版本历史（对照）
- v1：exp-gv36tr622y / art-6du7m58nl3，240.54 µs。估计量含 host 截距，元数据每次调用都重算。
- v2：exp-2hhj5dun55 / art-c7v1858a4h，225.91 µs，噪声 0.40%。元数据仍每次调用重算（约 71.5 µs）。
- v3：exp-72wd7s6pue / art-kqsfherd9r。元数据去重已生效，但 M=32 时每次调用多出一次整块 cache copy，并且 gather 能和上一次调用的 MLA 重叠，结果不可用（只用 M≤16 拟合约 175–179 µs）。
- v4：本次冻结版本，exp-o5x7nm9laz / art-fgn0zkg491。

## 未验证项

- 没有采集真实输入快照，使用合成输入。top-k 分布是在 [0,pos] 内均匀抽样，生产分布可能有局部性，会影响 gather 的访存模式。
- 没有做 CPU AOT 画像（ENTRY 算子、VMEM、spill/fill 等）。
- `k_scale` 用 1.0，没有和 checkpoint 的 per-tensor scale 对拍；它不改变计算量。
- 空循环自检斜率 -1.61 µs，未过 1 µs 阈值，待上游决定是否接受。
- gather 没有重叠造成约 23 µs 差距，单独调用无法复现生产的重叠。
- 单独调用与生产环境的差别：生产中这个调用和前后的 collective、其他层的计算重叠，并且 78 层共用 HBM 带宽。
