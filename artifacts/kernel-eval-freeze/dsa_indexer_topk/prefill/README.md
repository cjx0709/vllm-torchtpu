# kernel-eval-freeze：dsa_indexer_topk / prefill（子图 sub-7f70723d-6b6）

冻结 Arm 0（框架现有 `glm52_dense_indexer`）的生产工作点、输入、计时仪器和噪声算法。逐文件哈希见 [FREEZE.md](FREEZE.md)。

## 结果（冻结 v3，TPU 实测）

基线实验：`exp-f7rchk00jq` / `art-uwxqs9lxsh`，集群 `gke-tpu-train-us-central1-2-prod`，v7x `2x2x1`，计时只用单 TC（`jax.devices()[0]`）。环境为 jax/jaxlib 0.12.0、libtpu 0.0.50。job 内 7 个冻结文件 `sha256sum -c` 全部 OK，6 个框架源文件哈希也一致。下载的 result.json、raw_samples.json、runtime.json 与 artifact 内 `SHA256SUMS` 一致。artifact 路径为 `art-uwxqs9lxsh/dsa_indexer_topk_prefill/{result.json,raw_samples.json,runtime.json,bench.log,hlo/,xprof/,freeze/,SHA256SUMS}`。

### Arm 0（主用例 `prod_1m_local_skew`，scenario `prefill`）

| 指标 | 值 |
|---|---|
| 单次中位数 | **2069.8 µs**（50 个样本） |
| p90 | 2081.5 µs |
| A′ 中位数 | 2070.1 µs，A/A 相对差 0.015% |
| 斜率（A 和 A′ 各 5 轮） | 2062.3–2078.2 µs，相对极差 0.76% |
| 噪声 | **0.76%**，低于 2% 的阈值，判为 stable |
| 空核斜率 | 约 −0.5 µs（5 轮中位数），自检通过。t0 为 255–301 µs，是启动和同步开销，斜率已扣除 |
| 调用计数 | M=1/2/4 编译后的 custom call 数为 8/16/32，每次调用 4 tile × 2 |

**和生产对比**：生产是 9.87 ms/step ÷ 5 = 1974 µs/次。Arm 0 比它高 95.8 µs（+4.85%），量级一致，说明完整页表口径就是生产走的路径。剩余差异还没逐项归因，可能来自三处：生产值是 XPlane 上的设备时间，这里是 host 时钟斜率；生产中这个算子和相邻算子有 TC/SC 重叠；合成分布和真实分数分布不同。

### M6 分布扫描（同一 job，每种分布都和 A 交错跑）

| 用例 | 中位数 µs | p90 µs | 相对主用例 |
|---|---|---|---|
| `prod_1m_local_skew`（主用例） | 2069.8 | 2081.5 | — |
| `prod_1m_random` | 2053.8 | 2061.0 | −0.77% |
| `prod_1m_rising` | 2087.4 | 2094.3 | +0.85% |
| `spec_64p_random`（任务包 spec 用例：64 页，宽 65536，seq 55808） | 1825.9 | 1845.4 | −11.8% |

- 三种分布最多相差 1.6%，超过噪声，能测出来，但幅度小，说明 streaming_topk 对分数分布不敏感。主用例保留 local_skew：它最接近真实 indexer，耗时也在三者中间。
- 64 页用例快 11.8%，而它的可见长度也短 9.2%（55808 对 61440）。所以耗时主要跟可见长度走，1M 宽度对 64K 宽度的额外开销很小，因为 dense_logits_v2 的 `visible_only` 已经跳过了不可见列。
- 目标 742.032 µs，需要比 Arm 0 快 2.79 倍；roofline 是 618.36 µs。

### 输出抽查（不算验收）

4 个用例 1024 行的有效 id 个数都等于 min(可见长度, 2048)，id 都小于可见长度。抽 3 行和 float64 oracle 对比，recall 为 0.9956–0.9995。未命中的 key 分数都在第 k 名附近，相对差 ≤ 2e-3，是 bf16 舍入造成的并列。

### 仪器迭代记录（作废的运行）

| 版本 | 实验 | 结果 |
|---|---|---|
| v1 | `exp-4mxt1yeimu`（cluster-1） | 排队约 3 小时没调度，改投 cluster-2 后已 abort |
| v1 | `exp-5u0oamax3k`（cluster-2） | 编译失败：rolled `fori_loop` 里的 streaming_topk 触发 SparseCore lowering 的 RET_CHECK |
| v2 | `exp-s8x7iwuqtl` | 跑完了但结果无效：opt-barrier 被删，前 M−1 次调用被当作死代码去掉，单次耗时测成约 0.05 µs |
| v3 | `exp-f7rchk00jq` | 有效。用 `where(out[:, :1] < -1, 0, w)` 建立真实依赖，计时前断言 custom call 计数 |

## Arm 0 与调用口径

- 入口：`vllm_torchtpu.kernels.deepseek_v41.index_selection.glm52_dense.glm52_dense_indexer`（5d6a8c6e，`glm52_dense.py:395`），不改框架代码。
- 参数照生产调用点 `mla_attention_op.py:540-575` 构造：`q = bitcast(q_bytes uint8 → float8_e4m3fn)`，`weights` f32 `[T,32]`，`chunk_rows = envs.TPU_STREAMIDX_CHUNK_TOKENS`（生产未设，None），`scheduling_group_slot = 42`（PP4 stage 2 第一个 full-indexer 层）。
- **页表宽度**：生产 `TPU_GLM_DENSE_INDEXER_V2=1`，该分支在 `select_with_glm52_prefill_window` 之前就 return，所以传入完整页表。`max-model-len 1048576`，`pages_per_seq = 1024`，score 宽度 1048576。这与 XPlane 上 `streaming_topk` score 为 `f32[256,1048576]` 一致。64 页窗口只作用于非 v2 的 `streamindex_topk` 回退路径。
- 内部路径：`_resolve_chunk_rows` 选 256 行 tile，共 4 tile。每个 tile 先走 `dense_logits_v2(visible_only=True)` 打分，再走 `streaming_topk(exclude_neg_inf, unordered)`，两者由 `pipeline_score_topk` 做 TC/SC ping-pong。
- 计时范围：整个 `glm52_dense_indexer` 调用，包括 dense_logits_v2、streaming_topk 和流水胶水。K 追加写 `indexer_k_append` 不在计时范围内。

## 用例

| 用例 | 角色 | 页表 / 宽度 | seq_len / 可见长度 | 分布 |
|---|---|---|---|---|
| `prod_1m_local_skew` | **冻结主用例**（scenario `prefill`，target） | 8 seq × 1024 页，宽 1048576；1 个活跃序列，60 页打乱映射到 128 页池 | 61440 / 60417–61440 | 局部性偏斜 |
| `prod_1m_random` | M6 对照 | 同上 | 同上 | iid 随机 |
| `prod_1m_rising` | M6 探针（顺序敏感） | 同上 | 同上 | 分数尺度随位置递增 |
| `spec_64p_random` | 任务包 spec 用例（对照） | 64 页，宽 65536 | 55808 / 54785–55808 | `spec.make_case` 原样 |

输入是确定性合成输入，由 `inputs.py` 生成，SAL cache 用任务包里的 `spec.pack_sal` 打包。scale 行 byte1..3 填随机值。没有采集真实输入快照。

分布在 CPU 上的特征（第 0 行和第 1023 行的 float64 打分；按 8192 宽的 block 统计 top-2048 的分布）：

| 分布 | top-2048 落在最后 4096 个位置的比例 | 最后一个 8K block 的命中数 |
|---|---|---|
| random | 0.065 | 103–134（其余 block 各约 270） |
| local_skew | 0.43–0.73 | 863–1489 |
| rising | 0.54–0.60 | 全部集中在最后 3 个 block |

**主用例选 local_skew 的理由**：真实 DSA indexer 的分数有 attention sink 和近邻偏好，热点 key 在各行之间共享。streaming_topk 按打乱的 block 顺序扫描，阈值形成的快慢和压缩次数取决于这种偏斜。random 是过于均匀的下界情况，rising 是人为构造的极端顺序。local_skew 在两者之间，最接近生产。三种分布的耗时都会测量并记录。

## 测量仪器（M1–M9）

- M1：每个 arm 单独 jit，先 lower+compile，编译时间单列。每个 (arm, M) 先跑 3 次 warmup，不计入样本。
- M2（v3）：每个 (arm, M) 单独编译，M 次调用静态展开，第 i 次调用 slot=42+i。第 i+1 次调用读取 `where(out_i[:, :1] < -1, 0, weights_i)`：数值不变，但这是编译器去不掉的真实数据依赖。没有 `.at[].set`，没有标量规约，每次调用只多一个 [T,32] select。M ∈ {1,2,4}，拟合 `T(M)=t0+t1·M`。空核（只有 select）也拟合一条斜率，作为自检。计时前断言 custom call 数 = M × (M=1 时的数量)。HLO 放在 `hlo/*_M{m}.compiled.hlo.txt`。
- M3：host 时钟包住 `fn(M,...)` 加上对真实输出的 `block_until_ready`，同步只在批次末尾做一次。
- M4：A、A'、空核在同一 job、同一份输入上交替运行，每个 M 内部交替先后顺序。
- M6：三种分布加 spec 用例；每轮扫描都和 A 交错运行，以抵消漂移。
- M5/M8/M9：基线阶段，不适用。M7 由独立的正确性节点负责。bench 只抽 3 行与 float64 oracle 对比，作为布局探针，不作为验收。
- 估计量：单次耗时 = 每轮扫描内 `(T_i(4) − median T(1)) / 3`。Arm 0 基线取 A 的全部样本合并后的中位数和 p90，共 5 轮 × 10 个样本。
- 噪声 = max(A/A 中位数的相对差, A 和 A' 共 10 条斜率的 (max−min)/median)。稳定阈值 0.02，除 warmup 外不排除样本。

## 复现

```bash
cd artifacts/kernel-eval-freeze/dsa_indexer_topk/prefill
python render.py --out /tmp/kef-dsa-prefill     # 校验 FREEZE.md 哈希并生成 manifest
falcon workflow exp submit -f /tmp/kef-dsa-prefill/manifest.json --output json
falcon workflow exp wait <exp_id> --timeout 120m --output json
```

## 未验证项

- 设备基线、A/A 噪声、分布扫描：已由 `exp-f7rchk00jq` 实测，见上文“结果”一节。
- 和生产差 +4.85% 的原因还没逐项归因。artifact 里有 xprof/，但还没下载分析。
- 真实输入快照：未采集，使用合成输入。
- SAL 布局与框架 kernel 的对拍：bench 里只有 3 行 oracle 探针，任务包标注的“布局未对拍”需要正确性节点补做。
- CPU AOT 画像（ENTRY/custom call/VMEM/spill）：未做。本机没有 jax/libtpu 环境，需要下游 `kernel-aot-gate` 或 CPU AOT job 补上。
- 任务包 spec 里 page_indices 是 `[64]`（64 页窗口），生产传的是完整页表 `[8×1024]`。742.032 µs 的目标是按可见长度（roofline k=55296）算的，候选 kernel 需要按 seq_lens 跳过不可见的页。spec 的修正由主 agent 负责。
- 单独调用和生产的差异：单独 bench 里没有与其它层的 TC/SC 重叠和 HBM 竞争，生产 1974 µs/次是 XPlane 上的值。
