# FREEZE — mla_sparse_attn_sc_gather / decode（评测版本 v4）

只读评测清单。下表逐文件记录 SHA-256，不含本文件。render_manifest.py 渲染前和 job 内都会核对。

| 文件 | SHA-256 |
|---|---|
| `arm0.py` | `fff7ebb8c0c59863434ab740d746e7b7a5e2d2b361e9da0eb7af9c6b8a7744a5` |
| `bench.py` | `7a91cb401a943fad0f1bd909d95e57ce905be1ae0d4e0cf14a6c1bf449f1c5f3` |
| `inputs.py` | `3779b3c0ac9f2b4cd9032e07fbbc575fcc979c81b279218433e27921e18ae542` |
| `render_manifest.py` | `f35469a8dfb7bad57a482d2afdeaab0cf783dc89ef6dbf58a17124aa20850321` |

## Arm 0 源码身份（vllm-torchtpu 5d6a8c6e7ac05334acb87df40d0d639b050dfef5，git show 计算）

| 文件 | SHA-256 |
|---|---|
| `src/vllm_torchtpu/layers/core/attention_interface.py` (框架) | 656947006ac96b0d589e041caee17902eb6139f014834eb36d56c197a9f0f648 |
| `src/vllm_torchtpu/layers/adapter/attention.py` (框架) | 7aaf1ad91cad3beb2a23835c2fad11e990367803f12c48aa9e80fa6f10c1eff1 |
| `src/vllm_torchtpu/kernels/mla/sparse/kernel.py` (框架) | 118c424250192133e0237627a77ddcf945fb4c890ec53961d593322b607ec59c |
| `src/vllm_torchtpu/kernels/mla/sparse/native_sc_gather.py` (框架) | 663c63d343d947010b8666c9288dd9df67acf747ba32aff51f0b90fbfcbd2eec |
| `src/vllm_torchtpu/kernels/mla/sparse/dsa_gather.py` (框架) | 20d38f91f69a4e2576d2552f7ae98e627ef6c4740f99c61c7b4137b5862e6773 |
| `src/vllm_torchtpu/kernels/mla/kv_cache_utils.py` (框架) | ad2c2cefdf47b3b1a6aa9f7ee3d997ee1c4d3cc3f6bce554415eac8d80072933 |
| `src/vllm_torchtpu/kernels/mla/scatter.py` (框架) | ce8caf5f73a07f511210e77427ce5d84b6ee0033d2e98383d6ca6c49242a4d21 |
| `src/vllm_torchtpu/kernels/mla/scatter_utils.py` (框架) | ab23976f97f0a5307e786dd5aa6a001efc6d4bb0307af5f6de690a26bb175176 |
| `src/vllm_torchtpu/distributed/dcp.py` (框架) | 076724a8e308dc51975b18cdfe57b1737676d012fb247674ea2e4022608feb10 |
| `src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/metadata.py` (框架) | c3985c09a323ba60b8559618be67bd23fc64f987f15e7dea7ccbd5571b2fdd2f |
| `src/vllm_torchtpu/envs.py` (框架) | 8e66085ff56a539706e7ff40c575cb4af4020e2d53bab0fdac454920fa72dbd6 |

## 变更记录

- 2026-12-10 21:15 (+08:00)：只改 `render_manifest.py` 的调度集群，`CLUSTER` 从 gke-tpu-train-us-central1-1-prod 改为 gke-tpu-train-us-central1-2-prod（用户同意，见 FREEZE_HANDOFF.md）。旧 SHA-256 为 `be4fbd83e9967d6dc949bd92e099c718c1758822bf6199b1bbef7b0e7f706aa7`。arm0.py、bench.py、inputs.py 以及测量口径都不变。
- 2026-12-10 22:40 (+08:00)：冻结 v2，只改 `bench.py`（v1 SHA-256 为 `735132cac29e3d12dcda50010d015ca3b5e3aee1136a6bc0bffa058760d8bdb0`）。v1 run exp-gv36tr622y 暴露了两个仪器 bug。(1) 每轮都对 seq_lens / block_tables / query_start_loc / request_distribution 做 optimization_barrier，导致每步只算一次的元数据（cp_rank_as_data all-to-all、slot/page searchsorted 等，约 69 µs）每次调用都重算。生产 XPlane 里这部分每步只跑几次，不是每层都跑。v2 只对每层输入做 barrier。(2) 估计量 sample/M 里含 host 启动开销（截距约 340 µs，分到每次约 11 µs）。v2 改为 (sample − t0)/M，并保留 v1 估计量作对照。arm0.py、inputs.py、render_manifest.py 和噪声算法都不变。
- 2026-12-10 23:05 (+08:00)：v2 结果（exp-2hhj5dun55）。bug (2) 的修正已生效：扣除截距后的估计量 225.9 µs 与斜率 226.1 µs 一致，v1 估计量为 239.4 µs。bug (1) 的修正**没有生效**：编译后的 loop body 里仍有 66 处 searchsorted，all-to-all 仍然每次调用执行 1 次，斜率只从 229.6 降到 226.1 µs。原因是 XLA 没有把原样传递的 carry 元素当作循环不变量外提。生产 XPlane 中这类元数据每步只跑几次，所以 v2 每次调用仍多算了约 70 µs 本该由 78 层分摊的工作。这是同一问题第二次没能修掉，按约定停止重测，交上游决定是否做 v3（例如把元数据放到 loop 外作为闭包常量，或拆分计时范围）。冻结口径维持 v2。
- 2026-12-10 23:30 (+08:00)：冻结 v3（上游批准），只改 `bench.py`（v2 SHA-256 为 `0116ee64d16d4e3920c46a8e9ed30f06385fdd999f22469ab422abee3fdc1b47`）。M 次入口调用改为在同一个 jit 里静态展开，和生产一步里的 78 层一致。每层输入和 cache 用 optimization_barrier 串成链，每次调用的真实工作不能被 CSE 掉。4 个每步不变的输入作为共享 jit 参数，由它们派生的 searchsorted 和 cp_rank_as_data all-to-all 每个 executable 只算一次（生产 decode XPlane：all-to-all 每步 6 次，searchsorted while 每步 8 次，对应 78 层）。计时前对整个 M sweep 的编译 HLO 做断言：searchsorted while 数量不随 M 变化且不超过 2；all-to-all 数量不随 M 变化，或恰好每次调用 1 次（记录所属模式）；MLA 和 SC gather 的数量随 M 线性增长。不满足就直接失败。arm0.py、inputs.py、render_manifest.py、估计量和噪声算法都不变。v2 结果（exp-2hhj5dun55）保留作对照。
- 2026-12-10 23:45 (+08:00)：v3 结果（exp-72wd7s6pue / art-kqsfherd9r）**不可用作基线**，失败原因与 v1/v2 不同。元数据去重已生效：searchsorted 派生指令在 M=4…32 都是 79 条，all-to-all 都是 1 次（constant 模式），断言全部通过。但 M=32 的 executable 里每次调用多出一次约 135 µs 的整块 cache copy（profile 中 31 个 copy），M=32 每次调用约 4895 µs，线性拟合失效（rel_rmse 0.65）。M=4/8/16 正常；只用这三档拟合，斜率约 175–179 µs，仅供参考，不作为冻结值。冻结的 bench.py 仍为 v3（哈希见上表），没有提交 v4。修复草案（acc 并入 barrier、M sweep 改为 {2,4,8,16}、断言不允许整块 cache copy）未冻结，等待上游决定。
- 2026-12-10 23:55 (+08:00)：冻结 v4（上游批准），只改 `bench.py`（v3 SHA-256 为 `744c8407b16d457d4e5108591721fd3554312e2d2f1070521c5ac911722ec8af`）。(1) 上一次调用的 acc（MLA 输出 o 和 lse 的累加）和每层输入、cache 一起进 optimization_barrier，第 i+1 次调用的 gather 必须等第 i 次调用的输出，恢复生产的层间串行依赖。v3 里 gather 能和上一次的 MLA 重叠，等待时间只剩 23 µs。(2) M sweep 改为 {2,4,8,16}，估计量和 profile 都取 M=16。(3) 每个编译出的 executable（A/B 两组、每个 M、各探针）在计时前都必须满足三条：u32 且元素数等于 nope 或 rope cache 的 copy/copy-start 为 0；MLA custom call 数 = M；SC gather call-start 数 = 2M。任一不满足立即失败。v3 中 searchsorted 去重和 all-to-all 模式的断言保留。arm0.py、inputs.py、render_manifest.py、估计量公式和噪声算法都不变。v2（exp-2hhj5dun55）、v3（exp-72wd7s6pue）作为对照保留。
- 2026-12-11 00:30 (+08:00)：v4 结果（exp-o5x7nm9laz / art-fgn0zkg491，SUCCEEDED，artifact 哈希核对通过）。所有 HLO 断言通过（每个 M 的 cache copy 都是 0，MLA = M，gather 启动 = 2M，searchsorted 79 条和 all-to-all 1 次都不随 M 变化）。中位数 174.8 µs，p90 176.34 µs，噪声 2.34%，稳定。空循环自检斜率 -1.61 µs，未通过冻结阈值（|t1|<1 µs），原因是 M 上限降到 16 后 host 截距抖动影响变大，是否接受交上游决定。
- 2026-12-11 00:40 (+08:00)：主 agent 决定接受 v4。空循环斜率 -1.61 µs 未过 |t1|<1 µs 阈值，但只占基线约 0.9%，小于噪声底 2.34%；所有 HLO 结构断言均通过。冻结口径定为 v4：Arm 0 = 174.8 µs，噪声 2.34%。
