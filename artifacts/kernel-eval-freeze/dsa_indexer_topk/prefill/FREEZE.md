# FREEZE：dsa_indexer_topk / prefill 评测冻结清单（v3）

只读评测文件及其 SHA-256。本文件和 README.md 不在清单内。`render.py` 会先按此表重算哈希，再把这些文件打包进 Falcon worker 命令；job 内的 `run_job.sh` 会用 `sha256sum -c` 再校验一次。

| 文件 | SHA-256 | 作用 |
|---|---|---|
| `spec.py` | `9e81619e7d4dab528b6411857a49f77686162147842d9c54a6536dbae3a5d4bd` | 任务包 spec 原样复制，提供 `pack_sal`、`make_case` |
| `reference.py` | `efe5620668306458c862e70faa729bc14dd07ede71d0d61f37dbe8f0b26f310f` | 任务包 float64 oracle 原样复制，bench 只用其中的 `unpack_sal` 做抽行布局探针 |
| `inputs.py` | `88cef42eeb4c59baf3f37251158b048f7f8952c46143eabaecc849b5057a3d88` | 确定性合成输入：生产宽度三种分布 + 任务包 spec 用例 |
| `arm0.py` | `42c07b251b3d6c3a51f79fb6bf7747d8ee6cfa59fb1f00fc2a820a675f126110` | Arm 0 wrapper：按生产调用点调用 `glm52_dense_indexer` |
| `bench.py` | `0fe5bd4b9e37feb42b15ae2762773aeb9ccd30d0635fef4be3fab9b995a36e9e` | 计时仪器：预编译、warmup、M-sweep、A/A、空核、分布扫描、HLO 清单 |
| `run_job.sh` | `1763b67c5ac999e7cbaee50e45da3b424a31e630e65806b347e4c3baf7525254` | worker 入口：校验清单、下载 5d6a8c6e 源码并核对哈希、记录 runtime.json、运行 bench |
| `render.py` | `b968b3cdfe52ffc6cdacb7927bc0fbf1ea6e9b827694ba4f427642736b732f2c` | Falcon manifest renderer |

## 锁定的外部身份（不属于可变候选）

| 项 | 值 |
|---|---|
| 框架 | vllm-torchtpu `5d6a8c6e7ac05334acb87df40d0d639b050dfef5`（job 内从 GitHub tarball 下载，替换镜像内源码） |
| 镜像 | `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0` |
| `glm52_dense.py` | `d44c886b093b7fa71be4d2fe68453f8526074360a77791facb9d0250a188cfde` |
| `fp8/dense_logits_v2.py` | `f3849c3153ee2c296662bb7353712a714b81c110143e71ff8110412955c5d294` |
| `fp8/cache.py` | `bc84d23a5b1b844e1a4a76d8630a8edb806a95572216fba700d724348005badd` |
| `streamindex_topk/streaming_topk.py` | `3006b3f92654b0869fd24a9c7f8e2a297f5c6c6c67e787ad21825c7e70997581` |
| `deepseek_v41/indexer.py`（`pipeline_score_topk`） | `5d2515d672d0ffdce2fe657578d231879e1c4df65c7e40f9f286f92607fd59d3` |
| `custom_ops/mla_attention_op.py`（调用点） | `eb4bc70cb9ff49ab36f4109ebdeaa4f900cebae676c148de73314077af1e0d6a` |
| flags | `TPU_GLM_DENSE_INDEXER_V2=1`；`TPU_STREAMIDX_CHUNK_TOKENS` 不设（与生产一致）；`LIBTPU_INIT_ARGS` 由框架 `env_override` 按生产默认追加 |

## 变更记录

| 日期 | 文件 | 旧 SHA-256 | 新 SHA-256 | 说明 |
|---|---|---|---|---|
| 2026-12-10 | `render.py` | `b6c7eb708ed0a2d167f92e1acb0f1b280d5271c877f3a5848148d2d4be106a82` | `b968b3cdfe52ffc6cdacb7927bc0fbf1ea6e9b827694ba4f427642736b732f2c` | 只把调度集群 `CLUSTER` 从 cluster-1 改为 `gke-tpu-train-us-central1-2-prod`（用户已同意）。测量文件 spec/reference/inputs/arm0/bench/run_job.sh 不变 |
| 2026-12-10 | `bench.py`（v1→v2） | `a60a9e1ffa47a3a9a82747eda2006b8213a79b293cd385b1473d1c30577749f8` | `808f7e21f18a0d50181751fa997deb6273d2a8cfb1041525f2f9b51fc0918006` | 仪器 bug 修复：v1 用 rolled `fori_loop` 包住调用，在 v1 实验 exp-5u0oamax3k 中编译失败（SparseCore lowering RET_CHECK `lowering_emitter.cc:5506`，streaming_topk 的 `order_refs` 常量在 while body 中找不到 buffer）。v2 改为每个 M 静态展开 M 次调用，第 i 次调用 slot=42+i，链式依赖、估计量、噪声算法不变 |
| 2026-12-10 | `bench.py`（v2→v3） | `808f7e21f18a0d50181751fa997deb6273d2a8cfb1041525f2f9b51fc0918006` | `0fe5bd4b9e37feb42b15ae2762773aeb9ccd30d0635fef4be3fab9b995a36e9e` | 仪器 bug 修复：v2 实验 exp-s8x7iwuqtl 虽然成功，但结果无效。每个 M 编译后都只有 8 个 custom call（1 次调用 = 4 tile × 2），opt-barrier 被移除，前 M−1 次调用被当作死代码删除，单次耗时测成约 0.05 µs。v3 让第 i+1 次调用读取 `where(out_i[:, :1] < -1, 0, weights_i)`：数值不变，但这是真实数据依赖。计时前断言 custom call 数 = M × (M=1 的数量)。MS 改为 (1,2,4)，因为 M=8 每个 arm 要编译约 370 s。估计量和噪声算法不变 |
