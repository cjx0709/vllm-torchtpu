# FREEZE — dsa_indexer_topk / decode（kernel-eval-freeze v1）

只读评测文件（本文件自身不计入）。基线 job 运行的就是这些文件：render.py 把
bench.py / arm0.py / inputs.py / spec.py 打包进 manifest，job 内逐文件重算 SHA-256 并与渲染时的值比对，
不一致即失败。

| 文件 | SHA-256 | 作用 |
|---|---|---|
| `render.py` | `419c1c3a61ff618b1d3cf8f396a9291896a3bf0b279a69237080aa46587eee46` | Falcon manifest renderer (embeds bench/inputs/arm0/spec; env, image, hardware) |
| `bench.py` | `f39a4e72c8e63006678b6f8796d42debfde447cc2475609d4b1902e3157900d1` | benchmark: M1-M4 / M6 protocol, A/A, noise algorithm, HLO inventory |
| `inputs.py` | `3133cfbe690755394f1aacaef225c9b42593421da56c90015a0d5da3edf93f5c` | deterministic synthetic inputs + distribution / context sweeps |
| `arm0.py` | `be8b476494c525a601b8063a61a98e37c4a351334997f05c2d30af3748ab75d5` | Arm 0 wrapper: glm52_dense_indexer_dcp with production kwargs; framework hashes |
| `spec.py` | `4a5c5ed8fb2cc3b5f73e77923da7e6edb362698fb4d67824a41061f7a45ef706` | byte-identical copy of target-breakdown task-pack spec.py (shapes, make_case) |
| `freeze_manifest.py` | `526f2fd190447ffe75993cd11b72f5945b993fdba25c7002f8b9648ef9fedc2a` | this generator |

## Arm 0 身份（框架文件，vllm-torchtpu 5d6a8c6e7ac05334acb87df40d0d639b050dfef5）

job 内对实际 import 的源码重算并断言一致（见 `runtime.json`）。

| 路径 | SHA-256 |
|---|---|
| `src/vllm_torchtpu/kernels/deepseek_v41/index_selection/glm52_dense.py` | `d44c886b093b7fa71be4d2fe68453f8526074360a77791facb9d0250a188cfde` |
| `src/vllm_torchtpu/kernels/deepseek_v41/index_selection/block_topk.py` | `9dd782c0bb16e8c469e8851ea93c8b00fb745d52a020f25c8aad0284a50c33bd` |
| `src/vllm_torchtpu/kernels/deepseek_v4/sparsecore_topk.py` | `5329def90dda7aa4223794c2fd0f669fe69a24350bdd3a282d2281c2c8d63390` |
| `src/vllm_torchtpu/kernels/deepseek_v41/index_selection/fp8/dense_logits_v2.py` | `f3849c3153ee2c296662bb7353712a714b81c110143e71ff8110412955c5d294` |
| `src/vllm_torchtpu/layers/adapter/custom_ops/mla_attention_op.py` | `eb4bc70cb9ff49ab36f4109ebdeaa4f900cebae676c148de73314077af1e0d6a` |

镜像 `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`；env `TPU_DCP_INDEXER_LOCAL_WINDOW=49152`、
`TPU_GLM_DENSE_INDEXER_V2=1`、`TPU_SKIP_MDS_QUERY=1`，其余按框架默认。
spec.py 与任务包 `artifacts/target-breakdown/kernels/dsa_indexer_topk/decode/spec.py` 逐字节相同。

## 变更记录

| 日期 | 版本 | 变更 | 影响 |
|---|---|---|---|
| 2026-12-10 | v1.1 | render.py 的 `CLUSTER` 从 `gke-tpu-train-us-central1-1-prod` 改为 `gke-tpu-train-us-central1-2-prod`（旧 SHA-256 `54b1ca19f9f7b954a4f836b979142fe013e4f35ade56bbdc3da50333d6d9f721`） | 只改调度集群。bench.py、inputs.py、arm0.py、spec.py 未改，job 内打包和校验的测量文件哈希与 v1 相同 |

