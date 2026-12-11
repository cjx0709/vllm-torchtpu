# FREEZE：mla_sparse_attn_sc_gather / prefill（评测版本 v1）

本文件逐文件列出只读评测依赖的 SHA-256（不含本文件自身）。`render_manifest.py` 提交前按此表校验，job 内用 `sha256sum -c` 再校验一次。改动任一文件都要升评测版本并重跑基线。

## 只读评测文件

| 文件 | SHA-256 | 作用 |
|---|---|---|
| `bench.py` | `f2d7b362da726dea397ad7d4d63b17631d1e06e434327158c24c51246a3043ba` | 计时仪器：AOT 预编译、fori_loop 真实 carry、M-sweep、3 次重复、A/A、空核自检、M6 探针、xprof |
| `inputs.py` | `12706ab1a68e87756af7c8d69d0cc6adf913bedd4ad2029acfef8906a869896a` | 确定性合成输入（seed 7，与任务包 `spec.make_case` 同算法同抽样顺序），在设备上用框架 `pack_tokens` 转成 SparseCore uint32 布局 |
| `arm0.py` | `5e6f9fe1a7168d299d3a7e9ec2741d32d99e958edc0ce5fc794794118e867c5a` | Arm 0 wrapper：经公共入口 `sparse_mla_attention` 调用，参数取生产调用点 |
| `render_manifest.py` | `6fd0fa9808cb6b7b8c04020cf95af0b23f0cc0af44d11dd35bd3aa86b02a6c8b` | Falcon manifest renderer（集群、镜像、设备、env、源码下载与校验） |

## Arm 0 身份（incumbent，另行锁定，不属于可变候选）

框架 vllm-torchtpu `develop/glm52-serving` @ `5d6a8c6e7ac05334acb87df40d0d639b050dfef5`，job 内从 GitHub tarball 下载并替换镜像内源码；`runtime.json` 记录实际加载文件的 SHA-256，须与下表一致。

| 文件（`src/vllm_torchtpu/` 下） | SHA-256 |
|---|---|
| `layers/core/attention_interface.py` | `656947006ac96b0d589e041caee17902eb6139f014834eb36d56c197a9f0f648` |
| `layers/adapter/attention.py` | `7aaf1ad91cad3beb2a23835c2fad11e990367803f12c48aa9e80fa6f10c1eff1` |
| `kernels/mla/sparse/kernel.py` | `118c424250192133e0237627a77ddcf945fb4c890ec53961d593322b607ec59c` |
| `kernels/mla/sparse/native_sc_gather.py` | `663c63d343d947010b8666c9288dd9df67acf747ba32aff51f0b90fbfcbd2eec` |
| `kernels/mla/sparse/dsa_gather.py` | `20d38f91f69a4e2576d2552f7ae98e627ef6c4740f99c61c7b4137b5862e6773` |
| `kernels/mla/sparse/native_sc_cache_layout.py` | `0b6a91ab13b3ef8a3b40b23ff9ae99bbd7d7f3f5d53d63d79e7c7e1f66af0365` |
| `kernels/mla/kv_cache_utils.py` | `ad2c2cefdf47b3b1a6aa9f7ee3d997ee1c4d3cc3f6bce554415eac8d80072933` |
| `kernels/mla/scatter.py` | `ce8caf5f73a07f511210e77427ce5d84b6ee0033d2e98383d6ca6c49242a4d21` |
| `kernels/mla/scatter_utils.py` | `ab23976f97f0a5307e786dd5aa6a001efc6d4bb0307af5f6de690a26bb175176` |
| `kernels/mla/dispatch.py` | `0c4c16c3e2997a04ca0445a7016b4b3c0b4281d864735d1c5b0e8275a2661a84` |
| `envs.py` | `8e66085ff56a539706e7ff40c575cb4af4020e2d53bab0fdac454920fa72dbd6` |

## 环境与 flags

- 镜像 `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`；集群 `gke-tpu-train-us-central1-2-prod`，group `infra/falcon-ai-infra`；v7x `2x2x1`（1 host，最小可调度规格），bench 只用 `jax.devices()[0]` 一个 TC。
- env：`TPU_SKIP_MDS_QUERY=1`、`TPU_NUM_SPARSE_CORES_TO_TRACE=1`、`TPU_TRACE_MODE=TRACE_COMPUTE`（取自生产 prefill job exp-0ej3rdt64w）。sparse MLA 相关 env 全部保持框架默认：`TPU_SPARSE_MLA_NOPE_LAYOUT=ROPE_LAYOUT=sparsecore`、`TPU_SPARSE_MLA_CHUNK_TOKENS` 未设（chunk 64）、`TPU_MLA_SPARSE_SPLIT_Q=0`、`TPU_MLA_MASKED_DENSE_ENABLED=0`。
- 入口参数：`allow_masked_dense=False`、`sparsecore_gather_ring=True`、`sm_scale=1/sqrt(256)`、`k_scale=1.0`（静态 float，不影响工作量）。

## 变更记录

| 日期 | 文件 | 变更 | 影响 |
|---|---|---|---|
| 2026-12-10 | `render_manifest.py` | `CLUSTER` 由 `gke-tpu-train-us-central1-1-prod` 改为 `gke-tpu-train-us-central1-2-prod`，SHA-256 `db5f08f5…c445` → `6fd0fa98…6c8b` | 只改调度集群（用户同意改投，cluster-1 队首阻塞）；`bench.py`、`inputs.py`、`arm0.py` 与测量方法不变，评测版本仍为 v1 |
