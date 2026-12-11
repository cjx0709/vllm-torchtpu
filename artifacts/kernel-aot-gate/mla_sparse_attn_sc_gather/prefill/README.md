# kernel-aot-gate：mla_sparse_attn_sc_gather / prefill（v1）

## 结论

**门禁通过**。候选 `d6f8488f4986ac5c864d51f008f4ec310cbc21a5` 允许进入 `kernel-perf-diagnosis`。依据：

- 身份核对：候选和冻结评测包的哈希全部一致。
- 编译：目标 shape 和 4 个边界 shape 都在 v7x 上编译成功。
- LLO 审计：6 个配置都没有 hard_redline，`VMEM_TO_VMEM_DMA` 为 0。
- ENTRY 差异：候选比 Arm 0 多出的 op 都能对应到 solution.py 的 pack/unpack 或空行处理。少掉的那个 custom-call 是 XLA 在 topk 参数上生成的 `ConcatBitcast`，不是 incumbent 的 kernel。
- incumbent 是原样调用的：16 个 `MLA-sparsecore` 和 1 个 `gather_page_ids` 的 `tpu_custom_call`、SparseCore gather 和两种 KV scatter 的出现次数都与 Arm 0 相同。主 attention kernel 的 LLO 也逐项相同：27208 bundles、34066 spill。

本门禁不验收数值。VMEM 实际占用没有拿到，列为未验证。

| shape/config | lower | ENTRY/glue 与基线差异 | VMEM/spill/bundle | LLO 硬红线/advisory | 编译覆盖与限制 | 结论 |
|---|---|---|---|---|---|---|
| Arm 0 目标 shape（冻结基线，u32 cache 入参） | 成功，编译 28.9 s | 基线 | VMEM 未验证；65 个 LLO 程序，合计 52864 bundles、34292 spill | 无硬红线；advisory 见下文 | 只编译不执行 | 基线 |
| 候选目标 shape（T=1024，K=2048，P=240，ps=1024） | 成功，编译 30.7 s | copy +16、fusion +14、custom-call −1、DUS +1、reshape +5；逐条解释见下文 | VMEM 未验证；91 个 LLO 程序，合计 99171 bundles、34260 spill；incumbent kernel 与基线相同 | 无硬红线，V2V DMA 为 0 | 同上 | 通过 |
| 候选 single_fresh（T16，H4，K8，ps8） | 成功，1.7 s | 走 T/K 补齐分支 | 80 个程序，8238 bundles、10 spill | 无硬红线 | 同上 | 通过 |
| 候选 multi_seq_chunked（T32，H8，K16，ps8） | 成功，2.1 s | 走 T/K 补齐分支 | 84 个程序，10519 bundles、40 spill | 无硬红线 | 同上 | 通过 |
| 候选 empty_rows（T16，H4，K12，含全空行） | 成功，1.8 s | 走 T/K 补齐和空行哑元分支 | 84 个程序，8850 bundles、10 spill | 无硬红线 | 同上 | 通过 |
| 候选 page_size_1024_chunk（T64，H2，K256，ps1024） | 成功，3.3 s | T 和 K 都不需要补齐 | 78 个程序，33982 bundles、2767 spill | 无硬红线 | 同上 | 通过 |

“编译”指 `jax.jit(f).lower(*ShapeDtypeStruct).compile()`，只编译、不执行。SparseCore gather 在 CPU 上编不过（kernel-eval-freeze 已确认），所以这次在 v7x 设备上编译，没有使用 CPU AOT 或 BundleHop。

## 身份核对

| 对象 | 期望 | 实测 | 结果 |
|---|---|---|---|
| 候选 `solution.py`（d6f8488） | kernel-initial 报告 `adab859d135e08f1657b2d750b16e0a64084b9f6f0aefe168748c7e96278d312` | 本地 `git show d6f8488:` 计算一次，job 内 `sha256sum -c` 再核一次 | 一致 |
| 评测包 `arm0.py`、`inputs.py`、`bench.py`、`render_manifest.py` | [FREEZE.md](../../../kernel-eval-freeze/mla_sparse_attn_sc_gather/prefill/FREEZE.md) | 在 d6f8488 上逐个计算 | 一致 |
| 任务包 `spec.py` `67c8ed8f…`、`reference.py` `f9f777ef…`、`test_*.py` `0fed3760…`、`baseline_jnp.py` `171c80e3…` | kernel-initial job 内哈希 | 在 d6f8488 上计算 | 一致 |
| 框架 11 个文件（vllm-torchtpu@5d6a8c6e） | FREEZE.md | job 内对实际加载的文件执行 `sha256sum` | 11 项全部一致 |

job 的输入清单（`sha256sum -c` 全部 OK）：

```text
67c8ed8f77286bb654417526f1cf954465a20d319673e8a68651f3f334ef22b4  tb/kernels/mla_sparse_attn_sc_gather/prefill/spec.py
f9f777ef6806c3c45a01e36bbcb8a2e2d2fa2abc3cd8009f189e54b5b1697cdf  tb/kernels/mla_sparse_attn_sc_gather/prefill/reference.py
171c80e3c413d843ad1657e6479707987fdfa00895c39057abce076f2eca096e  tb/kernels/mla_sparse_attn_sc_gather/prefill/baseline_jnp.py
adab859d135e08f1657b2d750b16e0a64084b9f6f0aefe168748c7e96278d312  tb/kernels/mla_sparse_attn_sc_gather/prefill/solution.py
0fed37601c645852f028caf06dcee652623ed6312e8352255f43f8d460582749  tb/kernels/mla_sparse_attn_sc_gather/prefill/test_mla_sparse_attn_sc_gather.py
5e6f9fe1a7168d299d3a7e9ec2741d32d99e958edc0ce5fc794794118e867c5a  kef/arm0.py
342c4c2eaa880fec9d9ef1e60f28cc53683162b723ea588b3f8878849613f108  til/llo_audit.py
379d6f2bd1a5dd78510168bb663dea38deae4e140a0697d71d9174fa146406c5  aot.py
```

`til/llo_audit.py` 是 TIL 仓库 `tools/kernel_aot_gate/llo_audit.py` 的原样副本。

## ENTRY 差异逐条解释（目标 shape）

计数来自编译后 HLO 的 ENTRY computation。

| op | Arm 0 | 候选 | 差 |
|---|---|---|---|
| copy | 30 | 46 | +16 |
| transpose | 0 | 0 | 0 |
| convert | 2 | 2 | 0 |
| bitcast-convert | 2 | 2 | 0 |
| custom-call | 21 | 20 | −1 |
| fusion | 43 | 57 | +14 |
| dynamic-update-slice | 1 | 2 | +1 |
| reshape | 2 | 7 | +5 |
| slice | 4 | 3 | −1 |
| pad | 17 | 17 | 0 |
| while | 1 | 1 | 0 |

### custom-call −1：少的是 XLA 生成的 ConcatBitcast，不是 incumbent kernel

| custom-call | Arm 0 | 候选 |
|---|---|---|
| `tpu_custom_call` `MLA-sparsecore-p_512-bz_16-gcz_64`（TensorCore attention） | 16 | 16 |
| `tpu_custom_call` `gather_page_ids` | 1 | 1 |
| `AllocateBuffer`（SparseCore 暂存） | 2 | 2 |
| `ConcatBitcast` `bf16[1024,64,64]`（q_pe 拼接） | 1 | 1 |
| `ConcatBitcast` `s32[1024,2048]` | 1 | **0** |

- Arm 0 的 `s32[1024,2048]` `ConcatBitcast` 作用在 topk 入参上：XLA 把它拆成两段 `slice-start`/`slice-done` 异步搬运，再用 ConcatBitcast 拼回去。所以 Arm 0 的 `slice-start`/`slice-done` 各有 4 个，候选只有 2 个。
- 候选的 topk 先经过 `topk_indices.at[:, 0].set(...)`，即空行哑元。它在 HLO 里是 `dynamic-update-slice.2 s32[1024,2048]` 加 `copy.289 s32[1024,2048]`。incumbent 读到的 topk 由这个 DUS 产生，不再是入参，XLA 也就不再做那次拆分搬运。
- 这同时解释了 dynamic-update-slice +1 和 slice −1（Arm 0 的 slice 是把输出切到 512 维，候选把这一步融进了 `slice_select_fusion`）。
- incumbent 的 kernel 数量在 HLO 全文里也相同：`sc_native_sc_gather` 256、`MLA-sparsecore` 64、`scatter_nope_sparsecore_cache` 31、`scatter_rope_sparsecore_cache` 31、`tpu_custom_call` 35。这些是文本子串出现次数，两边计数口径相同。
- LLO 里 `MLA-sparsecore-p_512-bz_16-gcz_64.16` 在两边都是 27208 bundles、34066 spill、8 个 `shalt.err`。

所以候选没有少调 incumbent 的任何 kernel，KV scatter 也在，可以判为原样复用。

### copy +16

| 新增或减少的 copy | 数量 | 来源 |
|---|---|---|
| `u32[245760,1,16]` | +4 | pack：rope cache 拆成 4 个字节带后再合成 word（`pack_tokens`） |
| `u8[245760,1,16]` | +4 | unpack：rope word 拆回 4 个字节带后 stack |
| `f8e4m3fn[240,1024,64]` | +1 | unpack：rope 输出转成逻辑布局 |
| `f8e4m3fn[8,8,240,1024]` | +1 | unpack：rope 输出的中间重排 |
| `s32[1024,2048]` | +1 | 空行哑元：topk 经 DUS 后的拷贝 |
| `s32[1024,1]` | +7 | incumbent 内部取 topk 列和页表索引。Arm 0 里这些是融合在 fusion 里的 `s32[1024,1]{0,1:T(1,128)}`，候选的 topk 来自 DUS，布局变成 `{1,0:T(8,128)}`，XLA 改成了单独的 copy。每个约 4 KiB |
| `u32[240,1024,128]`、`u32[240,128,128]` | −2 | Arm 0 把入参 cache 拷贝到输出（入参没有 donate）；候选的 u32 cache 由 pack fusion 直接生成，不需要这次拷贝 |

合计 +18 −2 = +16。q_pe、kv_c_normed 入参的拷贝两边都有，只是 op_name 不同（`a[1]`、`a[2]`）。

### fusion +14

| 新增 fusion | 来源 |
|---|---|
| `bitcast-convert_convert_fusion` u32[240,1024,512]、`.1` u32[240,1024,64] | pack：fp8 → u8 → u32 |
| `fusion.45` u32[245760,1,128] 元组、`or_or_fusion` u32[245760,1,128] | pack nope：切 4 个字节带、移位后 OR |
| `fusion.46` u32[245760,1,16] 元组、`or_bitcast_fusion` u32[245760,16] | pack rope |
| `fusion.7` u8[245760,1,128]、`add_bitcast-convert_fusion` f8[245760,4,128] | unpack nope：拆字节带、stack、bitcast 回 fp8 |
| `fusion.11` u8[245760,1,16]、`add_bitcast-convert_fusion.1` f8[245760,4,16] | unpack rope |
| `compare_reduce_fusion` pred[1024]、`compare_reduce_fusion.10` pred[] | 空行掩码 `~(topk >= 0).any(-1)` |
| `slice_select_fusion` bf16[1024,64,512] | 输出切到 512 维并把空行置零（替代 Arm 0 的 slice） |
| s32[1024] 索引 fusion +2；s32[1024,1] fusion 2 → 1 | incumbent 内部的索引计算因 topk 布局变化重新融合 |

fusion 数在 Arm 0 和候选之间不能逐个配对，因为 XLA 的融合边界会随布局变化。上面按 shape 对照后，每个新增 fusion 都能在 solution.py 中找到对应的源码。

### reshape +5

pack/unpack 里的 `reshape(P*ps, …)`、`reshape(spec.shape)` 和 `reshape(logical_shape)`。没有逐个配对到源码行，只核对了它们都出现在 `jit(_forward)` 的 pack/unpack 范围内。

### 对 kernel-initial 报告的一处更正

kernel-initial README 写的是“目标 shape 下补齐全部是空操作”。T 和 K 的补齐确实被编译掉了，但下面几项在目标 shape 下仍然编译进程序，并且每次调用都执行：空行掩码 reduce、topk 上的 DUS 加 copy（8 MiB）、输出 select。数值上它们不改变结果，但它们是真实存在的 glue。这些已经计入上面的 glue 成本，也不计入优化目标口径。

## LLO 审计（`llo_audit.py`）

候选目标 shape 用 `--baseline` 的方式审计：同名 `*-final_bundles.txt` 和 Arm 0 配对比较，名字只在候选中出现的程序单独审计。

| 配置 | 程序数 | bundles | spill | V2V DMA | hard_redlines |
|---|---|---|---|---|---|
| Arm 0 目标 | 65 | 52864 | 34292 | 0 | 无 |
| 候选目标 | 91 | 99171 | 34260 | 0 | 无 |
| single_fresh | 80 | 8238 | 10 | 0 | 无 |
| multi_seq_chunked | 84 | 10519 | 40 | 0 | 无 |
| empty_rows | 84 | 8850 | 10 | 0 | 无 |
| page_size_1024_chunk | 78 | 33982 | 2767 | 0 | 无 |

候选比 Arm 0 多出 46247 bundles：65 个只在候选中出现的程序合计 55113 bundles、8 spill，减去 Arm 0 独有的 39 个程序。只在候选中出现的程序全部是 pack/unpack、空行处理和布局 copy。最大的几个是：

- `copy.92`：8215 bundles，rope 输出的布局拷贝；
- `fusion.45`：4103 bundles，pack nope 切带；
- `fusion.7` 和 `fusion.11`：各约 3790 bundles，unpack nope 和 rope。

这些都是单次遍历 cache 的逐元素程序。

advisories（不阻断门禁）：

| advisory | 出现位置 | 说明 |
|---|---|---|
| `VREG_SPILL_PRESENT` | 候选目标 3 个程序 | MLA kernel 34066，和 Arm 0 相同；`fusion.6.q_hbm_ref` 186，和 Arm 0 相同；新增 `reshape.830` 8 |
| `SERIAL_DMA_WAIT_PATTERN` | 2 个程序 | MLA kernel 和 TLP，Arm 0 同样有 |
| `STEADY_BOUNDS_CHECK_TRAP` | 1 个程序 | TLP，Arm 0 同样有 |
| `HIGH_RELAYOUT_OVERHEAD` | 17 个程序，Arm 0 是 6 个 | 新增的来自 pack/unpack 的拆带、stack 和布局 copy |
| `NON_ISOMORPHIC_LOOP_STRUCTURE`、`STEADY_STATE_BRANCH_INCREASE` | 各 4 个程序 | TLP、`dynamic-update-slice.2`、`or_bitcast_fusion`、`or_or_fusion` 与 Arm 0 的同名程序比较。同名程序在两边对应的是不同的 op，所以这是比较口径造成的，不说明 incumbent 的循环有变化 |
| `HIGH_PREDICATION_OVERHEAD` | 3 个小用例各 1 个 | 补齐分支的 select |

## 资源

| 项 | Arm 0 目标 | 候选目标 | 来源 |
|---|---|---|---|
| HBM 参数 | 226039296 B | 226039296 B | `compiled.memory_analysis()` |
| HBM 输出 | 208666656 B | 208666656 B | 同上 |
| HBM 临时 | 1440488512 B | 2214794528 B | 同上，+774 MB 是 pack/unpack 中间量 |
| HBM 峰值 | 1869218848 B | 2482636832 B | 同上 |
| 生成代码 | 30.4 MB | 33.7 MB | 同上 |
| VMEM 占用 | 未验证 | 未验证 | 编译后 HLO 的 `estimated_scoped_vmem_bytes` 全部是 0，LLO allocation dump 里 VMEM 的 size 字段是占位值 `0xffffffffffffffff`，都不能当作占用 |
| VMEM 上限 | 104857600 B | 104857600 B | 源码 `kernels/mla/sparse/kernel.py:29 DEFAULT_VMEM_LIMIT_BYTES`；没有从编译产物读出 |
| SparseCore 暂存 | `AllocateBuffer` × 2，scoped 32 MiB | 同左 | Arm 0 冻结时的编译后 HLO |

## 12 项实现能力审计

候选原样调用 incumbent，没有新的 kernel 设计。下表的“证据”是候选与 Arm 0 的编译对照，“不适用”的理由都是 incumbent 内部没有改动。

| # | 项 | 结论 | 证据 / 理由 |
|---|---|---|---|
| 1 | 数据流轴与 tiling 对齐，填充计入成本 | 不适用于 incumbent；glue 的补齐已计价 | incumbent 的 chunk 64 和 topk 宽度没改。T/K 补齐在目标 shape 下被编译掉；小用例的补齐开销见上表 |
| 2 | 输入多缓冲 | 不适用 | incumbent 内部的缓冲没改，MLA kernel LLO 与 Arm 0 相同 |
| 3 | 输出多缓冲与 drain | 不适用 | 同上 |
| 4 | 异步操作早提交、晚等待 | 不适用 | 同上；`SERIAL_DMA_WAIT_PATTERN` 在 Arm 0 已存在 |
| 5 | steady 基本块不被分支打断 | 不适用 | incumbent 没改；新增的 TLP 分支 advisory 来自 glue 程序 |
| 6 | 短循环展开与 spill 计价 | 不适用 | MLA kernel 的 spill 34066 与 Arm 0 相同 |
| 7 | 独立 MXU 累加器 | 不适用 | incumbent 没改 |
| 8 | VPU/EUP/XLU 与 MXU 重叠 | 不适用 | incumbent 没改 |
| 9 | layout、pack/unpack 计价 | 已计价 | pack/unpack 和空行处理新增 65 个 LLO 程序，合计 55113 bundles，HBM 临时 +774 MB；kernel-initial 目标用例 wall clock 比 Arm 0 多约 3.3 ms。这部分不计入优化目标 |
| 10 | VMEM/SMEM、寄存器峰值 | 部分验证 | HBM 峰值 2.48 GB，有编译证据；VMEM 占用未验证 |
| 11 | 源码期望在 LLO 中成立，硬红线清零 | 通过 | 6 个配置都没有 hard_redline，V2V DMA 为 0；ENTRY glue 逐条解释见上文 |
| 12 | 跨调用预取与生产一致 | 交给设备复核 | 候选没有引入跨调用预取。Arm 0 冻结计时的 M 循环是否受益于跨调用驻留，属于 kernel-eval-freeze 的口径，静态编译不能证明，交给 `kernel-perf-diagnosis` |

## 执行环境与命令

- Falcon：`exp-lcs9b3nil8` / `art-rjbry0bj20` / `job-iklwgnluq4`，cluster `gke-tpu-train-us-central1-2-prod`，group `infra/falcon-ai-infra`，v7x 2x2x1，单 TC `jax.devices()[0]`（TPU7x），2026-12-10 22:54–23:01，SUCCEEDED。
- 镜像 `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`；jax 0.12.0、jaxlib 0.12.0、libtpu 0.0.50、torch-tpu 0.2.0、numpy 2.3.5、ml_dtypes 0.7.0。
- 框架：job 内下载 vllm-torchtpu `5d6a8c6e7ac05334acb87df40d0d639b050dfef5` 的源码 tarball，通过 `PYTHONPATH` 加载。
- 每个配置在独立子进程中编译，父进程不 import jax。子进程设置：

```bash
LIBTPU_INIT_ARGS="--xla_jf_dump_to=$D/llo --xla_jf_dump_hlo_text=true --xla_jf_dump_llo_text=true \
  --xla_jf_emit_annotations=true --xla_mosaic_dump_to=$D/mosaic --xla_mosaic_enable_llo_source_annotations=true"
XLA_FLAGS="--xla_dump_to=$D/hlo --xla_dump_hlo_as_text=true"
JAX_ENABLE_COMPILATION_CACHE=false
```

- 驱动：`python3 aot.py --out $ARTIFACT_LOCAL_DIR`（sha256 `379d6f2b…`）。审计时调用 `llo_audit.audit_llo_files(cand, baseline_path=base)`。
- artifact 内容：`aot_result.json`（sha256 `b809f3d20ce92b34a2235993032004b95c7afda90fb77bce20a3c31675365a1e`，已下载核对）、每个配置的 `dump_<cfg>.tgz`（HLO、LLO、mosaic dump）、`llo_audit*/` 下逐程序的 JSON、`framework_SHA256SUMS`、`versions.json`、`pip-freeze.txt`、`SHA256SUMS.artifact`。

## 未验证项

- VMEM 实际占用：编译产物里没有可用的数字，上表的上限来自源码。
- reshape +5 只核对到 pack/unpack 范围，没有逐个对应到源码行。
- `NON_ISOMORPHIC_LOOP_STRUCTURE` 是同名程序不同 op 造成的，没有手工逐个打开 dump 确认。
- 跨调用预取（第 12 项）交给设备复核。
- 没有使用 BundleHop 回放，静态 bundle 数不代表时间。

## Falcon

| 用途 | exp | artifact | 状态 |
|---|---|---|---|
| AOT 编译审计 v1（审计脚本 mkdir bug，编译部分成功） | `exp-vcuwer0ezk` | `art-w7f9f1jxv0` | FAILED |
| AOT 编译审计 v1b（父节点批准重提） | `exp-lcs9b3nil8` | `art-rjbry0bj20` | SUCCEEDED |
| 下载 aot_result.json 的 helper | `exp-u6ae75spdu` | — | 下载完成后 abort；pod/lease 仍在（job-pm8wf1s3lr），没有 delete |
