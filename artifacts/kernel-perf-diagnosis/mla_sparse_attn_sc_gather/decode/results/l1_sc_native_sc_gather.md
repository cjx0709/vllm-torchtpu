# L1 Kernel XProf Performance Diagnosis

## Executive Summary

- **Quadrant**: `non_mxu_bottleneck` — Quadrant 3: Non-MXU Compute / Issue Bottleneck (VALU / XLU / Spill / Scalar)
- **Confidence**: `low`
- **Measured Latency**: 0.08 us (source: `xprof_op_p50`)
- **Roofline Lower Bound**: N/A (efficiency: N/A, gap: N/A)
- **Effective MFU**: N/A
- **MXU Activity**: active=0.00% (`100 - BUSY_0`), dual-busy=0.00% (`BUSY_2`), sync-wait=N/A
- **L2 BundleHop**: `RECOMMENDED` — Macro sync starvation and spatial waste are ruled out, but MXU is idle while non-MXU units (VALU/XLU/VREG spill/scalar) dominate. Use L2 BundleHop for 1-cycle instruction co-issue and stall attribution.

> COUNT_MXU_BUSY_2 is low (0.0%) and COUNT_SYNC_WAIT was not sampled (N/A). Tentatively classified as non-MXU bottleneck; re-capture with tpu_enable_kernel_profiling=True (24-counter preset) to verify COUNT_SYNC_WAIT and distinguish HBM/sync starvation (Quadrant 2) from VALU/XLU/spill/scalar bottlenecks.

## Device Timing & Benchmark Context

- **Plane**: `/device:TPU:0` (counter lines merged: `3`, matched windows: `48`)
- **Target XLA Op**: `pattern:sc_native_sc_gather` (count=48, p50=0.08 us, p90=89.66 us, mean=29.69 us)

## TensorCore 1 us Hardware Counters

> **Semantics**: COUNT_MXU_BUSY_0/1/2 (indices 56/57/58) are the cycle-share histogram of simultaneously busy MXUs (0, 1, or 2 active), not per-MXU utilization. mxu_active_pct = 100 - COUNT_MXU_BUSY_0; mxu_dual_busy_pct = COUNT_MXU_BUSY_2.

| Metric | Mean (%) | P50 (%) |
| :--- | ---: | ---: |
| `COUNT_MXU_BUSY_0` (0 MXUs busy / idle) | 100.28 | — |
| `COUNT_MXU_BUSY_1` (1 MXU busy) | 0.00 | — |
| `COUNT_MXU_BUSY_2` (2 MXUs busy) | 0.00 | 0.00 |
| Derived `mxu_active_pct` (`100 - BUSY_0`) | 0.00 | 0.00 |
| `COUNT_SYNC_WAIT` | N/A | N/A |
| `COUNT_SCALAR_ISSUE` | 0.35 | — |
| `VALU` total (`COUNT_VECTOR_ALU_INSTRUCTION_*`) | N/A | — |
| `VLD` total (`COUNT_VLD_INSTRUCTION_*`) | N/A | — |
| `VST` (`COUNT_VST_INSTRUCTION`) | N/A | — |
| `XLU` busy (`BUSY_1 + BUSY_2`) | N/A | — |
| `EUP` (`COUNT_EUP_INSTRUCTION`) | N/A | — |

## Recommended Actions

1. Re-capture a short window with tpu_enable_kernel_profiling=True (without explicit indices) to collect COUNT_SYNC_WAIT, VALU, VLD/VST, XLU, and EUP counters.
2. Check LLO static profile for VREG spills (vld/vst #allocation*_spill), vdelay+XLU, or bounds-check traps.
3. Optimize vectorization / spatial tiling to increase MXU-to-VALU co-issue overlap.

## LLO Static Anti-Pattern Audit

- **Status**: `not_requested` — No LLO final_bundles.txt input provided.

## Optional `xprof >= 2.24` Plugin

- **Available**: `False` (version: `None`, status: `disabled`)
- **Note**: xprof CLI plugin disabled by caller.

## L2 BundleHop Trigger Assessment

- **Recommend L2 BundleHop**: `True`
- **Macro Bottlenecks Cleared**: `True`
- **Rationale**: Macro sync starvation and spatial waste are ruled out, but MXU is idle while non-MXU units (VALU/XLU/VREG spill/scalar) dominate. Use L2 BundleHop for 1-cycle instruction co-issue and stall attribution.
