# L1 Kernel XProf Performance Diagnosis

## Executive Summary

- **Quadrant**: `non_mxu_bottleneck` — Quadrant 3: Non-MXU Compute / Issue Bottleneck (VALU / XLU / Spill / Scalar)
- **Confidence**: `low`
- **Measured Latency**: 63.45 us (source: `xprof_op_p50`)
- **Roofline Lower Bound**: N/A (efficiency: N/A, gap: N/A)
- **Effective MFU**: N/A
- **MXU Activity**: active=39.87% (`100 - BUSY_0`), dual-busy=26.35% (`BUSY_2`), sync-wait=N/A
- **L2 BundleHop**: `RECOMMENDED` — Macro sync starvation and spatial waste are ruled out, but MXU is idle while non-MXU units (VALU/XLU/VREG spill/scalar) dominate. Use L2 BundleHop for 1-cycle instruction co-issue and stall attribution.

> COUNT_MXU_BUSY_2 is low (26.4%) and COUNT_SYNC_WAIT was not sampled (N/A). Tentatively classified as non-MXU bottleneck; re-capture with tpu_enable_kernel_profiling=True (24-counter preset) to verify COUNT_SYNC_WAIT and distinguish HBM/sync starvation (Quadrant 2) from VALU/XLU/spill/scalar bottlenecks.

## Device Timing & Benchmark Context

- **Plane**: `/device:TPU:0` (counter lines merged: `3`, matched windows: `16`)
- **Target XLA Op**: `pattern:MLA-sparsecore` (count=16, p50=63.45 us, p90=63.73 us, mean=63.49 us)

## TensorCore 1 us Hardware Counters

> **Semantics**: COUNT_MXU_BUSY_0/1/2 (indices 56/57/58) are the cycle-share histogram of simultaneously busy MXUs (0, 1, or 2 active), not per-MXU utilization. mxu_active_pct = 100 - COUNT_MXU_BUSY_0; mxu_dual_busy_pct = COUNT_MXU_BUSY_2.

| Metric | Mean (%) | P50 (%) |
| :--- | ---: | ---: |
| `COUNT_MXU_BUSY_0` (0 MXUs busy / idle) | 60.13 | — |
| `COUNT_MXU_BUSY_1` (1 MXU busy) | 7.52 | — |
| `COUNT_MXU_BUSY_2` (2 MXUs busy) | 26.35 | 31.75 |
| Derived `mxu_active_pct` (`100 - BUSY_0`) | 39.87 | 47.90 |
| `COUNT_SYNC_WAIT` | N/A | N/A |
| `COUNT_SCALAR_ISSUE` | 67.47 | — |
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
