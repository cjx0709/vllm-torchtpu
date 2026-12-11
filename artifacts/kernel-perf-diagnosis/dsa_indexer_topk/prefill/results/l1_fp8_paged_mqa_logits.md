# L1 Kernel XProf Performance Diagnosis

## Executive Summary

- **Quadrant**: `non_mxu_bottleneck` — Quadrant 3: Non-MXU Compute / Issue Bottleneck (VALU / XLU / Spill / Scalar)
- **Confidence**: `medium`
- **Measured Latency**: 214.76 us (source: `xprof_op_p50`)
- **Roofline Lower Bound**: N/A (efficiency: N/A, gap: N/A)
- **Effective MFU**: N/A
- **MXU Activity**: active=57.35% (`100 - BUSY_0`), dual-busy=21.16% (`BUSY_2`), sync-wait=1.81%
- **L2 BundleHop**: `RECOMMENDED` — Macro sync starvation and spatial waste are ruled out, but MXU is idle while non-MXU units (VALU/XLU/VREG spill/scalar) dominate. Use L2 BundleHop for 1-cycle instruction co-issue and stall attribution.

> Both COUNT_MXU_BUSY_2 (21.2%) and COUNT_SYNC_WAIT (1.8%) are low. Execution is bottlenecked outside the MXU and HBM sync path — typically VALU, XLU cross-lane ops, VREG spill/fill traffic, or scalar issue overhead.

## Device Timing & Benchmark Context

- **Plane**: `/device:TPU:0` (counter lines merged: `3`, matched windows: `8`)
- **Target XLA Op**: `pattern:fp8_paged_mqa_logits` (count=8, p50=214.76 us, p90=433.37 us, mean=216.21 us)

## TensorCore 1 us Hardware Counters

> **Semantics**: COUNT_MXU_BUSY_0/1/2 (indices 56/57/58) are the cycle-share histogram of simultaneously busy MXUs (0, 1, or 2 active), not per-MXU utilization. mxu_active_pct = 100 - COUNT_MXU_BUSY_0; mxu_dual_busy_pct = COUNT_MXU_BUSY_2.

| Metric | Mean (%) | P50 (%) |
| :--- | ---: | ---: |
| `COUNT_MXU_BUSY_0` (0 MXUs busy / idle) | 42.65 | — |
| `COUNT_MXU_BUSY_1` (1 MXU busy) | 21.89 | — |
| `COUNT_MXU_BUSY_2` (2 MXUs busy) | 21.16 | 23.03 |
| Derived `mxu_active_pct` (`100 - BUSY_0`) | 57.35 | 61.53 |
| `COUNT_SYNC_WAIT` | 1.81 | 0.00 |
| `COUNT_SCALAR_ISSUE` | 79.72 | — |
| `VALU` total (`COUNT_VECTOR_ALU_INSTRUCTION_*`) | 187.20 | — |
| `VLD` total (`COUNT_VLD_INSTRUCTION_*`) | 48.21 | — |
| `VST` (`COUNT_VST_INSTRUCTION`) | 8.69 | — |
| `XLU` busy (`BUSY_1 + BUSY_2`) | 0.00 | — |
| `EUP` (`COUNT_EUP_INSTRUCTION`) | 0.00 | — |

## Recommended Actions

1. Inspect TC counters for VALU, VLD/VST, XLU, EUP, and COUNT_SCALAR_ISSUE hotspots.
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
