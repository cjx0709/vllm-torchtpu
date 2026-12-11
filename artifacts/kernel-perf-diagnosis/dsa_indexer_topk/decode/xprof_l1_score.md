# L1 Kernel XProf Performance Diagnosis

## Executive Summary

- **Quadrant**: `non_mxu_bottleneck` — Quadrant 3: Non-MXU Compute / Issue Bottleneck (VALU / XLU / Spill / Scalar)
- **Confidence**: `medium`
- **Measured Latency**: 76.50 us (source: `cli_override`)
- **Roofline Lower Bound**: N/A (efficiency: N/A, gap: N/A)
- **Effective MFU**: N/A
- **MXU Activity**: active=42.26% (`100 - BUSY_0`), dual-busy=16.88% (`BUSY_2`), sync-wait=7.77%
- **L2 BundleHop**: `RECOMMENDED` — Macro sync starvation and spatial waste are ruled out, but MXU is idle while non-MXU units (VALU/XLU/VREG spill/scalar) dominate. Use L2 BundleHop for 1-cycle instruction co-issue and stall attribution.

> Both COUNT_MXU_BUSY_2 (16.9%) and COUNT_SYNC_WAIT (7.8%) are low. Execution is bottlenecked outside the MXU and HBM sync path — typically VALU, XLU cross-lane ops, VREG spill/fill traffic, or scalar issue overhead.

## Device Timing & Benchmark Context

- **Plane**: `/device:TPU:0` (counter lines merged: `3`, matched windows: `16`)
- **Target XLA Op**: `pattern:fp8_paged_mqa_logits` (count=16, p50=76.36 us, p90=77.04 us, mean=76.52 us)

## TensorCore 1 us Hardware Counters

> **Semantics**: COUNT_MXU_BUSY_0/1/2 (indices 56/57/58) are the cycle-share histogram of simultaneously busy MXUs (0, 1, or 2 active), not per-MXU utilization. mxu_active_pct = 100 - COUNT_MXU_BUSY_0; mxu_dual_busy_pct = COUNT_MXU_BUSY_2.

| Metric | Mean (%) | P50 (%) |
| :--- | ---: | ---: |
| `COUNT_MXU_BUSY_0` (0 MXUs busy / idle) | 57.74 | — |
| `COUNT_MXU_BUSY_1` (1 MXU busy) | 16.34 | — |
| `COUNT_MXU_BUSY_2` (2 MXUs busy) | 16.88 | 18.35 |
| Derived `mxu_active_pct` (`100 - BUSY_0`) | 42.26 | 43.58 |
| `COUNT_SYNC_WAIT` | 7.77 | 0.00 |
| `COUNT_SCALAR_ISSUE` | 75.83 | — |
| `VALU` total (`COUNT_VECTOR_ALU_INSTRUCTION_*`) | 155.64 | — |
| `VLD` total (`COUNT_VLD_INSTRUCTION_*`) | 42.65 | — |
| `VST` (`COUNT_VST_INSTRUCTION`) | 9.65 | — |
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
