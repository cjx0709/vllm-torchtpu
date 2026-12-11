# L1 Kernel XProf Performance Diagnosis

## Executive Summary

- **Quadrant**: `starved_sync_hbm` — Quadrant 2: Time-Starved (HBM Bandwidth / DMA / Sync Stall)
- **Confidence**: `medium`
- **Measured Latency**: 0.05 us (source: `xprof_op_p50`)
- **Roofline Lower Bound**: N/A (efficiency: N/A, gap: N/A)
- **Effective MFU**: N/A
- **MXU Activity**: active=0.00% (`100 - BUSY_0`), dual-busy=0.00% (`BUSY_2`), sync-wait=99.56%
- **L2 BundleHop**: `NOT_RECOMMENDED` — Do not escalate to L2 BundleHop yet: fix the macro bottleneck(s) identified at L1 first, then re-measure.

> COUNT_MXU_BUSY_2 is low (0.0%) while COUNT_SYNC_WAIT is high (99.6% >= 30%). TensorCore execution is starved waiting on HBM memory bandwidth, DMA transfers, or synchronization barriers.

## Device Timing & Benchmark Context

- **Plane**: `/device:TPU:0` (counter lines merged: `3`, matched windows: `16`)
- **Target XLA Op**: `pattern:streaming_topk` (count=16, p50=0.05 us, p90=0.96 us, mean=20.53 us)

## TensorCore 1 us Hardware Counters

> **Semantics**: COUNT_MXU_BUSY_0/1/2 (indices 56/57/58) are the cycle-share histogram of simultaneously busy MXUs (0, 1, or 2 active), not per-MXU utilization. mxu_active_pct = 100 - COUNT_MXU_BUSY_0; mxu_dual_busy_pct = COUNT_MXU_BUSY_2.

| Metric | Mean (%) | P50 (%) |
| :--- | ---: | ---: |
| `COUNT_MXU_BUSY_0` (0 MXUs busy / idle) | 100.19 | — |
| `COUNT_MXU_BUSY_1` (1 MXU busy) | 0.00 | — |
| `COUNT_MXU_BUSY_2` (2 MXUs busy) | 0.00 | 0.00 |
| Derived `mxu_active_pct` (`100 - BUSY_0`) | 0.00 | 0.00 |
| `COUNT_SYNC_WAIT` | 99.56 | 100.00 |
| `COUNT_SCALAR_ISSUE` | 0.38 | — |
| `VALU` total (`COUNT_VECTOR_ALU_INSTRUCTION_*`) | 0.10 | — |
| `VLD` total (`COUNT_VLD_INSTRUCTION_*`) | 0.20 | — |
| `VST` (`COUNT_VST_INSTRUCTION`) | 0.11 | — |
| `XLU` busy (`BUSY_1 + BUSY_2`) | 0.00 | — |
| `EUP` (`COUNT_EUP_INSTRUCTION`) | 0.00 | — |

## Recommended Actions

1. Check arithmetic intensity and HBM traffic against hlo-roofline HBM lower bound.
2. Increase tile reuse / double-buffering (pipelined prefetch) to hide DMA latency behind compute.
3. Inspect LLO for VMEM->VMEM DMA redlines or mid-loop dma.done.wait serialization.

## LLO Static Anti-Pattern Audit

- **Status**: `not_requested` — No LLO final_bundles.txt input provided.

## Optional `xprof >= 2.24` Plugin

- **Available**: `False` (version: `None`, status: `disabled`)
- **Note**: xprof CLI plugin disabled by caller.

## L2 BundleHop Trigger Assessment

- **Recommend L2 BundleHop**: `False`
- **Macro Bottlenecks Cleared**: `False`
- **Rationale**: Do not escalate to L2 BundleHop yet: fix the macro bottleneck(s) identified at L1 first, then re-measure.
- **Macro Blockers**:
  - Macro sync/HBM starvation (COUNT_SYNC_WAIT=99.6% >= 60%)
