# L1 Kernel XProf Performance Diagnosis

## Executive Summary

- **Quadrant**: `starved_sync_hbm` — Quadrant 2: Time-Starved (HBM Bandwidth / DMA / Sync Stall)
- **Confidence**: `medium`
- **Measured Latency**: 1154.46 us (source: `xprof_op_p50`)
- **Roofline Lower Bound**: N/A (efficiency: N/A, gap: N/A)
- **Effective MFU**: N/A
- **MXU Activity**: active=19.52% (`100 - BUSY_0`), dual-busy=7.92% (`BUSY_2`), sync-wait=55.40%
- **L2 BundleHop**: `RECOMMENDED` — Moderate sync wait (< 60%) with no LLO hard redlines. Use L2 BundleHop to inspect exact DMA-to-compute overlap and dma.done.wait placement.

> COUNT_MXU_BUSY_2 is low (7.9%) while COUNT_SYNC_WAIT is high (55.4% >= 30%). TensorCore execution is starved waiting on HBM memory bandwidth, DMA transfers, or synchronization barriers.

## Device Timing & Benchmark Context

- **Plane**: `/device:TPU:0` (counter lines merged: `3`, matched windows: `2`)
- **Target XLA Op**: `while.14` (count=2, p50=1154.46 us, p90=1163.28 us, mean=1154.46 us)

## TensorCore 1 us Hardware Counters

> **Semantics**: COUNT_MXU_BUSY_0/1/2 (indices 56/57/58) are the cycle-share histogram of simultaneously busy MXUs (0, 1, or 2 active), not per-MXU utilization. mxu_active_pct = 100 - COUNT_MXU_BUSY_0; mxu_dual_busy_pct = COUNT_MXU_BUSY_2.

| Metric | Mean (%) | P50 (%) |
| :--- | ---: | ---: |
| `COUNT_MXU_BUSY_0` (0 MXUs busy / idle) | 80.48 | — |
| `COUNT_MXU_BUSY_1` (1 MXU busy) | 7.67 | — |
| `COUNT_MXU_BUSY_2` (2 MXUs busy) | 7.92 | 0.00 |
| Derived `mxu_active_pct` (`100 - BUSY_0`) | 19.52 | 0.05 |
| `COUNT_SYNC_WAIT` | 55.40 | 91.10 |
| `COUNT_SCALAR_ISSUE` | 36.53 | — |
| `VALU` total (`COUNT_VECTOR_ALU_INSTRUCTION_*`) | 73.49 | — |
| `VLD` total (`COUNT_VLD_INSTRUCTION_*`) | 20.44 | — |
| `VST` (`COUNT_VST_INSTRUCTION`) | 4.74 | — |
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

- **Recommend L2 BundleHop**: `True`
- **Macro Bottlenecks Cleared**: `True`
- **Rationale**: Moderate sync wait (< 60%) with no LLO hard redlines. Use L2 BundleHop to inspect exact DMA-to-compute overlap and dma.done.wait placement.
