#!/usr/bin/env python3
"""Static LLO bundle scanner and deterministic anti-pattern linter.

Parses libtpu LLO packed bundle dumps (e.g. `*-final_bundles.txt` or
`*-packed-bundles-post-ra.txt`) with pure Python (stdlib only, no side effects)
so both `kernel-aot-gate` and Phase 2 `kernel_xprof_report` can import and reuse
the same static profile & lint primitives.

Rule tiers:
- `hard_redline` (`blocking=True`): purely mechanical, low-false-positive LLO
  defects that should fail `kernel-aot-gate` unless explicitly justified
  (e.g. `VMEM_TO_VMEM_DMA`).
- `advisory` (`blocking=False`): deterministic facts or scheduling heuristics
  emitted strictly as non-blocking diagnostic telemetry for
  `kernel-perf-diagnosis` / `kernel_xprof_report` (e.g. VREG spills,
  non-isomorphic loop structure vs baseline, MXU/VALU co-issue drops,
  steady-state branch or bounds-check increases, `vdelay` with XLU).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import sys
from typing import Any, Literal

__all__ = [
    "LloStaticProfile",
    "LloAuditMetrics",
    "LintFinding",
    "LloComparisonResult",
    "LloAuditReport",
    "scan_llo_bundles",
    "parse_llo_bundles",
    "lint_llo_profile",
    "compare_llo_profiles",
    "compare_metrics",
    "audit_llo_text",
    "audit_file",
    "audit_llo_files",
    "main",
]

# Matches a packed bundle line in libtpu LLO dumps, e.g.:
#   0x2bb LB: > { op1 ;; op2 } /* Start region 445 */
#   0x137c   :  { op1 ;; op2 }
#        0   :  { ... }
_BUNDLE_LINE_RE = re.compile(
    r"^\s*(?:0x[0-9a-fA-F]+|\d+)\s*"
    r"(?P<tag>LH|LB|LE|PB|PF|CT)?\s*:\s*"
    r"(?P<depth>>*)\s*\{(?P<body>.*)\}"
)

_COMMENT_RE = re.compile(r"/\*.*?\*/")
_SPILL_ALLOC_RE = re.compile(r"#(allocation\d+_spill)\b")
_OP_SPILL_VLD_RE = re.compile(r"\bvld\b[^;]*#allocation\d+_spill\b")
_OP_SPILL_VST_RE = re.compile(r"\bvst\b[^;]*#allocation\d+_spill\b")
_OP_SBR_RE = re.compile(r"\bsbr(?:\.[a-z0-9_]+)?\b")
_OP_DMA_WAIT_RE = re.compile(r"\bdma\.done\.wait\b")
_OP_DMA_RE = re.compile(r"\bdma\.(?!done\.wait\b)[a-z0-9_.]*\b")
_OP_DMA_VMEM_TO_VMEM_RE = re.compile(r"\bdma\.vmem_to_vmem\b")
_COMMENT_VMEM_TO_VMEM_RE = re.compile(r"/\*\s*vmem[-_]to[-_]vmem\s*\*/")
_VMEM_ADDR_RE = re.compile(r"\[vmem:")
_OP_SHALT_ERR_RE = re.compile(r"\bshalt\.err\b")
_OP_VDELAY_RE = re.compile(r"\bvdelay\b")
_OP_MXU_RE = re.compile(r"\b(?:vmatmul\d*|vmatpush\d*|vmatprep\d*|vlgmr|vllmr)\b")
_OP_XLU_RE = re.compile(
    r"\b(?:v(?:add|max|min|mul)\.xlane|vxpose|vrot\.xlane|vperm\.xlane|"
    r"vcompress|vexpand|vmatpush\d*\.xpose)\b"
)
_OP_EUP_RE = re.compile(
    r"\b(?:vpow2|vrcp|vrecip|vrsqrt|vtanh|vexp|vlog|vsigmoid|vsin|vcos)\b"
)
# Vector ALU compute ops (excludes vld/vst/vmov/vpop/vpush/vmat*/vtrace/vsync*/vlaneseq/vsetiar).
_OP_VALU_RE = re.compile(
    r"\b(?:vadd|vsub|vmul|vmac|vsel|vcmp|vpack|vunpack|vcvt|vpow2|"
    r"vshrl|vshll|vshra|vand|vor|vxor|vmax|vmaxabs|vmin|vrcp|vrecip|vrsqrt|"
    r"vtanh|vexp|vlog|vabs|vneg|vrot|vperm|vmerge|vround|vfloor|vceil|vcombine)\b"
)
# Layout / lane-shuffle ops (excludes vpack/vunpack used by FP4/FP8 dequantization;
# high share signals upstream tensor layout mismatch).
_OP_RELAYOUT_RE = re.compile(
    r"\b(?:vrot(?:\.[a-z0-9_]+)?|vperm(?:\.[a-z0-9_]+)?|vcombine(?:\.[a-z0-9_]+)?|"
    r"vxpose(?:\.[a-z0-9_]+)?|vcompress(?:\.[a-z0-9_]+)?|vexpand(?:\.[a-z0-9_]+)?|"
    r"vmatpush\d*\.xpose)\b"
)
# Scalar ALU / control / memory ops.
_OP_SCALAR_RE = re.compile(
    r"\b(?:sadd|ssub|smul|scmp|sand|sor|sxor|sshl|sshr|smov|sphi|sbr|sdelay|sld|sst|sselect)"
    r"(?:\.[a-z0-9_]+)?\b"
)
# Vector load/store ops (including spill/fill traffic) for VLD/VST slot utilization.
_OP_VLD_RE = re.compile(r"\bvld(?:\.[a-z0-9_]+)?\b")
_OP_VST_RE = re.compile(r"\bvst(?:\.[a-z0-9_]+)?\b")
# Predicated non-branch / non-trap ops (If-Conversion pathology #5):
# libtpu LLO writes `(!%p95073_p9)` / `(%p12_p1)`, older syntax `@p0` / `@!p0`.
_OP_PREDICATED_RE = re.compile(r"(?:\(!?%p\d+(?:_p\d+)?\)|@!?p\d+)")

# TPU v7x TensorCore static issue slot widths per bundle.
V7X_SLOT_WIDTHS: dict[str, int] = {
    "valu": 4,
    "vld": 2,
    "vst": 2,
    "mxu": 2,
    "xlu": 1,
    "eup": 1,
    "salu": 2,
}
_SERIAL_DMA_WAIT_WINDOW = 12

FindingTier = Literal["hard_redline", "advisory"]
FindingSeverity = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class LloStaticProfile:
    """Pure static profile extracted from a packed LLO bundle dump."""

    path: str
    bundles_total: int
    steady_bundles: int
    max_loop_depth: int
    loop_header_markers: int
    loop_body_markers: int
    predicated_fallthrough_pf: int
    branch_sbr_total: int
    steady_branch_sbr: int
    spill_vld: int
    spill_vst: int
    spill_total: int
    steady_spill_total: int
    unique_spill_allocs: int
    mxu_bundles: int
    valu_bundles: int
    xlu_bundles: int
    eup_bundles: int
    dma_bundles: int
    mxu_valu_coissue_bundles: int
    mxu_valu_coissue_ratio: float
    steady_mxu_bundles: int
    steady_valu_bundles: int
    steady_mxu_valu_coissue_bundles: int
    steady_mxu_valu_coissue_ratio: float
    dma_wait_count: int
    steady_dma_wait_count: int
    vmem_to_vmem_dma_count: int
    shalt_err_count: int
    steady_shalt_err_count: int
    vdelay_count: int
    steady_vdelay_count: int
    scalar_bundles: int = 0
    mxu_ops: int = 0
    valu_ops: int = 0
    xlu_ops: int = 0
    eup_ops: int = 0
    dma_ops: int = 0
    scalar_ops: int = 0
    relayout_ops: int = 0
    steady_mxu_ops: int = 0
    steady_valu_ops: int = 0
    steady_xlu_ops: int = 0
    steady_eup_ops: int = 0
    steady_dma_ops: int = 0
    steady_scalar_ops: int = 0
    steady_relayout_ops: int = 0
    vld_ops: int = 0
    vst_ops: int = 0
    steady_vld_ops: int = 0
    steady_vst_ops: int = 0
    predicated_ops: int = 0
    steady_predicated_ops: int = 0
    steady_predicated_bundles: int = 0
    steady_predicated_bundle_ratio: float = 0.0
    steady_serial_dma_waits: int = 0
    steady_slot_utilization_pct: dict[str, float] = field(default_factory=dict)


# Backward-compatible alias.
LloAuditMetrics = LloStaticProfile


@dataclass(frozen=True)
class LintFinding:
    """A single static LLO lint finding."""

    code: str
    tier: FindingTier
    severity: FindingSeverity
    blocking: bool
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LloComparisonResult:
    """Baseline vs candidate LLO static comparison (advisory only)."""

    isomorphic_loop_structure: bool
    deltas: dict[str, int | float]
    advisories: tuple[LintFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "isomorphic_loop_structure": self.isomorphic_loop_structure,
            "deltas": dict(self.deltas),
            "advisories": [f.to_dict() for f in self.advisories],
        }


@dataclass(frozen=True)
class LloAuditReport:
    """Complete static LLO audit report for a candidate (and optional baseline)."""

    candidate: LloStaticProfile
    hard_redlines: tuple[LintFinding, ...]
    advisories: tuple[LintFinding, ...]
    gate_passed: bool
    baseline: LloStaticProfile | None = None
    comparison: LloComparisonResult | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "gate_passed": self.gate_passed,
            "candidate": asdict(self.candidate),
            "hard_redlines": [f.to_dict() for f in self.hard_redlines],
            "advisories": [f.to_dict() for f in self.advisories],
        }
        if self.baseline is not None:
            payload["baseline"] = asdict(self.baseline)
        if self.comparison is not None:
            payload["comparison"] = self.comparison.to_dict()
        return payload


def scan_llo_bundles(text: str, *, path: str = "<memory>") -> LloStaticProfile:
    """Parse packed LLO bundle text into an immutable `LloStaticProfile`."""
    bundles_total = 0
    steady_bundles = 0
    max_loop_depth = 0
    loop_header_markers = 0
    loop_body_markers = 0
    predicated_fallthrough_pf = 0
    branch_sbr_total = 0
    steady_branch_sbr = 0
    spill_vld = 0
    spill_vst = 0
    steady_spill_total = 0
    unique_spills: set[str] = set()
    mxu_bundles = 0
    valu_bundles = 0
    xlu_bundles = 0
    eup_bundles = 0
    dma_bundles = 0
    mxu_valu_coissue_bundles = 0
    steady_mxu_bundles = 0
    steady_valu_bundles = 0
    steady_mxu_valu_coissue_bundles = 0
    dma_wait_count = 0
    steady_dma_wait_count = 0
    vmem_to_vmem_dma_count = 0
    shalt_err_count = 0
    steady_shalt_err_count = 0
    vdelay_count = 0
    steady_vdelay_count = 0
    scalar_bundles = 0
    mxu_ops = 0
    valu_ops = 0
    xlu_ops = 0
    eup_ops = 0
    dma_ops = 0
    scalar_ops = 0
    relayout_ops = 0
    steady_mxu_ops = 0
    steady_valu_ops = 0
    steady_xlu_ops = 0
    steady_eup_ops = 0
    steady_dma_ops = 0
    steady_scalar_ops = 0
    steady_relayout_ops = 0
    vld_ops = 0
    vst_ops = 0
    steady_vld_ops = 0
    steady_vst_ops = 0
    predicated_ops = 0
    steady_predicated_ops = 0
    steady_predicated_bundles = 0
    steady_serial_dma_waits = 0
    last_steady_dma_idx: int | None = None

    for line in text.splitlines():
        m = _BUNDLE_LINE_RE.match(line)
        if not m:
            continue
        bundles_total += 1
        tag = m.group("tag") or ""
        depth = len(m.group("depth") or "")
        if depth > max_loop_depth:
            max_loop_depth = depth
        in_loop = depth >= 1
        if in_loop:
            steady_bundles += 1

        if tag == "LH":
            loop_header_markers += 1
        elif tag == "LB":
            loop_body_markers += 1
        elif tag == "PF":
            predicated_fallthrough_pf += 1

        raw_ops = [op.strip() for op in m.group("body").split(";;") if op.strip()]

        has_mxu = False
        has_valu = False
        has_xlu = False
        has_eup = False
        has_dma = False
        has_scalar = False
        has_predicated = False
        bundle_spills = 0

        for raw_op in raw_ops:
            op = _COMMENT_RE.sub(" ", raw_op).strip()
            if not op:
                continue
            if _OP_SPILL_VLD_RE.search(op):
                spill_vld += 1
                bundle_spills += 1
                unique_spills.update(_SPILL_ALLOC_RE.findall(op))
            elif _OP_SPILL_VST_RE.search(op):
                spill_vst += 1
                bundle_spills += 1
                unique_spills.update(_SPILL_ALLOC_RE.findall(op))

            if _OP_SBR_RE.search(op):
                branch_sbr_total += 1
                if in_loop:
                    steady_branch_sbr += 1

            if _OP_DMA_WAIT_RE.search(op):
                dma_wait_count += 1
                if in_loop:
                    steady_dma_wait_count += 1
                    if (
                        last_steady_dma_idx is not None
                        and (steady_bundles - last_steady_dma_idx) <= _SERIAL_DMA_WAIT_WINDOW
                    ):
                        steady_serial_dma_waits += 1
                        last_steady_dma_idx = None
            elif _OP_DMA_RE.search(op):
                has_dma = True
                dma_ops += 1
                if in_loop:
                    steady_dma_ops += 1
                    last_steady_dma_idx = steady_bundles
                if (
                    _OP_DMA_VMEM_TO_VMEM_RE.search(op)
                    or _COMMENT_VMEM_TO_VMEM_RE.search(raw_op)
                    or len(_VMEM_ADDR_RE.findall(op)) >= 2
                ):
                    vmem_to_vmem_dma_count += 1

            if _OP_SHALT_ERR_RE.search(op):
                shalt_err_count += 1
                if in_loop:
                    steady_shalt_err_count += 1

            if _OP_VDELAY_RE.search(op):
                vdelay_count += 1
                if in_loop:
                    steady_vdelay_count += 1

            if _OP_MXU_RE.search(op):
                has_mxu = True
                mxu_ops += 1
                if in_loop:
                    steady_mxu_ops += 1
            if _OP_VALU_RE.search(op):
                has_valu = True
                valu_ops += 1
                if in_loop:
                    steady_valu_ops += 1
            if _OP_XLU_RE.search(op):
                has_xlu = True
                xlu_ops += 1
                if in_loop:
                    steady_xlu_ops += 1
            if _OP_EUP_RE.search(op):
                has_eup = True
                eup_ops += 1
                if in_loop:
                    steady_eup_ops += 1
            if _OP_SCALAR_RE.search(op):
                has_scalar = True
                scalar_ops += 1
                if in_loop:
                    steady_scalar_ops += 1
            if _OP_RELAYOUT_RE.search(op):
                relayout_ops += 1
                if in_loop:
                    steady_relayout_ops += 1
            if _OP_VLD_RE.search(op):
                vld_ops += 1
                if in_loop:
                    steady_vld_ops += 1
            if _OP_VST_RE.search(op):
                vst_ops += 1
                if in_loop:
                    steady_vst_ops += 1
            if (
                _OP_PREDICATED_RE.search(op)
                and not _OP_SHALT_ERR_RE.search(op)
                and not _OP_SBR_RE.search(op)
            ):
                has_predicated = True
                predicated_ops += 1
                if in_loop:
                    steady_predicated_ops += 1

        if in_loop:
            steady_spill_total += bundle_spills
            if has_predicated:
                steady_predicated_bundles += 1

        if has_mxu:
            mxu_bundles += 1
            if in_loop:
                steady_mxu_bundles += 1
        if has_valu:
            valu_bundles += 1
            if in_loop:
                steady_valu_bundles += 1
        if has_xlu:
            xlu_bundles += 1
        if has_eup:
            eup_bundles += 1
        if has_dma:
            dma_bundles += 1
        if has_scalar:
            scalar_bundles += 1
        if has_mxu and has_valu:
            mxu_valu_coissue_bundles += 1
            if in_loop:
                steady_mxu_valu_coissue_bundles += 1

    coissue_ratio = (
        round(mxu_valu_coissue_bundles / mxu_bundles, 4) if mxu_bundles else 0.0
    )
    steady_coissue_ratio = (
        round(steady_mxu_valu_coissue_bundles / steady_mxu_bundles, 4)
        if steady_mxu_bundles
        else 0.0
    )
    steady_predicated_bundle_ratio = (
        round(steady_predicated_bundles / steady_bundles, 4)
        if steady_bundles
        else 0.0
    )
    denom_bundles = steady_bundles if steady_bundles > 0 else bundles_total
    slot_ops_src = (
        {
            "valu": steady_valu_ops,
            "vld": steady_vld_ops,
            "vst": steady_vst_ops,
            "mxu": steady_mxu_ops,
            "xlu": steady_xlu_ops,
            "eup": steady_eup_ops,
            "salu": steady_scalar_ops,
        }
        if steady_bundles > 0
        else {
            "valu": valu_ops,
            "vld": vld_ops,
            "vst": vst_ops,
            "mxu": mxu_ops,
            "xlu": xlu_ops,
            "eup": eup_ops,
            "salu": scalar_ops,
        }
    )
    steady_slot_utilization_pct = (
        {
            unit: round(min(100.0, (slot_ops_src[unit] / (denom_bundles * width)) * 100.0), 1)
            for unit, width in V7X_SLOT_WIDTHS.items()
        }
        if denom_bundles > 0
        else {unit: 0.0 for unit in V7X_SLOT_WIDTHS}
    )

    return LloStaticProfile(
        path=path,
        bundles_total=bundles_total,
        steady_bundles=steady_bundles,
        max_loop_depth=max_loop_depth,
        loop_header_markers=loop_header_markers,
        loop_body_markers=loop_body_markers,
        predicated_fallthrough_pf=predicated_fallthrough_pf,
        branch_sbr_total=branch_sbr_total,
        steady_branch_sbr=steady_branch_sbr,
        spill_vld=spill_vld,
        spill_vst=spill_vst,
        spill_total=spill_vld + spill_vst,
        steady_spill_total=steady_spill_total,
        unique_spill_allocs=len(unique_spills),
        mxu_bundles=mxu_bundles,
        valu_bundles=valu_bundles,
        xlu_bundles=xlu_bundles,
        eup_bundles=eup_bundles,
        dma_bundles=dma_bundles,
        mxu_valu_coissue_bundles=mxu_valu_coissue_bundles,
        mxu_valu_coissue_ratio=coissue_ratio,
        steady_mxu_bundles=steady_mxu_bundles,
        steady_valu_bundles=steady_valu_bundles,
        steady_mxu_valu_coissue_bundles=steady_mxu_valu_coissue_bundles,
        steady_mxu_valu_coissue_ratio=steady_coissue_ratio,
        dma_wait_count=dma_wait_count,
        steady_dma_wait_count=steady_dma_wait_count,
        vmem_to_vmem_dma_count=vmem_to_vmem_dma_count,
        shalt_err_count=shalt_err_count,
        steady_shalt_err_count=steady_shalt_err_count,
        vdelay_count=vdelay_count,
        steady_vdelay_count=steady_vdelay_count,
        scalar_bundles=scalar_bundles,
        mxu_ops=mxu_ops,
        valu_ops=valu_ops,
        xlu_ops=xlu_ops,
        eup_ops=eup_ops,
        dma_ops=dma_ops,
        scalar_ops=scalar_ops,
        relayout_ops=relayout_ops,
        steady_mxu_ops=steady_mxu_ops,
        steady_valu_ops=steady_valu_ops,
        steady_xlu_ops=steady_xlu_ops,
        steady_eup_ops=steady_eup_ops,
        steady_dma_ops=steady_dma_ops,
        steady_scalar_ops=steady_scalar_ops,
        steady_relayout_ops=steady_relayout_ops,
        vld_ops=vld_ops,
        vst_ops=vst_ops,
        steady_vld_ops=steady_vld_ops,
        steady_vst_ops=steady_vst_ops,
        predicated_ops=predicated_ops,
        steady_predicated_ops=steady_predicated_ops,
        steady_predicated_bundles=steady_predicated_bundles,
        steady_predicated_bundle_ratio=steady_predicated_bundle_ratio,
        steady_serial_dma_waits=steady_serial_dma_waits,
        steady_slot_utilization_pct=steady_slot_utilization_pct,
    )


# Backward-compatible alias.
parse_llo_bundles = scan_llo_bundles


def lint_llo_profile(profile: LloStaticProfile) -> list[LintFinding]:
    """Run deterministic single-kernel LLO lint rules.

    Only purely mechanical, low-false-positive rules are marked as
    `tier="hard_redline"` (`blocking=True`). All other deterministic signals are
    emitted as `tier="advisory"` (`blocking=False`) for diagnosis tools.
    """
    findings: list[LintFinding] = []

    # Hard redline: VMEM -> VMEM DMA (typically missing pltpu.HBM constraint or XLA MSA promotion).
    if profile.vmem_to_vmem_dma_count > 0:
        findings.append(
            LintFinding(
                code="VMEM_TO_VMEM_DMA",
                tier="hard_redline",
                severity="error",
                blocking=True,
                message=(
                    f"Detected {profile.vmem_to_vmem_dma_count} VMEM->VMEM DMA op(s) in LLO. "
                    f"This typically indicates a missing `pltpu.with_memory_space_constraint(..., pltpu.HBM)` "
                    f"or unintended XLA MSA VMEM promotion on an `async_copy` input."
                ),
                evidence={"vmem_to_vmem_dma_count": profile.vmem_to_vmem_dma_count},
            )
        )

    # Advisory: VREG spill/fill present (deterministic fact; not mechanically required to be zero).
    if profile.spill_total > 0:
        findings.append(
            LintFinding(
                code="VREG_SPILL_PRESENT",
                tier="advisory",
                severity="info",
                blocking=False,
                message=(
                    f"Detected {profile.spill_total} static VREG spill/fill ops "
                    f"(vld={profile.spill_vld}, vst={profile.spill_vst}, "
                    f"steady={profile.steady_spill_total}, "
                    f"unique_allocs={profile.unique_spill_allocs}). "
                    f"Non-blocking diagnostic telemetry; prioritize spatial tiling / "
                    f"double-buffered N-split over loop folding if spilling is bottlenecking."
                ),
                evidence={
                    "spill_vld": profile.spill_vld,
                    "spill_vst": profile.spill_vst,
                    "spill_total": profile.spill_total,
                    "steady_spill_total": profile.steady_spill_total,
                    "unique_spill_allocs": profile.unique_spill_allocs,
                },
            )
        )

    # Advisory: vdelay inside steady-state loop alongside XLU cross-lane ops (libtpu-agent#287).
    if profile.steady_vdelay_count > 0 and profile.xlu_bundles > 0:
        findings.append(
            LintFinding(
                code="STEADY_VDELAY_WITH_XLU",
                tier="advisory",
                severity="warning",
                blocking=False,
                message=(
                    f"Detected {profile.steady_vdelay_count} steady-state `vdelay` op(s) in a "
                    f"kernel with {profile.xlu_bundles} XLU bundle(s). Inserting `pl.delay` to "
                    f"suppress spills can expose 141c XLU latency and stall MXU."
                ),
                evidence={
                    "steady_vdelay_count": profile.steady_vdelay_count,
                    "xlu_bundles": profile.xlu_bundles,
                },
            )
        )

    # Advisory: bounds-check trap `shalt.err` inside steady-state loops.
    if profile.steady_shalt_err_count > 0:
        findings.append(
            LintFinding(
                code="STEADY_BOUNDS_CHECK_TRAP",
                tier="advisory",
                severity="info",
                blocking=False,
                message=(
                    f"Detected {profile.steady_shalt_err_count} `shalt.err` bounds-check trap(s) "
                    f"inside loop bodies (total={profile.shalt_err_count}). Consider "
                    f"`disable_bounds_checks=True` if indices are proven in-bounds."
                ),
                evidence={
                    "steady_shalt_err_count": profile.steady_shalt_err_count,
                    "shalt_err_count": profile.shalt_err_count,
                },
            )
        )

    # Advisory: high relayout / lane-shuffle op share (possible upstream layout mismatch).
    vec_compute_ops = profile.valu_ops + profile.xlu_ops
    relayout_ratio = profile.relayout_ops / vec_compute_ops if vec_compute_ops > 0 else 0.0
    if profile.relayout_ops >= 20 and relayout_ratio >= 0.25:
        findings.append(
            LintFinding(
                code="HIGH_RELAYOUT_OVERHEAD",
                tier="advisory",
                severity="warning",
                blocking=False,
                message=(
                    f"Detected {profile.relayout_ops} relayout/shuffle ops "
                    f"(steady={profile.steady_relayout_ops}, {relayout_ratio * 100:.1f}% of "
                    f"VALU+XLU ops={vec_compute_ops}). Consider checking upstream tensor "
                    f"layout/packing contract before micro-tuning single-kernel schedule."
                ),
                evidence={
                    "relayout_ops": profile.relayout_ops,
                    "steady_relayout_ops": profile.steady_relayout_ops,
                    "vec_compute_ops": vec_compute_ops,
                    "relayout_ratio": round(relayout_ratio, 4),
                },
            )
        )

    # Advisory (Pathology #5): heavy if-conversion / predication inside steady loop.
    if profile.steady_bundles >= 32 and profile.steady_predicated_bundle_ratio >= 0.25:
        findings.append(
            LintFinding(
                code="HIGH_PREDICATION_OVERHEAD",
                tier="advisory",
                severity="warning",
                blocking=False,
                message=(
                    f"Detected {profile.steady_predicated_ops} predicated ops across "
                    f"{profile.steady_predicated_bundles}/{profile.steady_bundles} steady bundles "
                    f"({profile.steady_predicated_bundle_ratio * 100:.1f}%). Consider loop peeling "
                    f"or true scalar branching (fori_loop) to avoid if-conversion bloat."
                ),
                evidence={
                    "steady_predicated_ops": profile.steady_predicated_ops,
                    "steady_predicated_bundles": profile.steady_predicated_bundles,
                    "steady_bundles": profile.steady_bundles,
                    "steady_predicated_bundle_ratio": profile.steady_predicated_bundle_ratio,
                },
            )
        )

    # Advisory (Pathology #6): short-distance dma -> dma.done.wait serialization inside loop.
    if profile.steady_serial_dma_waits > 0:
        findings.append(
            LintFinding(
                code="SERIAL_DMA_WAIT_PATTERN",
                tier="advisory",
                severity="warning",
                blocking=False,
                message=(
                    f"Detected {profile.steady_serial_dma_waits} steady-loop dma.done.wait op(s) "
                    f"within <= {_SERIAL_DMA_WAIT_WINDOW} bundles of a preceding DMA launch. "
                    f"Check for single-buffered / synchronous DMA stalls."
                ),
                evidence={
                    "steady_serial_dma_waits": profile.steady_serial_dma_waits,
                    "window_bundles": _SERIAL_DMA_WAIT_WINDOW,
                },
            )
        )

    return findings


def compare_llo_profiles(
    baseline: LloStaticProfile,
    candidate: LloStaticProfile,
    *,
    coissue_drop_abs_threshold: float = 0.05,
    coissue_drop_rel_threshold: float = 0.10,
    min_mxu_bundles_for_coissue: int = 10,
) -> LloComparisonResult:
    """Compare baseline vs candidate static profiles (non-blocking advisories only)."""
    advisories: list[LintFinding] = []

    spill_delta = candidate.spill_total - baseline.spill_total
    spill_delta_pct = (
        round((spill_delta / baseline.spill_total) * 100.0, 2)
        if baseline.spill_total > 0
        else 0.0
    )
    bundles_delta = candidate.bundles_total - baseline.bundles_total
    coissue_delta = round(
        candidate.mxu_valu_coissue_ratio - baseline.mxu_valu_coissue_ratio, 4
    )
    steady_coissue_delta = round(
        candidate.steady_mxu_valu_coissue_ratio - baseline.steady_mxu_valu_coissue_ratio,
        4,
    )

    depth_increased = candidate.max_loop_depth > baseline.max_loop_depth
    lb_increased = candidate.loop_body_markers > baseline.loop_body_markers
    steady_sbr_increased = candidate.steady_branch_sbr > baseline.steady_branch_sbr
    pf_increased = candidate.predicated_fallthrough_pf > baseline.predicated_fallthrough_pf

    isomorphic_loop_structure = not (depth_increased or lb_increased)

    # Advisory 1: Non-isomorphic loop structure invalidates naive static-spill delta comparison.
    if depth_increased or lb_increased:
        advisories.append(
            LintFinding(
                code="NON_ISOMORPHIC_LOOP_STRUCTURE",
                tier="advisory",
                severity="warning",
                blocking=False,
                message=(
                    f"Loop structure changed vs baseline (max_loop_depth: "
                    f"{baseline.max_loop_depth} -> {candidate.max_loop_depth}, LB markers: "
                    f"{baseline.loop_body_markers} -> {candidate.loop_body_markers}). "
                    f"Static spill delta ({spill_delta:+d}, {spill_delta_pct:+.1f}%) is "
                    f"non-isomorphic (1 static spill inside an inner loop executes N_iter times "
                    f"dynamically); do not claim a static-spill win without TPU measurement."
                ),
                evidence={
                    "baseline_max_loop_depth": baseline.max_loop_depth,
                    "candidate_max_loop_depth": candidate.max_loop_depth,
                    "baseline_loop_body_markers": baseline.loop_body_markers,
                    "candidate_loop_body_markers": candidate.loop_body_markers,
                    "spill_delta": spill_delta,
                },
            )
        )

    # Advisory 2: Candidate introduced VREG spills on a spill-free baseline.
    if baseline.spill_total == 0 and candidate.spill_total > 0:
        advisories.append(
            LintFinding(
                code="VREG_SPILL_INTRODUCED",
                tier="advisory",
                severity="warning",
                blocking=False,
                message=(
                    f"Candidate introduced {candidate.spill_total} static VREG spill/fill ops "
                    f"(steady={candidate.steady_spill_total}) compared to a spill-free baseline."
                ),
                evidence={
                    "baseline_spill_total": baseline.spill_total,
                    "candidate_spill_total": candidate.spill_total,
                    "candidate_steady_spill_total": candidate.steady_spill_total,
                },
            )
        )

    # Advisory 3: Steady-state branch / PF barrier increase (diagnostic only).
    if steady_sbr_increased or pf_increased:
        advisories.append(
            LintFinding(
                code="STEADY_STATE_BRANCH_INCREASE",
                tier="advisory",
                severity="info",
                blocking=False,
                message=(
                    f"Steady-state control flow markers increased (steady_branch_sbr: "
                    f"{baseline.steady_branch_sbr} -> {candidate.steady_branch_sbr}, "
                    f"PF markers: {baseline.predicated_fallthrough_pf} -> "
                    f"{candidate.predicated_fallthrough_pf}). Verify on TPU / XProf whether "
                    f"basic-block fragmentation impacts performance."
                ),
                evidence={
                    "baseline_steady_branch_sbr": baseline.steady_branch_sbr,
                    "candidate_steady_branch_sbr": candidate.steady_branch_sbr,
                    "baseline_pf": baseline.predicated_fallthrough_pf,
                    "candidate_pf": candidate.predicated_fallthrough_pf,
                },
            )
        )

    # Advisory 4: Static MXU/VALU co-issue drop while spills decreased (scheduling heuristic only).
    def _is_coissue_drop(base_r: float, cand_r: float, base_mxu: int) -> bool:
        if base_mxu < min_mxu_bundles_for_coissue or base_r <= 0.0:
            return False
        abs_drop = base_r - cand_r
        rel_drop = abs_drop / base_r
        return (
            abs_drop >= coissue_drop_abs_threshold
            or rel_drop >= coissue_drop_rel_threshold
        )

    whole_drop = _is_coissue_drop(
        baseline.mxu_valu_coissue_ratio,
        candidate.mxu_valu_coissue_ratio,
        baseline.mxu_bundles,
    )
    steady_drop = _is_coissue_drop(
        baseline.steady_mxu_valu_coissue_ratio,
        candidate.steady_mxu_valu_coissue_ratio,
        baseline.steady_mxu_bundles,
    )
    if spill_delta < 0 and (whole_drop or steady_drop):
        advisories.append(
            LintFinding(
                code="OVERLAP_DEGRADATION",
                tier="advisory",
                severity="info",
                blocking=False,
                message=(
                    f"Static spills decreased ({baseline.spill_total} -> {candidate.spill_total}, "
                    f"{spill_delta_pct:+.1f}%) while static MXU/VALU co-issue ratio dropped "
                    f"(whole: {baseline.mxu_valu_coissue_ratio:.3f} -> "
                    f"{candidate.mxu_valu_coissue_ratio:.3f}, steady: "
                    f"{baseline.steady_mxu_valu_coissue_ratio:.3f} -> "
                    f"{candidate.steady_mxu_valu_coissue_ratio:.3f}). "
                    f"Non-blocking heuristic signal; verify actual overlap on TPU / XProf."
                ),
                evidence={
                    "baseline_coissue_ratio": baseline.mxu_valu_coissue_ratio,
                    "candidate_coissue_ratio": candidate.mxu_valu_coissue_ratio,
                    "baseline_steady_coissue_ratio": baseline.steady_mxu_valu_coissue_ratio,
                    "candidate_steady_coissue_ratio": candidate.steady_mxu_valu_coissue_ratio,
                },
            )
        )

    deltas: dict[str, int | float] = {
        "bundles_total": bundles_delta,
        "spill_total": spill_delta,
        "spill_total_pct": spill_delta_pct,
        "max_loop_depth": candidate.max_loop_depth - baseline.max_loop_depth,
        "loop_body_markers": candidate.loop_body_markers - baseline.loop_body_markers,
        "steady_branch_sbr": candidate.steady_branch_sbr - baseline.steady_branch_sbr,
        "predicated_fallthrough_pf": (
            candidate.predicated_fallthrough_pf - baseline.predicated_fallthrough_pf
        ),
        "mxu_valu_coissue_ratio": coissue_delta,
        "steady_mxu_valu_coissue_ratio": steady_coissue_delta,
        "dma_wait_count": candidate.dma_wait_count - baseline.dma_wait_count,
        "steady_dma_wait_count": (
            candidate.steady_dma_wait_count - baseline.steady_dma_wait_count
        ),
        "vmem_to_vmem_dma_count": (
            candidate.vmem_to_vmem_dma_count - baseline.vmem_to_vmem_dma_count
        ),
    }

    return LloComparisonResult(
        isomorphic_loop_structure=isomorphic_loop_structure,
        deltas=deltas,
        advisories=tuple(advisories),
    )


def compare_metrics(
    baseline: LloStaticProfile,
    candidate: LloStaticProfile,
    *,
    coissue_drop_abs_threshold: float = 0.05,
    coissue_drop_rel_threshold: float = 0.10,
    min_mxu_bundles_for_coissue: int = 10,
) -> dict[str, Any]:
    """Dict-returning wrapper around `compare_llo_profiles`."""
    return compare_llo_profiles(
        baseline,
        candidate,
        coissue_drop_abs_threshold=coissue_drop_abs_threshold,
        coissue_drop_rel_threshold=coissue_drop_rel_threshold,
        min_mxu_bundles_for_coissue=min_mxu_bundles_for_coissue,
    ).to_dict()


def audit_llo_text(
    candidate_text: str,
    *,
    baseline_text: str | None = None,
    candidate_path: str = "<memory>",
    baseline_path: str = "<baseline>",
) -> LloAuditReport:
    """Pure end-to-end static LLO audit on in-memory bundle dump text."""
    candidate = scan_llo_bundles(candidate_text, path=candidate_path)
    single_findings = lint_llo_profile(candidate)
    hard_redlines = [f for f in single_findings if f.tier == "hard_redline"]
    advisories = [f for f in single_findings if f.tier == "advisory"]

    baseline: LloStaticProfile | None = None
    comparison: LloComparisonResult | None = None
    if baseline_text is not None:
        baseline = scan_llo_bundles(baseline_text, path=baseline_path)
        comparison = compare_llo_profiles(baseline, candidate)
        advisories.extend(comparison.advisories)

    gate_passed = not any(f.blocking for f in hard_redlines)
    return LloAuditReport(
        candidate=candidate,
        hard_redlines=tuple(hard_redlines),
        advisories=tuple(advisories),
        gate_passed=gate_passed,
        baseline=baseline,
        comparison=comparison,
    )


def audit_file(path: Path) -> LloStaticProfile:
    """Read a packed LLO bundle dump from disk and return its static profile."""
    return scan_llo_bundles(
        path.read_text(encoding="utf-8", errors="replace"), path=str(path)
    )


def audit_llo_files(
    candidate_path: Path,
    *,
    baseline_path: Path | None = None,
) -> LloAuditReport:
    """Read candidate (and optional baseline) LLO bundle dumps and run full audit."""
    cand_text = candidate_path.read_text(encoding="utf-8", errors="replace")
    base_text = (
        baseline_path.read_text(encoding="utf-8", errors="replace")
        if baseline_path is not None
        else None
    )
    return audit_llo_text(
        cand_text,
        baseline_text=base_text,
        candidate_path=str(candidate_path),
        baseline_path=str(baseline_path) if baseline_path is not None else "<baseline>",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "candidate",
        type=Path,
        help="Path to candidate LLO bundle dump (e.g. *-final_bundles.txt)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Optional baseline LLO bundle dump for advisory diff telemetry",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output JSON path (defaults to stdout)",
    )
    parser.add_argument(
        "--fail-on-redline",
        action="store_true",
        help="Exit with code 1 if any deterministic hard_redline finding is triggered",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.candidate.is_file():
        print(f"error: candidate LLO file not found: {args.candidate}", file=sys.stderr)
        return 2
    if args.baseline is not None and not args.baseline.is_file():
        print(f"error: baseline LLO file not found: {args.baseline}", file=sys.stderr)
        return 2

    report = audit_llo_files(args.candidate, baseline_path=args.baseline)
    rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    if args.fail_on_redline and not report.gate_passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
