"""Falcon custom analysis (read-only, CPU): export the kpd round-0 evidence of
kpd-dsa-indexer-prefill-r0 (dsa_indexer_topk/prefill).

Reads $ARTIFACT_LOCAL_DIR, writes $RESULT_LOCAL_DIR/{summary.json, report.md,
timeline_<tag>.json, l1_<pat>.md, job_tail.log}. Steps:
  1. re-hash every artifact file against SHA256SUMS.artifact;
  2. steps.tsv, runtime.json, bundle check, freeze bench result.json (minus raw samples);
  3. per diag group result.json (per-call estimator, fits, custom calls, HLO inventory,
     output checks, errors);
  4. analysis/timeline_*.json and analysis/l1_*.{json,md} copied verbatim;
  5. score-kernel / streaming_topk HLO custom-call lines of the M=1 programs.
"""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

root = Path(os.environ["ARTIFACT_LOCAL_DIR"]).resolve()
out = Path(os.environ["RESULT_LOCAL_DIR"])
out.mkdir(parents=True, exist_ok=True)
S = {}

rec = {}
sums = root / "SHA256SUMS.artifact"
if sums.is_file():
    for line in sums.read_text().splitlines():
        h, _, name = line.partition("  ")
        rec[name.removeprefix("./")] = h
act = {}
for p in sorted(root.rglob("*")):
    if p.is_file() and p.name != "SHA256SUMS.artifact":
        act[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
S["verify"] = dict(recorded=len(rec), actual=len(act),
                   mismatch=sorted(k for k, a in act.items() if k in rec and rec[k] != a),
                   missing=sorted(set(rec) - set(act)), extra=sorted(set(act) - set(rec))[:50])
S["xplane_files"] = {k: (root / k).stat().st_size for k in act if k.endswith(".xplane.pb")}


def txt(rel, n=20000):
    p = root / rel
    return p.read_text(errors="replace")[:n] if p.is_file() else None


def js(rel):
    p = root / rel
    return json.loads(p.read_text()) if p.is_file() else None


S["steps"] = txt("steps.tsv")
S["bundle_check"] = txt("bundle_check.txt")
S["runtime"] = js("dsa_indexer_topk_prefill/runtime.json")
S["freeze_check"] = txt("dsa_indexer_topk_prefill/freeze_check.txt")
fr = js("dsa_indexer_topk_prefill/result.json")
if fr:
    for c in (fr.get("compile") or {}).values():
        for m in c.values():
            if isinstance(m, dict):
                (m.get("inventory") or {}).pop("kernel_names", None)
S["freeze_result"] = fr
S["deep"] = js("deep/result.json")
S["groups"] = {}
for g in ("removal", "width", "visible", "chunk"):
    r = js(f"{g}/result.json")
    if r:
        r.pop("inputs", None)
    S["groups"][g] = r

for p in sorted((root / "analysis").glob("*")):
    if p.is_file():
        shutil.copy(p, out / p.name)
S["analysis_files"] = sorted(p.name for p in (root / "analysis").glob("*")) \
    if (root / "analysis").is_dir() else []

hlo = {}
for p in sorted(root.rglob("*_M1.compiled.hlo.txt")):
    lines = [l.strip()[:600] for l in p.read_text(errors="replace").splitlines()
             if "custom_call_target=" in l or re.search(r"\b(copy-start|copy-done|copy)\(", l)]
    hlo[str(p.relative_to(root))] = lines[:60]
S["hlo_m1_custom_calls"] = hlo

log = root / "job.log"
if log.is_file():
    t = log.read_text(errors="replace").splitlines()
    keep = [l for l in t if re.search(
        r"PER_CALL|PRIMARY|DIST|CHECK|STEP|FAILED|Error|error|Traceback|DONE|assert", l)]
    (out / "job_tail.log").write_text("\n".join(keep[-600:] + ["----- tail -----"] + t[-200:]))

(out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
(out / "report.md").write_text(
    f"# kpd dsa_indexer_topk/prefill r0 export\n\nverify: recorded {len(rec)}, actual {len(act)}, "
    f"mismatch {len(S['verify']['mismatch'])}, missing {len(S['verify']['missing'])}\n\n"
    f"steps:\n```\n{S['steps']}\n```\n")
print("done", len(json.dumps(S, default=str)))
