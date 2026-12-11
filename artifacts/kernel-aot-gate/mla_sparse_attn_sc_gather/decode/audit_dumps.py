"""Post-compile audit inside the job: inventory LLO / SC bundle dumps and run llo_audit.py.

  python3 audit_dumps.py DUMP_ROOT OUT_JSON

DUMP_ROOT/<variant>_<shape>/{llo,sc}/... come from the LIBTPU_INIT_ARGS dump flags set by the
worker for aot_one.py. Every bundle dump (*final_bundles.txt / *packed-bundles-post-ra.txt) gets
a static profile via llo_audit.audit_llo_files. Each cand file is then paired with the arm0 file
of the same shape whose normalized name matches and audited again with --baseline semantics.
Per-run totals (bundles, spills, VMEM-to-VMEM DMA, hard redlines, advisory codes) are summed.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import llo_audit

root, out = Path(sys.argv[1]), Path(sys.argv[2])
PAT = ("final_bundles.txt", "packed-bundles-post-ra.txt")


def norm(name):
    s = re.sub(r"^module_\d+\.", "", name)
    s = re.sub(r"\.\d+(?=[.\-])", "", s)
    s = re.sub(r"\d{4,}", "#", s)
    return s


def prof_of(rep):
    return rep.get("candidate") or rep.get("profile") or {}


inv = {}
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    files = [p for p in d.rglob("*") if p.is_file()]
    bundles = [p for p in files if p.name.endswith(PAT)]
    sc = [p for p in files if "/sc/" in str(p)]
    inv[d.name] = {
        "files": len(files), "bytes": sum(p.stat().st_size for p in files),
        "bundle_files": {str(p.relative_to(d)): p.stat().st_size for p in bundles},
        "sc_files": len(sc), "sc_bytes": sum(p.stat().st_size for p in sc),
        "sc_names": sorted({re.sub(r"\d+", "#", p.name) for p in sc})[:80],
    }

profiles, totals = {}, {}
for run, v in inv.items():
    t = Counter()
    codes = Counter()
    for rel in v["bundle_files"]:
        try:
            rep = llo_audit.audit_llo_files(root / run / rel).to_dict()
        except Exception as e:
            rep = {"error": repr(e)}
        profiles[f"{run}/{rel}"] = rep
        p = prof_of(rep)
        t["programs"] += 1
        for k in ("bundles_total", "spill_total", "steady_spill_total", "vmem_to_vmem_dma_count",
                  "shalt_err_count", "dma_wait_count"):
            t[k] += int(p.get(k, 0) or 0)
        t["hard_redlines"] += len(rep.get("hard_redlines", []) or [])
        for f in rep.get("advisories", []) or []:
            codes[f.get("code", "?")] += 1
    totals[run] = dict(t, advisory_codes=dict(codes))

pairs = {}
for run in inv:
    variant, shape = run.split("_", 1)
    if variant != "cand" or f"arm0_{shape}" not in inv:
        continue
    base_run = f"arm0_{shape}"
    base = {}
    for r in inv[base_run]["bundle_files"]:
        base.setdefault(norm(Path(r).name), r)
    for rel in inv[run]["bundle_files"]:
        key = norm(Path(rel).name)
        if key in base:
            try:
                rep = llo_audit.audit_llo_files(root / run / rel,
                                                baseline_path=root / base_run / base[key]).to_dict()
            except Exception as e:
                rep = {"error": repr(e)}
            pairs[f"{run}/{rel}"] = {"baseline": f"{base_run}/{base[key]}", "report": rep}
        else:
            pairs[f"{run}/{rel}"] = {"baseline": None, "report": None, "norm": key}

pair_summary = {}
for k, v in pairs.items():
    run = k.split("/", 1)[0]
    s = pair_summary.setdefault(run, Counter())
    s["files"] += 1
    if v["baseline"] is None:
        s["unpaired"] += 1
        continue
    s["paired"] += 1
    rep = v["report"] or {}
    s["hard_redlines"] += len(rep.get("hard_redlines", []) or [])
    for f in rep.get("advisories", []) or []:
        s["adv:" + f.get("code", "?")] += 1

out.write_text(json.dumps({"inventory": inv, "totals": totals, "pair_summary": pair_summary,
                           "profiles": profiles, "pairs": pairs}, indent=1, default=str))
print(json.dumps({"totals": totals, "pair_summary": pair_summary}, default=str))
