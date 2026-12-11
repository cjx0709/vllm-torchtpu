"""Post-compile audit inside the job: inventory LLO / SC bundle dumps and run llo_audit.py.

  python3 audit_dumps.py DUMP_ROOT OUT_JSON

DUMP_ROOT/<variant>_<shape>/{llo,sc}/... come from LIBTPU_INIT_ARGS dump flags of aot_one.py.
For every bundle file (*final_bundles.txt / *packed-bundles-post-ra.txt) the static profile is
taken with llo_audit.audit_llo_files; candidate files are paired with the arm0 file of the
same shape whose normalized name matches, and audited with --baseline semantics.
"""
import json
import re
import sys
from pathlib import Path

import llo_audit

root, out = Path(sys.argv[1]), Path(sys.argv[2])
PAT = ("final_bundles.txt", "packed-bundles-post-ra.txt")


def norm(name):
    s = re.sub(r"^module_\d+\.", "", name)
    s = re.sub(r"\.\d+(?=[.\-])", "", s)
    s = re.sub(r"\d{4,}", "#", s)
    return s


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
        "sample_names": sorted({re.sub(r"\d+", "#", p.name) for p in files})[:120],
    }

profiles = {}
for run, v in inv.items():
    for rel in v["bundle_files"]:
        p = root / run / rel
        try:
            rep = llo_audit.audit_llo_files(p).to_dict()
        except Exception as e:
            rep = {"error": repr(e)}
        profiles[f"{run}/{rel}"] = rep

pairs = {}
for run in inv:
    variant, shape = run.split("_", 1) if not run.startswith("cand_") else (
        "_".join(run.split("_")[:2]), run.split("_", 2)[2])
    if variant == "arm0":
        continue
    base_run = f"arm0_{shape}"
    if base_run not in inv:
        continue
    base = {norm(Path(r).name): r for r in inv[base_run]["bundle_files"]}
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

out.write_text(json.dumps({"inventory": inv, "profiles": profiles, "pairs": pairs}, indent=1))
print(json.dumps({r: {"bundle_files": len(v["bundle_files"]), "sc_files": v["sc_files"],
                      "bytes": v["bytes"]} for r, v in inv.items()}))
