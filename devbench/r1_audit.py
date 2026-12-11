"""Static LLO profile of the score kernel per AOT run (job-side).

  python3 r1_audit.py DUMP_ROOT OUT_JSON

DUMP_ROOT/<run>/llo/... come from --xla_jf_dump_to. For every *final_bundles.txt the TIL
llo_audit static profile is recorded; per run the score-kernel (fp8_paged_mqa_logits) and
total spill counts are summarised.
"""
import json
import sys
from pathlib import Path

import llo_audit

root, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    files = sorted(p for p in d.rglob("*final_bundles.txt"))
    runs = {}
    for f in files:
        try:
            prof = llo_audit.audit_llo_files(f).to_dict()
        except Exception as e:  # noqa: BLE001
            prof = {"error": repr(e)}
        runs[str(f.relative_to(d))] = prof
    score = {k: v for k, v in runs.items() if "paged_mqa" in k or "dense_v2" in k}

    def pick(dct, key):
        return [v.get("candidate", {}).get(key) for v in dct.values()]

    res[d.name] = dict(files=len(files), score_files=sorted(score), profiles=runs,
                       score_spill_total=pick(score, "spill_total"),
                       score_steady_spill_total=pick(score, "steady_spill_total"),
                       score_bundles_total=pick(score, "bundles_total"))
out.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: {kk: v[kk] for kk in ("files", "score_files", "score_spill_total",
                                           "score_bundles_total")} for k, v in res.items()},
                 default=str))
