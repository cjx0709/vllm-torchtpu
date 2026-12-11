"""Falcon custom analysis (read-only, CPU): export the small result files of the decode diagnosis job.

Reads $ARTIFACT_LOCAL_DIR, writes $RESULT_LOCAL_DIR/{summary.json, report.md, steps.tsv,
job_tail.txt, arm_<name>.json, freeze_bench.json, deep.json, l1_*.md}. Raw samples, traces and
HLO dumps stay in the Falcon artifact; only their SHA-256 is re-checked here.
"""
import hashlib
import json
import os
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
                   missing=sorted(set(rec) - set(act)), extra=sorted(set(act) - set(rec)))
(out / "SHA256SUMS.artifact.txt").write_text(sums.read_text() if sums.is_file() else "")

for n in ("steps.tsv", "framework_sha.txt", "framework_SHA256SUMS", "bundle_SHA256SUMS"):
    p = root / n
    (out / n.replace(".tsv", ".tsv")).write_text(p.read_text() if p.is_file() else "")
log = root / "job.log"
if log.is_file():
    lines = log.read_text(errors="replace").splitlines()
    keep = [l for l in lines if l.startswith(("=== STEP", "runtime:", "cache specs"))
            or " TIMING " in l or " HLO " in l or "Traceback" in l or "Error" in l
            or "TARGET SUMMARY" in l or l.startswith(("PROBE", "empty loop", "DEEP"))]
    (out / "job_tail.txt").write_text("\n".join(keep[-400:] + ["----- tail -----"] + lines[-150:]))

arms = {}
for p in sorted((root / "arms").glob("*_result.json")):
    d = json.loads(p.read_text())
    name = p.name[: -len("_result.json")]
    (out / f"arm_{name}.json").write_text(json.dumps(d, indent=1))
    prof = (d.get("profile") or {}).get("devices", {})
    arms[name] = {k: d.get(k) for k in ("median_us", "p90_us", "p10_us", "slope_t1_median_us",
                                        "slope_rel_range", "output_finite", "patch", "cand_info")}
    arms[name]["hlo_M16"] = (d.get("hlo_counts_by_M") or {}).get("16")
    arms[name]["live_per_rank"] = (d.get("workload") or {}).get("live_per_rank")
    arms[name]["profile_per_call"] = {k: v.get("per_call") for k, v in prof.items()}
S["arms"] = arms

fb = root / "freeze_bench" / "result.json"
if fb.is_file():
    d = json.loads(fb.read_text())
    (out / "freeze_bench.json").write_text(json.dumps(d, indent=1))
    t = d.get("target", {})
    S["freeze_bench"] = {"target": {k: v for k, v in t.items() if k not in ("hlo_ops_body",)},
                         "empty_loop": d.get("empty_loop"),
                         "probes": {k: v.get("median_us") for k, v in (d.get("probes") or {}).items()},
                         "profile": {k: {"per_entry_call_us": v.get("per_entry_call_us")}
                                     for k, v in (d.get("device_profile") or {}).get(
                                         "per_process", {}).items()
                                     if "SparseCore" not in k}}
dp = root / "deep" / "deep_result.json"
if dp.is_file():
    (out / "deep.json").write_text(dp.read_text())
for p in sorted((root / "deep").glob("l1_*.md")):
    (out / p.name).write_text(p.read_text())

(out / "summary.json").write_text(json.dumps(S, indent=1))
rows = ["| arm | median µs | p90 µs | slope µs | finite | MLA/call | gather SC busy | TC busy |",
        "|---|---|---|---|---|---|---|---|"]
for n, a in arms.items():
    pc = next(iter((a.get("profile_per_call") or {}).values()), None) or {}
    f = lambda x: f"{x:.2f}" if isinstance(x, (int, float)) else str(x)
    rows.append(f"| {n} | {f(a['median_us'])} | {f(a['p90_us'])} | {f(a['slope_t1_median_us'])} | "
                f"{a['output_finite']} | {f(pc.get('mla_us'))} | {f(pc.get('sc_gather_busy_us'))} | "
                f"{f(pc.get('tc_busy_excl_gather_wait_us'))} |")
(out / "report.md").write_text("# kpd decode export\n\n" + "\n".join(rows) + "\n\nverify: "
                               + json.dumps(S["verify"]) + "\n")
print("EXPORT DONE", len(arms))
