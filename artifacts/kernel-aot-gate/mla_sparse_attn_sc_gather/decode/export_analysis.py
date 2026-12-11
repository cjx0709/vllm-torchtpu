"""Falcon custom analysis (read-only, CPU): export the audit evidence of exp-6grqvfmz1b.

Reads $ARTIFACT_LOCAL_DIR (art-luo0gwy6ab), writes $RESULT_LOCAL_DIR/{summary.json, report.md,
entry_<run>.txt}. Steps:
  1. re-hash every artifact file against SHA256SUMS.artifact;
  2. per compile run: aot JSON (minus the long entry line dump), ENTRY op counts, custom calls
     with vmem_limit / used_scoped_memory, collectives anywhere in the module;
  3. ENTRY unified diffs arm0 vs cand per shape, and cand vs candabi (TP);
  4. llo_audit.json: programs with VMEM_TO_VMEM_DMA / hard redlines, per-program spill /
     bundles top lists, unpaired cand programs, paired advisories (NON_ISOMORPHIC etc.).
"""
import difflib
import hashlib
import json
import os
import re
from pathlib import Path

root = Path(os.environ["ARTIFACT_LOCAL_DIR"]).resolve()
out = Path(os.environ["RESULT_LOCAL_DIR"])
out.mkdir(parents=True, exist_ok=True)
S = {}

# 1. integrity
rec = {}
for line in (root / "SHA256SUMS.artifact").read_text().splitlines():
    h, _, name = line.partition("  ")
    rec[name.removeprefix("./")] = h
act = {}
for p in sorted(root.rglob("*")):
    if p.is_file() and p.name != "SHA256SUMS.artifact":
        act[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
S["verify"] = dict(recorded=len(rec), actual=len(act),
                   mismatch={k: (rec[k], a) for k, a in act.items() if k in rec and rec[k] != a},
                   missing=sorted(set(rec) - set(act)), extra=sorted(set(act) - set(rec)))
S["sizes"] = {k: (root / k).stat().st_size for k in act if not k.startswith("bundles/")}
for n in ("exit_codes.txt", "versions.json", "framework_sha_check.txt", "embedded_sha_check.txt",
          "framework_sha.txt", "embedded_SHA256SUMS"):
    p = root / n
    S[n] = p.read_text()[:20000] if p.is_file() else None


# 2. compile runs
def entry(txt):
    m = re.search(r"^ENTRY .*?^}", txt, re.S | re.M)
    return m.group(0) if m else ""


H, ent = {}, {}
S["aot"] = {}
for p in sorted((root / "aot").glob("*.json")):
    d = json.loads(p.read_text())
    ha = d.get("hlo_audit") or {}
    ha.pop("entry_lines", None)
    S["aot"][p.stem] = d
for p in sorted((root / "aot").glob("*.optimized_hlo.txt")):
    k = p.name.replace(".optimized_hlo.txt", "")
    t = p.read_text()
    H[k] = t
    ent[k] = entry(t)
    (out / f"entry_{k}.txt").write_text(ent[k])

COLL = r"\b(all-to-all|all-gather|all-reduce|collective-permute|reduce-scatter)(-start|-done)?\("
S["collectives_anywhere"] = {}
S["vmem"] = {}
for k, t in H.items():
    lines = t.splitlines()
    hits = [i for i, l in enumerate(lines) if re.search(COLL, l) or "partition-id(" in l
            or "replica-id(" in l]
    S["collectives_anywhere"][k] = [[x[:400] for x in lines[max(0, i - 1): i + 2]]
                                    for i in hits[:8]]
    vm = []
    for l in lines:
        if "custom_call_target=" not in l:
            continue
        name = re.match(r"\s*(?:ROOT\s+)?(%?[\w.\-]+)\s*=", l)
        tgt = re.search(r'custom_call_target="([^"]+)"', l)
        kn = re.findall(r'(?:kernel_name|name)\\?"?\s*[:=]\s*\\?"([A-Za-z0-9_.\-]{3,80})', l)
        lim = re.findall(r'vmem_limit_bytes\\?"?\s*[:=]\s*\\?"?(\d+)', l)
        used = re.search(r"used_scoped_memory_configs=\{([^}]*)\}", l)
        backend = re.search(r'backend_config="?(\{.{0,300})', l)
        vm.append(dict(name=name.group(1) if name else None, target=tgt.group(1) if tgt else None,
                       kernel_names=sorted(set(kn))[:6], vmem_limit_bytes=sorted(set(lim)),
                       used_scoped_memory=used.group(1)[:600] if used else None,
                       backend_head=backend.group(1)[:300] if backend else None,
                       in_entry=name is not None and name.group(1) in ent[k]))
    S["vmem"][k] = vm
    S["vmem_limit_values"] = S.get("vmem_limit_values", {})
    S["vmem_limit_values"][k] = sorted(set(int(x) for x in re.findall(
        r'vmem_limit_bytes\\?"?\s*[:=]\s*\\?"?(\d+)', t)))
    S.setdefault("used_scoped_all", {})[k] = sorted(set(re.findall(
        r"used_scoped_memory_configs=\{([^}]*)\}", t)))[:40]

# 3. ENTRY diffs
def d(a, b, n=500):
    if a not in ent or b not in ent:
        return None
    x = list(difflib.unified_diff(ent[a].splitlines(), ent[b].splitlines(), lineterm="", n=0))
    return [l[:500] for l in x[:n]]


S["entry_diffs"] = {f"{a}__{b}": d(a, b) for a, b in (
    ("arm0_F", "cand_F"), ("arm0_TP", "cand_TP"), ("arm0_B12", "cand_B12"),
    ("cand_TP", "candabi_TP"))}

# 4. LLO audit
la = json.loads((root / "llo_audit.json").read_text())
S["llo_totals"] = la.get("totals")
S["llo_pair_summary"] = la.get("pair_summary")
S["llo_inventory"] = {k: {kk: v.get(kk) for kk in ("files", "bytes", "sc_files", "sc_bytes",
                                                    "sc_names")}
                      for k, v in la.get("inventory", {}).items()}
v2v, red, per_run = {}, {}, {}
for key, rep in la.get("profiles", {}).items():
    run = key.split("/", 1)[0]
    c = rep.get("candidate") or {}
    if c.get("vmem_to_vmem_dma_count"):
        v2v[key] = c["vmem_to_vmem_dma_count"]
    if rep.get("hard_redlines"):
        red[key] = rep["hard_redlines"]
    per_run.setdefault(run, []).append(dict(
        prog=key.split("/", 1)[1], bundles=c.get("bundles_total", 0), spill=c.get("spill_total", 0),
        v2v=c.get("vmem_to_vmem_dma_count", 0), shalt=c.get("shalt_err_count", 0),
        dma_wait=c.get("dma_wait_count", 0),
        adv=[f.get("code") for f in rep.get("advisories", []) or []]))
S["vmem_to_vmem_programs"] = v2v
S["hard_redlines_detail"] = red
S["top_programs"] = {r: {"by_bundles": sorted(v, key=lambda x: -x["bundles"])[:25],
                         "by_spill": [x for x in sorted(v, key=lambda x: -x["spill"]) if x["spill"]][:15],
                         "with_shalt": [x for x in v if x["shalt"]][:40],
                         "with_adv": [x for x in v if x["adv"]][:40]}
                     for r, v in per_run.items()}
unp, iso = {}, {}
for key, v in la.get("pairs", {}).items():
    run = key.split("/", 1)[0]
    if v.get("baseline") is None:
        c = (la["profiles"].get(key) or {}).get("candidate") or {}
        unp.setdefault(run, []).append(dict(prog=key.split("/", 1)[1], norm=v.get("norm"),
                                            bundles=c.get("bundles_total"),
                                            spill=c.get("spill_total")))
        continue
    rep = v.get("report") or {}
    advs = rep.get("advisories", []) or []
    if any(f.get("code") == "NON_ISOMORPHIC_LOOP_STRUCTURE" for f in advs) or rep.get("hard_redlines"):
        iso[key] = dict(baseline=v["baseline"], advisories=advs,
                        comparison=rep.get("comparison"))
# arm0 programs without a cand partner (per shape)
arm_only = {}
for run, inv in la.get("inventory", {}).items():
    if not run.startswith("arm0_"):
        continue
    shape = run.split("_", 1)[1]
    paired = {v["baseline"] for k, v in la.get("pairs", {}).items()
              if k.startswith(f"cand_{shape}/") and v.get("baseline")}
    rest = [r for r in inv["bundle_files"] if f"{run}/{r}" not in paired]
    arm_only[run] = [dict(prog=r, bundles=((la["profiles"].get(f"{run}/{r}") or {}).get("candidate")
                                           or {}).get("bundles_total"),
                          v2v=((la["profiles"].get(f"{run}/{r}") or {}).get("candidate")
                               or {}).get("vmem_to_vmem_dma_count")) for r in rest]
S["cand_unpaired"] = unp
S["arm0_unpaired"] = arm_only
S["paired_flagged"] = iso
# small example of the VMEM->VMEM DMA lines
ex = {}
bt = root / "bundles" / "llo_bundles.tgz"
if bt.is_file() and v2v:
    import tarfile
    with tarfile.open(bt) as tf:
        names = {m.name.lstrip("./"): m for m in tf.getmembers()}
        for key in list(v2v)[:6]:
            m = names.get(key)
            if m is None:
                continue
            txt = tf.extractfile(m).read().decode("utf-8", "replace")
            ex[key] = [l.strip()[:400] for l in txt.splitlines()
                       if re.search(r"dma", l) and l.count("vmem:") >= 2][:6]
S["vmem_to_vmem_examples"] = ex
ec = root / "exec_checks.json"
S["exec_checks"] = json.loads(ec.read_text()) if ec.is_file() else None
(out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
(out / "report.md").write_text(
    f"# ag export exp-6grqvfmz1b\n\nverify: recorded {len(rec)}, actual {len(act)}, "
    f"mismatch {len(S['verify']['mismatch'])}, missing {len(S['verify']['missing'])}\n")
print("done", len(json.dumps(S, default=str)))
