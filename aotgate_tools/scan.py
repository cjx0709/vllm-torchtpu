"""ag2 scan: summarize aot_one.py JSON + LLO/SC dumps (regex subset of TIL llo_audit.py 08b6846)."""
import json, re, sys
from pathlib import Path
R = Path(sys.argv[1])
B = re.compile(r"^\s*(?:0x[0-9a-fA-F]+|\d+)\s*(?:LH|LB|LE|PB|PF|CT)?\s*:\s*(>*)\s*\{(.*)\}")
C = re.compile(r"/\*.*?\*/")
SV = re.compile(r"\bvld\b[^;]*#allocation\d+_spill\b")
SS = re.compile(r"\bvst\b[^;]*#allocation\d+_spill\b")
SA = re.compile(r"#(allocation\d+_spill)\b")
DW = re.compile(r"\bdma\.done\.wait\b")
D = re.compile(r"\bdma\.(?!done\.wait\b)[a-z0-9_.]*\b")
V2V = re.compile(r"\bdma\.vmem_to_vmem\b")
V2VC = re.compile(r"/\*\s*vmem[-_]to[-_]vmem\s*\*/")
VA = re.compile(r"\[vmem:")
SH = re.compile(r"\bshalt\.err\b")
SCOPED = re.compile(r'used_scoped_memory_configs\\?"\s*:\s*\[(.*?)\]')
SIZE = re.compile(r'size\\?"\s*:\s*\\?"(\d+)')


def scan(p):
    n = st = sp = ssp = v2v = sh = dma = md = 0
    al = set()
    for line in p.open(errors="replace"):
        m = B.match(line)
        if not m:
            continue
        n += 1
        dep = len(m.group(1))
        md = max(md, dep)
        il = dep >= 1
        st += il
        for raw in m.group(2).split(";;"):
            op = C.sub(" ", raw).strip()
            if not op:
                continue
            if SV.search(op) or SS.search(op):
                sp += 1
                ssp += il
                al.update(SA.findall(op))
            if SH.search(op):
                sh += 1
            if not DW.search(op) and D.search(op):
                dma += 1
                if V2V.search(op) or V2VC.search(raw) or len(VA.findall(op)) >= 2:
                    v2v += 1
    return dict(b=n, st=st, depth=md, spill=sp, steady_spill=ssp, allocs=len(al), v2v=v2v,
                shalt=sh, dma=dma)


out = {}
for j in sorted((R / "aot").glob("*.json")):
    a = json.loads(j.read_text())
    run = f"{a['tag']}_{a['shape']}"
    r = dict(err=a.get("error", "")[-300:] or None)
    if not r["err"]:
        h = a["hlo_audit"]
        cc = h["custom_calls"]
        names = {}
        for c in cc:
            names[c["kernel_name"] or c["target"]] = names.get(c["kernel_name"] or c["target"], 0) + 1
        hlo = (R / "aot" / (j.stem + ".optimized_hlo.txt")).read_text()
        sc = []
        for line in hlo.splitlines():
            if "custom-call(" in line and "paged_mqa" in line:
                sizes = [int(x) for blk in SCOPED.findall(line) for x in SIZE.findall(blk)]
                sc.append(max(sizes) if sizes else None)
        r.update(lower_s=round(a["lower_s"], 1), compile_s=round(a["compile_s"], 1),
                 out=a["out"], plan={k: a["plan"][k] for k in ("tile_rows", "num_tiles", "pipelined", "selector")},
                 hlo_sha=a["optimized_hlo_sha256_no_header"][:12],
                 entry={k: v for k, v in h["entry_glue"].items() if v},
                 entry_coll=sum(h["entry_collectives"].values()), all_coll=sum(h["all_collectives"].values()),
                 n_cc=len(cc), cc_names=names,
                 vmem_limit=sorted({c["vmem_limit_bytes"] for c in cc if c["vmem_limit_bytes"]}),
                 score_scoped_vmem=sorted({x for x in sc if x is not None}), score_cc_lines=len(sc),
                 temp=a.get("memory_analysis", {}).get("temp_size_in_bytes"))
    d = R / "dump" / run
    files = sorted((d / "llo").rglob("*final_bundles.txt")) if (d / "llo").exists() else []
    if files:
        prof = {f.name: scan(f) for f in files}
        tot = {k: sum(p[k] for p in prof.values()) for k in ("b", "spill", "v2v", "shalt", "dma")}
        score = {k[-70:]: v for k, v in prof.items() if "paged_mqa" in k or "dense_v2" in k}
        top = sorted(prof.items(), key=lambda kv: -kv[1]["spill"])[:3]
        r["llo"] = dict(files=len(files), tot=tot, score=score,
                        top_spill={k[-60:]: v["spill"] for k, v in top if v["spill"]})
        scf = [p for p in (d / "sc").rglob("*") if p.is_file()]
        r["sc"] = dict(files=len(scf), bytes=sum(p.stat().st_size for p in scf))
    out[run] = r
print(json.dumps(out, separators=(",", ":")))
la = R / "llo_audit.json"
if la.exists():
    L = json.loads(la.read_text())
    summ = {}
    for key, rep in L["profiles"].items():
        run = key.split("/", 1)[0]
        s = summ.setdefault(run, dict(files=0, gate_false=0, red={}, adv={}, err=0))
        s["files"] += 1
        if "error" in rep:
            s["err"] += 1
            continue
        s["gate_false"] += (not rep["gate_passed"])
        for f in rep["hard_redlines"]:
            s["red"][f["code"]] = s["red"].get(f["code"], 0) + 1
        for f in rep["advisories"]:
            s["adv"][f["code"]] = s["adv"].get(f["code"], 0) + 1
    pairs = dict(total=0, unmatched=0, adv={}, red={}, noniso=0, err=0)
    for key, v in L["pairs"].items():
        pairs["total"] += 1
        rep = v["report"]
        if rep is None:
            pairs["unmatched"] += 1
            continue
        if "error" in rep:
            pairs["err"] += 1
            continue
        for f in rep["hard_redlines"]:
            pairs["red"][f["code"]] = pairs["red"].get(f["code"], 0) + 1
        for f in rep["advisories"]:
            pairs["adv"][f["code"]] = pairs["adv"].get(f["code"], 0) + 1
        if not rep.get("comparison", {}).get("isomorphic_loop_structure", True):
            pairs["noniso"] += 1
    print(json.dumps(dict(llo_audit_profiles=summ, llo_audit_pairs=pairs), separators=(",", ":")))
