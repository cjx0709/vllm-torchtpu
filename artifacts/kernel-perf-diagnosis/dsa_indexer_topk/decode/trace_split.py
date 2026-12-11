"""Per-arm op split and TC/SC busy/idle timeline from the job's xplane traces (pure Python).

  python3 trace_split.py PROFILE_ROOT OUT_JSON

Uses TIL tools/e2e_gap_analyzer/xplane_parser.py (protobuf wire decoder, no TF). For every
XLA module window on /device:TPU:0 and :1 (one window = one M-call loop of one arm) it reports:
  ops        per op family (name with .N suffix stripped): count, total and per-call us
  tc         TC busy (union of XLA Ops), idle, window length
  sc         per SparseCore: Sparse Core Ops busy, TEC 0 busy, module busy
  steady     one steady iteration (between consecutive score-kernel starts, or window / M):
             ordered TC op list with start offsets and the TC idle gaps > 0.2 us
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import xplane_parser as xp

root, out = Path(sys.argv[1]), Path(sys.argv[2])
SCORE = "fp8_paged_mqa_logits"


def fam(name):
    return re.sub(r"(\.\d+)+(?=$|\.)", "", re.sub(r"\.(clone|metadata_\d+_|inputs_\d+_)", "", name))


def abs_events(line):
    base = line.timestamp_ns * 1000
    return sorted(((base + e.start_ps) / 1e6, e.duration_ps / 1e6, e.label) for e in line.events)


def union(iv):
    tot, cur_s, cur_e = 0.0, None, None
    for s, d, _ in sorted(iv):
        e = s + d
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def analyze(pb):
    cap = xp.parse_xplane_bytes(pb.read_bytes(), keep_event_stats=False, include_low_level_tracks=True)
    planes = {p.name: {l.label: abs_events(l) for l in p.lines} for p in cap.planes}
    res = {}
    for dev in ("/device:TPU:0", "/device:TPU:1"):
        P = planes.get(dev)
        if not P:
            continue
        mods = P.get("XLA Modules", [])
        ops = P.get("XLA Ops", [])
        scs = {n: L for n, L in planes.items() if n.startswith(dev + " SparseCore")}
        for (ms, md, mname) in mods:
            me = ms + md
            m_ops = [o for o in ops if ms <= o[0] < me]
            mm = re.search(r"run_P([A-Za-z0-9]+)_M(\d+)", mname)
            key = mm.group(1) if mm else mname
            M = int(mm.group(2)) if mm else 1
            fams = defaultdict(lambda: [0, 0.0])
            for s, d, n in m_ops:
                f = fams[fam(n)]
                f[0] += 1
                f[1] += d
            tc_busy = union([o for o in m_ops if not o[2].startswith("while")])
            sc_out = {}
            for sname, L in scs.items():
                sops = [o for o in L.get("Sparse Core Ops", []) if ms <= o[0] < me]
                sf = defaultdict(lambda: [0, 0.0])
                for s, d, n in sops:
                    sf[fam(n)][0] += 1
                    sf[fam(n)][1] += d
                tec = [o for o in L.get("TEC 0", []) if ms <= o[0] < me and not o[2].startswith("ep_")]
                tf = defaultdict(lambda: [0, 0.0])
                for s, d, n in tec:
                    tf[fam(n)][0] += 1
                    tf[fam(n)][1] += d
                sc_out[sname.split(" ", 1)[1]] = {
                    "sc_ops_busy_us": union(sops), "tec0_busy_us": union(tec),
                    "module_busy_us": union([o for o in L.get("Sparse Core Modules", [])
                                             if ms <= o[0] < me]),
                    "sc_ops": {k: {"n": v[0], "us": round(v[1], 3)} for k, v in sf.items()},
                    "tec0_ops": {k: {"n": v[0], "us": round(v[1], 3)} for k, v in tf.items()}}
            starts = [o[0] for o in m_ops if SCORE in o[2]]
            steady = None
            if len(starts) >= 3:
                a, b = starts[-3], starts[-2]
            elif len(starts) == 2:
                a, b = starts
            else:
                a, b = None, None
            if a is not None:
                it = [o for o in m_ops if a <= o[0] < b and not o[2].startswith("while")]
                gaps, last = [], a
                for s, d, n in it:
                    if s > last + 0.2:
                        gaps.append([round(last - a, 2), round(s - last, 2), n])
                    last = max(last, s + d)
                sc_it = {}
                for sname, L in scs.items():
                    sc_it[sname.split(" ", 1)[1]] = [
                        [round(s - a, 2), round(d, 2), n] for s, d, n in L.get("Sparse Core Ops", [])
                        if a <= s < b and d > 0.05]
                steady = {"period_us": round(b - a, 3), "tc_busy_us": round(union(it), 3),
                          "tc_ops": [[round(s - a, 2), round(d, 2), n] for s, d, n in it if d > 0.05],
                          "tc_gaps": gaps, "sc_ops": sc_it}
            res.setdefault(key, {})[dev] = {
                "module": mname, "M": M, "window_us": round(md, 3), "n_ops": len(m_ops),
                "tc_busy_us": round(tc_busy, 3), "tc_idle_us": round(md - tc_busy, 3),
                "ops": {k: {"n": v[0], "us": round(v[1], 3), "per_call_us": round(v[1] / M, 3)}
                        for k, v in sorted(fams.items(), key=lambda kv: -kv[1][1])},
                "sc": sc_out, "steady": steady}
    return {"planes": sorted(planes), "warnings": cap.warnings[:10], "modules": res}


report = {}
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    pbs = sorted(d.rglob("*.xplane.pb"))
    report[d.name] = {"files": [str(p.relative_to(root)) for p in pbs]}
    for pb in pbs[:1]:
        try:
            report[d.name].update(analyze(pb))
        except Exception as e:
            report[d.name]["error"] = repr(e)
out.write_text(json.dumps(report, indent=1))
print("trace_split", {k: sorted(v.get("modules", {})) for k, v in report.items()})
