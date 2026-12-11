"""TC/SC op split and busy/idle timeline from xplane traces (pure Python, no TF).

  python3 trace_timeline.py PROFILE_DIR OUT_JSON

Uses TIL tools/e2e_gap_analyzer/xplane_parser.py. For every XLA module on /device:TPU:0
whose name contains "run_" (one module = one M-call chain of one arm) it reports, per call
(module length / M parsed from the name "..._M<n>"):
  ops       per op family (".N" suffixes stripped) on the TC "XLA Ops" line: count, us
  tc        TC busy = union of XLA Ops, idle = window - busy
  sc        per SparseCore plane: union of "Sparse Core Ops" inside the window
  overlap   TC busy intersect SC busy; both-idle time
  tiles     ordered score-kernel (fp8_paged_mqa_logits) and SC (streaming_topk) intervals
            relative to the module start, so serial vs pipelined tiles can be read off
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import xplane_parser as xp

SCORE = "fp8_paged_mqa_logits"
TOPK = "streaming_topk"
FALLBACK_M = 2


def fam(name):
    return re.sub(r"(\.\d+)+$", "", name)


def events(line):
    base = line.timestamp_ns * 1000
    return sorted(((base + e.start_ps) / 1e6, (base + e.start_ps + e.duration_ps) / 1e6,
                   e.label) for e in line.events)


def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(u):
    return sum(e - s for s, e in u)


def inter(a, b):
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        tot += max(0.0, e - s)
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def analyze(pb):
    cap = xp.parse_xplane_bytes(pb.read_bytes(), keep_event_stats=False,
                                include_low_level_tracks=False)
    dev = "/device:TPU:0"
    mods, ops, sc = [], [], defaultdict(list)
    for p in cap.planes:
        for ln in p.lines:
            if p.name == dev and ln.label == "XLA Modules":
                mods += events(ln)
            elif p.name == dev and ln.label == "XLA Ops":
                ops += events(ln)
            elif p.name.startswith(dev + " SparseCore") and ln.label == "Sparse Core Ops":
                sc[p.name] += events(ln)
    res = []
    for ms, me, mname in mods:
        mm = re.search(r"run_(\w+?)_M(\d+)", mname)
        if mm:
            m = int(mm.group(2))
        elif re.match(r"jit_run(\.\d+)?$", mname):
            m = FALLBACK_M  # frozen bench.py --profile traces its M=2 program "jit_run"
        else:
            continue
        win = me - ms
        tc = [(s, e, n) for s, e, n in ops if s >= ms and e <= me]
        tcu = union([(s, e) for s, e, _ in tc])
        fams = defaultdict(lambda: [0, 0.0])
        for s, e, n in tc:
            f = fams[fam(n)]
            f[0] += 1
            f[1] += e - s
        scu_all, sc_planes = [], {}
        for pn, lst in sc.items():
            u = union([(s, e) for s, e, _ in lst if s >= ms and e <= me])
            sc_planes[pn] = length(u) / m
            scu_all += u
        scu = union(scu_all)
        any_u = union(tcu + scu)
        score_iv = [(round(s - ms, 1), round(e - ms, 1)) for s, e, n in tc if SCORE in n]
        sc0 = sorted(sc.get(dev + " SparseCore 0", []))
        topk_iv = [(round(s - ms, 1), round(e - ms, 1), n) for s, e, n in sc0
                   if s >= ms and e <= me and (e - s) > 5.0]
        top = sorted(((v[1] / m, k, v[0] // m) for k, v in fams.items()), reverse=True)[:25]
        res.append(dict(
            module=mname, M=m, window_us=win, per_call_us=win / m,
            tc_busy_us_per_call=length(tcu) / m, tc_idle_us_per_call=(win - length(tcu)) / m,
            sc_busy_us_per_call=length(scu) / m, sc_busy_by_plane_per_call=sc_planes,
            tc_sc_overlap_us_per_call=inter(tcu, scu) / m,
            both_idle_us_per_call=(win - length(any_u)) / m,
            score_kernel_us_per_call=sum(e - s for s, e in score_iv) / m,
            score_kernel_count=len(score_iv),
            top_ops_per_call=[dict(op=k, us=round(us, 2), n=n) for us, k, n in top],
            score_tiles=score_iv, sc0_events_gt5us=topk_iv[:64]))
    return res


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    summary = {}
    for pb in sorted(root.rglob("*.xplane.pb")):
        try:
            summary[str(pb.relative_to(root))] = analyze(pb)
        except Exception as e:  # noqa: BLE001
            summary[str(pb.relative_to(root))] = {"error": repr(e)}
    out.write_text(json.dumps(summary, indent=1))
    print("trace_timeline", out, len(summary), flush=True)


if __name__ == "__main__":
    main()
