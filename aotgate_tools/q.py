import json,re
from pathlib import Path
R=Path.home()/"runs/ag2"
L=json.loads((R/"llo_audit.json").read_text())
for k,v in L["pairs"].items():
    rep=v["report"]
    if rep is None:
        print("UNMATCHED",k[-80:]); continue
    codes=[f["code"] for f in rep["advisories"] if f["code"] in ("NON_ISOMORPHIC_LOOP_STRUCTURE","STEADY_STATE_BRANCH_INCREASE")]
    if codes:
        d=rep.get("comparison",{}).get("deltas",{})
        print("PAIR",k[-70:],codes,{x:d.get(x) for x in ("spill_total","bundles_total","steady_branch_sbr","max_loop_depth")})
for run in ("arm0_P0","cand_P0"):
    h=(R/"aot"/f"{run}.optimized_hlo.txt").read_text()
    lims=set(re.findall(r'vmem_limit[^0-9]{0,12}(\d{6,})',h))
    print(run,"vmem_limit",sorted(lims))
