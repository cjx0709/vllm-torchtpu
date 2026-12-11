# Round 2 dev run on the RadixArk box: numerics, then 3 alternating timing sweeps.
# Run under: flock ~/tpu.lock timeout 3000 bash ~/r2/dev.sh
set -u
cd ~/r2
OB="$HOME/v012/bin/python -u opt_bench.py"
O=~/runs/r2dev
mkdir -p $O
ARMS="arm0:base r1:mla-decode-live-rows r2:mla-decode-kvlen-cut"
for a in $ARMS; do n=${a%%:*}; w=${a##*:}
  PYTHONPATH=~/$w/src:. $OB --mode numerics --arm $n --out $O > $O/num_$n.log 2>&1
  echo "numerics_$n rc=$?"; done
for rep in 0 1 2; do for a in $ARMS; do n=${a%%:*}; w=${a##*:}
  P=""; [ $rep = 0 ] && P="--profile"
  PYTHONPATH=~/$w/src:. $OB --mode time --arm $n --rep $rep $P --out $O > $O/time_${n}_$rep.log 2>&1
  echo "time_${n}_$rep rc=$?"; done; done
PYTHONPATH=~/base/src:. $OB --mode summarize --out $O > $O/summarize.log 2>&1
echo "summarize rc=$?"
$HOME/v012/bin/python - <<'PY'
import json, os
S = json.load(open(os.path.expanduser("~/runs/r2dev/summary.json")))
keep = ("median_us", "p90_us", "p10_us", "slope_t1_median_us", "n")
small = {k: S.get(k) for k in ("r1_vs_arm0_rel", "r2_vs_arm0_rel", "r2_vs_r1_rel", "numerics")}
small["arms"] = {n: {k: a[k] for k in keep} | {
    "rep_medians": {r: v["median_us"] for r, v in a["reps"].items()},
    "names": [v["gather_names"] for v in a["reps"].values()],
    "profile_per_call": a["profile_per_call"]} for n, a in S["arms"].items()}
json.dump(small, open(os.path.expanduser("~/runs/r2dev_small.json"), "w"), indent=1)
PY
echo R2DEV_DONE
