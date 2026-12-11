#!/bin/bash
set -u
R=$HOME/runs/ag2
T=$HOME/aotgate-tools/aotgate_tools
G=$HOME/bench/artifacts/kernel-aot-gate/dsa_indexer_topk/prefill
F=$HOME/bench/artifacts/kernel-eval-freeze/dsa_indexer_topk/prefill
mkdir -p "$R/aot" "$R/dump" "$R/logs"
export TPU_GLM_DENSE_INDEXER_V2=1 TPU_SKIP_MDS_QUERY=1
unset TPU_STREAMIDX_CHUNK_TOKENS
: > "$R/exit_codes.txt"
for fw in arm0:base cand:indexer-prefill-topk; do
  tag=${fw%%:*}; wt=${fw#*:}
  echo "$tag $(git -C "$HOME/$wt" rev-parse HEAD) dirty=$(git -C "$HOME/$wt" status --short | wc -l)" >> "$R/exit_codes.txt"
  PYTHONPATH=$HOME/$wt/src "$HOME/v012/bin/python" -c "import importlib.util as u;print('origin',u.find_spec('vllm_torchtpu').origin)" >> "$R/exit_codes.txt" 2>&1
  for s in P0 S49 S61 B512 B128 B1000; do
    run=${tag}_$s; d=$R/dump/$run; rm -rf "$d"; mkdir -p "$d/llo" "$d/sc"
    flags=""
    [ "$s" != S61 ] && flags="--xla_jf_dump_to=$d/llo --xla_jf_dump_llo_text=true --xla_sc_dump_bundles_to=$d/sc"
    (cd "$R" && LIBTPU_INIT_ARGS="$flags" PYTHONPATH=$HOME/$wt/src:$HOME/bench:$F timeout 900 \
      "$HOME/v012/bin/python" "$T/aot_one_v2.py" --variant arm0 --shape "$s" --out "$R/aot" --tag "$tag") \
      > "$R/logs/$run.log" 2>&1
    echo "$run rc=$?" >> "$R/exit_codes.txt"
  done
done
(cd "$R" && PYTHONPATH=$T "$HOME/v012/bin/python" "$G/audit_dumps.py" "$R/dump" "$R/llo_audit.json" > "$R/logs/audit_dumps.log" 2>&1); echo "audit_dumps rc=$?" >> "$R/exit_codes.txt"
"$HOME/v012/bin/python" "$T/scan.py" "$R" > "$R/small.json" 2> "$R/logs/scan.err"
echo "scan rc=$?" >> "$R/exit_codes.txt"
echo AG2_DONE >> "$R/exit_codes.txt"
