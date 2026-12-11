#!/bin/bash
# shellcheck disable=SC2086
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Round-2 dev runs (not for merge). Usage: r2_run.sh aot|bench NAME FRAMEWORK_WORKTREE [ARMS]
set -u
mode=$1 name=$2 fw=$3 arms=${4:-}
export KPD_FREEZE_DIR=$HOME/bench/artifacts/kernel-eval-freeze/dsa_indexer_topk/prefill
export PYTHONPATH=$HOME/$fw/src:$HOME/indexer-prefill-score-bench/devbench:$KPD_FREEZE_DIR
PY="$HOME/v012/bin/python -u $HOME/indexer-prefill-score-bench/devbench/r2_bench.py"
O=$HOME/runs/$name
mkdir -p "$O"
cd "$O" || exit 1
git -C "$HOME/$fw" log --oneline -1
if [ "$mode" = aot ]; then
  tags=${arms:-qs6,qs8}
  for tag in ${tags//,/ }; do
    qs=${tag:2:1} mxu=
    [ "${tag:3}" = m ] && mxu=--mxu
    d=$O/dump_$tag
    rm -rf "$d" && mkdir -p "$d"
    LIBTPU_INIT_ARGS="--xla_jf_dump_to=$d --xla_jf_dump_llo_text=true" \
      $PY --mode aot --tag "$tag" --qs "$qs" $mxu --out "$O"
    echo "aot_$tag rc=$?"
    $PY --mode spill --dump "$d" --out "$O/spill_$tag.json" > /dev/null
    echo "spill_$tag rc=$?"
  done
  "$HOME/v012/bin/python" - "$O" "$tags" <<'PY'
import json, pathlib, sys
o = pathlib.Path(sys.argv[1])
small = {}
for tag in sys.argv[2].split(","):
    s = json.loads((o / f"spill_{tag}.json").read_text())
    a = json.loads((o / f"aot_{tag}.json").read_text())
    small[tag] = dict(compile_s=round(a["compile_s"], 1), hlo=a["hlo_sha256"][:12],
                            scoped=[x[-160:] for x in a["scoped"]][:4],
                            spill={k[-90:]: v for k, v in s.items()})
(o.parent / f"{o.name}_small.json").write_text(json.dumps(small, indent=0))
PY
else
  $PY --mode bench --out "$O" --arms "$arms" --summary "$HOME/runs/${name}_small.json"
  echo "bench rc=$?"
fi
echo R2_DONE
