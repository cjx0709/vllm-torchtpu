#!/bin/bash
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

# shellcheck disable=SC2086
# Round-3 dev runs (not for merge).
#   r3_run.sh decode NAME FRAMEWORK_WORKTREE
#   r3_run.sh bench NAME FRAMEWORK_WORKTREE ARMS
set -u
mode=$1 name=$2 fw=$3 arms=${4:-}
B=$HOME/indexer-prefill-score-bench/devbench
F=$HOME/bench/artifacts/kernel-eval-freeze/dsa_indexer_topk
PY="$HOME/v012/bin/python -u"
mkdir -p "$HOME/runs"
git -C "$HOME/$fw" log --oneline -1
if [ "$mode" = decode ]; then
  cd "$F/decode" || exit 1
  PYTHONPATH=$HOME/$fw/src:$F/decode $PY $B/r3_decode.py --out "$HOME/runs/${name}.json"
  echo "decode rc=$?"
else
  export KPD_FREEZE_DIR=$F/prefill
  cd "$KPD_FREEZE_DIR" || exit 1
  PYTHONPATH=$HOME/$fw/src:$B:$KPD_FREEZE_DIR $PY $B/r3_bench.py \
    --out "$HOME/runs/$name" --arms "$arms" --summary "$HOME/runs/${name}_small.json"
  echo "bench rc=$?"
fi
echo R3_DONE
