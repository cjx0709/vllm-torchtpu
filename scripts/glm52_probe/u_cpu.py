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
"""CPU: per-64-token-chunk unique-row ratio u of the indexer top-2048 on the frozen
dsa_indexer_topk/prefill synthetic inputs (oracle semantics of reference.py, float32
matmul then bf16 rounding of dots, exact top-k via argpartition).

    PYTHONPATH=<indexer freeze dir> python u_cpu.py --case prod_1m_local_skew --out OUT
"""

import argparse
import json
import pathlib
import time

import inputs
import ml_dtypes
import numpy as np
import reference

ap = argparse.ArgumentParser()
ap.add_argument("--case", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
c = inputs.make_inputs(a.case)
kf, ks = reference.unpack_sal(c["cache_kv"])
P, ps = ks.shape
kf = kf.reshape(-1, kf.shape[-1]).astype(np.float32)
ks = ks.reshape(-1)
S = c["seq_lens"].shape[0]
table = np.asarray(c["page_indices"], np.int64).reshape(S, -1)
width = table.shape[1] * ps
T = c["q"].shape[0]
lengths, seq_of = reference.row_lengths(
    c["seq_lens"], c["cu_q_lens"], c["distribution"], T, width
)
qf = np.asarray(c["q"]).astype(np.float32)
wf = np.asarray(c["weights"], np.float64)
K = 2048
topk = np.full((T, K), -1, np.int64)
t0 = time.time()
for t in range(T):
    n = int(lengths[t])
    j = np.arange(n)
    slots = table[seq_of[t], j // ps] * ps + j % ps
    d = (qf[t] @ kf[slots].T).astype(ml_dtypes.bfloat16).astype(np.float64)
    s = (np.maximum(d, 0) * wf[t][:, None]).sum(0) * ks[slots]
    m = min(K, n)
    topk[t, :m] = np.argpartition(-s, m - 1)[:m]
print("scored", T, "rows in", round(time.time() - t0, 1), "s", flush=True)
CH = 64
u = []
for ci in range(T // CH):
    blk = topk[ci * CH : (ci + 1) * CH]
    v = blk[blk >= 0]
    u.append(np.unique(v).size / v.size)
# overlap of adjacent tokens and with the chunk's first token
adj = [np.intersect1d(topk[t], topk[t + 1]).size / K for t in range(0, T - 1)]
res = dict(
    case=a.case,
    T=T,
    K=K,
    chunk=CH,
    visible_min=int(lengths.min()),
    visible_max=int(lengths.max()),
    u_per_chunk=u,
    u_min=min(u),
    u_median=float(np.median(u)),
    u_max=max(u),
    adjacent_token_overlap_median=float(np.median(adj)),
    adjacent_token_overlap_min=float(min(adj)),
    frac_in_last_4096=float((topk >= lengths[:, None] - 4096).mean()),
    frac_in_first_16=float((topk < 16).mean()),
)
out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{a.case}_topk_cpu.npy", topk.astype(np.int32))
(out / f"{a.case}_u_cpu.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "u_per_chunk"}), flush=True)
