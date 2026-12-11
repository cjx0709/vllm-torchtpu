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
"""TPU: run the frozen dsa_indexer_topk/prefill Arm 0 (glm52_dense_indexer,
production call) once per prod_1m case, take the top-2048 ids, and measure the
per-64-token-chunk unique ratio u. Saves the worst-u chunk of the primary case
as the real index for the write-back probe. Uses the frozen bench files unchanged
(inputs.py, arm0.py, spec.py).

    cd <indexer freeze dir> && python3 u_tpu.py --out OUT
"""

import argparse
import hashlib
import json
import pathlib
import time

import arm0 as arm0_mod  # framework import first (env_override), as bench.py does
import inputs
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

CASES = ("prod_1m_local_skew", "prod_1m_random", "prod_1m_rising")
PRIMARY = "prod_1m_local_skew"
CH = 64
ARG_NAMES = (
    "weights",
    "cache_kv",
    "seq_lens",
    "page_indices",
    "cu_q_lens",
    "distribution",
)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)
dev = jax.devices()[0]
fn = jax.jit(
    lambda *xs: arm0_mod.arm0(
        *xs, k=arm0_mod.TOPK, scheduling_group_slot=arm0_mod.SCHEDULING_GROUP_SLOT
    )
)
res = {"device": str(dev), "chunk_tokens_env": arm0_mod.chunk_tokens()}
for name in CASES:
    c = inputs.make_inputs(name)
    args = [jax.device_put(np.asarray(c["q"]).view(np.uint8), dev)] + [
        jax.device_put(np.asarray(c[n]), dev) for n in ARG_NAMES
    ]
    q_dev = lax.bitcast_convert_type(args[0], jnp.float8_e4m3fn)
    assert arm0_mod.supported(q_dev, args[2], args[4], args[3]), name
    t0 = time.time()
    topk = np.asarray(jax.block_until_ready(fn(*args)))
    secs = time.time() - t0
    lens = inputs.visible_lengths(c)
    valid = topk >= 0
    T, K = topk.shape
    u = []
    for ci in range(T // CH):
        blk = topk[ci * CH : (ci + 1) * CH]
        v = blk[blk >= 0]
        u.append(float(np.unique(v).size / v.size))
    adj = [
        np.intersect1d(topk[t][valid[t]], topk[t + 1][valid[t + 1]]).size / K
        for t in range(T - 1)
    ]
    worst = int(np.argmax(u))
    d = dict(
        shape=list(topk.shape),
        first_call_s=secs,
        rows_count_ok=int((valid.sum(1) == np.minimum(lens, K)).sum()),
        max_id_lt_visible=bool(np.all(topk.max(1) < lens)),
        min_id=int(topk.min()),
        u_per_chunk=u,
        u_min=min(u),
        u_median=float(np.median(u)),
        u_max=max(u),
        worst_chunk=worst,
        adjacent_overlap_median=float(np.median(adj)),
        adjacent_overlap_min=float(min(adj)),
        frac_in_last_4096=float((topk >= lens[:, None] - 4096).mean()),
        topk_sha256=hashlib.sha256(topk.astype(np.int32).tobytes()).hexdigest(),
    )
    np.save(out / f"{name}_topk_tpu.npy", topk.astype(np.int32))
    if name == PRIMARY:
        chunk = topk[worst * CH : (worst + 1) * CH].astype(np.int32)
        assert chunk.min() >= 0 and chunk.max() < 61440, (chunk.min(), chunk.max())
        np.save(out / "real_idx_chunk.npy", chunk)
        d["real_idx_chunk_sha256"] = hashlib.sha256(
            (out / "real_idx_chunk.npy").read_bytes()
        ).hexdigest()
    res[name] = d
    print(
        "U_TPU",
        name,
        json.dumps({k: v for k, v in d.items() if k != "u_per_chunk"}),
        flush=True,
    )
(out / "u_tpu.json").write_text(json.dumps(res, indent=1))
