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
"""Standalone block_topk cost sweep (RadixArk dev machine, device 0 only).

  PYTHONPATH=<framework>/src python3 bt_cost.py OUT.json [--quick]

Per-call time = paired slope (T(32) - T(4)) / 28 of a fori_loop that carries the lengths
through optimization_barrier (frozen bench loop shape), rep 0 dropped, median.
Scores are f32 N(0,1) over the full 524288 width, -inf past each row's length;
maxima are the exact 8-key block maxima (as the score kernel supplies them).
"""

import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import vllm_torchtpu  # noqa: F401
from vllm_torchtpu.kernels.deepseek_v41.index_selection import block_topk as bt

W, BLK = 524288, 8
MS = (4, 32)
quick = "--quick" in sys.argv
REPS = 4 if quick else 12


def make(rows, length, seed=0):
    rng = np.random.default_rng(seed)
    sc = rng.standard_normal((rows, W), dtype=np.float32)
    ln = np.full((rows,), length, np.int32)
    sc[np.arange(W)[None, :] >= ln[:, None]] = -np.inf
    mx = sc.reshape(rows, -1, BLK).max(-1)
    return jnp.asarray(sc), jnp.asarray(ln), jnp.asarray(mx)


def loop(k, m):
    def f(s, lens, mx):
        def call(lens_):
            return bt.block_topk(
                s,
                lens_,
                k=k,
                block_size=BLK,
                maxima=mx,
                maxima_block=BLK,
                return_scores=True,
            )

        o0 = call(lens)

        def body(_, c):
            lc, o = c
            lc, o = lax.optimization_barrier((lc, o))
            return (lc, call(lc))

        return lax.fori_loop(0, m - 1, body, (lens, o0))[1]

    return jax.jit(f)


def tcall(c, a):
    t0 = time.perf_counter()
    jax.block_until_ready(c(*a))
    return time.perf_counter() - t0


def measure(rows, length, k):
    a = make(rows, length)
    comp = {m: loop(k, m).lower(*a).compile() for m in MS}
    for m in MS:
        for _ in range(3):
            tcall(comp[m], a)
    t = {m: [] for m in MS}
    for _ in range(REPS):
        for m in MS:
            t[m].append(tcall(comp[m], a))
    s = [(t[32][i] - t[4][i]) / 28 * 1e6 for i in range(1, REPS)]
    plan = bt._selection_plan(
        rows, W, k, BLK, BLK, 0, forced=False, publish=0, return_scores=True
    )
    return {
        "rows": rows,
        "len": length,
        "k": k,
        "us": round(float(np.median(s)), 3),
        "us_min": round(float(min(s)), 3),
        "us_max": round(float(max(s)), 3),
        "plan": None if plan is None else [int(x) for x in plan],
    }


CFG = []
for L in (2048, 8192, 16384, 22496, 32768, 44992, 65536, 98304, 131072, 262144, 524288):
    CFG.append((32, L, 2048))
for r in (16, 48, 64, 96):
    CFG.append((r, 44992, 2048))
for k in (256, 512, 1024):
    CFG.append((32, 44992, k))
CFG.append((32, 0, 2048))
if quick:
    CFG = CFG[:2]

res = {
    "jax": jax.__version__,
    "device": str(jax.devices()[0]),
    "reps": REPS,
    "runs": [],
}
for rows, L, k in CFG:
    try:
        r = measure(rows, L, k)
    except Exception as e:
        r = {"rows": rows, "len": L, "k": k, "error": repr(e)[:300]}
    res["runs"].append(r)
    print(json.dumps(r), flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump(res, f)
print("done", flush=True)
