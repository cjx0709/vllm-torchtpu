"""Stage split of block_topk at the decode target shape (RadixArk dev, not TIL evidence).

  PYTHONPATH=~/base/src python stage_probe.py OUT.json

STAGE 0 = launch + per-row skeleton, 1 = + block-maxima shortlist, 2 = + gather of the
chosen blocks, 3 = full kernel. Each STAGE is a fresh import of probe_bt.py with the
constant patched. Timing: jit(fori_loop of N calls carried through optimization_barrier),
slope between N=4 and N=16, median of REPS paired samples, arms interleaved per rep.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

import vllm_torchtpu  # noqa: F401
import jax
import jax.numpy as jnp
from jax import lax

HERE = Path(__file__).resolve().parent
K, BLK, WIDTH = 2048, 8, 524288
REPS, WARM, NS = 15, 3, (4, 16)


def load(stage):
    src = (HERE / "probe_bt.py").read_text().replace("STAGE = 3", f"STAGE = {stage}", 1)
    p = HERE / f"probe_bt_s{stage}.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location(f"probe_bt_s{stage}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_inputs(rows, tokens, dist, seed=0):
    rng = np.random.default_rng(seed)
    sc = np.full((rows, WIDTH), -np.inf, np.float32)
    live = rng.standard_normal((rows, tokens), dtype=np.float32)
    if dist == "recency":
        live += np.linspace(0, 3, tokens, dtype=np.float32)[None]
    if dist == "ties":
        live = np.round(live * 4) / 4
    sc[:, :tokens] = live
    ln = np.full((rows,), tokens, np.int32) - (np.arange(rows) % 4).astype(np.int32)
    sc[np.arange(WIDTH)[None, :] >= ln[:, None]] = -np.inf
    mx = sc.reshape(rows, -1, BLK).max(-1)
    return jnp.asarray(sc), jnp.asarray(ln), jnp.asarray(mx)


def main():
    out = Path(sys.argv[1])
    mods = {s: load(s) for s in (0, 1, 2, 3)}
    res = {"jax": jax.__version__, "device": str(jax.devices()[0]), "runs": []}

    def loop_fn(mod, n):
        def f(s, l, m):
            def call(s_):
                return mod.block_topk(s_, l, k=K, block_size=BLK, maxima=m,
                                      maxima_block=BLK, return_scores=True)
            o = call(s)

            def body(_, c):
                s_, o_ = lax.optimization_barrier(c)
                return s_, call(s_)
            return lax.fori_loop(0, n - 1, body, (s, o))[1]
        return jax.jit(f)

    def t(c, a):
        t0 = time.perf_counter()
        jax.block_until_ready(c(*a))
        return time.perf_counter() - t0

    cases = [(48, 44992, "gaussian"), (32, 44992, "gaussian"), (16, 44992, "gaussian"),
             (48, 44992, "recency"), (48, 44992, "ties"), (48, 22496, "gaussian")]
    for rows, tokens, dist in cases:
        a = make_inputs(rows, tokens, dist)
        comp = {s: {n: loop_fn(mods[s], n).lower(*a).compile() for n in NS} for s in mods}
        for s in comp:
            for n in NS:
                for _ in range(WARM):
                    t(comp[s][n], a)
        samp = {s: [] for s in comp}
        for _ in range(REPS):
            for s in comp:
                lo, hi = t(comp[s][NS[0]], a), t(comp[s][NS[1]], a)
                samp[s].append((hi - lo) / (NS[1] - NS[0]) * 1e6)
        r = {"rows": rows, "tokens": tokens, "dist": dist,
             "us": {s: round(float(np.median(v)), 3) for s, v in samp.items()},
             "p10_p90": {s: [round(float(np.percentile(v, 10)), 3),
                             round(float(np.percentile(v, 90)), 3)] for s, v in samp.items()}}
        # Full-kernel ids must match the unmodified block_topk.
        if dist == "gaussian" and rows == 48:
            from vllm_torchtpu.kernels.deepseek_v41.index_selection import block_topk as bt
            ref = jax.jit(lambda s, l, m: bt.block_topk(
                s, l, k=K, block_size=BLK, maxima=m, maxima_block=BLK, return_scores=True))(*a)
            got = jax.jit(lambda s, l, m: mods[3].block_topk(
                s, l, k=K, block_size=BLK, maxima=m, maxima_block=BLK, return_scores=True))(*a)
            r["s3_equals_base"] = bool(all(np.array_equal(x, y) for x, y in zip(ref, got)))
        res["runs"].append(r)
        print(json.dumps(r), flush=True)
        out.write_text(json.dumps(res))
    print("done", flush=True)


if __name__ == "__main__":
    main()
