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
"""Decode-shape gather-only probe: split the per-atom fixed cost of `_ring_kernel`.

Shape = one DCP rank of the frozen decode bench: nope u32[1060*1024, 128],
rope u32[1060*128, 128] (rope_words 16), 48 tokens x topk 2048 = 98304 rows,
32 owners, 3 owner batches of 1024 rows each. Indices are uniform random rows.

The probe kernel is `_ring_kernel` (5d6a8c6e native_sc_gather.py:260-429,
without the live-count path) with each piece switchable, plus a variable atom
size (`rows` per indirect DMA). One process runs all arms, alternating arm order
across 3 repeats; each arm: AOT compile, fori_loop over M gathers, M in
(2,4,8,16), warmup 3, 30 samples; per-call = sample / M.

    python3 decode_atom_probe.py --out OUT [--arms a,b,...]
"""

import argparse
import functools
import json
import pathlib
import statistics
import time

M_SWEEP = (2, 4, 8, 16)
M_PRIMARY = 16
WARMUP = 3
N_SAMPLES = 30
REPEATS = 3
NUM_ROWS_NOPE = 1060 * 1024
OUT_SIZE = 48 * 2048
SEED = 7

BASE = dict(
    rows=64,
    apb=16,
    ring=4,
    g_nope=True,
    g_rope=True,
    w_nope=True,
    w_rope=True,
    transpose=True,
    owners="all",
)
ARMS = {
    "full": {},
    "no_transpose": dict(transpose=False),
    "no_rope_write": dict(w_rope=False),
    "no_nope_write": dict(w_nope=False),
    "no_rope_gather": dict(g_rope=False),
    "no_nope_gather": dict(g_nope=False),
    "no_rope_path": dict(g_rope=False, w_rope=False, transpose=False),
    "no_gather": dict(g_nope=False, g_rope=False),
    "no_dma": dict(g_nope=False, g_rope=False, w_nope=False, w_rope=False),
    "loop_only": dict(
        g_nope=False, g_rope=False, w_nope=False, w_rope=False, transpose=False
    ),
    "even_owners": dict(owners="even"),
    "rows128": dict(rows=128, apb=8),
    "rows256_ring2": dict(rows=256, apb=4, ring=2),
    "rows64_ring2": dict(ring=2),
}
CHECK_ARMS = ("full", "rows128", "rows256_ring2", "rows64_ring2")


def _fit(ms, ts):
    n = len(ms)
    mx, mt = sum(ms) / n, sum(ts) / n
    sxx = sum((m - mx) ** 2 for m in ms)
    t1 = sum((m - mx) * (t - mt) for m, t in zip(ms, ts)) / sxx
    return {"t0_us": mt - t1 * mx, "t1_us": t1}


def probe_kernel(
    nope_hbm_ref,
    rope_hbm_ref,
    indices_hbm_ref,
    nope_out_hbm_ref,
    rope_out_hbm_ref,
    nope_buf,
    rope_buf,
    rope_out_buf,
    idx_buf,
    gather_sem,
    nope_out_sem,
    rope_out_sem,
    idx_sem,
    *,
    g,
    jnp,
    lax,
    pl,
    pltpu,
    num_owners,
    batches_per_owner,
    rope_words,
    cfg,
):
    rows, apb, ring_slots = cfg["rows"], cfg["apb"], cfg["ring"]
    quads = rows // g.ROPE_PACKING
    batch_rows = apb * rows
    log_atoms = apb.bit_length() - 1
    owner = lax.axis_index(("core", "subcore"))
    owner_batches = jnp.int32(batches_per_owner)
    num_atoms = owner_batches * apb

    def batch_of(j):
        return lax.shift_right_logical(j, log_atoms)

    def atom_in_batch(j):
        return jnp.bitwise_and(j, apb - 1)

    def global_atom(j):
        return (owner + batch_of(j) * num_owners) * apb + atom_in_batch(j)

    def slot(j):
        return jnp.bitwise_and(j, ring_slots - 1)

    def idx_copy(b):
        half = jnp.bitwise_and(b, 1)
        return pltpu.make_async_copy(
            indices_hbm_ref.at[owner + b * num_owners],
            idx_buf.at[pl.ds(half * batch_rows, batch_rows)],
            idx_sem.at[half],
        )

    def gather_copies(j):
        half = jnp.bitwise_and(batch_of(j), 1)
        idx = idx_buf.at[pl.ds(half * batch_rows + atom_in_batch(j) * rows, rows)]
        s = slot(j)
        out = []
        if cfg["g_nope"]:
            out.append(
                pltpu.make_async_copy(
                    nope_hbm_ref.at[idx], nope_buf.at[s], gather_sem.at[0, s]
                )
            )
        if cfg["g_rope"]:
            out.append(
                pltpu.make_async_copy(
                    rope_hbm_ref.at[idx], rope_buf.at[s], gather_sem.at[1, s]
                )
            )
        return out

    def nope_write(j):
        return pltpu.make_async_copy(
            nope_buf.at[slot(j)],
            nope_out_hbm_ref.at[pl.ds(global_atom(j) * rows, rows)],
            nope_out_sem.at[slot(j)],
        )

    def rope_write(j):
        half = jnp.bitwise_and(j, 1)
        return pltpu.make_async_copy(
            rope_out_buf.at[half],
            rope_out_hbm_ref.at[pl.ds(global_atom(j) * quads, quads)],
            rope_out_sem.at[half],
        )

    def start_gather(j):
        a = atom_in_batch(j)
        b = batch_of(j)

        @pl.when((a == 0) & (b > 0))
        def _():
            idx_copy(b).wait()

        @pl.when((a == ring_slots) & (b + 1 < owner_batches))
        def _():
            idx_copy(b + 1).start()

        for copy in gather_copies(j):
            copy.start()

    def transpose_atom(rope_src, rope_dst):
        for row in range(quads):
            data = [
                rope_src[pl.ds(row * g.ROPE_PACKING + s, 1), pl.ds(0, rope_words)]
                for s in range(g.ROPE_PACKING)
            ]
            data = g.transpose_quad(data)
            for band in range(g.ROPE_PACKING):
                rope_dst[pl.ds(row, 1), pl.ds(band * rope_words, rope_words)] = data[
                    band
                ]

    def run():
        first = idx_copy(jnp.int32(0))
        first.start()
        for half in range(2):
            for row in range(quads):
                for band in range(g.ROPE_PACKING, 128 // rope_words):
                    rope_out_buf[
                        half, pl.ds(row, 1), pl.ds(band * rope_words, rope_words)
                    ] = jnp.zeros((1, rope_words), jnp.uint32)
        first.wait()
        for j in range(ring_slots - 1):
            pl.when(j < num_atoms)(functools.partial(start_gather, jnp.int32(j)))

        def step(j, carry):
            for copy in gather_copies(j):
                copy.wait()
            if cfg["w_nope"]:
                nope_write(j).start()
            if cfg["w_rope"]:

                @pl.when(j >= 2)
                def _():
                    rope_write(j - 2).wait()

            if cfg["transpose"]:
                transpose_atom(
                    rope_buf.at[slot(j)], rope_out_buf.at[jnp.bitwise_and(j, 1)]
                )
            if cfg["w_rope"]:
                rope_write(j).start()
            if cfg["w_nope"]:

                @pl.when(j >= 1)
                def _():
                    nope_write(j - 1).wait()

            pl.when(j + ring_slots - 1 < num_atoms)(
                functools.partial(start_gather, j + ring_slots - 1)
            )
            return carry

        lax.fori_loop(0, num_atoms, step, 0)
        if cfg["w_nope"]:
            nope_write(num_atoms - 1).wait()
        if cfg["w_rope"]:
            rope_write(num_atoms - 1).wait()

            @pl.when(num_atoms >= 2)
            def _():
                rope_write(num_atoms - 2).wait()

    if cfg["owners"] == "even":
        pl.when(jnp.bitwise_and(owner, 1) == 0)(run)
    else:
        run()


def build(arm, rope_words):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as g
    from vllm_torchtpu.kernels.sparse_core import core_map_helper

    cfg = dict(BASE, **ARMS[arm])
    info = pltpu.get_tpu_info().sparse_core
    num_owners = info.num_cores * info.num_subcores
    rows, apb, ring = cfg["rows"], cfg["apb"], cfg["ring"]
    occ = apb * rows
    num_batches = OUT_SIZE // occ
    assert num_batches % num_owners == 0, (num_batches, num_owners)
    scratch = {
        "nope_buf": pltpu.VMEM((ring, rows, 128), jnp.uint32),
        "rope_buf": pltpu.VMEM((ring, rows, rope_words), jnp.uint32),
        "rope_out_buf": pltpu.VMEM((2, rows // g.ROPE_PACKING, 128), jnp.uint32),
        "idx_buf": pltpu.VMEM((2 * occ,), jnp.int32),
        "gather_sem": pltpu.SemaphoreType.DMA((2, ring)),
        "nope_out_sem": pltpu.SemaphoreType.DMA((ring,)),
        "rope_out_sem": pltpu.SemaphoreType.DMA((2,)),
        "idx_sem": pltpu.SemaphoreType.DMA((2,)),
    }
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    body = functools.partial(
        probe_kernel,
        g=g,
        jnp=jnp,
        lax=lax,
        pl=pl,
        pltpu=pltpu,
        num_owners=num_owners,
        batches_per_owner=num_batches // num_owners,
        rope_words=rope_words,
        cfg=cfg,
    )
    kern = core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((OUT_SIZE, 128), jnp.uint32),
            jax.ShapeDtypeStruct((OUT_SIZE // g.ROPE_PACKING, 128), jnp.uint32),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch,
        mesh=mesh,
        name=f"probe_dec_{arm}",
    )

    def gather(nope, rope, idx):
        return kern(nope, rope, idx.reshape(num_batches, occ))

    return gather, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax

    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as g

    dev = jax.devices()[0]
    assert dev.platform == "tpu", dev
    k1, k2 = jax.random.split(jax.random.PRNGKey(SEED))
    nope = jax.device_put(jax.random.bits(k1, (NUM_ROWS_NOPE, 128), jnp.uint32), dev)
    rope_words = 16
    rope = jax.device_put(
        jax.random.bits(k2, (NUM_ROWS_NOPE * rope_words // 128, 128), jnp.uint32), dev
    )
    rng = np.random.default_rng(SEED)
    idx_np = rng.integers(0, NUM_ROWS_NOPE, size=(48, 2048)).astype(np.int32)
    idx = jax.device_put(jnp.asarray(idx_np), dev)
    res = {"arms": {}, "checks": {}}

    # --- bitwise check against the framework gather (untimed) -----------------
    ref_n, ref_r = jax.jit(
        lambda n, r, i: g.dsa_gather_native_sc(
            n,
            r,
            i,
            out_size=OUT_SIZE,
            atoms_per_batch=16,
            ring_slots=4,
        )
    )(nope, rope, idx)
    ref_n, ref_r = np.asarray(ref_n), np.asarray(ref_r)
    res["checks"]["ref_nope_vs_host"] = bool(
        (ref_n[:4096] == np.asarray(nope)[idx_np.reshape(-1)[:4096]]).all()
    )
    gathers = {}
    rope_v = rope.reshape(-1, rope_words)
    for arm in arms:
        try:
            gather, cfg = build(arm, rope_words)
            res["arms"][arm] = {"cfg": cfg, "reps": []}
            if arm in CHECK_ARMS:
                o_n, o_r = jax.jit(gather)(nope, rope_v, idx)
                res["checks"][arm] = {
                    "nope_eq_framework": bool((np.asarray(o_n) == ref_n).all()),
                    "rope_eq_framework": bool((np.asarray(o_r) == ref_r).all()),
                }
            gathers[arm] = gather
        except Exception as e:  # record and drop the arm, keep the others
            res["arms"][arm] = {"error": repr(e)[:600]}
        print(arm, "built", json.dumps(res["checks"].get(arm)), flush=True)

    def build_loop(gather, M):
        def run(n, r, i, acc):
            def body(_, c):
                i_, acc_ = c
                on, orp = gather(n, r, i_)
                dep = on[0, 0] ^ orp[0, 0] ^ on[-1, -1] ^ orp[-1, -1]
                i2, dep2 = lax.optimization_barrier((i_, dep))
                return i2, acc_ ^ dep2

            return lax.fori_loop(0, M, body, (i, acc))

        return jax.jit(run)

    acc0 = jnp.uint32(0)
    exe = {}
    for arm in list(gathers):
        try:
            exe[arm] = {
                M: build_loop(gathers[arm], M).lower(nope, rope_v, idx, acc0).compile()
                for M in M_SWEEP
            }
        except Exception as e:
            res["arms"][arm] = {"error": repr(e)[:600]}
            print(arm, "COMPILE_FAIL", repr(e)[:300], flush=True)
    arms = [a for a in arms if a in exe]
    state = {"i": idx, "acc": acc0}

    def execute(arm, M):
        t0 = time.perf_counter_ns()
        i2, acc2 = exe[arm][M](nope, rope_v, state["i"], state["acc"])
        jax.block_until_ready((i2, acc2))
        state["i"], state["acc"] = i2, acc2
        return (time.perf_counter_ns() - t0) / 1e3

    for rep in range(REPEATS):
        order = arms if rep % 2 == 0 else arms[::-1]
        for arm in order:
            meds = {}
            per_call = []
            for M in M_SWEEP:
                for _ in range(WARMUP):
                    execute(arm, M)
                smp = [execute(arm, M) for _ in range(N_SAMPLES)]
                meds[M] = statistics.median(smp)
                if M == M_PRIMARY:
                    per_call = [s / M for s in smp]
            res["arms"][arm]["reps"].append(
                {
                    "median_us": statistics.median(per_call),
                    "slope_us": _fit(list(meds), list(meds.values()))["t1_us"],
                    "per_call16": per_call,
                }
            )
            print(arm, rep, round(statistics.median(per_call), 2), flush=True)

    summary = {}
    for arm in arms:
        pc = sorted(x for r in res["arms"][arm]["reps"] for x in r["per_call16"])
        summary[arm] = {
            "median_us": round(statistics.median(pc), 2),
            "p10_us": round(pc[len(pc) // 10], 2),
            "p90_us": round(pc[9 * len(pc) // 10], 2),
            "rep_medians": [round(r["median_us"], 2) for r in res["arms"][arm]["reps"]],
            "slope_us": round(
                statistics.median(r["slope_us"] for r in res["arms"][arm]["reps"]), 2
            ),
        }
    small = {
        "summary": summary,
        "checks": res["checks"],
        "errors": {k: v["error"] for k, v in res["arms"].items() if "error" in v},
    }
    (out / "result.json").write_text(json.dumps(res))
    (out / "small.json").write_text(json.dumps(small, indent=1))
    print("SMALL", json.dumps(small), flush=True)


if __name__ == "__main__":
    main()
