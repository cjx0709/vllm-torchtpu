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
"""kernel-opt-impl step 1 probe: SC write-back cost and the dedup (method C) prototype.

Extends pipeline-design probe_rows_vs_bytes.py (exp-qheodd1ywt): same `_ring_kernel`
copy (5d6a8c6e native_sc_gather.py:260-429, ring_slots=4, atoms_per_batch=16), same
chunk (64 tokens x topk 2048 = 131072 rows, seq 61440, no -1 slots), same estimator.

    python3 probe_writeback.py --arm full --out OUT [--real-idx real_idx_chunk.npy]

Arms (one process each):
  full         both indirect gathers + both write-backs; checked bit-identical to
               the framework `dsa_gather_native_sc` (repeat of exp-qheodd1ywt `full`).
  write_only   no indirect gather; both write-backs (nope 67.1 MB + rope 16.8 MB per
               call, incl. the rope register transpose) kept, sending stale VMEM.
  read_only    both indirect gathers of all 131072 rows; no write-back DMAs.
  dedup_041    synthetic index (u = 0.41, same rows as `full`): every occurrence whose
               row already appeared earlier in the chunk is replaced by -1 and skipped
               by the DMA engine (plsc.Indices(ignored_value=-1)), so HBM serves only
               the unique rows; the full write-back of all 131072 slots is kept.
               Skipped slots keep stale VMEM: the in-VMEM replication by mapping is
               NOT implemented and not priced by this arm.
  dedup_real   dedup_041 on an indexer top-k chunk read from --real-idx.
  full_real    `full` (no dedup) on the same --real-idx chunk.

Checks: per-trace count of indirect-gather `.start()` call sites per arm
(== ring_slots x gathers-per-atom), probe kernel name present in the compiled
HLO, outputs compared bitwise against a host gather / the framework
gather, and the loop carry depends on both outputs (no DCE).

Timing copies kernel-perf-diagnosis v1: AOT compile, lax.fori_loop over M
gathers, M in (2,4,8,16), WARMUP 3, N 30, 3 repeats; per-call = sample / M;
least-squares slope over M.
"""

import argparse
import functools
import hashlib
import json
import pathlib
import re
import statistics
import time

M_SWEEP = (2, 4, 8, 16)
M_PRIMARY = 16
WARMUP = 3
N_SAMPLES = 30
REPEATS = 3

NUM_PAGES = 240
PAGE_SIZE = 1024
SEQ_LEN = 61440
CHUNK = 64
TOPK = 2048
RING = 4
ATOMS = 16
SEED = 7

ARMS = {
    #           do_nope do_rope nope_words do_write idx    dedup
    "full": (True, True, 128, True, "synth", False),
    "write_only": (False, False, 128, True, "synth", False),
    "read_only": (True, True, 128, False, "synth", False),
    "dedup_041": (True, True, 128, True, "synth", True),
    "dedup_real": (True, True, 128, True, "real", True),
    "full_real": (True, True, 128, True, "real", False),
    # write-back bytes vs time (no gathers; stale VMEM is written):
    "wonly_nope": (False, False, 128, "nope", "synth", False),  # 67.1 MB
    "wonly_nope_half": (False, False, 64, "nope", "synth", False),  # 33.6 MB
    "wonly_rope": (False, False, 128, "rope", "synth", False),  # 16.8 MB
    "wonly_none": (False, False, 128, False, "synth", False),  # loop floor
    # per-atom vs per-row cost: same atom count, nope gather + nope write only,
    # 64 (full) or 32 (half) rows per atom. No rope gather / rope write.
    "nope_rows64": (True, False, 128, "nope", "synth", False),
    "nope_rows32": (True, False, 128, "nope", "synth", False),
}
HALF_ROW_ARMS = {"nope_rows32"}
# do_write: True = nope + rope write-back, "nope" / "rope" = that one only.
GATHER_TRACES = []  # per kernel trace: number of indirect-gather start call sites


def _fit(ms, ts):
    n = len(ms)
    mx, mt = sum(ms) / n, sum(ts) / n
    sxx = sum((m - mx) ** 2 for m in ms)
    t1 = sum((m - mx) * (t - mt) for m, t in zip(ms, ts)) / sxx
    return {"t0_us": mt - t1 * mx, "t1_us": t1}


def make_indices(np):
    """Physical rows of chunk 0 at the target shape (seq 61440, last 1024 tokens)."""
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(NUM_PAGES).astype(np.int64)
    pages = perm[: SEQ_LEN // PAGE_SIZE]
    first = SEQ_LEN - 1024
    rows = np.empty((CHUNK, TOPK), np.int64)
    for t in range(CHUNK):
        pos = first + t
        pick = np.unique(rng.integers(0, pos, size=2 * TOPK))
        pick = rng.permutation(pick)[: TOPK - 1]
        rows[t] = rng.permutation(np.append(pick, pos))
    phys = pages[rows // PAGE_SIZE] * PAGE_SIZE + rows % PAGE_SIZE
    return phys.astype(np.int32)


def real_indices(np, path):
    """Logical top-k chunk [64, 2048] mapped to physical rows with the same page
    permutation as make_indices (first draw of default_rng(SEED))."""
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(NUM_PAGES).astype(np.int64)
    pages = perm[: SEQ_LEN // PAGE_SIZE]
    rows = np.load(path).astype(np.int64)
    assert rows.shape == (CHUNK, TOPK) and rows.min() >= 0 and rows.max() < SEQ_LEN, (
        rows.shape
    )
    phys = pages[rows // PAGE_SIZE] * PAGE_SIZE + rows % PAGE_SIZE
    return phys.astype(np.int32)


def first_occurrence_mask(np, idx):
    flat = idx.reshape(-1)
    _, first = np.unique(flat, return_index=True)
    mask = np.zeros(flat.size, bool)
    mask[first] = True
    return mask.reshape(idx.shape)


def probe_ring_kernel(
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
    atoms_per_batch,
    batches_per_owner,
    ring_slots,
    rope_words,
    do_nope,
    do_rope,
    nope_index_scale,
    do_write=True,
    dedup=False,
    plsc=None,
    nope_rows=None,
):
    """`_ring_kernel` (5d6a8c6e) without the live-count path, gathers switchable."""
    GATHER_TRACES.append(0)
    write_nope = do_write in (True, "nope")
    write_rope = do_write in (True, "rope")
    rows = g.OCCURRENCES_PER_ATOM
    nr = rows if nope_rows is None else nope_rows  # nope rows used per atom
    batch_rows = atoms_per_batch * rows
    log_atoms = atoms_per_batch.bit_length() - 1
    owner = lax.axis_index(("core", "subcore"))
    owner_batches = jnp.int32(batches_per_owner)
    num_atoms = owner_batches * atoms_per_batch

    def batch_of(j):
        return lax.shift_right_logical(j, log_atoms)

    def atom_in_batch(j):
        return jnp.bitwise_and(j, atoms_per_batch - 1)

    def global_atom(j):
        return (owner + batch_of(j) * num_owners) * atoms_per_batch + atom_in_batch(j)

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
        if dedup:
            idx = plsc.Indices(idx, ignored_value=-1)
        out = []
        if do_nope:
            nidx = (
                idx
                if nr == rows
                else idx_buf.at[pl.ds(half * batch_rows + atom_in_batch(j) * rows, nr)]
            )
            out.append(
                pltpu.make_async_copy(
                    nope_hbm_ref.at[nidx],
                    nope_buf.at[slot(j), pl.ds(0, nr)],
                    gather_sem.at[0, slot(j)],
                )
            )
        if do_rope:
            out.append(
                pltpu.make_async_copy(
                    rope_hbm_ref.at[idx],
                    rope_buf.at[slot(j)],
                    gather_sem.at[1, slot(j)],
                )
            )
        return out

    def nope_write(j):
        return pltpu.make_async_copy(
            nope_buf.at[slot(j), pl.ds(0, nr)],
            nope_out_hbm_ref.at[pl.ds(global_atom(j) * rows, nr)],
            nope_out_sem.at[slot(j)],
        )

    def rope_write(j):
        half = jnp.bitwise_and(j, 1)
        return pltpu.make_async_copy(
            rope_out_buf.at[half],
            rope_out_hbm_ref.at[
                pl.ds(global_atom(j) * g.QUADS_PER_ATOM, g.QUADS_PER_ATOM)
            ],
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
            GATHER_TRACES[-1] += 1
            copy.start()

    @pl.when(num_atoms > 0)
    def _run():
        first = idx_copy(jnp.int32(0))
        first.start()
        for half in range(2):
            for row in range(g.QUADS_PER_ATOM):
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
            if write_nope:
                nope_write(j).start()
            if write_rope:

                @pl.when(j >= 2)
                def _():
                    rope_write(j - 2).wait()

            rope_src = rope_buf.at[slot(j)]
            g._rope_transpose_atom(
                lambda rank: rope_src[pl.ds(rank, 1), pl.ds(0, rope_words)],
                rope_out_buf.at[jnp.bitwise_and(j, 1)],
                rope_words,
                zero_tail=False,
            )
            if write_rope:
                rope_write(j).start()
            if write_nope:

                @pl.when(j >= 1)
                def _():
                    nope_write(j - 1).wait()

            pl.when(j + ring_slots - 1 < num_atoms)(
                functools.partial(start_gather, j + ring_slots - 1)
            )
            return carry

        lax.fori_loop(0, num_atoms, step, 0)
        if write_nope:
            nope_write(num_atoms - 1).wait()
        if write_rope:
            rope_write(num_atoms - 1).wait()

            @pl.when(num_atoms >= 2)
            def _():
                rope_write(num_atoms - 2).wait()


def build_probe_gather(arm, nope_rows_view, rope_rows_view, out_size):
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as g
    from vllm_torchtpu.kernels.sparse_core import core_map_helper

    do_nope, do_rope, nope_words, do_write, _idx_kind, dedup = ARMS[arm]
    # Same derivation as dsa_gather_native_sc (native_sc_gather.py:495-502).
    rope_words = rope_rows_view.size // (nope_rows_view.size // 128)
    assert rope_words in (16, 32), rope_words
    info = pltpu.get_tpu_info().sparse_core
    num_cores, num_subcores = info.num_cores, info.num_subcores
    num_owners = num_cores * num_subcores
    occ = ATOMS * g.OCCURRENCES_PER_ATOM
    num_batches = out_size // occ
    assert out_size % (num_owners * occ) == 0
    scratch = {
        "nope_buf": pltpu.VMEM((RING, g.OCCURRENCES_PER_ATOM, nope_words), jnp.uint32),
        "rope_buf": pltpu.VMEM((RING, g.OCCURRENCES_PER_ATOM, rope_words), jnp.uint32),
        "rope_out_buf": pltpu.VMEM((2, g.QUADS_PER_ATOM, 128), jnp.uint32),
        "idx_buf": pltpu.VMEM((2 * occ,), jnp.int32),
        "gather_sem": pltpu.SemaphoreType.DMA((2, RING)),
        "nope_out_sem": pltpu.SemaphoreType.DMA((RING,)),
        "rope_out_sem": pltpu.SemaphoreType.DMA((2,)),
        "idx_sem": pltpu.SemaphoreType.DMA((2,)),
    }
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    body = functools.partial(
        probe_ring_kernel,
        g=g,
        jnp=jnp,
        lax=lax,
        pl=pl,
        pltpu=pltpu,
        num_owners=num_owners,
        atoms_per_batch=ATOMS,
        batches_per_owner=num_batches // num_owners,
        ring_slots=RING,
        rope_words=rope_words,
        do_nope=do_nope,
        do_rope=do_rope,
        nope_index_scale=128 // nope_words,
        nope_rows=g.OCCURRENCES_PER_ATOM // 2 if arm in HALF_ROW_ARMS else None,
        do_write=do_write,
        dedup=dedup,
        plsc=plsc,
    )
    kern = core_map_helper.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((out_size, nope_words), jnp.uint32),
            jax.ShapeDtypeStruct((out_size // g.ROPE_PACKING, 128), jnp.uint32),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch,
        mesh=mesh,
        name=f"probe_wb_{arm}",
    )
    scale = 128 // nope_words

    def prep(indices):
        # Done once, outside the timed loop. nope_half: word row 2*idx of the
        # [2N, 64] view is the first 256 B of token idx.
        idx = indices.reshape(num_batches, occ)
        return idx * scale if scale != 1 else idx

    def gather(nope_cache, rope_cache, idx):
        return kern(
            nope_cache.reshape(-1, nope_words), rope_cache.reshape(-1, rope_words), idx
        )

    return (
        prep,
        gather,
        {
            "num_owners": num_owners,
            "rope_words": rope_words,
            "nope_words": nope_words,
            "do_nope": do_nope,
            "do_rope": do_rope,
            "do_write": do_write,
            "dedup": dedup,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real-idx", default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arm = a.arm

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax

    from vllm_torchtpu.kernels.mla import kv_cache_utils as kcu
    from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as g

    dev = jax.devices()[0]
    assert dev.platform == "tpu", dev
    import arm0  # frozen bench v1: production spec factory (fp8, sparsecore layouts)

    try:
        nope_spec, rope_spec = arm0.cache_specs(NUM_PAGES, PAGE_SIZE)
        spec_source = "arm0.cache_specs"
    except ModuleNotFoundError as e:  # dev box without vllm: same args as
        # PallasMLAttentionBackend.get_sparse_kv_cache_specs (attention.py:2011-2037,
        # fp8 -> packing 4, env default layout sparsecore, rope_dim 64).
        print("SPEC_FALLBACK", e, flush=True)
        mk = kcu.SparseMLAKVCacheSpec.create
        nope_spec = mk(
            kcu.KVCacheType.NOPE,
            kcu.KVCacheLayout.SPARSECORE,
            NUM_PAGES,
            PAGE_SIZE,
            arm0.HEAD_SIZE - 64,
            4,
        )
        rope_spec = mk(
            kcu.KVCacheType.ROPE,
            kcu.KVCacheLayout.SPARSECORE,
            NUM_PAGES,
            PAGE_SIZE,
            64,
            4,
        )
        spec_source = "kv_cache_utils fallback"
    assert nope_spec.layout is kcu.KVCacheLayout.SPARSECORE, nope_spec
    assert rope_spec.layout is kcu.KVCacheLayout.SPARSECORE, rope_spec
    key = jax.random.PRNGKey(SEED)
    k1, k2 = jax.random.split(key)
    nope = jax.device_put(jax.random.bits(k1, tuple(nope_spec.shape), jnp.uint32), dev)
    rope = jax.device_put(jax.random.bits(k2, tuple(rope_spec.shape), jnp.uint32), dev)
    idx_kind, dedup = ARMS[arm][4], ARMS[arm][5]
    idx_np = make_indices(np) if idx_kind == "synth" else real_indices(np, a.real_idx)
    first_mask = first_occurrence_mask(np, idx_np)
    idx_dev_np = np.where(first_mask, idx_np, -1).astype(np.int32) if dedup else idx_np
    idx = jax.device_put(jnp.asarray(idx_dev_np), dev)
    out_size = CHUNK * TOPK
    rope_words = rope.size // (nope.size // 128)
    res = {
        "spec_source": spec_source,
        "arm": a.arm,
        "rope_spec_head_dim": rope_spec.head_dim,
        "nope_shape": list(nope.shape),
        "rope_shape": list(rope.shape),
        "rope_words": int(rope_words),
        "out_size": out_size,
        "idx_sha256": hashlib.sha256(idx_np.tobytes()).hexdigest(),
        "unique_rows": int(np.unique(idx_np).size),
        "idx_kind": idx_kind,
        "u": float(np.unique(idx_np).size / idx_np.size),
        "dma_rows_requested": int((idx_dev_np >= 0).sum())
        if (ARMS[arm][0] or ARMS[arm][1])
        else 0,
        "real_idx_sha256": (
            hashlib.sha256(pathlib.Path(a.real_idx).read_bytes()).hexdigest()
            if idx_kind == "real"
            else None
        ),
    }

    def framework_gather(n, r, i):
        return g.dsa_gather_native_sc(
            n, r, i, out_size=out_size, atoms_per_batch=ATOMS, ring_slots=RING
        )

    GATHER_TRACES.clear()
    prep, gather, info = build_probe_gather(arm, nope, rope, out_size)
    name_pat = rf"probe_wb_{arm}"
    expect_starts = RING * (int(info["do_nope"]) + int(info["do_rope"]))
    res["info"] = info
    pidx = jax.block_until_ready(jax.jit(prep)(idx))

    # --- correctness / not-a-no-op check (one untimed call) -------------------
    o_n, o_r = jax.jit(gather)(nope, rope, pidx)
    jax.block_until_ready((o_n, o_r))
    res["gather_starts_per_trace"] = list(GATHER_TRACES)
    res["gather_starts_traced"] = GATHER_TRACES[0] if GATHER_TRACES else 0
    assert GATHER_TRACES and all(c == expect_starts for c in GATHER_TRACES), (
        GATHER_TRACES,
        expect_starts,
    )
    rng = np.random.default_rng(1)
    sample = np.unique(np.concatenate([np.arange(64), rng.integers(0, out_size, 4096)]))
    if dedup:  # only first-occurrence slots hold gathered data; check those
        firsts = np.flatnonzero(first_mask.reshape(-1))
        sample = np.unique(np.concatenate([firsts[:64], rng.choice(firsts, 4096)]))
    flat_idx = idx_np.reshape(-1)[sample]
    checks = {}
    if info["do_nope"] and info["do_write"] and arm not in HALF_ROW_ARMS:
        cache_view = np.asarray(nope).reshape(-1, 128)
        got = np.asarray(o_n)[sample]
        checks["nope_rows_equal_host_gather"] = bool(
            (got == cache_view[flat_idx]).all()
        )
    if arm in ("full", "full_real"):
        try:
            ref_n, ref_r = jax.jit(framework_gather)(nope, rope, idx)
        except ModuleNotFoundError as e:  # dev box without vllm (logger import)
            print("FRAMEWORK_CHECK_SKIPPED", e, flush=True)
            checks["framework_check_skipped"] = str(e)
        else:
            checks["rope_equal_framework"] = bool(
                (np.asarray(o_r) == np.asarray(ref_r)).all()
            )
            checks["nope_equal_framework"] = bool(
                (np.asarray(o_n) == np.asarray(ref_n)).all()
            )
    res["checks"] = checks
    assert all(checks.values()), checks
    print(
        a.arm,
        "CHECKS",
        json.dumps(checks),
        "starts",
        res.get("gather_starts_traced"),
        flush=True,
    )

    # --- timing loop: carry depends on both outputs ---------------------------
    def build(M):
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
    for M in M_SWEEP:
        exe[M] = build(M).lower(nope, rope, pidx, acc0).compile()
        if M == M_PRIMARY:
            txt = exe[M].as_text()
            (out / f"{a.arm}_M16_compiled_hlo.txt").write_text(txt)
            calls = len(re.findall(rf"%{name_pat}[\w.\-]* = [^\n]*custom-call\(", txt))
            res["hlo_gather_custom_calls"] = calls
            res["hlo_name_hits"] = len(re.findall(name_pat, txt))
            print(
                a.arm,
                "HLO gather custom-calls",
                calls,
                "name hits",
                res["hlo_name_hits"],
                flush=True,
            )
            assert res["hlo_name_hits"] >= 1, "gather kernel missing from compiled HLO"
    state = {"i": pidx, "acc": acc0}
    pidx_np = np.asarray(pidx)

    def execute(M):
        t0 = time.perf_counter_ns()
        i2, acc2 = exe[M](nope, rope, state["i"], state["acc"])
        jax.block_until_ready((i2, acc2))
        dt = (time.perf_counter_ns() - t0) / 1e3
        state["i"], state["acc"] = i2, acc2
        return dt

    # A/A: the same sweep twice in this process (halves A and B), estimator per half.
    raw = []
    for half in ("A", "B"):
        for rep in range(REPEATS):
            for M in M_SWEEP:
                for _ in range(WARMUP):
                    execute(M)
                raw.append(
                    {
                        "half": half,
                        "rep": rep,
                        "M": M,
                        "samples_us": [execute(M) for _ in range(N_SAMPLES)],
                    }
                )

    def summarize(rows):
        per_call = sorted(
            s / M_PRIMARY for r in rows if r["M"] == M_PRIMARY for s in r["samples_us"]
        )
        slopes = []
        for key in sorted({(r["half"], r["rep"]) for r in rows}):
            meds = {
                r["M"]: statistics.median(r["samples_us"])
                for r in rows
                if (r["half"], r["rep"]) == key
            }
            slopes.append(_fit(list(meds), list(meds.values())))
        t1s = [x["t1_us"] for x in slopes]
        return {
            "median_us": statistics.median(per_call),
            "p10_us": per_call[len(per_call) // 10],
            "p90_us": per_call[(9 * len(per_call)) // 10],
            "n": len(per_call),
            "slopes": slopes,
            "slope_t1_median_us": statistics.median(t1s),
            "slope_rel_range": (max(t1s) - min(t1s)) / statistics.median(t1s),
            "per_call_by_M_median_us": {
                M: statistics.median(
                    [s / M for r in rows if r["M"] == M for s in r["samples_us"]]
                )
                for M in M_SWEEP
            },
        }

    res.update(summarize(raw))
    res["A"] = summarize([r for r in raw if r["half"] == "A"])
    res["B"] = summarize([r for r in raw if r["half"] == "B"])
    res["aa_rel_median_diff"] = (
        abs(res["A"]["median_us"] - res["B"]["median_us"]) / res["median_us"]
    )
    res["idx_unchanged"] = bool((np.asarray(state["i"]) == pidx_np).all())
    (out / f"{a.arm}_raw.json").write_text(json.dumps(raw))
    (out / f"{a.arm}_result.json").write_text(json.dumps(res, indent=1))
    print(
        a.arm,
        "TIMING",
        json.dumps(
            {
                k: res[k]
                for k in (
                    "median_us",
                    "p90_us",
                    "slope_t1_median_us",
                    "slope_rel_range",
                    "aa_rel_median_diff",
                    "per_call_by_M_median_us",
                    "rope_words",
                    "hlo_gather_custom_calls",
                    "idx_unchanged",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
