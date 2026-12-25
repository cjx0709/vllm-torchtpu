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
"""4-chip TPU v7x A/B microbenchmark for GLM-5.4 Loop1->Loop2 gathered-KV reuse.

Measures pure standalone custom-op device execution latency (us, via queued
pre-jitted dispatch without cross-layer XLA fusion or host round-trip stalls)
and numerical accuracy across:
1. Prefill (DCP=1, T=1024, H=64, TopK=2048, 61K random context): Cycle 0, Cycle 1
   Bank A, single pair, and 6-pair total.
2. Decode MTP-5 (DCP=2, T=48 = 8 reqs x 6Q, H=64, TopK=2048, interleave=4, 61K).
3. Decode short bucket (DCP=2, T=16, H=64, TopK=2048, interleave=4, 61K).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.deepseek_v4 import streamindex_topk
from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.layers.core import attention_interface

LKV_DIM = 512
ROPE_DIM = 64
NUM_HEADS = 64
TOPK = 2048
PAGE_SIZE = 1024
SM_SCALE = 1.0 / 16.0
K_SCALE = 1.0


def _qtimed_ab(
    fn_a: Any,
    arg_sets_a: list[tuple[Any, ...]],
    fn_b: Any,
    arg_sets_b: list[tuple[Any, ...]],
    *,
    warmup: int = 3,
    batch: int = 6,
    rounds: int = 11,
) -> dict[str, Any]:
    na, nb = len(arg_sets_a), len(arg_sets_b)
    for i in range(warmup):
        jax.block_until_ready(fn_a(*arg_sets_a[i % na]))
        jax.block_until_ready(fn_b(*arg_sets_b[i % nb]))

    times_a: list[float] = []
    times_b: list[float] = []
    for r in range(rounds):
        if r % 2 == 0:
            jax.block_until_ready(fn_a(*arg_sets_a[0]))
            t0 = time.perf_counter_ns()
            outs_a = [fn_a(*arg_sets_a[i % na]) for i in range(batch)]
            jax.block_until_ready(outs_a)
            times_a.append((time.perf_counter_ns() - t0) / 1e3 / batch)
            del outs_a

            jax.block_until_ready(fn_b(*arg_sets_b[0]))
            t0 = time.perf_counter_ns()
            outs_b = [fn_b(*arg_sets_b[i % nb]) for i in range(batch)]
            jax.block_until_ready(outs_b)
            times_b.append((time.perf_counter_ns() - t0) / 1e3 / batch)
            del outs_b
        else:
            jax.block_until_ready(fn_b(*arg_sets_b[0]))
            t0 = time.perf_counter_ns()
            outs_b = [fn_b(*arg_sets_b[i % nb]) for i in range(batch)]
            jax.block_until_ready(outs_b)
            times_b.append((time.perf_counter_ns() - t0) / 1e3 / batch)
            del outs_b

            jax.block_until_ready(fn_a(*arg_sets_a[0]))
            t0 = time.perf_counter_ns()
            outs_a = [fn_a(*arg_sets_a[i % na]) for i in range(batch)]
            jax.block_until_ready(outs_a)
            times_a.append((time.perf_counter_ns() - t0) / 1e3 / batch)
            del outs_a

    med_a = statistics.median(times_a)
    med_b = statistics.median(times_b)
    return {
        "baseline_median_us": round(med_a, 2),
        "optimized_median_us": round(med_b, 2),
        "saved_us": round(med_a - med_b, 2),
        "delta_pct": round((med_b - med_a) / med_a * 100.0, 2),
        "speedup": round(med_a / med_b, 3),
    }


def _combine_pair(c0: dict[str, Any], c1: dict[str, Any], pairs: int = 1) -> dict[str, Any]:
    base = (c0["baseline_median_us"] + c1["baseline_median_us"]) * pairs
    opt = (c0["optimized_median_us"] + c1["optimized_median_us"]) * pairs
    return {
        "baseline_median_us": round(base, 2),
        "optimized_median_us": round(opt, 2),
        "saved_us": round(base - opt, 2),
        "delta_pct": round((opt - base) / base * 100.0, 2),
        "speedup": round(base / opt, 3),
    }


def _err_stats(ref: jax.Array, got: jax.Array) -> dict[str, float]:
    a = np.asarray(ref, dtype=np.float32)
    b = np.asarray(got, dtype=np.float32)
    finite = np.isfinite(a) & np.isfinite(b)
    if not np.array_equal(np.isneginf(a), np.isneginf(b)):
        raise AssertionError("Mismatch in -inf LSE positions")
    diff = np.abs(a[finite] - b[finite])
    denom = float(np.linalg.norm(a[finite])) or 1.0
    return {
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rel_l2": float(np.linalg.norm(a[finite] - b[finite]) / denom),
    }


def bench_prefill_dcp1(num_pairs: int = 6) -> dict[str, Any]:
    num_tokens = 1024
    num_pages = 65
    context_len = 61440
    spec = SparseMLAKVCacheSpec.create(
        KVCacheType.UNIFIED,
        KVCacheLayout.SPARSECORE,
        num_pages,
        PAGE_SIZE,
        LKV_DIM + ROPE_DIM,
        4,
        rope_dim=ROPE_DIM,
    )
    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rng = np.random.default_rng(5401)

    caches = [
        jax.device_put(
            jnp.asarray(rng.integers(0, 100, size=spec.shape, dtype=np.uint32)),
            sharding,
        )
        for _ in range(2)
    ]
    qn0 = [
        jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_tokens, NUM_HEADS, LKV_DIM)).astype(
                    np.float32
                ),
                jnp.bfloat16,
            ),
            sharding,
        )
        for _ in range(2)
    ]
    qp0 = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, NUM_HEADS, ROPE_DIM)).astype(np.float32),
            jnp.bfloat16,
        ),
        sharding,
    )
    qn1 = [
        jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_tokens, NUM_HEADS, LKV_DIM)).astype(
                    np.float32
                ),
                jnp.bfloat16,
            ),
            sharding,
        )
        for _ in range(2)
    ]
    qp1 = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, NUM_HEADS, ROPE_DIM)).astype(np.float32),
            jnp.bfloat16,
        ),
        sharding,
    )
    kvc = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, LKV_DIM)).astype(np.float32)
        ).astype(jnp.float8_e4m3fn),
        sharding,
    )
    kpe = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, ROPE_DIM)).astype(np.float32)
        ).astype(jnp.float8_e4m3fn),
        sharding,
    )
    topk_np = np.stack(
        [
            rng.choice(context_len - num_tokens + t + 1, size=TOPK, replace=False)
            for t in range(num_tokens)
        ]
    ).astype(np.int32)
    topk = jax.device_put(jnp.asarray(topk_np), sharding)
    seq_lens = jax.device_put(jnp.array([context_len], dtype=jnp.int32), sharding)
    block_tables = jax.device_put(
        jnp.asarray(rng.permutation(num_pages).astype(np.int32)), sharding
    )
    q_loc = jax.device_put(jnp.array([0, num_tokens], dtype=jnp.int32), sharding)
    dist = jax.device_put(jnp.array([0, 1, 1], dtype=jnp.int32), sharding)

    base_c0 = jax.jit(
        lambda c, qn: attention_interface.sparse_mla_attention_unified(
            qn, qp0, kvc, kpe, c, topk, seq_lens, block_tables, q_loc, dist, mesh, spec,
            sm_scale=SM_SCALE, k_scale=K_SCALE, tune_glm52=True,
        )
    )
    opt_c0 = jax.jit(
        lambda c, qn: attention_interface.sparse_mla_attention_unified(
            qn, qp0, kvc, kpe, c, topk, seq_lens, block_tables, q_loc, dist, mesh, spec,
            sm_scale=SM_SCALE, k_scale=K_SCALE, tune_glm52=True, return_gathered_kv=True,
        )
    )
    base_c1 = jax.jit(
        lambda c, qn: attention_interface.sparse_mla_attention_unified(
            qn, qp1, None, None, c, topk, seq_lens, block_tables, q_loc, dist, mesh, spec,
            sm_scale=SM_SCALE, k_scale=K_SCALE, tune_glm52=True, skip_kv_update=True, return_lse=True,
        )
    )

    c_ref, o0_ref = jax.block_until_ready(base_c0(caches[0], qn0[0]))
    c_opt, o0_opt, gn_slots, gr_slots, gl = jax.block_until_ready(
        opt_c0(caches[0], qn0[0])
    )
    np.testing.assert_array_equal(np.asarray(c_ref), np.asarray(c_opt))

    opt_c1 = jax.jit(
        lambda qn: attention_interface.sparse_mla_from_gathered_kv(
            qn, qp1, gn_slots, gr_slots, gl, q_loc, dist, mesh,
            sm_scale=SM_SCALE, k_scale=K_SCALE, tune_glm52=True,
        )
    )
    o1_ref, l1_ref = jax.block_until_ready(base_c1(c_ref, qn1[0]))
    o1_opt, l1_opt = jax.block_until_ready(opt_c1(qn1[0]))

    c0_stats = _qtimed_ab(
        base_c0, list(zip(caches, qn0)), opt_c0, list(zip(caches, qn0)), batch=5
    )
    c1_stats = _qtimed_ab(
        base_c1, [(c_ref, qn1[0]), (c_ref, qn1[1])], opt_c1, [(qn1[0],), (qn1[1],)], batch=6
    )
    return {
        "numerics": {
            "cycle0_out": _err_stats(o0_ref, o0_opt),
            "cycle1_bank_a_out": _err_stats(o1_ref, o1_opt),
            "cycle1_bank_a_lse": _err_stats(l1_ref, l1_opt),
        },
        "cycle0_op": c0_stats,
        "cycle1_bank_a_op": c1_stats,
        "single_loop_pair_sum": _combine_pair(c0_stats, c1_stats, pairs=1),
        f"{num_pairs}_loop_pairs_sum": _combine_pair(c0_stats, c1_stats, pairs=num_pairs),
    }


def bench_decode_dcp2(num_tokens: int, num_pairs: int = 6) -> dict[str, Any]:
    dcp_size = 2
    interleave_size = 4
    num_seqs = 8
    q_per_seq = num_tokens // num_seqs
    num_pages = 256
    local_tokens_cap = 32 * PAGE_SIZE
    spec = SparseMLAKVCacheSpec.create(
        KVCacheType.UNIFIED,
        KVCacheLayout.SPARSECORE,
        num_pages,
        PAGE_SIZE,
        LKV_DIM + ROPE_DIM,
        4,
        rope_dim=ROPE_DIM,
    )
    mesh = jax.sharding.Mesh(
        np.array(jax.local_devices()[:dcp_size]),
        (streamindex_topk.DCP_AXIS_NAME,),
    )
    sharded_cache = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(streamindex_topk.DCP_AXIS_NAME)
    )
    sharded_rows = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(streamindex_topk.DCP_AXIS_NAME, None)
    )
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rng = np.random.default_rng(5402 + num_tokens)

    caches = [
        jax.device_put(
            jnp.asarray(
                rng.integers(
                    0,
                    100,
                    size=(dcp_size * spec.shape[0], *spec.shape[1:]),
                    dtype=np.uint32,
                )
            ),
            sharded_cache,
        )
        for _ in range(2)
    ]
    qn0 = [
        jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_tokens, NUM_HEADS, LKV_DIM)).astype(
                    np.float32
                ),
                jnp.bfloat16,
            ),
            replicated,
        )
        for _ in range(2)
    ]
    qp0 = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, NUM_HEADS, ROPE_DIM)).astype(np.float32),
            jnp.bfloat16,
        ),
        replicated,
    )
    qn1 = [
        jax.device_put(
            jnp.asarray(
                rng.standard_normal((num_tokens, NUM_HEADS, LKV_DIM)).astype(
                    np.float32
                ),
                jnp.bfloat16,
            ),
            replicated,
        )
        for _ in range(2)
    ]
    qp1 = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, NUM_HEADS, ROPE_DIM)).astype(np.float32),
            jnp.bfloat16,
        ),
        replicated,
    )
    kvc = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, LKV_DIM)).astype(np.float32)
        ).astype(jnp.float8_e4m3fn),
        replicated,
    )
    kpe = jax.device_put(
        jnp.asarray(
            rng.standard_normal((num_tokens, ROPE_DIM)).astype(np.float32)
        ).astype(jnp.float8_e4m3fn),
        replicated,
    )

    local_topk_np = np.full((dcp_size * num_tokens, TOPK), -1, dtype=np.int32)
    for t in range(num_tokens):
        r0_cnt = 1016 + (t % 5) * 4
        r1_cnt = TOPK - r0_cnt
        local_topk_np[t, :r0_cnt] = rng.choice(
            local_tokens_cap, size=r0_cnt, replace=False
        )
        local_topk_np[num_tokens + t, :r1_cnt] = rng.choice(
            local_tokens_cap, size=r1_cnt, replace=False
        )
    local_topk = jax.device_put(jnp.asarray(local_topk_np), sharded_rows)
    seq_lens = jax.device_put(
        jnp.full((num_seqs,), 61440, dtype=jnp.int32), replicated
    )
    pages_per_seq = num_pages // num_seqs
    block_tables = jax.device_put(
        jnp.arange(num_seqs * pages_per_seq, dtype=jnp.int32), replicated
    )
    q_loc = jax.device_put(
        jnp.arange(num_seqs + 1, dtype=jnp.int32) * q_per_seq, replicated
    )
    dist = jax.device_put(
        jnp.array(
            [num_seqs if q_per_seq == 1 else 0, num_seqs, num_seqs], dtype=jnp.int32
        ),
        replicated,
    )

    base_c0 = jax.jit(
        lambda c, qn: attention_interface.sparse_mla_attention_dcp_unified(
            qn, qp0, kvc, kpe, c, local_topk, seq_lens, block_tables, q_loc, dist, mesh, spec,
            sm_scale=SM_SCALE, k_scale=K_SCALE, dcp_size=dcp_size, interleave_size=interleave_size, tune_glm52=True,
        )
    )
    opt_c0 = jax.jit(
        lambda c, qn: attention_interface.sparse_mla_attention_dcp_unified(
            qn, qp0, kvc, kpe, c, local_topk, seq_lens, block_tables, q_loc, dist, mesh, spec,
            sm_scale=SM_SCALE, k_scale=K_SCALE, dcp_size=dcp_size, interleave_size=interleave_size, tune_glm52=True, return_gathered_kv=True,
        )
    )
    base_c1 = jax.jit(
        lambda c, qn: attention_interface.sparse_mla_attention_dcp_unified(
            qn, qp1, None, None, c, local_topk, None, block_tables, q_loc, dist, mesh, spec,
            sm_scale=SM_SCALE, k_scale=K_SCALE, dcp_size=dcp_size, interleave_size=interleave_size, tune_glm52=True, skip_kv_update=True,
        )
    )

    c_ref, o0_ref, l0_ref = jax.block_until_ready(base_c0(caches[0], qn0[0]))
    c_opt, o0_opt, l0_opt, gn, gr, gl = jax.block_until_ready(
        opt_c0(caches[0], qn0[0])
    )
    np.testing.assert_array_equal(np.asarray(c_ref), np.asarray(c_opt))

    opt_c1 = jax.jit(
        lambda qn: attention_interface.sparse_mla_dcp_from_gathered_kv(
            qn, qp1, gn, gr, gl, q_loc, dist, mesh,
            sm_scale=SM_SCALE, k_scale=K_SCALE, dcp_size=dcp_size, interleave_size=interleave_size, tune_glm52=True,
        )
    )
    o1_ref, l1_ref = jax.block_until_ready(base_c1(c_ref, qn1[0]))
    o1_opt, l1_opt = jax.block_until_ready(opt_c1(qn1[0]))

    c0_stats = _qtimed_ab(
        base_c0, list(zip(caches, qn0)), opt_c0, list(zip(caches, qn0)), batch=12
    )
    c1_stats = _qtimed_ab(
        base_c1, [(c_ref, qn1[0]), (c_ref, qn1[1])], opt_c1, [(qn1[0],), (qn1[1],)], batch=12
    )
    return {
        "numerics": {
            "cycle0_out": _err_stats(o0_ref, o0_opt),
            "cycle0_lse": _err_stats(l0_ref, l0_opt),
            "cycle1_bank_a_out": _err_stats(o1_ref, o1_opt),
            "cycle1_bank_a_lse": _err_stats(l1_ref, l1_opt),
        },
        "cycle0_op": c0_stats,
        "cycle1_bank_a_op": c1_stats,
        "single_loop_pair_sum": _combine_pair(c0_stats, c1_stats, pairs=1),
        f"{num_pairs}_loop_pairs_sum": _combine_pair(c0_stats, c1_stats, pairs=num_pairs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()
    devices = jax.local_devices()
    report = {
        "jax_version": jax.__version__,
        "device_count": len(devices),
        "device_kind": devices[0].device_kind,
        "prefill_dcp1_t1024": bench_prefill_dcp1(num_pairs=6),
        "decode_dcp2_mtp5_t48": bench_decode_dcp2(num_tokens=48, num_pairs=6),
        "decode_dcp2_t16": bench_decode_dcp2(num_tokens=16, num_pairs=6),
    }
    encoded = json.dumps(report, indent=2)
    print(encoded, flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(encoded + "\n")


if __name__ == "__main__":
    main()
