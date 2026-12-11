"""Deterministic synthetic inputs for mla_sparse_attn_sc_gather / prefill.

Logical values are bit-identical to the target-breakdown task package
(`artifacts/target-breakdown/kernels/mla_sparse_attn_sc_gather/prefill/spec.py`
`make_case(target_case())`, seed 7): the same numpy generator, the same draw
order. The paged caches are then converted on device into the framework's
SparseCore uint32 word layout with the framework's own
`kv_cache_utils.pack_tokens`, so the Arm 0 entry reads real production layout.

Working point: one TC, one layer call, T=1024 (max_num_batched_tokens),
H=64, lkv=512, rope=64, topk=2048, page 1024, max_num_seqs=16. The step is the
last 1024-token chunk (positions 60416..61439) of one request with 49152
cached + 12288 new tokens (61440 = 60 pages); C16 over DP4 gives 4 resident
requests per DP rank, so the cache holds 4 x 60 = 240 pages.
"""

import math

import ml_dtypes
import numpy as np

LKV = 512
ROPE = 64
PAGE_SIZE = 1024
FP8 = ml_dtypes.float8_e4m3fn

TARGET = dict(
    name="prefill_mla_sc_gather_t1024_k2048",
    seqs=[(49152 + 12288 - 1024, 1024)],
    num_tokens=1024,
    num_heads=64,
    topk=2048,
    page_size=PAGE_SIZE,
    pages_per_seq=60,
    max_num_seqs=16,
    num_pages=240,
    sm_scale=1.0 / math.sqrt(256),
    k_scale=1.0,
    seed=7,
)

# M6 workload probes (same shapes, different work distribution). Not targets.
PROBES = {
    # First chunk of a fresh request: token p keeps p+1 valid entries, the
    # rest of each row is -1 tail padding.
    "probe_fresh_chunk": dict(TARGET, name="probe_fresh_chunk", seqs=[(0, 1024)]),
    # Only 512 real tokens in the 1024-token batch (padded tail tokens).
    "probe_half_tokens": dict(
        TARGET, name="probe_half_tokens", seqs=[(49152 + 12288 - 512, 512)]
    ),
}


def _fp8(rng, shape, scale=1.0):
    return (rng.standard_normal(shape, dtype=np.float32) * scale).astype(FP8)


def make_case(case):
    """Numpy inputs, logical cache layout `[pages, page_size, dim]` fp8.

    Copy of the task package `spec.make_case` (same algorithm and draw order).
    """
    rng = np.random.default_rng(case["seed"])
    T, H, K = case["num_tokens"], case["num_heads"], case["topk"]
    ps, pps = case["page_size"], case["pages_per_seq"]
    S, P = case["max_num_seqs"], case["num_pages"]
    seqs = case["seqs"]
    n = len(seqs)
    total_new = sum(q for _, q in seqs)
    assert n <= S and total_new <= T
    need = sum(-(-(c + q) // ps) for c, q in seqs)
    assert need <= P and all(-(-(c + q) // ps) <= pps for c, q in seqs)

    perm = rng.permutation(P).astype(np.int32)
    block_tables = np.zeros((S, pps), np.int32)
    used = 0
    for i, (c, q) in enumerate(seqs):
        k = -(-(c + q) // ps)
        block_tables[i, :k] = perm[used:used + k]
        used += k

    seq_lens = np.zeros((S,), np.int32)
    seq_lens[:n] = [c + q for c, q in seqs]
    qsl = np.full((S + 1,), total_new, np.int32)
    qsl[0] = 0
    qsl[1:n + 1] = np.cumsum([q for _, q in seqs])

    empty = set(case.get("empty_rows", ()))
    topk = np.full((T, K), -1, np.int32)
    t = 0
    for c, q in seqs:
        for j in range(q):
            pos = c + j
            if t not in empty:
                cnt = min(K, pos + 1)
                if pos + 1 <= 4 * K:
                    pick = rng.permutation(pos)[:cnt - 1]
                else:
                    pick = np.unique(rng.integers(0, pos, size=2 * cnt))
                    pick = rng.permutation(pick)[:cnt - 1]
                    while pick.size < cnt - 1:  # pragma: no cover
                        extra = np.setdiff1d(rng.integers(0, pos, size=cnt), pick)
                        pick = np.concatenate([pick, extra])[:cnt - 1]
                row = rng.permutation(np.append(pick, pos))
                topk[t, :cnt] = row
            t += 1

    return {
        "ql_nope": rng.standard_normal((T, H, LKV), dtype=np.float32).astype(
            ml_dtypes.bfloat16
        ),
        "q_pe": rng.standard_normal((T, H, ROPE), dtype=np.float32).astype(
            ml_dtypes.bfloat16
        ),
        "kv_c_normed": _fp8(rng, (T, LKV)),
        "k_pe": _fp8(rng, (T, ROPE)),
        "kv_cache_nope": _fp8(rng, (P, ps, LKV)),
        "kv_cache_rope": _fp8(rng, (P, ps, ROPE)),
        "topk_indices": topk,
        "seq_lens": seq_lens,
        "block_tables": block_tables.reshape(-1),
        "query_start_loc": qsl,
        "request_distribution": np.array([0, n, n], np.int32),
        "sm_scale": float(case["sm_scale"]),
        "k_scale": float(case["k_scale"]),
        "num_valid_tokens": total_new,
    }


def describe(case_np):
    """Workload statistics recorded next to the samples."""
    topk = case_np["topk_indices"]
    kv_lens = (topk != -1).sum(-1)
    nv = int(case_np["num_valid_tokens"])
    return {
        "num_valid_tokens": nv,
        "kv_len_min": int(kv_lens[:nv].min()) if nv else 0,
        "kv_len_max": int(kv_lens[:nv].max()) if nv else 0,
        "kv_len_mean": float(kv_lens[:nv].mean()) if nv else 0.0,
        "valid_topk_entries": int(kv_lens.sum()),
        "seq_lens_nonzero": [int(x) for x in case_np["seq_lens"] if x],
        "query_start_loc": [int(x) for x in case_np["query_start_loc"]],
        "request_distribution": [int(x) for x in case_np["request_distribution"]],
    }


def to_device(case_np, nope_spec, rope_spec, device):
    """Device arrays in the Arm 0 argument order; caches in SparseCore words.

    Packing uses the framework's `kv_cache_utils.pack_tokens`, the same
    function its writer (`_scatter_rows`, `scatter.scatter`) uses, so the
    gathered bytes are what the framework would have stored.
    """
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.mla import kv_cache_utils

    put = lambda x: jax.device_put(x, device)  # noqa: E731

    def packed(logical, spec):
        P, ps, _ = logical.shape
        flat = put(logical.reshape(P * ps, -1))
        words = jax.jit(kv_cache_utils.pack_tokens, static_argnums=1)(
            flat, spec.token_bytes
        )
        out = words.reshape(spec.shape).astype(spec.jax_dtype)
        assert out.shape == tuple(spec.shape), (out.shape, spec.shape)
        return out

    nope = packed(case_np["kv_cache_nope"], nope_spec)
    rope = packed(case_np["kv_cache_rope"], rope_spec)
    args = dict(
        ql_nope=put(jnp.asarray(case_np["ql_nope"])),
        q_pe=put(jnp.asarray(case_np["q_pe"])),
        kv_c_normed=put(jnp.asarray(case_np["kv_c_normed"])),
        k_pe=put(jnp.asarray(case_np["k_pe"])),
        kv_cache_nope=nope,
        kv_cache_rope=rope,
        topk_indices=put(case_np["topk_indices"]),
        seq_lens=put(case_np["seq_lens"]),
        block_tables=put(case_np["block_tables"]),
        query_start_loc=put(case_np["query_start_loc"]),
        request_distribution=put(case_np["request_distribution"]),
    )
    jax.block_until_ready(args)
    return args
