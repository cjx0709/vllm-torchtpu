"""Deterministic synthetic inputs for the frozen MLA DCP decode benchmark.

Working point (decode-90k-c128-mtp5, one DCP2 group = 2 TensorCores):
  T=48 tokens (8 requests x 6 MTP5 verify tokens), context 89984 cached + 6 new
  (seq_len 89990), H=64 heads after the DCP head all-gather, topk=2048 global,
  page_size=1024, DCP2 interleave 4.

Production geometry taken from the decode XPlane (exp-baxuyt6ftv, see
README): per-rank SparseCore nope cache u32[1060*1024,128] -> num_pages=1060
per rank; per-token page rows s32[48,512] -> pages_per_seq=512
(max_model_len 1048576 / (page 1024 * dcp 2)).

Everything is passed in the *global* form the public entry
`sparse_mla_attention_dcp` takes: caches are `[dcp*num_pages, ...]` sharded
over the `dcp` mesh axis, `local_topk_indices` is `[dcp*T, K]` sharded over
`dcp` (rank r owns rows r*T:(r+1)*T), everything else is replicated.

Synthetic distribution (no real snapshot):
- each request gets 44 virtual pages mapped to a random permutation of the
  1060 physical pages per rank; the virtual ordinal is phys + 1060*r, r in
  {0,1,2}, so the framework's `mod num_pages` resolution is exercised;
- each real token at global position p selects `topk` distinct positions
  uniformly from [0, p] (always including p), split by DCP owner into
  rank-local coordinates `vpage*page_size + slot`, -1 tail padded. Uniform
  selection gives ~1024 live entries per rank (binomial, sd ~23);
- M6 probes force explicit per-rank live counts (n0, n1);
- cache words are random finite fp8 bytes (bit 6 of every byte cleared so no
  byte is an e4m3fn NaN), generated on device per shard.
"""

import math

import numpy as np

LKV = 512
ROPE = 64
PAGE_SIZE = 1024
DCP_SIZE = 2
INTERLEAVE = 4
NUM_HEADS = 64
NUM_TOKENS = 48
NUM_SEQS = 8
Q_LEN = 6
CONTEXT = 89984
TOPK = 2048
NUM_PAGES = 1060  # per rank, from the production XPlane
PAGES_PER_SEQ = 512  # max_model_len 1048576 / (1024 * 2)
SM_SCALE = 1.0 / math.sqrt(256)  # layer.scale, qk_head_dim 192 + 64
K_SCALE = 1.0

TARGET = {"name": "target", "live": None, "seed": 7}
PROBES = {
    "live512x512": {"name": "live512x512", "live": (512, 512), "seed": 11},
    "live1536x512": {"name": "live1536x512", "live": (1536, 512), "seed": 12},
    "live2048x2048": {"name": "live2048x2048", "live": (2048, 2048), "seed": 13},
}


def dcp_page_and_slot(pos):
    """Owner rank, virtual page and slot (mirrors `_get_dcp_page_and_slot`)."""
    pos = np.asarray(pos, np.int64)
    vps = PAGE_SIZE * DCP_SIZE
    cycle = DCP_SIZE * INTERLEAVE
    offset = pos % vps
    owner = (offset % cycle) // INTERLEAVE
    slot = (offset // cycle) * INTERLEAVE + offset % INTERLEAVE
    return owner, pos // vps, slot


def _topk_rows(rng, pos, live):
    """Rank-local index rows [DCP, TOPK] for one token at position `pos`."""
    rows = np.full((DCP_SIZE, TOPK), -1, np.int32)
    cand = np.arange(pos + 1, dtype=np.int64)
    owner_all = dcp_page_and_slot(cand)[0]
    if live is None:
        pick = rng.permutation(pos)[: TOPK - 1]
        pick = rng.permutation(np.append(pick, pos))
        per_rank = [pick[owner_all[pick] == r] for r in range(DCP_SIZE)]
    else:
        per_rank = []
        for r in range(DCP_SIZE):
            mine = cand[owner_all == r]
            per_rank.append(rng.permutation(mine)[: live[r]])
    for r, sel in enumerate(per_rank):
        _, vp, slot = dcp_page_and_slot(sel)
        loc = (vp * PAGE_SIZE + slot).astype(np.int32)
        rows[r, : loc.size] = loc
    return rows


def make_case(case):
    """Host-side small inputs (numpy) for one case; caches are made on device."""
    import ml_dtypes

    rng = np.random.default_rng(case["seed"])
    T, S, P, PPS = NUM_TOKENS, NUM_SEQS, NUM_PAGES, PAGES_PER_SEQ
    seq_len = CONTEXT + Q_LEN
    vpages = -(-seq_len // (PAGE_SIZE * DCP_SIZE))
    assert vpages * S <= P and vpages <= PPS
    perm = rng.permutation(P).astype(np.int32)
    bt = np.zeros((S, PPS), np.int32)
    for s in range(S):
        phys = perm[s * vpages:(s + 1) * vpages]
        bt[s, :vpages] = phys + P * rng.integers(0, 3, size=vpages).astype(np.int32)
    seq_lens = np.full((S,), seq_len, np.int32)
    qsl = np.arange(S + 1, dtype=np.int32) * Q_LEN
    topk = np.full((DCP_SIZE, T, TOPK), -1, np.int32)
    t = 0
    for s in range(S):
        for j in range(Q_LEN):
            topk[:, t] = _topk_rows(rng, CONTEXT + j, case["live"])
            t += 1
    live = (topk >= 0).sum(-1)
    return {
        "name": case["name"],
        "ql_nope": rng.standard_normal((T, NUM_HEADS, LKV), dtype=np.float32).astype(ml_dtypes.bfloat16),
        "q_pe": rng.standard_normal((T, NUM_HEADS, ROPE), dtype=np.float32).astype(ml_dtypes.bfloat16),
        "kv_c_normed": rng.standard_normal((T, LKV), dtype=np.float32).astype(ml_dtypes.float8_e4m3fn),
        "k_pe": rng.standard_normal((T, ROPE), dtype=np.float32).astype(ml_dtypes.float8_e4m3fn),
        "local_topk_indices": topk.reshape(DCP_SIZE * T, TOPK),
        "seq_lens": seq_lens,
        "block_tables": bt.reshape(-1),
        "query_start_loc": qsl,
        "request_distribution": np.array([S, S, S], np.int32),
        "sm_scale": SM_SCALE,
        "k_scale": K_SCALE,
        "seed": case["seed"],
        "live_per_rank": {"mean": live.mean(axis=1).tolist(),
                          "min": live.min(axis=1).tolist(),
                          "max": live.max(axis=1).tolist()},
    }


def describe(c):
    return {
        "name": c["name"], "num_tokens": NUM_TOKENS, "num_heads": NUM_HEADS,
        "topk": TOPK, "page_size": PAGE_SIZE, "num_seqs": NUM_SEQS, "q_len": Q_LEN,
        "context": CONTEXT, "num_pages_per_rank": NUM_PAGES,
        "pages_per_seq": PAGES_PER_SEQ, "dcp_size": DCP_SIZE,
        "interleave_size": INTERLEAVE, "sm_scale": c["sm_scale"],
        "k_scale": c["k_scale"], "seed": c["seed"],
        "live_per_rank": c["live_per_rank"],
    }


def make_caches(mesh, nope_spec, rope_spec, seed):
    """Global SparseCore uint32 caches `[dcp*pages, ...]`, sharded over dcp."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    sh = NamedSharding(mesh, P("dcp"))

    def gen(key, shape):
        bits = jax.random.bits(key, shape, jnp.uint32)
        return bits & jnp.uint32(0xBFBFBFBF)  # every fp8 byte finite

    k1, k2 = jax.random.split(jax.random.key(seed))
    nope_shape = (DCP_SIZE * nope_spec.shape[0],) + tuple(nope_spec.shape[1:])
    rope_shape = (DCP_SIZE * rope_spec.shape[0],) + tuple(rope_spec.shape[1:])
    nope = jax.jit(lambda k: gen(k, nope_shape), out_shardings=sh)(k1)
    rope = jax.jit(lambda k: gen(k, rope_shape), out_shardings=sh)(k2)
    assert nope.dtype == nope_spec.jax_dtype and rope.dtype == rope_spec.jax_dtype
    return nope, rope


def to_device(c, mesh, nope_spec, rope_spec):
    """Entry-order device arrays (global shapes, production shardings)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    rep = NamedSharding(mesh, P())
    dcp = NamedSharding(mesh, P("dcp"))
    nope, rope = make_caches(mesh, nope_spec, rope_spec, c["seed"] + 1000)
    put = lambda x, s=rep: jax.device_put(jnp.asarray(x), s)
    return {
        "ql_nope": put(c["ql_nope"]), "q_pe": put(c["q_pe"]),
        "kv_c_normed": put(c["kv_c_normed"]), "k_pe": put(c["k_pe"]),
        "kv_cache_nope": nope, "kv_cache_rope": rope,
        "local_topk_indices": put(c["local_topk_indices"], dcp),
        "seq_lens": put(c["seq_lens"]), "block_tables": put(c["block_tables"]),
        "query_start_loc": put(c["query_start_loc"]),
        "request_distribution": put(c["request_distribution"]),
    }
