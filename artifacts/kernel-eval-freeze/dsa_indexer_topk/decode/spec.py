"""Task contract for dsa_indexer_topk (decode): GLM-5.2 DSA indexer score + top-k, DCP2.

ABI follows the per-rank body (`_local`) of vllm-torchtpu 5d6a8c6e
`kernels/deepseek_v41/index_selection/glm52_dense.py:436 glm52_dense_indexer_dcp`:
rank-local scoring (`glm52_dense_indexer_local`, return_scores=True) followed by the
DCP merge (`all_gather` of the local top-k scores + `sparsecore_topk_dcp_merge`).
The SAL cache packing in `pack_sal` was rebuilt from `fp8/cache.py` and
`fp8/dense_logits_v2.py` by reading source; it has NOT been cross-checked against
the framework kernel (布局未对拍).
"""
import ml_dtypes
import numpy as np

KERNEL_NAME = "dsa_indexer_topk"
PHASE = "decode"
SCENARIO_ID = "decode-90k-c128-mtp5"
CASE_ID = "decode_dsa_indexer_90k_t48_k2048"
CALLS_PER_STEP = 21  # 21 full-indexer layers per decode step
ROOFLINE_US = 28.76  # A 口径 module_budgets (exp-9rvk8a0cz3): 603.9 us / 21, includes wq/wk projection
TARGET_US = 34.512  # 1.2 x ROOFLINE_US, single call, single rank
ENTRYPOINT = "dsa_indexer_topk"

# The output is an unordered set per rank. Tests map both ranks' local indices back to
# global positions, take the union, and compare it with the unsharded float64 oracle:
#   score_rtol: every selected position scores >= kth_best - score_rtol * max|row score|
#   sum_rtol:   sum of selected oracle scores >= best possible sum - sum_rtol * sum|best|
#   min_recall: overlap with the oracle top set, only for rows with >= recall_min_rows picks
# Count, uniqueness, ownership, range and -1 padding are checked exactly.
TOL = {"score_rtol": 1e-2, "sum_rtol": 1e-3, "min_recall": 0.99, "recall_min_rows": 256}

HEADS = 32
HEAD_DIM = 128
PAGE_ROWS = 33  # 32 word rows of fp8 features + 1 row with the UE8M0 scale in byte 0
DCP_SIZE = 2
INTERLEAVE = 4
DCP_AXIS_NAME = "dcp"

INPUTS = [
    {"name": "q", "shape": "[T=48, 32, 128]", "dtype": "float8_e4m3fn",
     "description": "indexer query，两 rank 相同（replicated）；T=48 为 8 请求 × 6 token（MTP5），每 token 32 head × 128 维"},
    {"name": "weights", "shape": "[T=48, 32]", "dtype": "float32",
     "description": "每 token 每 head 的加权系数，可为负，两 rank 相同；padding token 行不读"},
    {"name": "cache_kv", "shape": "[num_pages_local=352, 33, 4, page_size=1024]", "dtype": "uint8",
     "description": "本 rank 的 SAL FP8 index-K cache 分片：本地 key l 特征 d 在 [page, d//4, d%4, l%page_size]；行 32 byte0 为 UE8M0 scale 指数 e（scale=2^(e-127)，e=0 记 0），byte1..3 不用。只读"},
    {"name": "seq_lens", "shape": "[max_num_seqs=8]", "dtype": "int32",
     "description": "每请求的全局总长度（已含本步 6 个 token），两 rank 相同；只读前 distribution[2] 项"},
    {"name": "page_indices", "shape": "[max_num_seqs*pages_per_seq=4096]", "dtype": "int32",
     "description": "按请求展平的虚拟页表，两 rank 相同，pages_per_seq=512；本 rank 物理页 = page_indices mod num_pages_local（负数记 -1），本地位置 l 在第 l//page_size 项"},
    {"name": "cu_q_lens", "shape": "[max_num_seqs+1=9]", "dtype": "int32",
     "description": "query token 前缀和，请求 s 的 token 为 [cu_q_lens[s], cu_q_lens[s+1])"},
    {"name": "distribution", "shape": "[3]", "dtype": "int32",
     "description": "请求分布；只用 distribution[2]=活跃请求数，token >= cu_q_lens[distribution[2]] 为 padding"},
    {"name": "dcp_rank", "shape": "[]", "dtype": "int32",
     "description": "本 rank 在 DCP 轴上的序号（0 或 1），以数据传入（框架用 cp_rank_as_data 得到）"},
    {"name": "k", "shape": "[]", "dtype": "int (static)",
     "description": "全局 top-k 个数，keyword-only，目标值 2048"},
    {"name": "dcp_size", "shape": "[]", "dtype": "int (static)",
     "description": "DCP rank 数，keyword-only，目标值 2"},
    {"name": "interleave_size", "shape": "[]", "dtype": "int (static)",
     "description": "DCP 交错粒度（token），keyword-only，目标值 4：全局位置 j 属于 rank (j//4)%2，本地坐标 (j//8)*4+j%4"},
    {"name": "dcp_axis_name", "shape": "[]", "dtype": "str (static)",
     "description": "集合通信轴名，keyword-only，默认 \"dcp\"；函数在 shard_map（或 vmap）的该轴下调用，内部做跨 rank 合并"},
]
OUTPUTS = [
    {"name": "local_topk_indices", "shape": "[T=48, 2048]", "dtype": "int32",
     "description": "全局 top-min(k, 全局可见长度) 中由本 rank 持有的位置，用本 rank 本地坐标表示，前缀压缩，其余填 -1；空行全 -1。两 rank 并集即全局 top-k"},
]

# Each case: seqs = ((seq_len, q_len), ...) for the active requests, in token order.
CASES = {
    # 8 requests x 6 tokens at 89984 context: global visible 89979..89984,
    # rank-local visible 44989..44992, local page table 512 pages (score width 524288).
    CASE_ID: dict(seqs=((89984, 6),) * 8, tokens=48, max_num_seqs=8, pages_per_seq=512,
                  page_size=1024, num_pages_local=352, k=2048, seed=0),
    # CPU small cases (dcp_size=2, interleave 4 throughout).
    "small_mtp_two_rank": dict(seqs=((100, 3), (57, 3), (37, 3)), tokens=12, max_num_seqs=4,
                               pages_per_seq=8, page_size=16, num_pages_local=24, k=16, seed=1),
    "small_visible_lt_k": dict(seqs=((5, 2), (13, 4)), tokens=8, max_num_seqs=2,
                               pages_per_seq=4, page_size=16, num_pages_local=6, k=32, seed=2),
    "small_interleave_boundary": dict(seqs=((24, 8), (33, 6)), tokens=16, max_num_seqs=2,
                                      pages_per_seq=4, page_size=8, num_pages_local=10, k=8,
                                      seed=3),
    "small_empty_rows": dict(seqs=(), tokens=8, max_num_seqs=2, pages_per_seq=2,
                             page_size=16, num_pages_local=4, k=16, seed=4),
    "small_mtp6_k_large": dict(seqs=((300, 6), (180, 6)), tokens=12, max_num_seqs=2,
                               pages_per_seq=8, page_size=32, num_pages_local=12, k=64, seed=5),
}
TARGET_CASES = (CASE_ID,)
SMALL_CASES = tuple(name for name in CASES if name.startswith("small_"))


def local_length(n, rank, size=DCP_SIZE, inter=INTERLEAVE):
    """Global positions < n owned by `rank` (streamindex_topk metadata.cp_local_length)."""
    if size == 1:
        return n
    cycle = size * inter
    full = n // cycle
    return full * inter + min(max(n - full * cycle - rank * inter, 0), inter)


def owner_rank(j, size=DCP_SIZE, inter=INTERLEAVE):
    return (np.asarray(j) // inter) % size


def global_to_local(j, size=DCP_SIZE, inter=INTERLEAVE):
    j = np.asarray(j)
    return (j // (size * inter)) * inter + j % inter


def local_to_global(local, rank, size=DCP_SIZE, inter=INTERLEAVE):
    local = np.asarray(local)
    return (local // inter) * size * inter + rank * inter + local % inter


def target_shapes(name=CASE_ID):
    """Concrete per-rank (shape, dtype) per array input/output, keyed by name."""
    c = CASES[name]
    t, s = c["tokens"], c["max_num_seqs"]
    return {
        "q": ((t, HEADS, HEAD_DIM), ml_dtypes.float8_e4m3fn),
        "weights": ((t, HEADS), np.float32),
        "cache_kv": ((c["num_pages_local"], PAGE_ROWS, 4, c["page_size"]), np.uint8),
        "seq_lens": ((s,), np.int32),
        "page_indices": ((s * c["pages_per_seq"],), np.int32),
        "cu_q_lens": ((s + 1,), np.int32),
        "distribution": ((3,), np.int32),
        "dcp_rank": ((), np.int32),
        "local_topk_indices": ((t, c["k"]), np.int32),
    }


def pack_sal(k_fp8, scale_exp):
    """Pack logical keys into the SAL cache.

    k_fp8: float8_e4m3fn[num_pages, page_size, 128]; scale_exp: uint8[num_pages, page_size].
    Returns uint8[num_pages, 33, 4, page_size]: byte d%4 of word row d//4 holds the
    fp8 bits of K[t, d]; row 32 byte 0 holds the UE8M0 exponent; row 32 bytes 1..3 = 0.
    """
    n, p, d = k_fp8.shape
    bits = np.asarray(k_fp8).view(np.uint8).reshape(n, p, d // 4, 4)
    cache = np.zeros((n, PAGE_ROWS, 4, p), np.uint8)
    cache[:, :32] = bits.transpose(0, 2, 3, 1)
    cache[:, 32, 0] = scale_exp
    return cache


def make_case(name):
    """Build framework-layout inputs for both ranks.

    Returns a dict keyed by input name. `cache_kv` is stacked per rank:
    uint8[dcp_size, num_pages_local, 33, 4, page_size]; every other array is replicated.
    """
    c = CASES[name]
    rng = np.random.default_rng(c["seed"])
    t, s, pps = c["tokens"], c["max_num_seqs"], c["pages_per_seq"]
    page_size, num_pages = c["page_size"], c["num_pages_local"]
    seqs = c["seqs"]
    assert len(seqs) <= s and sum(q for _, q in seqs) <= t

    q = rng.standard_normal((t, HEADS, HEAD_DIM), np.float32).astype(ml_dtypes.float8_e4m3fn)
    weights = (rng.standard_normal((t, HEADS), np.float32) / np.sqrt(HEADS)).astype(np.float32)
    caches = []
    for _ in range(DCP_SIZE):
        keys = rng.standard_normal((num_pages, page_size, HEAD_DIM), np.float32)
        keys = keys.astype(ml_dtypes.float8_e4m3fn)
        scale_exp = rng.integers(124, 131, (num_pages, page_size), dtype=np.uint8)
        cache = pack_sal(keys, scale_exp)
        # Bytes 1..3 of the scale row are unused by the framework (raw & 0xFF); fill garbage.
        cache[:, 32, 1:] = rng.integers(0, 256, (num_pages, 3, page_size), dtype=np.uint8)
        caches.append(cache)
    cache_kv = np.stack(caches)

    seq_lens = np.zeros(s, np.int32)
    cu_q_lens = np.zeros(s + 1, np.int32)
    page_indices = np.full((s, pps), -1, np.int32)  # unused table entries are -1
    perm = rng.permutation(num_pages)
    used = 0
    for i, (seq_len, q_len) in enumerate(seqs):
        assert q_len <= seq_len
        local_max = max(local_length(seq_len, r) for r in range(DCP_SIZE))
        pages = -(-local_max // page_size)
        assert pages <= pps and used + pages <= num_pages, "case does not fit the page pool"
        phys = perm[used + np.arange(pages)]
        # Virtual page ordinals: the rank-local page is ordinal mod num_pages_local; add
        # random multiples of num_pages_local so the mod is exercised.
        page_indices[i, :pages] = phys + num_pages * rng.integers(0, 3, pages)
        used += pages
        seq_lens[i] = seq_len
        cu_q_lens[i + 1] = cu_q_lens[i] + q_len
    cu_q_lens[len(seqs) + 1:] = cu_q_lens[len(seqs)]
    distribution = np.array([len(seqs), len(seqs), len(seqs)], np.int32)
    return dict(q=q, weights=weights, cache_kv=cache_kv, seq_lens=seq_lens,
                page_indices=page_indices.reshape(-1), cu_q_lens=cu_q_lens,
                distribution=distribution, k=c["k"])


ARRAY_NAMES = ("q", "weights", "cache_kv", "seq_lens", "page_indices", "cu_q_lens",
               "distribution", "dcp_rank")


def static_kwargs(case):
    return {"k": case["k"], "dcp_size": DCP_SIZE, "interleave_size": INTERLEAVE,
            "dcp_axis_name": DCP_AXIS_NAME}


def as_args(case, rank):
    """(positional args, keyword args) for one rank, in the entrypoint signature order."""
    arrays = dict(case, cache_kv=case["cache_kv"][rank], dcp_rank=np.int32(rank))
    return tuple(arrays[n] for n in ARRAY_NAMES), static_kwargs(case)


def as_stacked_args(case):
    """Positional args stacked along a leading dcp axis (for vmap / shard_map), plus kwargs.

    Replicated arrays are broadcast; cache_kv keeps its per-rank shards; dcp_rank = arange.
    """
    def rep(x):
        x = np.asarray(x)
        return np.broadcast_to(x, (DCP_SIZE,) + x.shape)
    arrays = {n: rep(case[n]) for n in ARRAY_NAMES[:-1]}
    arrays["cache_kv"] = case["cache_kv"]
    arrays["dcp_rank"] = np.arange(DCP_SIZE, dtype=np.int32)
    return tuple(arrays[n] for n in ARRAY_NAMES), static_kwargs(case)
