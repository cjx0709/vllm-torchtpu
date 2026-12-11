"""Task contract for dsa_indexer_topk (prefill): GLM-5.2 DSA indexer score + top-k.

ABI follows vllm-torchtpu 5d6a8c6e
`kernels/deepseek_v41/index_selection/glm52_dense.py:395 glm52_dense_indexer`
(DCP1). The SAL cache packing in `pack_sal` was rebuilt from
`fp8/cache.py` and `fp8/dense_logits_v2.py` by reading source; it has NOT been
cross-checked against the framework kernel (布局未对拍).
"""
import ml_dtypes
import numpy as np

KERNEL_NAME = "dsa_indexer_topk"
PHASE = "prefill"
SCENARIO_ID = "prefill-49k-ext12k-c16"
CASE_ID = "prefill_dsa_indexer_49k_t1024_k2048"
# PP4 stage 2 (pp_rank=2, layers 39-58) has 5 full-indexer layers (42/46/50/54/58);
# exp-0ej3rdt64w XPlane: 80 streaming_topk done on the pp_rank=2 rank = 4 steps x 4 tiles x 5.
CALLS_PER_STEP = 5
ROOFLINE_US = 618.36
TARGET_US = 742.032  # 1.2 x ROOFLINE_US, single call
ENTRYPOINT = "dsa_indexer_topk"

# top-k output is an unordered set; compare against the float64 oracle scores.
#   score_rtol: every selected index must score >= kth_best - score_rtol * max|row score|
#   sum_rtol:   sum of selected oracle scores >= best possible sum - sum_rtol * sum|best|
#   min_recall: overlap with the oracle top set, only for rows with >= recall_min_rows picks
TOL = {"score_rtol": 1e-2, "sum_rtol": 1e-3, "min_recall": 0.99, "recall_min_rows": 256}

HEADS = 32
HEAD_DIM = 128
PAGE_ROWS = 33  # 32 word rows of fp8 features + 1 row with the UE8M0 scale in byte 0

INPUTS = [
    {"name": "q", "shape": "[T=1024, 32, 128]", "dtype": "float8_e4m3fn",
     "description": "indexer query，每 token 32 个 head、每 head 128 维；框架在调用点把 uint8 q_bytes bitcast 成 fp8"},
    {"name": "weights", "shape": "[T=1024, 32]", "dtype": "float32",
     "description": "每 token 每 head 的加权系数，可为负；padding token 行不读"},
    {"name": "cache_kv", "shape": "[num_pages=64, 33, 4, page_size=1024]", "dtype": "uint8",
     "description": "SAL FP8 index-K cache：key t 特征 d 在 [page, d//4, d%4, t]；行 32 byte0 为 UE8M0 scale 指数 e（scale=2^(e-127)，e=0 记 0），行 32 byte1..3 不用。只读"},
    {"name": "seq_lens", "shape": "[max_num_seqs=1]", "dtype": "int32",
     "description": "每序列当前总长度（已含本次 chunk 的 token）；只读前 distribution[2] 项"},
    {"name": "page_indices", "shape": "[max_num_seqs*pages_per_seq=64]", "dtype": "int32",
     "description": "按序列展平的物理页表，pages_per_seq=64（64 页窗口，score 宽度 65536）；可见范围内必须是 [0, num_pages) 的有效页"},
    {"name": "cu_q_lens", "shape": "[max_num_seqs+1=2]", "dtype": "int32",
     "description": "query token 前缀和，序列 s 的 token 为 [cu_q_lens[s], cu_q_lens[s+1])"},
    {"name": "distribution", "shape": "[3]", "dtype": "int32",
     "description": "请求分布；本 kernel 只用 distribution[2]=活跃序列数，token >= cu_q_lens[distribution[2]] 为 padding"},
    {"name": "k", "shape": "[]", "dtype": "int (static)",
     "description": "每行选出的 key 数，keyword-only，目标值 2048"},
]
OUTPUTS = [
    {"name": "topk_indices", "shape": "[T=1024, 2048]", "dtype": "int32",
     "description": "每 token 选出的 min(k, 可见长度) 个逻辑 key 位置（序列内位置 0..visible-1），无序；其余填 -1，空行全 -1"},
]

# Each case: seqs = ((seq_len, q_len), ...) for the active sequences, in token order.
CASES = {
    # Roofline-aligned chunk: visible length 54785..55808, mean 55296 (= roofline k 55296).
    CASE_ID: dict(seqs=((55808, 1024),), tokens=1024, max_num_seqs=1, pages_per_seq=64,
                  page_size=1024, num_pages=64, k=2048, seed=0),
    # Last 1024-token chunk of 49152 + 12288: visible length up to 61440.
    "prefill_dsa_indexer_61k_tail_t1024_k2048": dict(
        seqs=((61440, 1024),), tokens=1024, max_num_seqs=1, pages_per_seq=64,
        page_size=1024, num_pages=64, k=2048, seed=1),
    # CPU small cases.
    "small_multi_seq": dict(seqs=((20, 20), (150, 30), (5, 5)), tokens=64, max_num_seqs=4,
                            pages_per_seq=8, page_size=32, num_pages=16, k=32, seed=2),
    "small_chunked_continue": dict(seqs=((300, 16),), tokens=16, max_num_seqs=2,
                                   pages_per_seq=16, page_size=32, num_pages=12, k=64, seed=3),
    "small_visible_lt_k": dict(seqs=((7, 7), (40, 3)), tokens=12, max_num_seqs=2,
                               pages_per_seq=4, page_size=16, num_pages=8, k=64, seed=4),
    "small_empty_rows": dict(seqs=(), tokens=8, max_num_seqs=2, pages_per_seq=2,
                             page_size=16, num_pages=4, k=16, seed=5),
    "small_k_eq_width": dict(seqs=((64, 64),), tokens=64, max_num_seqs=1, pages_per_seq=4,
                             page_size=16, num_pages=6, k=64, seed=6),
}
TARGET_CASES = (CASE_ID, "prefill_dsa_indexer_61k_tail_t1024_k2048")
SMALL_CASES = tuple(name for name in CASES if name.startswith("small_"))


def target_shapes(name=CASE_ID):
    """Concrete (shape, dtype) per input/output for a case, in INPUTS/OUTPUTS order."""
    c = CASES[name]
    t, s = c["tokens"], c["max_num_seqs"]
    return {
        "q": ((t, HEADS, HEAD_DIM), ml_dtypes.float8_e4m3fn),
        "weights": ((t, HEADS), np.float32),
        "cache_kv": ((c["num_pages"], PAGE_ROWS, 4, c["page_size"]), np.uint8),
        "seq_lens": ((s,), np.int32),
        "page_indices": ((s * c["pages_per_seq"],), np.int32),
        "cu_q_lens": ((s + 1,), np.int32),
        "distribution": ((3,), np.int32),
        "topk_indices": ((t, c["k"]), np.int32),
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
    """Build framework-layout inputs for a case. Returns a dict keyed by input name."""
    c = CASES[name]
    rng = np.random.default_rng(c["seed"])
    t, s, pps = c["tokens"], c["max_num_seqs"], c["pages_per_seq"]
    page_size, num_pages = c["page_size"], c["num_pages"]
    seqs = c["seqs"]
    assert len(seqs) <= s and sum(q for _, q in seqs) <= t

    q = rng.standard_normal((t, HEADS, HEAD_DIM), np.float32).astype(ml_dtypes.float8_e4m3fn)
    weights = (rng.standard_normal((t, HEADS), np.float32) / np.sqrt(HEADS)).astype(np.float32)
    keys = rng.standard_normal((num_pages, page_size, HEAD_DIM), np.float32)
    keys = keys.astype(ml_dtypes.float8_e4m3fn)
    scale_exp = rng.integers(124, 131, (num_pages, page_size), dtype=np.uint8)
    cache_kv = pack_sal(keys, scale_exp)
    # Bytes 1..3 of the scale row are unused by the framework (raw & 0xFF); fill garbage.
    cache_kv[:, 32, 1:] = rng.integers(0, 256, (num_pages, 3, page_size), dtype=np.uint8)

    seq_lens = np.zeros(s, np.int32)
    cu_q_lens = np.zeros(s + 1, np.int32)
    page_indices = np.zeros((s, pps), np.int32)  # unused table entries stay 0
    perm = rng.permutation(num_pages)
    used = 0
    for i, (seq_len, q_len) in enumerate(seqs):
        assert q_len <= seq_len
        pages = min(-(-seq_len // page_size), pps)
        # Physical pages may repeat across sequences when the pool is small; only the
        # mapping matters for the oracle.
        page_indices[i, :pages] = perm[(used + np.arange(pages)) % num_pages]
        used += pages
        seq_lens[i] = seq_len
        cu_q_lens[i + 1] = cu_q_lens[i] + q_len
    cu_q_lens[len(seqs) + 1:] = cu_q_lens[len(seqs)]
    distribution = np.array([0, 0, len(seqs)], np.int32)
    return dict(q=q, weights=weights, cache_kv=cache_kv, seq_lens=seq_lens,
                page_indices=page_indices.reshape(-1), cu_q_lens=cu_q_lens,
                distribution=distribution, k=c["k"])


def as_args(case):
    """(positional args, keyword args) in the entrypoint signature order."""
    names = ("q", "weights", "cache_kv", "seq_lens", "page_indices", "cu_q_lens", "distribution")
    return tuple(case[n] for n in names), {"k": case["k"]}
