"""Deterministic synthetic inputs for dsa_indexer_topk / decode (frozen).

Base layout comes from the task pack (`spec.py`, a byte-identical copy of
artifacts/target-breakdown/kernels/dsa_indexer_topk/decode/spec.py): 8 requests x 6 MTP
tokens at context 89984, T=48, per-rank SAL uint8 cache [352, 33, 4, 1024], virtual page
table with shuffled physical pages (+ random multiples of num_pages_local).

Score distributions (M6 workload check; shapes are identical so one compile serves all):
  gaussian   spec.make_case as-is: iid N(0,1) fp8 keys, UE8M0 exponent 124..130.
  hot_tail   gaussian keys; 1% of slots get exponent 134 (16x), the rest 124..126:
             a few hundred dominant keys per row, the rest a narrow bulk.
  recency    gaussian keys; exponent rises with the page ordinal inside each request
             (120 + 12*j/43), so the top-k concentrates in the newest pages.
  ties       every key slot holds the same fp8 key and exponent 127: all visible
             scores in a row are equal (worst case for threshold/radix selection).
Context sweep (work-size check, gaussian keys): seq_lens replaced by a constant context.
"""
import numpy as np

import spec

CASE = spec.CASE_ID
DISTRIBUTIONS = ("gaussian", "hot_tail", "recency", "ties")
CONTEXT_SWEEP = (22496, 44992, 89984)


def _page_ordinals(case):
    """phys page -> (request, ordinal) for the pages each request uses."""
    c = spec.CASES[CASE]
    table = case["page_indices"].reshape(c["max_num_seqs"], c["pages_per_seq"])
    out = {}
    for s in range(table.shape[0]):
        for j, v in enumerate(table[s]):
            if v >= 0:
                out[int(v) % c["num_pages_local"]] = (s, j)
    return out


def make(distribution="gaussian", context=None):
    """Return the spec-style case dict (cache_kv stacked per rank, numpy)."""
    case = spec.make_case(CASE)
    cache = case["cache_kv"]  # [dcp, pages, 33, 4, page_size] uint8
    rng = np.random.default_rng(1234)
    if distribution == "gaussian":
        pass
    elif distribution == "hot_tail":
        exp = rng.integers(124, 127, cache[:, :, 32, 0].shape, dtype=np.uint8)
        hot = rng.random(exp.shape) < 0.01
        exp[hot] = 134
        cache[:, :, 32, 0] = exp
    elif distribution == "recency":
        ords = _page_ordinals(case)
        pages = cache.shape[1]
        exp = np.full((pages,), 120, np.uint8)
        for p, (_, j) in ords.items():
            exp[p] = 120 + (12 * j) // 43
        cache[:, :, 32, 0] = exp[None, :, None]
    elif distribution == "ties":
        key = cache[0, 0, :32, :, 0].copy()  # one key: [32 words, 4 bytes]
        cache[:, :, :32] = key[None, None, :, :, None]
        cache[:, :, 32, 0] = 127
    else:
        raise ValueError(distribution)
    case["cache_kv"] = cache
    if context is not None:
        c = spec.CASES[CASE]
        n = len(c["seqs"])
        case["seq_lens"] = case["seq_lens"].copy()
        case["seq_lens"][:n] = context
    return case


def global_arrays(case):
    """(q, w, cache_global, seq_lens, page_indices, cu_q_lens, distribution) for the
    framework entry: cache ranks concatenated on dim 0 (sharded P('dcp'))."""
    cache = case["cache_kv"]
    cache_global = cache.reshape((-1,) + cache.shape[2:])
    return (case["q"], case["weights"], cache_global, case["seq_lens"],
            case["page_indices"], case["cu_q_lens"], case["distribution"])


def visible_lengths(case):
    """Global visible length per token row (task README definition)."""
    t = case["q"].shape[0]
    vis = np.zeros(t, np.int64)
    cu, sl, n = case["cu_q_lens"], case["seq_lens"], int(case["distribution"][2])
    for s in range(n):
        ql = cu[s + 1] - cu[s]
        for i in range(ql):
            pos = sl[s] - ql + i
            vis[cu[s] + i] = min(sl[s], pos + 1)
    return vis
