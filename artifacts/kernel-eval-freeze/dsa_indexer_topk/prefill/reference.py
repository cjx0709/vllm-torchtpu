"""Independent numpy float64 oracle for the GLM-5.2 DSA indexer score + top-k.

Semantics follow vllm-torchtpu 5d6a8c6e `glm52_dense_indexer` (DCP1):
  dot[t, h, j]  = bf16(f32(q[t, h] . K[j]))                 (dense_logits_v2 qk)
  score[t, j]   = scale[j] * sum_h w[t, h] * relu(dot[t, h, j])
  visible[t]    = min(seq_len, token_pos + 1)              (_effective_row_lengths, C=1)
  topk[t]       = indices of the min(k, visible) largest score[t, :visible], -1 padded.
relu is applied per head before weighting. The framework additionally rounds
w / max|w| to bf16 before the head sum (dense_logits_v2 `peaks` path); the oracle keeps
exact float64 weights and the comparison tolerance absorbs that rounding.
"""
import ml_dtypes
import numpy as np


def unpack_sal(cache_kv):
    """uint8[num_pages, 33, 4, page_size] -> (K float64[num_pages, page_size, 128],
    scale float64[num_pages, page_size]); scale = 2^(e-127), e=0 -> 0 (f32 bits 0)."""
    cache = np.asarray(cache_kv)
    n, _, _, p = cache.shape
    bits = cache[:, :32].transpose(0, 3, 1, 2).reshape(n, p, 128).copy()
    k = bits.view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    e = cache[:, 32, 0].astype(np.float64)
    scale = np.where(e > 0, np.exp2(e - 127.0), 0.0)
    return k, scale


def row_lengths(seq_lens, cu_q_lens, distribution, tokens, width):
    """Visible key count per token row; 0 for padding tokens."""
    qsl = np.asarray(cu_q_lens, np.int64)
    sl = np.asarray(seq_lens, np.int64)
    num_seqs = int(distribution[2])
    seq_of = np.full(tokens, -1, np.int64)
    lengths = np.zeros(tokens, np.int64)
    for s in range(num_seqs):
        q_len = qsl[s + 1] - qsl[s]
        for t in range(int(qsl[s]), min(int(qsl[s + 1]), tokens)):
            pos = sl[s] - q_len + (t - qsl[s])
            lengths[t] = min(sl[s], pos + 1, width)
            seq_of[t] = s
    return lengths, seq_of


def scores_and_lengths(q, weights, cache_kv, seq_lens, page_indices, cu_q_lens,
                       distribution, rows=None):
    """Returns (scores float64[T, width] with -inf outside visible, lengths int64[T]).

    rows: optional iterable of token rows to compute (others stay -inf); used to
    sample large target cases.
    """
    kf, ks = unpack_sal(cache_kv)
    num_pages, page_size = ks.shape
    kf, ks = kf.reshape(-1, kf.shape[-1]), ks.reshape(-1)
    max_seqs = np.asarray(seq_lens).shape[0]
    table = np.asarray(page_indices, np.int64).reshape(max_seqs, -1)
    width = table.shape[1] * page_size
    qf = np.asarray(q).astype(np.float64)
    wf = np.asarray(weights, np.float64)
    tokens = qf.shape[0]
    lengths, seq_of = row_lengths(seq_lens, cu_q_lens, distribution, tokens, width)
    scores = np.full((tokens, width), -np.inf)
    for t in (range(tokens) if rows is None else rows):
        n = int(lengths[t])
        if n == 0:
            continue
        j = np.arange(n)
        pages = table[seq_of[t], j // page_size]
        assert np.all((pages >= 0) & (pages < num_pages)), "visible page out of range"
        slots = pages * page_size + j % page_size
        dots = (qf[t] @ kf[slots].T).astype(np.float32).astype(ml_dtypes.bfloat16)
        dots = dots.astype(np.float64)  # [H, n]
        scores[t, :n] = (np.maximum(dots, 0.0) * wf[t][:, None]).sum(0) * ks[slots]
    return scores, lengths


def topk(scores, lengths, k):
    """Indices of the min(k, n) largest visible scores per row, -1 padded."""
    out = np.full((scores.shape[0], k), -1, np.int64)
    for t in range(scores.shape[0]):
        n = int(lengths[t])
        if n == 0:
            continue
        sel = np.argsort(-scores[t, :n], kind="stable")[: min(k, n)]
        out[t, : sel.size] = sel
    return out


def dsa_indexer_topk(q, weights, cache_kv, seq_lens, page_indices, cu_q_lens,
                     distribution, *, k=2048):
    scores, lengths = scores_and_lengths(q, weights, cache_kv, seq_lens, page_indices,
                                         cu_q_lens, distribution)
    return topk(scores, lengths, k)
