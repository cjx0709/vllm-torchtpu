"""Small execution checks added to the AOT job (results go into the report, not the gate).

  python3 exec_checks.py --out DIR

(a) frozen eval input (inputs.TARGET, 1060 pages/rank): candidate vs Arm 0, bit for bit.
    Arm 0 runs the public sparse_mla_attention_dcp on the (1, 2) DCP mesh with global
    sharded inputs. The caches/top-k for the candidate are first brought to the host and then
    placed on ONE device per call (rank r), as the single-rank ABI expects:
      - cand_abi : shipped entry solution.mla_sparse_attn_sc_gather (logical fp8 caches)
      - cand_u32 : production path solution._incumbent on native u32 caches (pack = identity)
(b) incumbent path with k_scale=0.5 (sm_scale=1/sqrt(576)) at the task-pack target shape vs the
    float64 reference on tokens (0, 5, 6, 23, 41, 47), both ranks.
"""
import argparse
import functools
import json
import sys
import traceback
import types
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

import vllm_torchtpu  # noqa: F401,E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import NamedSharding, PartitionSpec as P  # noqa: E402

import arm0 as A  # noqa: E402
import inputs as I  # noqa: E402
from kernels.mla_sparse_attn_sc_gather.decode import reference, solution as S, spec  # noqa: E402

R = {"devices": [str(d) for d in jax.devices()]}
dev0 = jax.devices()[0]
on0 = lambda x: jax.device_put(np.asarray(x) if not isinstance(x, jax.Array) else x, dev0)
u8 = lambda x: np.ascontiguousarray(np.asarray(x)).view(np.uint8)


def beq(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return bool(x.shape == y.shape and np.array_equal(u8(x), u8(y)))


def cmp(sol, ref, n):
    so, ro = np.asarray(sol[2])[:n], np.asarray(ref[2])[:n]
    sl, rl = np.asarray(sol[3])[:n], np.asarray(ref[3])[:n]
    fin = np.isfinite(rl)
    d = np.abs(so.astype(np.float32) - ro.astype(np.float32))
    return {"out_bitwise_equal": beq(so, ro), "lse_bitwise_equal": beq(sl, rl),
            "out_max_abs_diff": float(d[fin].max()) if fin.any() else 0.0,
            "lse_max_abs_diff": float(np.abs(sl[fin] - rl[fin]).max()) if fin.any() else 0.0,
            "lse_inf_pattern_equal": bool(np.array_equal(np.isneginf(sl), np.isneginf(rl))),
            "nope_bytes_equal": beq(sol[0], ref[0]), "rope_bytes_equal": beq(sol[1], ref[1])}


def step(name, fn):
    try:
        R[name] = fn()
    except Exception as e:  # recorded, not fatal
        R[name] = {"error": "".join(traceback.format_exception_only(type(e), e))[-2000:],
                   "traceback": traceback.format_exc()[-6000:]}
    print(name, json.dumps(R[name], default=str)[:3000], flush=True)
    (out / "exec_checks.json").write_text(json.dumps(R, indent=1, default=str))


def check_a():
    mesh = A.make_mesh(A.pick_dcp_devices())
    nspec, rspec = A.cache_specs()
    fc = I.make_case(I.TARGET)
    d = I.to_device(fc, mesh, nspec, rspec)
    # Host copies of the per-rank u32 shards and top-k rows (before Arm 0 donates/updates).
    Pn = I.NUM_PAGES
    nope_h = np.asarray(d["kv_cache_nope"])
    rope_h = np.asarray(d["kv_cache_rope"])
    topk_h = np.asarray(fc["local_topk_indices"]).reshape(I.DCP_SIZE, I.NUM_TOKENS, I.TOPK)
    fn = jax.jit(A.make_arm0(mesh, nspec, rspec, fc["sm_scale"], fc["k_scale"]))
    keys = ("ql_nope", "q_pe", "kv_c_normed", "k_pe", "kv_cache_nope", "kv_cache_rope",
            "local_topk_indices", "seq_lens", "block_tables", "query_start_loc",
            "request_distribution")
    a0 = jax.block_until_ready(fn(*[d[k] for k in keys]))
    T = I.NUM_TOKENS
    a0n, a0r = np.asarray(a0[0]), np.asarray(a0[1])
    a0o, a0l = np.asarray(a0[2]), np.asarray(a0[3])
    del a0, d
    res = {"sm_scale": fc["sm_scale"], "k_scale": fc["k_scale"], "num_pages": Pn,
           "live_per_rank": fc["live_per_rank"]}
    common = [fc[k] for k in ("ql_nope", "q_pe", "kv_c_normed", "k_pe")]
    meta = [fc[k] for k in ("seq_lens", "block_tables", "query_start_loc",
                            "request_distribution")]
    like = lambda dim: types.SimpleNamespace(shape=(Pn, I.PAGE_SIZE, dim), dtype=jnp.float8_e4m3fn)
    unpack_n = jax.jit(lambda w: S._unpack(w, nspec, like(I.LKV)))
    unpack_r = jax.jit(lambda w: S._unpack(w, rspec, like(I.ROPE)))
    pack_n = jax.jit(lambda c: S._pack(c, nspec))
    pack_r = jax.jit(lambda c: S._pack(c, rspec))
    for r in range(I.DCP_SIZE):
        sl = slice(r * Pn, (r + 1) * Pn)
        ref = (a0n[sl], a0r[sl], a0o[r * T:(r + 1) * T], a0l[r * T:(r + 1) * T])
        nw, rw = on0(nope_h[sl]), on0(rope_h[sl])
        # cand_abi: logical fp8 caches derived on device from the same words.
        nl, rl = unpack_n(nw), unpack_r(rw)
        args = [on0(x) for x in common] + [nl, rl, on0(topk_h[r])] + [on0(x) for x in meta] \
            + [on0(np.int32(r))]
        sol = jax.block_until_ready(S.mla_sparse_attn_sc_gather(
            *args, fc["sm_scale"], fc["k_scale"], I.DCP_SIZE, I.INTERLEAVE))
        path = S.LAST_PATH[0]
        c = cmp((pack_n(sol[0]), pack_r(sol[1]), sol[2], sol[3]), ref, T)
        c["path"] = path
        res[f"cand_abi/rank{r}"] = c
        del sol, nl, rl
        # cand_u32: production `_local` path on native u32 caches (pack/unpack = identity).
        saved = (S._pack, S._unpack, S._cache_specs)
        S._pack, S._unpack = (lambda cache, spec: cache), (lambda w, spec, like: w)
        S._cache_specs = lambda *_: (nspec, rspec)
        try:
            args = [on0(x) for x in common] + [nw, rw, on0(topk_h[r])] + \
                [on0(x) for x in meta] + [on0(np.int32(r))]
            sol = jax.block_until_ready(jax.jit(functools.partial(
                saved_incumbent, sm_scale=fc["sm_scale"], k_scale=fc["k_scale"],
                dcp_size=I.DCP_SIZE, interleave_size=I.INTERLEAVE))(*args))
        finally:
            S._pack, S._unpack, S._cache_specs = saved
        res[f"cand_u32/rank{r}"] = cmp(sol, ref, T)
        del sol, nw, rw
    return res


saved_incumbent = S._incumbent


def check_b():
    tc = dict(spec.cases[spec.CASE_ID], k_scale=0.5, sm_scale=1.0 / np.sqrt(576.0), seed=21)
    data = spec.make_case(tc)
    rows = [0, 5, 6, 23, 41, 47]
    res = {"sm_scale": data["sm_scale"], "k_scale": data["k_scale"], "tokens": rows,
           "tol": spec.TOL}
    n_arr = len(spec.ARRAY_ARG_NAMES)
    for r in range(spec.DCP_SIZE):
        args = spec.as_args(data, r)
        dv = [on0(x) for x in args[:n_arr]]
        got = jax.block_until_ready(S.mla_sparse_attn_sc_gather(*dv, *args[n_arr:]))
        path = S.LAST_PATH[0]
        ref = reference.mla_sparse_attn_sc_gather(*args, tokens=rows)
        o = np.asarray(got[2], np.float32)[rows].astype(np.float64)
        l = np.asarray(got[3])[rows].astype(np.float64)
        fin = np.isfinite(ref[3][rows])
        ok = True
        try:
            np.testing.assert_allclose(o, ref[2][rows], **spec.TOL)
            np.testing.assert_allclose(l[fin], ref[3][rows][fin], **spec.TOL)
        except AssertionError:
            ok = False
        res[f"rank{r}"] = {
            "path": path, "within_tol": ok,
            "out_max_abs": float(np.abs(o - ref[2][rows]).max()),
            "lse_max_abs": float(np.abs(l[fin] - ref[3][rows][fin]).max()) if fin.any() else 0.0,
            "lse_neginf_ok": bool(np.all(np.isneginf(l[~fin]))),
            "nope_bytes_equal": beq(got[0], ref[0]), "rope_bytes_equal": beq(got[1], ref[1])}
    return res


step("a_frozen_vs_arm0", check_a)
step("b_kscale_half_vs_reference", check_b)
print("EXEC_CHECKS_DONE", flush=True)
