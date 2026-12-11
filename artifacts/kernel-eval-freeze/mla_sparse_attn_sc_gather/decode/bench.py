"""Frozen device benchmark v4: Arm 0 DCP sparse MLA decode (M1-M4, M6, A/A noise).

Run inside the Falcon job (see render_manifest.py):

    python3 bench.py --out "$OUT"

Timing scope: one full public-entry call
`sparse_mla_attention_dcp(...)` on a DCP2 mesh of 2 TensorCores, i.e. both
ranks in parallel: per rank the DCP KV write (2 SparseCore scatter kernels),
the in-entry rank exchange `cp_rank_as_data` (one tiny all-to-all over
`dcp`), `owns`/dummy-key fix-up, the q concat [T,64,512]+[T,64,64] ->
[T,64,640], the SparseCore top-k gather and the MLA-sparsecore TensorCore
kernel, and the lse mask. The q head all-gather before the entry and the lse
merge after it are outside the entry and not timed.

Instrument (frozen):
- M1: every (arm, case, M) loop executable is AOT-compiled before any timing;
  compile seconds recorded. Per (rep, M, arm): WARMUP executions discarded,
  then N_SAMPLES timed executions.
- M2 (v3): M entry calls statically unrolled in one jit, like the 78 layers of
  one production step. The caches each call writes are the caches the next
  call reads (true serial dependence). The per-layer inputs (ql_nope, q_pe,
  kv_c_normed, k_pe, local_topk_indices) are chained with the caches through
  `lax.optimization_barrier` before every call, so per-layer work (KV write,
  owns/topk fix-up, q concat, gather, MLA) is neither hoisted nor CSE'd. The
  step-invariant metadata (seq_lens, block_tables, query_start_loc,
  request_distribution) is the same jit parameter for every call, so the
  work derived only from it (slot/page searchsorted, cp_rank_as_data
  all-to-all) is computed once per executable, as in production (decode
  XPlane exp-baxuyt6ftv: all-to-all 6 and searchsorted while 8 executions
  per 78-layer step). Before any timing, check_unrolled_hlo() asserts on the
  compiled HLO across the M sweep: the searchsorted while count is constant
  and <= 2, all-to-all is constant (or exactly one per call, recorded as the
  mode), and MLA / SC-gather starts grow linearly with M. Any other result
  fails the run. v1/v2 used a rolled fori_loop, where XLA re-ran the
  metadata every iteration (about 70 us per call). v4: the previous call's
  outputs join each barrier (serial layer dependence as in production), the
  sweep is M in {2, 4, 8, 16} with the estimator at M = 16, and the compiled
  HLO must contain no full KV-cache copy at any M (v3 at M = 32 copied the
  nope cache once per call).
  Outputs are consumed locally on each shard: acc_out += out[..., :128],
  acc_lse = max(acc_lse, lse); both stay sharded over `dcp` (no `.at[].set`
  in the carry, no reduction to a replicated scalar, no added collective).
  M sweep {4, 8, 16, 32}; T(M) = t0 + t1*M by least squares per (rep, arm).
  The compiled HLO is also scanned for kernel names, collectives and the q
  shape. Empty-loop self check: the same harness with M chained
  `optimization_barrier(carry)` and no entry call; its slope must be
  sub-microsecond.
- M3: one host sync (`block_until_ready` on the carried outputs) per executed
  loop, i.e. per sample of M calls; wall clock (perf_counter_ns).
- A/A: arms "A" and "B" are two independently traced/compiled copies of Arm 0
  with their own buffers, interleaved per (rep, M). REPEATS full sweeps.
- Estimator (v2): per-call = (sample_us - t0) / M at M = M_PRIMARY (16 since v4), t0 = intercept
  of the same (rep, arm) T(M) fit (removes host launch/sync overhead),
  pooled over repeats (median, p90). Slope t1 and the v1 estimator
  (sample_us / M) are reported alongside.
- Noise (frozen): max( |median_A - median_B| / mean(median_A, median_B),
  (max - min) / median of the per-(rep, arm) slopes t1 ).
  Stability threshold 0.03; above it the run is flagged unstable.
  Exclusion: only warmup executions; no outlier rejection.
- M6: same instrument (M=16, one arm) on forced per-rank live top-k counts.
- Device time: one profiler trace of the M=M_PRIMARY (16) loop; per-op device time per
  TPU process, and the while-loop module time / M.
"""

import argparse
import gzip
import hashlib
import importlib.metadata as md
import json
import os
import pathlib
import platform
import re
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

M_SWEEP = (2, 4, 8, 16)
M_PRIMARY = 16
WARMUP = 3
N_SAMPLES = 30
REPEATS = 3
ARMS = ("A", "B")
PROBE_M = 16
PROBE_SAMPLES = 20
STABILITY_THRESHOLD = 0.03
ACC_LANES = 128
KERNEL_PATTERNS = {
    "mla_sparsecore": "MLA-sparsecore",
    "sc_gather": "sc_native_sc_gather",
    "scatter_nope": "scatter_nope_sparsecore_cache",
    "scatter_rope": "scatter_rope_sparsecore_cache",
    "gather_page_ids": "gather_page_ids",
}
COLLECTIVES = ("all-to-all", "all-gather", "all-reduce", "reduce-scatter",
               "collective-permute")


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _fit(ms, ts):
    n = len(ms)
    mx, mt = sum(ms) / n, sum(ts) / n
    sxx = sum((m - mx) ** 2 for m in ms)
    t1 = sum((m - mx) * (t - mt) for m, t in zip(ms, ts)) / sxx
    t0 = mt - t1 * mx
    res = [t - (t0 + t1 * m) for m, t in zip(ms, ts)]
    return {"t0_us": t0, "t1_us": t1,
            "max_abs_residual_us": max(abs(r) for r in res),
            "rel_rmse": (sum(r * r for r in res) / n) ** 0.5 / mt}


def _prod(xs):
    n = 1
    for x in xs:
        n *= int(x)
    return n


def _sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def runtime_info(devices):
    import jax
    import vllm_torchtpu

    pkgs = {}
    for k in ["jax", "jaxlib", "libtpu", "torch", "torch-tpu", "vllm",
              "vllm-torchtpu", "numpy", "ml_dtypes"]:
        try:
            pkgs[k] = md.version(k)
        except Exception:
            pkgs[k] = None
    root = pathlib.Path(vllm_torchtpu.__file__).parent
    srcs = ["layers/core/attention_interface.py", "layers/adapter/attention.py",
            "kernels/mla/sparse/kernel.py", "kernels/mla/sparse/native_sc_gather.py",
            "kernels/mla/sparse/dsa_gather.py",
            "kernels/mla/kv_cache_utils.py", "kernels/mla/scatter.py",
            "kernels/mla/scatter_utils.py", "distributed/dcp.py",
            "kernels/deepseek_v4/streamindex_topk/metadata.py", "envs.py"]
    shas = {}
    for s in srcs:
        p = root / s
        shas[s] = _sha(p) if p.is_file() else None
    return {
        "python": platform.python_version(),
        "packages": pkgs,
        "vllm_torchtpu_file": vllm_torchtpu.__file__,
        "arm0_source_sha256": shas,
        "bench_files_sha256": {p.name: _sha(p) for p in sorted(HERE.glob("*.py"))},
        "devices_all": [{"id": d.id, "kind": d.device_kind, "platform": d.platform,
                         "coords": list(getattr(d, "coords", [])),
                         "core_on_chip": getattr(d, "core_on_chip", None)}
                        for d in jax.devices()],
        "dcp_mesh_devices": [d.id for d in devices],
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("TPU_", "LIBTPU", "XLA_", "JAX_", "VLLM_"))},
    }


def hlo_ops(txt):
    kern = {k: txt.count(p) for k, p in KERNEL_PATTERNS.items()}
    coll = {}
    for c in COLLECTIVES:
        coll[c] = len(re.findall(r"= [^=\n]*? " + re.escape(c) + r"(?:-start)?\(", txt))
    mla_lines = [ln.strip()[:400] for ln in txt.splitlines()
                 if "MLA-sparsecore" in ln and "custom-call(" in ln]
    q_shapes = sorted(set(re.findall(r"bf16\[\d+,\d+,(?:640|576|512)\]", "\n".join(mla_lines))))
    return {"kernel_name_hits": kern, "collectives": coll,
            "while_ops": txt.count(" while("),
            "mla_custom_call_lines": mla_lines[:4],
            "mla_operand_q_shapes": q_shapes,
            "custom_call_targets": sorted(set(re.findall(r'custom_call_target="([^"]+)"', txt)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--skip-profile", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke: 1 rep, 5 samples")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reps = 1 if a.quick else REPEATS
    n_samples = 5 if a.quick else N_SAMPLES

    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import NamedSharding, PartitionSpec as P

    import arm0
    import inputs

    devices = arm0.pick_dcp_devices()
    rt = runtime_info(devices)
    (out / "runtime.json").write_text(json.dumps(rt, indent=2))
    print("runtime:", json.dumps(rt["packages"]), rt["dcp_mesh_devices"], flush=True)
    assert all(d.platform == "tpu" for d in devices) and len(devices) == 2, devices

    mesh = arm0.make_mesh(devices)
    nope_spec, rope_spec = arm0.cache_specs()
    spec_info = {}
    for nm, sp in (("nope", nope_spec), ("rope", rope_spec)):
        spec_info[nm] = {"layout": sp.layout.value, "shape_per_rank": list(sp.shape),
                         "dtype": str(jnp.dtype(sp.jax_dtype)),
                         "page_size": sp.page_size, "head_dim": sp.head_dim,
                         "num_pages": sp.num_pages}
    print("cache specs:", spec_info, "mesh:", dict(mesh.shape), flush=True)
    dcp_sh = NamedSharding(mesh, P("dcp"))

    ARG_ORDER = ("ql_nope", "q_pe", "kv_c_normed", "k_pe", "kv_cache_nope",
                 "kv_cache_rope", "local_topk_indices", "seq_lens", "block_tables",
                 "query_start_loc", "request_distribution")

    def init_state(fn, d):
        args = tuple(d[k] for k in ARG_ORDER)
        shp = jax.eval_shape(fn, *args)
        o, l = shp[2], shp[3]
        acc_o = jax.device_put(jnp.zeros(o.shape[:-1] + (ACC_LANES,), o.dtype), dcp_sh)
        acc_l = jax.device_put(jnp.full(l.shape, -jnp.inf, l.dtype), dcp_sh)
        return {"caches": (d["kv_cache_nope"], d["kv_cache_rope"]),
                "inputs": tuple(d[k] for k in ARG_ORDER if not k.startswith("kv_cache")),
                "acc": (acc_o, acc_l), "out_shape": [list(o.shape), str(o.dtype)],
                "lse_shape": [list(l.shape), str(l.dtype)]}

    def build_loop(fn, M, empty=False):
        # v3: the M entry calls are statically unrolled in one jit, like the
        # 78 layers of one production step. The step-invariant metadata
        # (seq_lens, block_tables, query_start_loc, request_distribution) is
        # the same jit parameter for every call, so XLA CSE computes the work
        # derived only from it (slot/page searchsorted, cp_rank_as_data
        # all-to-all) once per executable, not once per call. That is the
        # production behaviour (decode XPlane exp-baxuyt6ftv: all-to-all 6 and
        # searchsorted 2 calls per step for 78 layers). v2 kept a rolled
        # fori_loop, where XLA did not hoist it (66 searchsorted ops in the
        # body). The per-layer inputs are chained through
        # optimization_barrier together with the caches the previous call
        # wrote, so each call gets distinct values and its real per-layer work
        # (KV write, owns/topk fix-up, q concat, gather, MLA) cannot be CSE'd.
        # check_unrolled_hlo() asserts both properties before any timing.
        def run(caches, ins, acc):
            if empty:
                c = (caches, ins, acc)
                for _ in range(M):
                    c = lax.optimization_barrier(c)
                return c
            per_layer, meta = ins[:5], ins[5:]
            sl, bt, qsl, rd = meta
            for _ in range(M):
                # v4: the previous call's output (acc) joins the barrier, so the
                # next call cannot start (e.g. its SC gather overlapping this
                # call's MLA) before this call finishes -- production layer
                # i+1's q depends on layer i's attention output.
                per_layer, caches, acc = lax.optimization_barrier((per_layer, caches, acc))
                ql, qp, kvc, kpe, topk = per_layer
                n2, r2, o, l = fn(ql, qp, kvc, kpe, caches[0], caches[1],
                                  topk, sl, bt, qsl, rd)
                caches = (n2, r2)
                acc = (acc[0] + o[..., :ACC_LANES], jnp.maximum(acc[1], l))
            return caches, tuple(per_layer) + tuple(meta), acc
        return jax.jit(run, donate_argnums=(0, 2))

    def unrolled_counts(txt):
        lhs = [ln.strip().split(" = ", 1)[0] for ln in txt.splitlines() if " = " in ln]
        whiles = [ln for ln in txt.splitlines() if re.search(r"= [^=\n]*? while\(", ln)]
        return {
            "searchsorted_while": sum("searchsorted" in ln for ln in whiles),
            # informational: instructions whose metadata mentions searchsorted
            # (fusions may mix it with per-layer work, so not asserted)
            "searchsorted_ops": sum("searchsorted" in ln for ln in txt.splitlines()
                                    if " = " in ln),
            "all_to_all": len(re.findall(r"= [^=\n]*? all-to-all(?:-start)?\(", txt)),
            "mla_custom_calls": sum("MLA-sparsecore" in ln and "custom-call(" in ln
                                    for ln in txt.splitlines()),
            "sc_gather_starts": sum("sc_native_sc_gather" in h and "call-start" in h
                                    and "update" not in h for h in lhs),
            "while_total": len(whiles),
            # v4: full KV-cache copies (v3 at M=32 copied the nope cache once
            # per call); must be 0 at every M. Matches any copy / copy-start
            # whose result holds a u32 array with a cache's element count,
            # whatever its shape (3-D page view or flattened row view).
            "cache_copies": _cache_copies(txt),
        }

    cache_elems = {int(_prod(sp.shape)) for sp in (nope_spec, rope_spec)}

    def _cache_copies(txt):
        n = 0
        for ln in txt.splitlines():
            if " = " not in ln:
                continue
            rhs = ln.split(" = ", 1)[1]
            m = re.match(r"(.*?) (copy|copy-start)\(", rhs)
            if not m:
                continue
            for dims in re.findall(r"u32\[([\d,]+)\]", m.group(1)):
                if _prod(int(d) for d in dims.split(",")) in cache_elems:
                    n += 1
                    break
        return n

    def check_unrolled_hlo(counts_by_m):
        """Fail before timing unless per-layer work scales with M and the
        step-invariant searchsorted does not.

        searchsorted (slot/page lookup, ~70 us/call in v1/v2): must be
        constant in M and <= 2 (production: 2 lookups per step).
        all-to-all (cp_rank_as_data, ~3 us/call): XLA may not CSE a
        collective, so it is accepted either constant (production-like,
        6 per 78-layer step) or exactly one per call; the mode is recorded
        and reported, anything else fails.
        MLA / SC gather: must scale exactly linearly with M.
        """
        ms = sorted(counts_by_m)
        m0, c0 = ms[0], counts_by_m[ms[0]]
        for M in ms:
            assert counts_by_m[M]["cache_copies"] == 0, f"full cache copy at M={M}: {counts_by_m}"
        ss = c0["searchsorted_while"]
        assert ss <= 2, f"searchsorted not deduplicated: {counts_by_m}"
        a2a_mode = None
        for M in ms:
            c = counts_by_m[M]
            assert c["searchsorted_while"] == ss, f"searchsorted scales with M: {counts_by_m}"
            # v4: exact per-executable counts, MLA == M and SC gather starts
            # == 2M (nope + rope gather per call), else fail before timing.
            assert c["mla_custom_calls"] == M, f"M={M}: MLA calls != M: {counts_by_m}"
            assert c["sc_gather_starts"] == 2 * M, f"M={M}: gather starts != 2M: {counts_by_m}"
            mode = ("constant" if c["all_to_all"] == c0["all_to_all"] and c0["all_to_all"] <= 2
                    else "per_call" if c["all_to_all"] == M else "bad")
            assert mode != "bad", f"all-to-all count unexpected: {counts_by_m}"
            if M != m0:
                a2a_mode = mode if a2a_mode in (None, mode) else "bad"
            assert a2a_mode != "bad", f"all-to-all mode inconsistent: {counts_by_m}"
        return {"searchsorted_while": ss, "all_to_all_mode": a2a_mode or "constant",
                "counts_by_M": counts_by_m}

    def call(exe, st):
        c, i, acc = exe(st["caches"], st["inputs"], st["acc"])
        jax.block_until_ready((c, acc))
        st["caches"], st["inputs"], st["acc"] = c, i, acc

    results = {"instrument": {
        "timing_scope": "one sparse_mla_attention_dcp entry call on a DCP2 mesh (2 TC), "
                        "incl. in-entry KV write, cp_rank_as_data all-to-all, q concat, "
                        "SC gather, MLA-sparsecore, lse mask",
        "m_sweep": M_SWEEP, "m_primary": M_PRIMARY, "warmup": WARMUP,
        "n_samples": n_samples, "repeats": reps, "arms": ARMS,
        "stability_threshold": STABILITY_THRESHOLD,
        "noise_algorithm": "max(|medA-medB|/mean(medA,medB), (max-min)/median of per-(rep,arm) slopes)",
        "estimator": f"per-call = (sample_us - t0 of that (rep,arm) fit) / M at M={M_PRIMARY}, pooled over repeats",
        "timer": "perf_counter_ns around loop call + block_until_ready(carried outputs)",
        "loop_carry": "v3: M calls statically unrolled in one jit; caches (written->read) and "
                      "per-layer inputs (q, q_pe, new kv, k_pe, topk) chained via "
                      "optimization_barrier; step-invariant metadata (seq_lens, block_tables, "
                      "query_start_loc, request_distribution) shared so its derived work is "
                      "CSE'd once per executable (asserted on compiled HLO before timing); "
                      "acc_out += out[..., :128], acc_lse = max(acc_lse, lse); all local shards",
    }, "cache_specs": spec_info, "mesh": {k: int(v) for k, v in mesh.shape.items()}}

    def run_case(case, ms, arms, repeats, n_samp, tag):
        c_np = inputs.make_case(case)
        desc = inputs.describe(c_np)
        print(tag, "workload:", desc, flush=True)
        fn = {arm: arm0.make_arm0(mesh, nope_spec, rope_spec, c_np["sm_scale"],
                                  c_np["k_scale"]) for arm in arms}
        state = {arm: init_state(fn[arm], inputs.to_device(c_np, mesh, nope_spec, rope_spec))
                 for arm in arms}
        exe, compile_s, ops, counts = {}, {}, {}, {}
        for arm in arms:
            for M in ms:
                st = state[arm]
                t = time.perf_counter()
                comp = build_loop(fn[arm], M).lower(st["caches"], st["inputs"], st["acc"]).compile()
                compile_s[f"{arm}/M{M}"] = time.perf_counter() - t
                exe[(arm, M)] = comp
                txt = comp.as_text()
                cnt = unrolled_counts(txt)
                # v4: every compiled executable (both arms, every M, probes):
                # no full-cache copy, MLA == M, SC gather starts == 2M.
                assert (cnt["cache_copies"] == 0 and cnt["mla_custom_calls"] == M
                        and cnt["sc_gather_starts"] == 2 * M), (
                    f"{tag} {arm}/M{M} HLO check failed: {cnt}")
                if arm == arms[0]:
                    counts[M] = cnt
                    if M == ms[0]:
                        (out / f"{tag}_M{M}_compiled_hlo.txt").write_text(txt)
                        ops = hlo_ops(txt)
        print(tag, "unrolled HLO counts:", json.dumps(counts), flush=True)
        # Single-M cases (probes) are checked against the target's mode.
        ops["unrolled_check"] = (check_unrolled_hlo(counts) if len(ms) > 1 else
                                 {"counts_by_M": counts,
                                  "searchsorted_while": counts[ms[0]]["searchsorted_while"]})
        assert all(c["cache_copies"] == 0 for c in counts.values()), counts
        assert ops["unrolled_check"]["searchsorted_while"] <= 2, counts
        ops["out_shape"] = state[arms[0]]["out_shape"]
        ops["lse_shape"] = state[arms[0]]["lse_shape"]
        print(tag, "compile_s:", compile_s, "ops:", json.dumps(
            {k: ops[k] for k in ("kernel_name_hits", "collectives", "mla_operand_q_shapes",
                                 "out_shape", "lse_shape")}), flush=True)
        raw = []
        for rep in range(repeats):
            for M in ms:
                for arm in arms:
                    for _ in range(WARMUP):
                        call(exe[(arm, M)], state[arm])
                    samples = []
                    for _ in range(n_samp):
                        t0 = time.perf_counter_ns()
                        call(exe[(arm, M)], state[arm])
                        samples.append((time.perf_counter_ns() - t0) / 1e3)
                    raw.append({"rep": rep, "arm": arm, "M": M, "samples_us": samples})
        acc_o, acc_l = state[arms[0]]["acc"]
        finite = bool(jnp.isfinite(acc_o.astype(jnp.float32)).all())
        return c_np, desc, compile_s, ops, raw, finite, state, fn, exe

    # ---- empty-loop self check ------------------------------------------
    c0 = inputs.make_case(inputs.TARGET)
    fn0 = arm0.make_arm0(mesh, nope_spec, rope_spec, c0["sm_scale"], c0["k_scale"])
    st0 = init_state(fn0, inputs.to_device(c0, mesh, nope_spec, rope_spec))
    empty_med, empty_coll = {}, None
    for M in M_SWEEP:
        ex = build_loop(fn0, M, empty=True).lower(st0["caches"], st0["inputs"], st0["acc"]).compile()
        if empty_coll is None:
            empty_coll = hlo_ops(ex.as_text())["collectives"]
        ts = []
        for _ in range(WARMUP + n_samples):
            t0 = time.perf_counter_ns()
            call(ex, st0)
            ts.append((time.perf_counter_ns() - t0) / 1e3)
        empty_med[M] = statistics.median(ts[WARMUP:])
    empty_fit = _fit(list(empty_med), list(empty_med.values()))
    results["empty_loop"] = {"median_us_by_M": empty_med, "fit": empty_fit,
                             "collectives": empty_coll,
                             "pass": abs(empty_fit["t1_us"]) < 1.0}
    print("empty loop:", results["empty_loop"], flush=True)
    del st0, fn0

    # ---- target: M sweep x repeats x A/A ----------------------------------
    c_np, desc, compile_s, ops, raw, finite, state, fn, exe = run_case(
        inputs.TARGET, M_SWEEP, ARMS, reps, n_samples, "target")
    slopes, per_call = {}, {arm: [] for arm in ARMS}
    for rep in range(reps):
        for arm in ARMS:
            meds = {r["M"]: statistics.median(r["samples_us"]) for r in raw
                    if r["rep"] == rep and r["arm"] == arm}
            slopes[f"{arm}/rep{rep}"] = _fit(list(meds), list(meds.values()))
    raw_div_m = {arm: [] for arm in ARMS}
    for r in raw:
        if r["M"] == M_PRIMARY:
            t0 = slopes[f"{r['arm']}/rep{r['rep']}"]["t0_us"]
            per_call[r["arm"]] += [(s - t0) / M_PRIMARY for s in r["samples_us"]]
            raw_div_m[r["arm"]] += [s / M_PRIMARY for s in r["samples_us"]]
    med = {arm: statistics.median(v) for arm, v in per_call.items()}
    aa = abs(med["A"] - med["B"]) / ((med["A"] + med["B"]) / 2)
    t1s = [v["t1_us"] for v in slopes.values()]
    slope_range = (max(t1s) - min(t1s)) / statistics.median(t1s)
    noise = max(aa, slope_range)
    pooled = per_call["A"] + per_call["B"]
    summary = {
        "arm0_median_us": med["A"],
        "arm0_p90_us": _pct(per_call["A"], 0.9),
        "arm0_p10_us": _pct(per_call["A"], 0.1),
        "arm0_n": len(per_call["A"]),
        "armB_median_us": med["B"],
        "armB_p90_us": _pct(per_call["B"], 0.9),
        "pooled_median_us": statistics.median(pooled),
        "pooled_p90_us": _pct(pooled, 0.9),
        "slope_t1_us_median": statistics.median(t1s),
        "v1_estimator_sample_div_M_median_us": statistics.median(raw_div_m["A"]),
        "slopes": slopes,
        "aa_rel_median_diff": aa,
        "slope_rel_range": slope_range,
        "noise_floor_relative": noise,
        "stable": noise <= STABILITY_THRESHOLD,
        "output_finite": finite,
        "compile_s": compile_s,
        "hlo_ops_body": ops,
        "workload": desc,
    }
    results["target"] = summary
    (out / "raw_samples_target.json").write_text(json.dumps(raw))
    (out / "result.json").write_text(json.dumps(results, indent=2))  # partial
    print("TARGET SUMMARY:", json.dumps({k: v for k, v in summary.items()
                                         if k not in ("slopes", "hlo_ops_body")}),
          flush=True)

    # ---- device-time profile (target state, arm A, M=M_PRIMARY) ----------------
    if not a.skip_profile:
        try:
            results["device_profile"] = profile(out, jax, exe[("A", M_PRIMARY)],
                                                state["A"], call)
        except Exception as e:  # profiling is evidence, not the timing source
            results["device_profile"] = {"error": repr(e)}
        print("DEVICE PROFILE:", json.dumps(results["device_profile"])[:4000], flush=True)
    del state, fn, exe

    # ---- M6 workload probes -----------------------------------------------
    if not a.skip_probes:
        results["probes"] = {}
        for name, case in inputs.PROBES.items():
            _, pdesc, pcomp, pops, praw, pfin, pst, pfn, pexe = run_case(
                case, (PROBE_M,), ("A",), 1, PROBE_SAMPLES, name)
            pc = [s / PROBE_M for s in praw[0]["samples_us"]]
            results["probes"][name] = {
                "M": PROBE_M, "median_us": statistics.median(pc),
                "p90_us": _pct(pc, 0.9), "workload": pdesc, "compile_s": pcomp,
                "estimator": "sample_us / M (single M, includes launch overhead; "
                             "compare probes with each other, not with the target estimator)",
                "samples_us": praw[0]["samples_us"], "output_finite": pfin}
            print("PROBE", name, results["probes"][name]["median_us"], flush=True)
            del pst, pfn, pexe

    (out / "result.json").write_text(json.dumps(results, indent=2))
    print("DONE", flush=True)


def profile(out, jax, ex, st, call):
    M, n_exec = M_PRIMARY, 3
    for _ in range(WARMUP):
        call(ex, st)
    tdir = out / "xprof"
    jax.profiler.start_trace(str(tdir), create_perfetto_trace=True)
    for _ in range(n_exec):
        call(ex, st)
    jax.profiler.stop_trace()
    files = sorted(tdir.rglob("*.json.gz"))
    res = {"trace_dir": "xprof",
           "files": [str(f.relative_to(out)) for f in tdir.rglob("*") if f.is_file()],
           "calls_profiled": M * n_exec}
    if not files:
        res["error"] = "no perfetto trace"
        return res
    with gzip.open(files[0], "rt") as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    pname, tname = {}, {}
    for e in ev:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pname[e["pid"]] = e["args"].get("name", "")
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tname[(e["pid"], e.get("tid"))] = e["args"].get("name", "")
    agg = {}
    for e in ev:
        if e.get("ph") != "X":
            continue
        p = pname.get(e.get("pid"), "")
        if "TPU" not in p and "/device" not in p:
            continue
        th = tname.get((e.get("pid"), e.get("tid")), "")
        key = (p, th, e.get("name", ""))
        a = agg.setdefault(key, [0, 0.0])
        a[0] += 1
        a[1] += float(e.get("dur", 0.0))
    rows = sorted(({"process": k[0], "thread": k[1], "name": k[2], "count": v[0],
                    "total_us": v[1]} for k, v in agg.items()),
                  key=lambda r: -r["total_us"])
    calls = M * n_exec
    per_proc = {}
    for r in rows:
        pp = per_proc.setdefault(r["process"], {"threads": set(), "ops": {}, "modules": {}})
        pp["threads"].add(r["thread"])
        if r["thread"] == "XLA Ops":
            for k, pat in KERNEL_PATTERNS.items():
                if pat in r["name"]:
                    o = pp["ops"].setdefault(k, [0, 0.0])
                    o[0] += r["count"]
                    o[1] += r["total_us"]
            for c in COLLECTIVES:
                if c in r["name"] or c.replace("-", "_") in r["name"]:
                    o = pp["ops"].setdefault(c, [0, 0.0])
                    o[0] += r["count"]
                    o[1] += r["total_us"]
            o = pp["ops"].setdefault("ALL_XLA_OPS", [0, 0.0])
            o[0] += r["count"]
            o[1] += r["total_us"]
        if r["thread"] == "XLA Modules":
            pp["modules"][r["name"][:120]] = [r["count"], r["total_us"]]
    summary = {}
    for p, pp in per_proc.items():
        summary[p] = {
            "threads": sorted(pp["threads"]),
            "per_entry_call_us": {k: v[1] / calls for k, v in pp["ops"].items()},
            "per_entry_call_counts": {k: v[0] / calls for k, v in pp["ops"].items()},
            "modules_total_us": pp["modules"],
            "loop_module_us_per_call": (max((v[1] for v in pp["modules"].values()), default=0.0)
                                        / calls),
        }
    res["per_process"] = summary
    res["top_ops"] = rows[:80]
    return res


if __name__ == "__main__":
    main()
