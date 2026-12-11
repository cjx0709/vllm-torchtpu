"""kernel-perf-diagnosis for mla_sparse_attn_sc_gather / decode (round 0, no design).

Runs next to the frozen bench v4 files (bench.py / inputs.py / arm0.py, unchanged; this file
only imports inputs.py and arm0.py). Candidate = kernel-initial d03b4c9 solution.py.

    python3 diag.py --mode arm  --arm <name> --out DIR   # one arm, own process
    python3 diag.py --mode deep --out DIR                # Arm 0 timeline + TC counters

Instrument (copied from bench v4 build_loop, same DCP2 mesh on the 2 TCs of one chip):
M entry calls statically unrolled in one jit; per-layer inputs, caches and the previous
call's accumulated outputs pass through one optimization_barrier before every call; the 4
step-invariant metadata arrays are shared jit parameters. M in (2, 4, 8, 16), 3 repeats,
WARMUP 3 + 30 samples per (rep, M); estimator (sample - t0)/16 with t0 the intercept of that
rep's T(M) fit, pooled; slope t1 reported alongside. Each arm also gets one light profile
(M=16, 2 executions, perfetto trace) parsed into a per-call TC/SC breakdown.

Arms (diagnostic only, never delivered, numerics not checked):
  arm0, arm0_end   frozen arm0.make_arm0 (first and last, drift check)
  cand             candidate production call form: jit(shard_map(solution._incumbent)) on
                   the same mesh, native u32 caches (pack/unpack = identity), dcp_rank from
                   a P("dcp")-sharded iota constant (no all-to-all)
  cand_a2a         same, dcp_rank = cp_rank_as_data (the all-to-all Arm 0 runs)
  live512/live1024/live2048
                   forced per-rank live top-k counts, width (capacity) 2048 unchanged
  k1024_a8         top-k width 1024 (first 1024 columns), gather atoms_per_batch 8
                   (48*1024 is not a multiple of the default 32*16*64 owner batch)
  arm0_a8          control for k1024_a8: width 2048, atoms_per_batch 8
  mla_only         SC gather launched with num_live_indices = 0 (moves no rows); MLA
                   attends the unwritten buffers with the real kv_lens
  gather_only      MLA pallas_call replaced by optimization_barrier(q, nope, rope, lse)
                   whose gathered rows feed q[0,0,0] (x 0.0), so the gather stays live
  ring<n>, atoms<n>, bz<n>
                   kernel kwargs overridden at trace time (sparsecore_gather_ring_slots,
                   sparsecore_atoms_per_batch, attention_kernel_batch_size)
  <other>          unchanged workload; the caller sets an env switch (split_q, chunk16,
                   topkcap1024, ...)
"""

import argparse
import functools
import gzip
import json
import os
import pathlib
import re
import statistics
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

M_SWEEP = (2, 4, 8, 16)
M_PRIMARY = 16
WARMUP = 3
N_SAMPLES = 30
REPEATS = 3
ACC_LANES = 128

LIVE_ARMS = {"live512": (512, 512), "live1024": (1024, 1024), "live2048": (2048, 2048)}
KW_ARMS = {  # kernel kwargs overrides
    "ring2": {"sparsecore_gather_ring_slots": 2},
    "ring8": {"sparsecore_gather_ring_slots": 8},
    "ring0": {"sparsecore_gather_ring_slots": 0},
    "atoms8": {"sparsecore_atoms_per_batch": 8},
    "arm0_a8": {"sparsecore_atoms_per_batch": 8},
    "k1024_a8": {"sparsecore_atoms_per_batch": 8},
    "bz8": {"attention_kernel_batch_size": 8},
    "bz48": {"attention_kernel_batch_size": 48},
}


def _pct(xs, q):
    xs = sorted(xs)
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
    return {"t0_us": t0, "t1_us": t1, "max_abs_residual_us": max(abs(r) for r in res)}


# --------------------------------------------------------------------------
# Arm definitions (trace-time patches; frozen and framework files untouched)
# --------------------------------------------------------------------------

def apply_patch(arm):
    import jax.numpy as jnp
    from jax import lax

    notes = []
    if arm in KW_ARMS:
        from vllm_torchtpu.kernels.mla.sparse import kernel as K

        orig = K.sparse_ragged_paged_attention
        over = KW_ARMS[arm]

        def patched(*a, **kw):
            kw.update(over)
            return orig(*a, **kw)

        K.sparse_ragged_paged_attention = patched
        notes.append(f"sparse_ragged_paged_attention kwargs override {over}")
    if arm == "mla_only":
        from vllm_torchtpu.kernels.mla.sparse import native_sc_gather as g

        orig_g = g.dsa_gather_native_sc

        def patched_g(nope_cache, rope_cache, indices, **kw):
            kw["num_live_indices"] = jnp.zeros((), jnp.int32)
            kw.setdefault("live_multiple", 1)
            return orig_g(nope_cache, rope_cache, indices, **kw)

        g.dsa_gather_native_sc = patched_g
        notes.append("dsa_gather_native_sc(num_live_indices=0): gather launched, no rows moved")
    if arm == "gather_only":
        import jax.experimental.pallas as pl

        orig_pc = pl.pallas_call

        def patched_pc(body, *a, name=None, **kw):
            if name and name.startswith("MLA-"):
                def fake(*args):
                    # 3 scalar prefetches, q, gathered nope, gathered rope, [q_pe], lse.
                    q, nope, rope, lse = args[3], args[4], args[5], args[-1]
                    q, nope, rope, lse = lax.optimization_barrier((q, nope, rope, lse))
                    tap = (nope.reshape(-1)[-1].astype(jnp.float32)
                           + rope.reshape(-1)[-1].astype(jnp.float32))
                    q = q.at[0, 0, 0].add((tap * 0.0).astype(q.dtype))
                    return q, lse
                return fake
            return orig_pc(body, *a, name=name, **kw)

        pl.pallas_call = patched_pc
        notes.append("pallas_call(name='MLA-*') -> barrier(q, nope, rope, lse); "
                     "last gathered word feeds q[0,0,0]*0")
    return "; ".join(notes) or None


def make_case(arm):
    import numpy as np
    import inputs

    if arm in LIVE_ARMS:
        case = {"name": arm, "live": LIVE_ARMS[arm], "seed": 20 + list(LIVE_ARMS).index(arm)}
    else:
        case = inputs.TARGET
    c = inputs.make_case(case)
    if arm == "k1024_a8":
        t = c["local_topk_indices"]
        c["local_topk_indices"] = np.ascontiguousarray(t[:, :1024])
        live = (c["local_topk_indices"] >= 0).sum(-1).reshape(inputs.DCP_SIZE, -1)
        c["live_per_rank"] = {"mean": live.mean(axis=1).tolist(), "min": live.min(axis=1).tolist(),
                              "max": live.max(axis=1).tolist()}
    return c


def make_cand(mesh, nope_spec, rope_spec, sm_scale, k_scale, solution_dir, a2a):
    """Candidate production call form on the same DCP mesh as Arm 0."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import shard_map
    from jax.sharding import PartitionSpec as P
    import inputs

    sys.path.insert(0, str(solution_dir))
    import solution as S
    from vllm_torchtpu.kernels.deepseek_v4 import streamindex_topk

    S._pack = lambda cache, spec: cache
    S._unpack = lambda words, spec, like: words
    S._cache_specs = lambda *_: (nope_spec, rope_spec)
    statics = dict(sm_scale=sm_scale, k_scale=k_scale, dcp_size=inputs.DCP_SIZE,
                   interleave_size=inputs.INTERLEAVE)
    r3, r2, r1 = P(None, None, None), P(None, None), P(None)
    cs = P("dcp")
    in_specs = (r3, r3, r2, r2, cs, cs, P("dcp", None), r1, r1, r1, r1, P("dcp"))
    out_specs = (cs, cs, P("dcp", None, None), P("dcp", None))

    def local(ql, qp, kvc, kpe, n, r, tk, sl, bt, qsl, rd, rank):
        if a2a:
            dcp_rank = streamindex_topk.cp_rank_as_data("dcp", inputs.DCP_SIZE)
        else:
            dcp_rank = rank[0]
        return S._incumbent(ql, qp, kvc, kpe, n, r, tk, sl, bt, qsl, rd, dcp_rank, **statics)

    smap = shard_map.shard_map(local, mesh=mesh, in_specs=in_specs, out_specs=out_specs,
                               check_rep=False)

    def cand(*args):
        rank = jnp.arange(inputs.DCP_SIZE, dtype=jnp.int32)
        return jax.jit(smap)(*args, rank)

    return cand, {"solution_file": str(pathlib.Path(S.__file__).name),
                  "dcp_rank": "cp_rank_as_data all-to-all" if a2a else "P('dcp') iota constant"}


# --------------------------------------------------------------------------
# Instrument (bench v4 build_loop, unchanged semantics)
# --------------------------------------------------------------------------

ARG_ORDER = ("ql_nope", "q_pe", "kv_c_normed", "k_pe", "kv_cache_nope", "kv_cache_rope",
             "local_topk_indices", "seq_lens", "block_tables", "query_start_loc",
             "request_distribution")


def build_loop(jax, fn, M):
    import jax.numpy as jnp
    from jax import lax

    def run(caches, ins, acc):
        per_layer, meta = ins[:5], ins[5:]
        sl, bt, qsl, rd = meta
        for _ in range(M):
            per_layer, caches, acc = lax.optimization_barrier((per_layer, caches, acc))
            ql, qp, kvc, kpe, topk = per_layer
            n2, r2, o, l = fn(ql, qp, kvc, kpe, caches[0], caches[1], topk, sl, bt, qsl, rd)
            caches = (n2, r2)
            acc = (acc[0] + o[..., :ACC_LANES], jnp.maximum(acc[1], l))
        return caches, tuple(per_layer) + tuple(meta), acc
    return jax.jit(run, donate_argnums=(0, 2))


def hlo_counts(txt, cache_elems):
    lhs = [ln.strip().split(" = ", 1)[0] for ln in txt.splitlines() if " = " in ln]
    copies = 0
    for ln in txt.splitlines():
        if " = " not in ln:
            continue
        m = re.match(r"(.*?) (copy|copy-start)\(", ln.split(" = ", 1)[1])
        if m:
            for dims in re.findall(r"u32\[([\d,]+)\]", m.group(1)):
                n = 1
                for d in dims.split(","):
                    n *= int(d)
                if n in cache_elems:
                    copies += 1
                    break
    return {
        "mla_custom_calls": sum("MLA-sparsecore" in ln and "custom-call(" in ln
                                for ln in txt.splitlines()),
        "sc_gather_starts": sum("sc_native_sc_gather" in h and "call-start" in h
                                and "update" not in h for h in lhs),
        "sc_gather_names": sorted(set(re.findall(r"sc_native_sc_gather_[a-z0-9_]+", txt)))[:6],
        "all_to_all": len(re.findall(r"= [^=\n]*? all-to-all(?:-start)?\(", txt)),
        "other_collectives": len(re.findall(
            r"= [^=\n]*? (?:all-gather|all-reduce|reduce-scatter|collective-permute)(?:-start)?\(",
            txt)),
        "cache_copies": copies,
        "mla_q_shapes": sorted(set(re.findall(r"bf16\[\d+,\d+,(?:640|576|512)\]", "\n".join(
            ln for ln in txt.splitlines() if "MLA-sparsecore" in ln and "custom-call(" in ln)))),
        "mla_names": sorted(set(re.findall(r"MLA-sparsecore[\w\-]*", txt)))[:4],
    }


# --------------------------------------------------------------------------
# Trace parsing: per-call TC / SC breakdown on both ranks
# --------------------------------------------------------------------------

def _union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _len(iv):
    return sum(e - s for s, e in iv)


def _inter(a, b):
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def tc_cat(name):
    if name.startswith("MLA-sparsecore"):
        return "mla"
    if "sc_native_sc_gather" in name:
        return "gather_done" if "done" in name else "gather_start"
    if "sparsecore_cache" in name:
        return "scatter"
    if "gather_page_ids" in name:
        return "gather_page_ids"
    if "all-to-all" in name or "all_to_all" in name:
        return "all_to_all"
    return "small_ops"


def sc_cat(name):
    if "sc_native_sc_gather" in name:
        return "gather"
    if "sparsecore_cache" in name or "scatter" in name:
        return "scatter"
    return "other"


def parse_trace(tdir, calls_per_module, keep_timeline=False):
    files = sorted(pathlib.Path(tdir).rglob("perfetto_trace.json.gz")) or sorted(
        pathlib.Path(tdir).rglob("*.trace.json.gz"))
    if not files:
        return {"error": "no trace json"}
    with gzip.open(files[0], "rt") as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    pname, tname = {}, {}
    for e in ev:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pname[e["pid"]] = e["args"].get("name", "")
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tname[(e["pid"], e.get("tid"))] = e["args"].get("name", "")
    dev = {}
    for e in ev:
        if e.get("ph") != "X":
            continue
        p = pname.get(e.get("pid"), "")
        th = tname.get((e.get("pid"), e.get("tid")), "")
        m = re.match(r"/device:TPU:(\d+)( SparseCore (\d+))?$", p)
        if not m:
            continue
        d = dev.setdefault(int(m.group(1)), {"mods": [], "tc": [], "sc": {}})
        s, du = float(e["ts"]), float(e.get("dur", 0.0))
        nm = e.get("name", "")
        if m.group(2) is None and th == "XLA Modules":
            d["mods"].append((s, s + du, nm))
        elif m.group(2) is None and th == "XLA Ops":
            d["tc"].append((s, s + du, nm))
        elif m.group(2) is not None and th == "Sparse Core Ops":
            d["sc"].setdefault(int(m.group(3)), []).append((s, s + du, nm))
    res = {"trace_file": files[0].name, "devices": {}}
    for di, d in sorted(dev.items()):
        mods = sorted(x for x in d["mods"] if x[2].startswith("jit_run")) or sorted(d["mods"])
        per = []
        for ms, me, _ in mods:
            ops = [o for o in d["tc"] if o[0] >= ms and o[1] <= me]
            cat, top = {}, {}
            for o in ops:
                c = cat.setdefault(tc_cat(o[2]), [0.0, 0])
                c[0] += o[1] - o[0]
                c[1] += 1
                if tc_cat(o[2]) == "small_ops":
                    base = re.sub(r"\.\d+$", "", o[2])
                    top[base] = top.get(base, 0.0) + o[1] - o[0]
            tc_u = _union([(o[0], o[1]) for o in ops])
            busy_nowait = _union([(o[0], o[1]) for o in ops if tc_cat(o[2]) != "gather_done"])
            mla_u = _union([(o[0], o[1]) for o in ops if tc_cat(o[2]) == "mla"])
            sc_u, sc_catd = {}, {}
            for ci, lst in d["sc"].items():
                inwin = [o for o in lst if o[0] >= ms and o[1] <= me]
                sc_u[ci] = _union([(o[0], o[1]) for o in inwin])
                for o in inwin:
                    c = sc_catd.setdefault(sc_cat(o[2]), [0.0, 0])
                    c[0] += o[1] - o[0]
                    c[1] += 1
            sc_all = _union([iv for u in sc_u.values() for iv in u])
            sc_gather = _union([(o[0], o[1]) for lst in d["sc"].values() for o in lst
                                if o[0] >= ms and o[1] <= me and sc_cat(o[2]) == "gather"])
            wl = me - ms
            rec = {
                "module_us": wl,
                "tc_by_cat_us": {k: v[0] for k, v in cat.items()},
                "tc_by_cat_n": {k: v[1] for k, v in cat.items()},
                "small_ops_top": sorted(top.items(), key=lambda kv: -kv[1])[:20],
                "tc_busy_us": _len(tc_u),
                "tc_busy_excl_gather_wait_us": _len(busy_nowait),
                "tc_idle_us": wl - _len(tc_u),
                "mla_us": _len(mla_u),
                "sc_busy_us_by_core": {str(k): _len(v) for k, v in sc_u.items()},
                "sc_busy_any_us": _len(sc_all),
                "sc_gather_busy_us": _len(sc_gather),
                "sc_by_cat_us": {k: v[0] for k, v in sc_catd.items()},
                "sc_by_cat_n": {k: v[1] for k, v in sc_catd.items()},
                "mla_sc_overlap_us": _inter(mla_u, sc_all),
                "tc_real_work_sc_overlap_us": _inter(busy_nowait, sc_all),
                "both_idle_us": wl - _len(_union(busy_nowait + sc_all)),
            }
            if keep_timeline and not per:
                rows = [("TC", round(o[0] - ms, 2), round(o[1] - o[0], 2), o[2][:72])
                        for o in sorted(ops)]
                for ci, lst in sorted(d["sc"].items()):
                    rows += [(f"SC{ci}", round(o[0] - ms, 2), round(o[1] - o[0], 2), o[2][:72])
                             for o in sorted(lst) if o[0] >= ms and o[1] <= me]
                rows.sort(key=lambda r: r[1])
                rec["timeline_first_exec"] = rows[:900]
            per.append(rec)
        k = calls_per_module
        agg = {}
        if per:
            for key in ("module_us", "tc_busy_us", "tc_busy_excl_gather_wait_us", "tc_idle_us",
                        "mla_us", "sc_busy_any_us", "sc_gather_busy_us", "mla_sc_overlap_us",
                        "tc_real_work_sc_overlap_us", "both_idle_us"):
                agg[key] = statistics.median(p[key] for p in per) / k
            for fld in ("tc_by_cat_us", "sc_by_cat_us", "tc_by_cat_n", "sc_by_cat_n"):
                keys = {c for p in per for c in p[fld]}
                agg[fld] = {c: statistics.median(p[fld].get(c, 0.0) for p in per) / k
                            for c in sorted(keys)}
            keys = {c for p in per for c in p["sc_busy_us_by_core"]}
            agg["sc_busy_us_by_core"] = {c: statistics.median(
                p["sc_busy_us_by_core"].get(c, 0.0) for p in per) / k for c in sorted(keys)}
            small = {}
            for p in per:
                for nm, v in p["small_ops_top"]:
                    small[nm] = small.get(nm, 0.0) + v / len(per) / k
            agg["small_ops_top"] = sorted(small.items(), key=lambda kv: -kv[1])[:20]
        res["devices"][str(di)] = {"n_modules": len(per), "per_call": agg,
                                   "timeline_first_exec": (per[0].get("timeline_first_exec")
                                                           if per else None)}
    return res


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------

def setup(arm, solution_dir):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    import arm0
    import inputs

    devices = arm0.pick_dcp_devices()
    assert all(d.platform == "tpu" for d in devices) and len(devices) == 2, devices
    mesh = arm0.make_mesh(devices)
    nope_spec, rope_spec = arm0.cache_specs()
    patch = apply_patch(arm)
    c = make_case(arm)
    info = {}
    if arm.startswith("cand"):
        fn, info = make_cand(mesh, nope_spec, rope_spec, c["sm_scale"], c["k_scale"],
                             solution_dir, a2a=(arm == "cand_a2a"))
    else:
        fn = arm0.make_arm0(mesh, nope_spec, rope_spec, c["sm_scale"], c["k_scale"])
    d = inputs.to_device(c, mesh, nope_spec, rope_spec)
    dcp_sh = NamedSharding(mesh, P("dcp"))
    args = tuple(d[k] for k in ARG_ORDER)
    shp = jax.eval_shape(fn, *args)
    o, l = shp[2], shp[3]
    acc = (jax.device_put(jnp.zeros(o.shape[:-1] + (ACC_LANES,), o.dtype), dcp_sh),
           jax.device_put(jnp.full(l.shape, -jnp.inf, l.dtype), dcp_sh))
    state = {"caches": (d["kv_cache_nope"], d["kv_cache_rope"]),
             "inputs": tuple(d[k] for k in ARG_ORDER if not k.startswith("kv_cache")),
             "acc": acc}
    cache_elems = set()
    for sp in (nope_spec, rope_spec):
        n = 1
        for x in sp.shape:
            n *= int(x)
        cache_elems.add(n)
    desc = inputs.describe(c)
    desc["topk_width"] = int(c["local_topk_indices"].shape[-1])
    return jax, fn, state, desc, patch, info, cache_elems, [dd.id for dd in devices]


def run_arm(arm, out, solution_dir):
    res = {"arm": arm, "env": {k: v for k, v in os.environ.items()
                               if k.startswith(("TPU_", "LIBTPU", "XLA_"))}}
    jax, fn, state, desc, patch, info, cache_elems, devs = setup(arm, solution_dir)
    res.update({"workload": desc, "patch": patch, "cand_info": info, "mesh_devices": devs})
    print(arm, "workload", json.dumps(desc), "patch", patch, info, flush=True)
    exe, comp_s, counts = {}, {}, {}
    for M in M_SWEEP:
        t = time.perf_counter()
        exe[M] = build_loop(jax, fn, M).lower(state["caches"], state["inputs"],
                                              state["acc"]).compile()
        comp_s[M] = time.perf_counter() - t
        txt = exe[M].as_text()
        counts[M] = hlo_counts(txt, cache_elems)
        if M == 2:
            (out / f"{arm}_M2_compiled_hlo.txt").write_text(txt)
    res["compile_s"] = comp_s
    res["hlo_counts_by_M"] = counts
    print(arm, "HLO", json.dumps(counts), flush=True)

    def call(M):
        c, i, a = exe[M](state["caches"], state["inputs"], state["acc"])
        jax.block_until_ready((c, a))
        state["caches"], state["inputs"], state["acc"] = c, i, a

    raw = []
    for rep in range(REPEATS):
        for M in M_SWEEP:
            for _ in range(WARMUP):
                call(M)
            smp = []
            for _ in range(N_SAMPLES):
                t0 = time.perf_counter_ns()
                call(M)
                smp.append((time.perf_counter_ns() - t0) / 1e3)
            raw.append({"rep": rep, "M": M, "samples_us": smp})
    fits, per_call, div_m = {}, [], []
    for rep in range(REPEATS):
        meds = {r["M"]: statistics.median(r["samples_us"]) for r in raw if r["rep"] == rep}
        fits[rep] = _fit(list(meds), list(meds.values()))
    for r in raw:
        if r["M"] == M_PRIMARY:
            per_call += [(s - fits[r["rep"]]["t0_us"]) / M_PRIMARY for s in r["samples_us"]]
            div_m += [s / M_PRIMARY for s in r["samples_us"]]
    t1s = [f["t1_us"] for f in fits.values()]
    res.update({
        "median_us": statistics.median(per_call), "p90_us": _pct(per_call, 0.9),
        "p10_us": _pct(per_call, 0.1), "n": len(per_call),
        "slope_t1_median_us": statistics.median(t1s),
        "slope_rel_range": (max(t1s) - min(t1s)) / abs(statistics.median(t1s)),
        "fits": fits, "sample_div_M_median_us": statistics.median(div_m),
        "output_finite": bool(jax.numpy.isfinite(state["acc"][0].astype("float32")).all()),
    })
    (out / f"{arm}_raw.json").write_text(json.dumps(raw))
    (out / f"{arm}_result.json").write_text(json.dumps(res, indent=1))
    print(arm, "TIMING", json.dumps({k: res[k] for k in (
        "median_us", "p90_us", "slope_t1_median_us", "slope_rel_range")}), flush=True)
    try:
        tdir = pathlib.Path("/tmp/tpu_logs/profile") / arm
        jax.profiler.start_trace(str(tdir), create_perfetto_trace=True)
        for _ in range(2):
            call(M_PRIMARY)
        jax.profiler.stop_trace()
        res["profile"] = parse_trace(tdir, M_PRIMARY, keep_timeline=False)
        os.system(f"mkdir -p '{out}/profile' && cp -a '{tdir}' '{out}/profile/'")
    except Exception:
        res["profile"] = {"error": traceback.format_exc()}
    (out / f"{arm}_result.json").write_text(json.dumps(res, indent=1))
    pc = {k: v.get("per_call") for k, v in res["profile"].get("devices", {}).items()}
    print(arm, "PROFILE", json.dumps(pc)[:3000], flush=True)


def run_deep(out, solution_dir):
    jax, fn, state, desc, _, _, _, _ = setup("arm0", solution_dir)
    ex = build_loop(jax, fn, M_PRIMARY).lower(state["caches"], state["inputs"],
                                             state["acc"]).compile()

    def call():
        c, i, a = ex(state["caches"], state["inputs"], state["acc"])
        jax.block_until_ready((c, a))
        state["caches"], state["inputs"], state["acc"] = c, i, a

    for _ in range(WARMUP):
        call()
    res = {"libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", ""), "workload": desc}
    t1 = pathlib.Path("/tmp/tpu_logs/profile/deep_timeline")
    jax.profiler.start_trace(str(t1), create_perfetto_trace=True)
    for _ in range(3):
        call()
    jax.profiler.stop_trace()
    try:
        res["timeline"] = parse_trace(t1, M_PRIMARY, keep_timeline=True)
    except Exception:
        res["timeline"] = {"error": traceback.format_exc()}
    (out / "deep_result.json").write_text(json.dumps(res, indent=1))
    pc = {k: v.get("per_call") for k, v in res["timeline"].get("devices", {}).items()}
    print("DEEP TIMELINE", json.dumps(pc)[:5000], flush=True)
    try:  # Mechanism C: 1 us TC counters, minimal indices, one execution.
        opts = jax.profiler.ProfileOptions()
        opts.advanced_configuration = {
            "tpu_enable_periodic_counter_sampling": True,
            "tpu_tc_perf_counter_sampling_options":
                "interval_us:1 scaling:0 counter_size_bits:1 indices:1 indices:10 "
                "indices:11 indices:56 indices:57 indices:58",
        }
        t2 = pathlib.Path("/tmp/tpu_logs/profile/deep_counters")
        jax.profiler.start_trace(str(t2), profiler_options=opts)
        call()
        jax.profiler.stop_trace()
        res["counters_trace"] = [str(p.relative_to(t2)) for p in t2.rglob("*") if p.is_file()]
    except Exception:
        res["counters_trace"] = {"error": traceback.format_exc()}
    os.system(f"mkdir -p '{out}/profile' && cp -a /tmp/tpu_logs/profile/deep_timeline "
              f"/tmp/tpu_logs/profile/deep_counters '{out}/profile/'")
    (out / "deep_result.json").write_text(json.dumps(res, indent=1))
    print("DEEP DONE", json.dumps(res.get("counters_trace"))[:500], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("arm", "deep"), required=True)
    ap.add_argument("--arm", default="arm0")
    ap.add_argument("--solution-dir", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sol = pathlib.Path(a.solution_dir) if a.solution_dir else None
    if a.mode == "arm":
        run_arm(a.arm, out, sol)
    else:
        run_deep(out, sol)


if __name__ == "__main__":
    main()
