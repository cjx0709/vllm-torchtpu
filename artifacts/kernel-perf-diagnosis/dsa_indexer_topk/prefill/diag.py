"""kernel-perf-diagnosis round 0 for dsa_indexer_topk/prefill: diagnostic arms + deep xprof.

  python3 diag.py --mode group --group <removal|width|visible|chunk> --out DIR
  python3 diag.py --mode deep --out DIR

Runs next to the frozen bench v3 (bench.py / arm0.py / inputs.py, imported unchanged; the
estimator, sweep loop, compile and HLO inventory helpers are bench.py's own functions).
Every group re-carries Arm 0 and has <= 4 arms. Arms other than Arm 0 / cand are
diagnostic only (never deliverable):

  arm0        frozen Arm 0 on prod_1m_local_skew (width 1048576, visible 60417..61440)
  cand        task-package solution.py @ 2dec7c6 (q passed as fp8, weights from param)
  score_only  Arm 0 with streaming_topk replaced by a [rows,1] read of the score tile
              (score kernel still runs in full; 4 custom calls per indexer call)
  topk_only   Arm 0 with dense_logits_v2 replaced by precomputed f32 score tiles
              (N(0,1) on visible columns, -inf beyond; routed through an
              optimization_barrier with the chained weights, so each call is distinct)
  w256k/w64k  Arm 0 with the page table cut to 256 / 64 pages per sequence
              (score width 262144 / 65536, visible keys unchanged)
  v32k/v16k   Arm 0, width 1M, seq_len 32768 / 16384 (same generator, q_len 1024)
  chunk128/512  Arm 0 traced with TPU_STREAMIDX_CHUNK_TOKENS=128 / 512

Chain (bench.py make_chain v3 protocol): M statically unrolled calls, call i uses
scheduling_group_slot 42+i, call i+1 reads where(out_i[:, :1] < -1, 0, w_i). Each
(arm, M) program is checked for M x the expected custom calls per call before timing.
"""
import argparse
import contextlib
import json
import os
import pathlib
import sys
import time
import traceback
import types

HERE = pathlib.Path(__file__).resolve().parent
FREEZE = pathlib.Path(os.environ.get("KPD_FREEZE_DIR", "/tmp/kef/freeze"))
sys.path.insert(0, str(FREEZE))

import bench  # noqa: E402  (imports arm0 -> vllm_torchtpu first, like the frozen bench)
import arm0 as arm0_mod  # noqa: E402
import inputs  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from vllm_torchtpu.kernels.deepseek_v41.index_selection import glm52_dense as g52  # noqa: E402

SWEEPS = 3
SLOT = arm0_mod.SCHEDULING_GROUP_SLOT
TOPK = arm0_mod.TOPK
PRIMARY = "prod_1m_local_skew"
GROUPS = {
    "removal": ["arm0", "cand", "score_only", "topk_only"],
    "width": ["arm0", "w256k", "w64k"],
    "visible": ["arm0", "v32k", "v16k"],
    "chunk": ["arm0", "chunk128", "chunk512"],
}
# arm -> (input key, call kind, trace-time env, expected tpu_custom_calls per indexer call)
ARMS = {
    "arm0": ("base", "arm0", {}, 8),
    "cand": ("base_fp8", "cand", {}, 8),
    "score_only": ("base", "score_only", {}, 4),
    "topk_only": ("base_tiles", "topk_only", {}, 4),
    "w256k": ("w256k", "arm0", {}, 8),
    "w64k": ("w64k", "arm0", {}, 8),
    "v32k": ("v32k", "arm0", {}, 8),
    "v16k": ("v16k", "arm0", {}, 8),
    "chunk128": ("base", "arm0", {"TPU_STREAMIDX_CHUNK_TOKENS": "128"}, 16),
    "chunk512": ("base", "arm0", {"TPU_STREAMIDX_CHUNK_TOKENS": "512"}, 4),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ inputs
def make_case(key):
    base = inputs.CASES[PRIMARY]
    if key.startswith("v"):
        seq = {"v32k": 32768, "v16k": 16384}[key]
        return inputs._prod_case(dict(base, seq_len=seq))
    case = inputs.make_inputs(PRIMARY)
    if key.startswith("w"):
        pps = {"w256k": 256, "w64k": 64}[key]
        s = case["seq_lens"].shape[0]
        case = dict(case, page_indices=np.ascontiguousarray(
            case["page_indices"].reshape(s, -1)[:, :pps].reshape(-1)))
    return case


def score_tiles(case, dev, tile_rows=256):
    """Synthetic f32 score tiles [tile_rows, width]: N(0,1) where col < visible, else -inf."""
    lens = jnp.asarray(inputs.visible_lengths(case), jnp.int32)
    width = case["page_indices"].size // case["seq_lens"].size * inputs.PAGE_SIZE
    t = lens.shape[0]

    @jax.jit
    def gen(key, lens_tile):
        x = jax.random.normal(key, (tile_rows, width), jnp.float32)
        col = lax.broadcasted_iota(jnp.int32, (tile_rows, width), 1)
        return jnp.where(col < lens_tile[:, None], x, -jnp.inf)

    keys = jax.random.split(jax.random.key(7), t // tile_rows)
    return [jax.device_put(gen(keys[i], lens[i * tile_rows:(i + 1) * tile_rows]), dev)
            for i in range(t // tile_rows)]


# ------------------------------------------------------------------ arm calls
_TILES = {"list": None, "next": 0}


def _fake_scorer(q, cache_kv, weights, row_lengths, table, **kw):
    tiles = _TILES["list"]
    tile = tiles[_TILES["next"] % len(tiles)]
    _TILES["next"] += 1
    rows = kw.get("query_count")
    assert rows == tile.shape[0], (rows, tile.shape)
    tile, _ = lax.optimization_barrier((tile, weights))
    return tile


def _fake_streaming_topk(scored, *, valid_lengths=None, k=512, **kw):
    hit = jnp.where(scored[:, :1] == jnp.float32(12345.678), 0, -1).astype(jnp.int32)
    return jnp.broadcast_to(hit, (scored.shape[0], k))


@contextlib.contextmanager
def patched(kind, env):
    saved_env = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    saved = (g52.dense_logits_v2, g52.streaming_topk)
    if kind == "score_only":
        real = g52.streaming_topk
        g52.streaming_topk = types.SimpleNamespace(
            streaming_topk=_fake_streaming_topk, is_supported=real.is_supported)
    if kind == "topk_only":
        g52.dense_logits_v2 = _fake_scorer
    try:
        yield
    finally:
        g52.dense_logits_v2, g52.streaming_topk = saved
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def make_call(kind):
    if kind == "cand":
        from kernels.dsa_indexer_topk.prefill import solution
        inner = getattr(solution.dsa_indexer_topk, "__wrapped__", None)
        assert inner is not None, "solution.dsa_indexer_topk has no __wrapped__"

        def call(a, w, slot):
            solution.SCHEDULING_GROUP_SLOT = slot
            return inner(a[0], w, *a[2:7], k=TOPK)
        return call

    def call(a, w, slot):
        if kind == "topk_only":
            _TILES["list"], _TILES["next"] = list(a[7:]), 0
        return arm0_mod.arm0(a[0], w, *a[2:7], k=TOPK, scheduling_group_slot=slot)
    return call


def make_chain(call, m, name):
    def run(*args):
        t = args[0].shape[0]
        w, out = args[1], jnp.full((t, TOPK), -1, jnp.int32)
        for i in range(m):
            out = call(args, w, SLOT + i)
            w = jnp.where(out[:, :1] < -1, jnp.zeros_like(w), w)
        return out, w
    run.__name__ = run.__qualname__ = name
    return jax.jit(run)


# ------------------------------------------------------------------ modes
def run_group(group, out):
    dev = jax.devices()[0]
    res = {"group": group, "arms": GROUPS[group], "device": str(dev), "jax": jax.__version__,
           "env": {k: v for k, v in os.environ.items() if k.startswith(("TPU_", "LIBTPU", "XLA"))},
           "config": dict(MS=bench.MS, N_SAMPLES=bench.N_SAMPLES, WARMUP=bench.WARMUP,
                          SWEEPS=SWEEPS), "errors": [], "arm": {}}

    def save():
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))

    cases, args = {}, {}
    for arm in GROUPS[group]:
        key = ARMS[arm][0]
        ck = key.replace("_fp8", "").replace("_tiles", "")
        if ck not in cases:
            cases[ck] = make_case(ck)
        if key in args:
            continue
        a = bench.device_args(cases[ck], dev)
        if key == "base_fp8":
            a[0] = jax.device_put(np.asarray(cases[ck]["q"]), dev)
        if key == "base_tiles":
            a = a + score_tiles(cases[ck], dev)
        args[key] = a
    res["inputs"] = {k: inputs.describe(c) for k, c in cases.items()}

    progs = {}
    for arm in GROUPS[group]:
        key, kind, env, cc = ARMS[arm]
        info = {"input": key, "kind": kind, "env": env, "expected_cc_per_call": cc,
                "compile": {}}
        res["arm"][arm] = info
        try:
            with patched(kind, env):
                q_dev = lax.bitcast_convert_type(args[key][0], jnp.float8_e4m3fn) \
                    if args[key][0].dtype == jnp.uint8 else args[key][0]
                info["supported"] = bool(arm0_mod.supported(
                    q_dev, args[key][2], args[key][4], args[key][3]))
                info["chunk_tokens"] = arm0_mod.chunk_tokens()
                call = make_call(kind)
                progs[arm] = {}
                for m in bench.MS:
                    fn = make_chain(call, m, f"run_{arm}_M{m}")
                    progs[arm][m], info["compile"][str(m)] = bench.compile_program(
                        fn, args[key], out, f"{arm}_M{m}")
                    log(arm, m, json.dumps(info["compile"][str(m)]))
            n = {m: bench.n_custom_calls(info["compile"][str(m)]) for m in bench.MS}
            info["custom_calls"] = n
            # DCE guard (fatal for the arm): custom calls must scale with M.
            n1 = n[bench.MS[0]]
            assert n1 > 0 and all(n[m] == n1 * m // bench.MS[0] for m in bench.MS), \
                f"{arm}: custom calls {n} do not scale with M"
            info["custom_calls_match_expected"] = n1 == bench.MS[0] * cc
        except Exception:
            res["errors"].append(f"{arm}: " + traceback.format_exc())
            progs.pop(arm, None)
            log("ARM FAILED", arm, res["errors"][-1][-1500:])
        save()

    for arm in progs:
        key = ARMS[arm][0]
        for m in bench.MS:
            for _ in range(bench.WARMUP):
                bench.timed(progs[arm], m, args[key])
    raw, fits = bench.sweep(progs, {a: args[ARMS[a][0]] for a in progs}, SWEEPS, seed=7)
    for arm in progs:
        info = res["arm"][arm]
        info["per_call"] = bench.per_call(raw[arm])
        info["fits"] = fits[arm]
        info["slope_spread"] = bench.slope_spread([fits[arm]])
        log(arm, "PER_CALL", json.dumps(info["per_call"]))
    if "arm0" in progs:
        a0 = res["arm"]["arm0"]["per_call"]["median_us"]
        for arm in progs:
            res["arm"][arm]["delta_vs_arm0_us"] = res["arm"][arm]["per_call"]["median_us"] - a0
    (out / "raw_samples.json").write_text(json.dumps(raw))
    save()

    for arm in progs:
        key, kind = ARMS[arm][:2]
        try:
            _, o = bench.timed(progs[arm], 1, args[key])
            ck = key.replace("_fp8", "").replace("_tiles", "")
            res["arm"][arm]["output_check"] = bench.output_check(cases[ck], o)
        except Exception:
            res["errors"].append(f"check {arm}: " + traceback.format_exc())
    save()

    # Light timeline trace per arm: one session per arm, 2 runs of M=2 (no extra flags).
    for arm in progs:
        key = ARMS[arm][0]
        tdir = pathlib.Path("/tmp/tpu_logs/profile") / group / arm
        try:
            jax.profiler.start_trace(str(tdir))
            for _ in range(2):
                bench.timed(progs[arm], 2, args[key])
            jax.profiler.stop_trace()
            os.system(f"mkdir -p '{out}/profile' && cp -a '{tdir}' '{out}/profile/'")
            res["arm"][arm]["profile"] = f"profile/{arm}"
        except Exception:
            res["errors"].append(f"profile {arm}: " + traceback.format_exc())
    save()
    log("GROUP DONE", group, "errors", len(res["errors"]))


def run_deep(out):
    """Arm 0, Mechanism A (LIBTPU_INIT_ARGS from the caller) + Mechanism C counters."""
    dev = jax.devices()[0]
    case = make_case("base")
    a = bench.device_args(case, dev)
    res = {"libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", ""), "errors": []}
    prog = {}
    for m in (1, 2):
        prog[m], res[f"compile_M{m}"] = bench.compile_program(
            make_chain(make_call("arm0"), m, f"run_deep_M{m}"), a, out, f"deep_M{m}")
    for m in (1, 2):
        for _ in range(bench.WARMUP):
            bench.timed(prog, m, a)
    base = pathlib.Path("/tmp/tpu_logs/profile")
    try:
        jax.profiler.start_trace(str(base / "deep_timeline"))
        for _ in range(3):
            bench.timed(prog, 2, a)
        jax.profiler.stop_trace()
    except Exception:
        res["errors"].append("timeline: " + traceback.format_exc())
    try:
        opts = jax.profiler.ProfileOptions()
        opts.advanced_configuration = {"tpu_enable_kernel_profiling": True}
        jax.profiler.start_trace(str(base / "deep_counters"), profiler_options=opts)
        bench.timed(prog, 1, a)
        jax.profiler.stop_trace()
    except Exception:
        res["errors"].append("counters: " + traceback.format_exc())
    os.system(f"mkdir -p '{out}/profile' && cp -a '{base}/deep_timeline' "
              f"'{base}/deep_counters' '{out}/profile/'")
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log("DEEP DONE", len(res["errors"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("group", "deep"), required=True)
    ap.add_argument("--group", choices=tuple(GROUPS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "deep":
        run_deep(out)
    else:
        run_group(a.group, out)


if __name__ == "__main__":
    main()
