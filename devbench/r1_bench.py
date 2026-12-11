"""kernel-opt-impl round 1 (stage 0 chunk128 + stage 1 score issue-depth sweep).

  python3 r1_bench.py --out DIR

Runs on the pristine framework 5d6a8c6e (hash-checked by the worker) next to the frozen
bench v3 (bench.py / arm0.py / inputs.py imported unchanged). Trace-time env selects the
arm, exactly like the kernel-perf-diagnosis chunk group:

  arm0      frozen Arm 0 (4 x 256 rows, issue depth default 8)
  arm0b     Arm 0 executables timed again as a separate interleaved arm (A/A)
  c128      TPU_STREAMIDX_CHUNK_TOKENS=128 (8 x 128 rows, depth 8)
  c128_d4   c128 + TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH=4
  c128_d2   c128 + TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH=2

Discrimination arms (review question 1, streaming_topk alone, k=2048, width 1M,
synthetic N(0,1) visible scores, visible lengths = first r rows of the primary case):

  topk64 / topk128 / topk256   one streaming_topk call on an [r, 1M] f32 tile per call;
                               call i+1 reads valid_lengths masked by out_i[:, 0] < -1.

Estimator: bench.sweep (MS=(1,2,4), N_SAMPLES=10), SWEEPS sweeps, arms interleaved.
Numerics: every indexer arm vs Arm 0 (per-row set equality / recall) on the three
prod_1m distributions (same compiled M=1 executable, shapes are identical), plus the
float64 oracle on sampled rows with spec.TOL.
"""
import argparse
import json
import os
import pathlib
import sys
import time
import traceback

FREEZE = pathlib.Path(os.environ.get("KPD_FREEZE_DIR", "/tmp/kef/freeze"))
sys.path.insert(0, str(FREEZE))

import bench  # noqa: E402  (imports arm0 -> vllm_torchtpu first)
import arm0 as arm0_mod  # noqa: E402
import inputs  # noqa: E402
import reference  # noqa: E402
import spec  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import streaming_topk as st  # noqa: E402
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.tuned import (  # noqa: E402
    topk_reconstruction_threshold,
)

SWEEPS = 3
SLOT = arm0_mod.SCHEDULING_GROUP_SLOT
TOPK = arm0_mod.TOPK
PRIMARY = "prod_1m_local_skew"
NUM_CASES = ("prod_1m_local_skew", "prod_1m_random", "prod_1m_rising")
ORACLE_ROWS = (0, 127, 128, 255, 256, 511, 512, 767, 768, 1023)
CHUNK = "TPU_STREAMIDX_CHUNK_TOKENS"
DEPTH = "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH"
# arm -> (trace-time env, expected tpu custom calls per indexer call)
INDEXER_ARMS = {
    "arm0": ({}, 8),
    "arm0b": ({}, 8),
    "c128": ({CHUNK: "128"}, 16),
    "c128_d4": ({CHUNK: "128", DEPTH: "4"}, 16),
    "c128_d2": ({CHUNK: "128", DEPTH: "2"}, 16),
}
TOPK_ROWS = {"topk64": 64, "topk128": 128, "topk256": 256}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class env_ctx:
    def __init__(self, env):
        self.env = env

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in (CHUNK, DEPTH)}
        for k in (CHUNK, DEPTH):
            os.environ.pop(k, None)
        os.environ.update(self.env)

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def indexer_chain(m, name):
    def run(*args):
        t = args[0].shape[0]
        w, out = args[1], jnp.full((t, TOPK), -1, jnp.int32)
        for i in range(m):
            out = arm0_mod.arm0(args[0], w, *args[2:7], k=TOPK,
                                scheduling_group_slot=SLOT + i)
            w = jnp.where(out[:, :1] < -1, jnp.zeros_like(w), w)
        return out, w
    run.__name__ = run.__qualname__ = name
    return jax.jit(run)


def topk_chain(m, name):
    def run(tile, lens):
        out = jnp.full((tile.shape[0], TOPK), -1, jnp.int32)
        for _ in range(m):
            out = st.streaming_topk(
                tile, valid_lengths=lens, k=TOPK, exclude_neg_inf=True,
                reconstruct_threshold=topk_reconstruction_threshold(TOPK), unordered=True)
            lens = jnp.where(out[:, 0] < -1, 0, lens)
        return out, lens
    run.__name__ = run.__qualname__ = name
    return jax.jit(run)


def synth_tile(rows, lens, width, dev):
    @jax.jit
    def gen(key, lens_tile):
        x = jax.random.normal(key, (rows, width), jnp.float32)
        col = lax.broadcasted_iota(jnp.int32, (rows, width), 1)
        return jnp.where(col < lens_tile[:, None], x, -jnp.inf)
    lt = jax.device_put(jnp.asarray(lens[:rows], jnp.int32), dev)
    return [jax.device_put(gen(jax.random.key(7 + rows), lt), dev), lt]


def compare_to_ref(ref, out, lens):
    """Per-row set comparison of two unordered top-k outputs (ids >= 0)."""
    ref, out = np.asarray(ref), np.asarray(out)
    recalls, exact = [], 0
    for r in range(ref.shape[0]):
        a, b = ref[r][ref[r] >= 0], out[r][out[r] >= 0]
        if a.size == 0 and b.size == 0:
            recalls.append(1.0)
            exact += 1
            continue
        sa, sb = set(a.tolist()), set(b.tolist())
        recalls.append(len(sa & sb) / max(len(sa), 1))
        exact += int(sa == sb and len(b) == len(sb))
    rec = np.asarray(recalls)
    return dict(rows=int(ref.shape[0]), rows_set_equal=int(exact),
                recall_min=float(rec.min()), recall_mean=float(rec.mean()),
                rows_recall_lt_0_99=int((rec < 0.99).sum()),
                bitwise_equal=bool(np.array_equal(ref, out)))


def oracle_rows(case, outs, rows):
    """float64 oracle (task-package semantics) on sampled rows, spec.TOL criteria."""
    kf, ks = reference.unpack_sal(case["cache_kv"])
    page_size = ks.shape[1]
    kf, ks = kf.reshape(-1, kf.shape[-1]), ks.reshape(-1)
    table = np.asarray(case["page_indices"], np.int64).reshape(case["seq_lens"].shape[0], -1)
    lens = inputs.visible_lengths(case)
    qf = np.asarray(case["q"]).astype(np.float64)
    wf = np.asarray(case["weights"], np.float64)
    tol = spec.TOL
    res = {arm: [] for arm in outs}
    for r in rows:
        n = int(lens[r])
        j = np.arange(n)
        slots = table[0, j // page_size] * page_size + j % page_size
        dots = (qf[r] @ kf[slots].T).astype(np.float32).astype(ml_dtypes.bfloat16)
        sc = (np.maximum(dots.astype(np.float64), 0) * wf[r][:, None]).sum(0) * ks[slots]
        kk = min(TOPK, n)
        best = np.argsort(-sc, kind="stable")[:kk]
        kth, scale = sc[best[-1]], np.abs(sc).max()
        best_sum = sc[best].sum()
        for arm, out in outs.items():
            got = np.asarray(out)[r]
            got = got[got >= 0]
            deficit = float(max(0.0, (kth - sc[got].min()) / scale)) if got.size else 1.0
            sum_def = float(max(0.0, (best_sum - sc[got].sum()) / np.abs(sc[best]).sum()))
            recall = float(np.isin(got, best).mean()) if got.size else 0.0
            ok = (got.size == kk and np.unique(got).size == got.size and deficit <= tol["score_rtol"]
                  and sum_def <= tol["sum_rtol"]
                  and (kk < tol["recall_min_rows"] or recall >= tol["min_recall"]))
            res[arm].append(dict(row=int(r), visible=n, recall=recall,
                                 score_deficit_rel=deficit, sum_deficit_rel=sum_def, ok=bool(ok)))
    return res


def write_summary(res, path):
    """Small (< 20 KB) digest: per-arm median/p90, deltas, A/A, numerics verdicts."""
    arms = {}
    for arm, info in res["arm"].items():
        pc = info.get("per_call") or {}
        arms[arm] = dict(kind=info.get("kind"), rows=info.get("rows"), env=info.get("env"),
                         cc=info.get("custom_calls"), med=pc.get("median_us"), p90=pc.get("p90_us"),
                         n=pc.get("n"), delta=info.get("delta_vs_arm0_us"),
                         slope_rel_range=(info.get("slope_spread") or {}).get("rel_range"),
                         compile_s={m: round(c["compile_s"], 1)
                                    for m, c in info.get("compile", {}).items()})
    num = {}
    for case, e in res.get("numerics", {}).items():
        num[case] = dict(
            vs_arm0={a: {k: v[k] for k in ("rows_set_equal", "recall_min", "rows_recall_lt_0_99",
                                            "bitwise_equal")} for a, v in e["vs_arm0"].items()},
            sanity={a: [v["rows_count_ok"], v["max_id_lt_visible"]] for a, v in e["sanity"].items()},
            oracle={a: dict(all_ok=all(r["ok"] for r in rows),
                            recall_min=min(r["recall"] for r in rows),
                            score_deficit_max=max(r["score_deficit_rel"] for r in rows))
                    for a, rows in e.get("oracle", {}).items()})
    path.write_text(json.dumps(dict(arms=arms, aa=res.get("aa_rel_median_diff"), numerics=num,
                                    errors=[x[-300:] for x in res["errors"]]), indent=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--summary", default="")
    ap.add_argument("--arms", default="", help="comma list; default all")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.arms:
        keep = set(a.arms.split(","))
        for d in (INDEXER_ARMS, TOPK_ROWS):
            for k in [k for k in d if k not in keep]:
                d.pop(k)
    dev = jax.devices()[0]
    res = dict(device=str(dev), jax=jax.__version__, sweeps=SWEEPS,
               config=dict(MS=bench.MS, N_SAMPLES=bench.N_SAMPLES, WARMUP=bench.WARMUP),
               env={k: v for k, v in os.environ.items() if k.startswith(("TPU_", "LIBTPU", "XLA"))},
               errors=[], arm={})

    def save():
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))

    cases = {n: inputs.make_inputs(n) for n in NUM_CASES}
    args = {n: bench.device_args(c, dev) for n, c in cases.items()}
    res["inputs"] = {n: inputs.describe(c) for n, c in cases.items()}
    lens = inputs.visible_lengths(cases[PRIMARY])
    width = cases[PRIMARY]["page_indices"].size // cases[PRIMARY]["seq_lens"].size * inputs.PAGE_SIZE

    progs, arm_args = {}, {}
    for arm, (env, cc) in INDEXER_ARMS.items():
        info = res["arm"][arm] = dict(kind="indexer", env=env, expected_cc_per_call=cc, compile={})
        if arm == "arm0b" and "arm0" in progs:
            # A/A: same executables as arm0, timed as a separate interleaved arm.
            progs[arm], arm_args[arm] = progs["arm0"], args[PRIMARY]
            info["same_executable_as"] = "arm0"
            continue
        try:
            with env_ctx(env):
                q_dev = lax.bitcast_convert_type(args[PRIMARY][0], jnp.float8_e4m3fn)
                info["supported"] = bool(arm0_mod.supported(
                    q_dev, args[PRIMARY][2], args[PRIMARY][4], args[PRIMARY][3]))
                info["chunk_tokens"] = arm0_mod.chunk_tokens()
                progs[arm] = {}
                for m in bench.MS:
                    progs[arm][m], info["compile"][str(m)] = bench.compile_program(
                        indexer_chain(m, f"run_{arm}_M{m}"), args[PRIMARY], out, f"{arm}_M{m}")
                    log(arm, m, json.dumps(info["compile"][str(m)]["compile_s"]))
            n = {m: bench.n_custom_calls(info["compile"][str(m)]) for m in bench.MS}
            info["custom_calls"] = n
            assert n[1] > 0 and all(n[m] == n[1] * m for m in bench.MS), f"{arm}: {n}"
            info["custom_calls_match_expected"] = n[1] == cc
            arm_args[arm] = args[PRIMARY]
        except Exception:
            res["errors"].append(f"{arm}: " + traceback.format_exc())
            progs.pop(arm, None)
            log("ARM FAILED", arm, res["errors"][-1][-1500:])
        save()

    for arm, rows in TOPK_ROWS.items():
        info = res["arm"][arm] = dict(kind="topk_only", rows=rows, compile={},
                                      visible=[int(lens[:rows].min()), int(lens[:rows].max())])
        try:
            targs = synth_tile(rows, lens, width, dev)
            progs[arm] = {}
            for m in bench.MS:
                progs[arm][m], info["compile"][str(m)] = bench.compile_program(
                    topk_chain(m, f"run_{arm}_M{m}"), targs, out, f"{arm}_M{m}")
            n = {m: bench.n_custom_calls(info["compile"][str(m)]) for m in bench.MS}
            info["custom_calls"] = n
            assert n[1] > 0 and all(n[m] == n[1] * m for m in bench.MS), f"{arm}: {n}"
            arm_args[arm] = targs
        except Exception:
            res["errors"].append(f"{arm}: " + traceback.format_exc())
            progs.pop(arm, None)
            log("ARM FAILED", arm, res["errors"][-1][-1500:])
        save()

    for arm in progs:
        for m in bench.MS:
            for _ in range(bench.WARMUP):
                bench.timed(progs[arm], m, arm_args[arm])
    raw, fits = bench.sweep(progs, arm_args, SWEEPS, seed=21)
    for arm in progs:
        info = res["arm"][arm]
        info["per_call"] = bench.per_call(raw[arm])
        info["fits"] = fits[arm]
        info["slope_spread"] = bench.slope_spread([fits[arm]])
        log(arm, "PER_CALL", json.dumps(info["per_call"]))
    if "arm0" in progs:
        a0 = res["arm"]["arm0"]["per_call"]["median_us"]
        for arm in progs:
            if res["arm"][arm]["kind"] == "indexer":
                res["arm"][arm]["delta_vs_arm0_us"] = res["arm"][arm]["per_call"]["median_us"] - a0
        if "arm0b" in progs:
            b = res["arm"]["arm0b"]["per_call"]["median_us"]
            res["aa_rel_median_diff"] = abs(a0 - b) / a0
    (out / "raw_samples.json").write_text(json.dumps(raw))
    save()

    # Numerics: same compiled M=1 executable on the three prod_1m distributions.
    num = res["numerics"] = {}
    for name in NUM_CASES:
        outs = {}
        for arm in progs:
            if res["arm"][arm]["kind"] != "indexer" or arm == "arm0b":
                continue
            try:
                _, o = bench.timed(progs[arm], 1, args[name])
                outs[arm] = np.asarray(o)
                np.save(out / f"topk_{arm}_{name}.npy", outs[arm])
            except Exception:
                res["errors"].append(f"run {arm} {name}: " + traceback.format_exc())
        entry = num[name] = {"sanity": {}, "vs_arm0": {}}
        for arm, o in outs.items():
            entry["sanity"][arm] = bench.output_check(cases[name], o)
            if "arm0" in outs:
                entry["vs_arm0"][arm] = compare_to_ref(outs["arm0"], o, None)
        try:
            entry["oracle"] = oracle_rows(cases[name], outs, ORACLE_ROWS)
        except Exception:
            res["errors"].append(f"oracle {name}: " + traceback.format_exc())
        log("NUMERICS", name, json.dumps(entry["vs_arm0"]))
        save()

    if a.summary:
        write_summary(res, pathlib.Path(a.summary))
    # Light timeline trace per arm (2 runs of M=2), split later by trace_timeline.py.
    for arm in ([] if a.no_profile else progs):
        tdir = pathlib.Path("/tmp/tpu_logs/profile") / "r1" / arm
        try:
            jax.profiler.start_trace(str(tdir))
            for _ in range(2):
                bench.timed(progs[arm], 2, arm_args[arm])
            jax.profiler.stop_trace()
            os.system(f"mkdir -p '{out}/profile' && cp -a '{tdir}' '{out}/profile/'")
            res["arm"][arm]["profile"] = f"profile/{arm}"
        except Exception:
            res["errors"].append(f"profile {arm}: " + traceback.format_exc())
    save()
    log("R1 BENCH DONE errors", len(res["errors"]))


if __name__ == "__main__":
    main()
