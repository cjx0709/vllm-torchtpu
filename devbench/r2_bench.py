# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ruff: noqa: E501
"""kernel-opt-impl round 2 dev bench (score 4.3 / 4.2). Not for merge.

  python3 r2_bench.py --mode bench --out DIR [--arms a,b,...] [--summary FILE]
  LIBTPU_INIT_ARGS=<dump> python3 r2_bench.py --mode aot --tag TAG --qs N --out DIR
  python3 r2_bench.py --mode spill --dump DIR --out FILE

One process, candidate framework source on PYTHONPATH. Arms differ only by explicit
glm52_dense_indexer kwargs, so the baselines reproduce their commits exactly:

  arm0   chunk_rows=256, query_size=6  (= 5d6a8c6e defaults; 4 x 256)
  c128   chunk_rows=128, query_size=6  (= 1f4ffecf defaults; 8 x 128)
  cand   framework defaults of the candidate branch
  s6/s8  score kernel only: one dense_logits_v2 call per 128-row tile, query_size 6/8

Estimator, numerics and oracle are reused from r1_bench (frozen bench v3: MS=(1,2,4),
N_SAMPLES=10, SWEEPS=3, arms interleaved).
"""

import argparse
import inspect
import json
import pathlib
import re
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SPILL_VLD = re.compile(r"\bvld\b[^;]*#allocation\d+_spill\b")
SPILL_VST = re.compile(r"\bvst\b[^;]*#allocation\d+_spill\b")
SPILL_ALLOC = re.compile(r"#(allocation\d+_spill)\b")
BUNDLE = re.compile(
    r"^\s*(?:0x[0-9a-fA-F]+|\d+)\s*(?:LH|LB|LE|PB|PF|CT)?\s*:\s*(>*)\s*\{(.*)\}"
)
COMMENT = re.compile(r"/\*.*?\*/")


def spill_scan(path):
    """Static score-kernel LLO counts (same regexes as kernel_aot_gate llo_audit)."""
    vld = vst = bundles = steady = steady_spill = 0
    allocs = set()
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        m = BUNDLE.match(line)
        if not m:
            continue
        bundles += 1
        loop = len(m.group(1)) >= 1
        steady += loop
        for op in m.group(2).split(";;"):
            op = COMMENT.sub(" ", op)
            if SPILL_VLD.search(op):
                vld += 1
            elif SPILL_VST.search(op):
                vst += 1
            else:
                continue
            allocs.update(SPILL_ALLOC.findall(op))
            steady_spill += loop
    return dict(
        spill_vld=vld,
        spill_vst=vst,
        spill_total=vld + vst,
        steady_spill=steady_spill,
        spill_allocs=len(allocs),
        bundles=bundles,
        steady_bundles=steady,
    )


def mode_spill(a):
    files = sorted(
        p
        for p in pathlib.Path(a.dump).rglob("*final_bundles.txt")
        if "paged_mqa" in str(p) or "dense_v2" in str(p)
    )
    res = {str(p.relative_to(a.dump)): spill_scan(p) for p in files}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res)[-3000:], flush=True)


def setup():
    import jax
    import jax.numpy as jnp
    import r1_bench as r1
    from jax import lax

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
        _effective_row_lengths,
    )
    from vllm_torchtpu.kernels.deepseek_v41.index_selection import glm52_dense as gd
    from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
        PackedFP8Layout,
    )

    rows = 128

    def indexer_chain(m, name, chunk, qs):
        kw = {} if chunk is None else dict(chunk_rows=chunk, query_size=qs)

        def run(q_bytes, w, cache, seq_lens, pages, cu, dist):
            q = lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
            out = jnp.full((q.shape[0], r1.TOPK), -1, jnp.int32)
            for i in range(m):
                out = gd.glm52_dense_indexer(
                    q,
                    w,
                    cache,
                    seq_lens,
                    pages,
                    cu,
                    dist,
                    k=r1.TOPK,
                    scheduling_group_slot=r1.SLOT + i,
                    **kw,
                )
                w = jnp.where(out[:, :1] < -1, jnp.zeros_like(w), w)
            return out, w

        run.__name__ = run.__qualname__ = name
        return jax.jit(run)

    def score_chain(m, name, qs, mxu=False):
        raw = inspect.unwrap(gd.dense_logits_v2)

        def run(q_bytes, w, cache, seq_lens, pages, cu, dist):
            q = lax.bitcast_convert_type(q_bytes, jnp.float8_e4m3fn)
            t = q.shape[0]
            table = pages.reshape(seq_lens.shape[0], -1)
            width = table.shape[1] * cache.shape[-1]
            lens = _effective_row_lengths(
                seq_lens=seq_lens,
                cu_q_lens=cu,
                distribution=dist,
                num_tokens=t,
                num_positions=width,
                compression_ratio=1,
                cp_rank=0,
                cp_size=1,
                interleave_c=1,
            )
            active = cu[dist[2]].astype(jnp.int32)
            offs = (
                jnp.minimum(jnp.minimum(cu.astype(jnp.int32), active), t).at[-1].set(t)
            )
            layout = PackedFP8Layout(cache.shape[0], page_size=cache.shape[-1])
            out = None
            for i in range(m):
                out = raw(
                    q,
                    cache,
                    w,
                    lens,
                    table,
                    query_start_loc=offs,
                    max_model_len=width,
                    q_scale=jnp.ones_like(w),
                    query_size=qs,
                    cache_layout=layout,
                    query_start=(i * rows) % t,
                    query_count=rows,
                    reuse_keys=False,
                    block_maxima=0,
                    visible_only=True,
                    ue8m0_scale=True,
                    issue_depth=0,
                    **({"mxu_heads": True} if mxu else {}),
                )
                w = jnp.where(out[:1, :1] > 3e38, jnp.zeros_like(w), w)
            return out[:, :8], w

        run.__name__ = run.__qualname__ = name
        return jax.jit(run)

    return r1, indexer_chain, score_chain


ARMS = {
    "arm0": ("indexer", 256, 6, 8),
    "c128": ("indexer", 128, 6, 16),
    "cand": ("indexer", None, None, 16),
    "s6": ("score", None, 6, 1),
    "s8": ("score", None, 8, 1),
    "s8m": ("score", None, 8, 1),  # + mxu_heads (score 4.2)
}


def mode_aot(a):
    import hashlib
    import time

    r1, _, score_chain = setup()
    import bench
    import inputs
    import jax

    dev = jax.devices()[0]
    case = inputs.make_inputs(r1.PRIMARY)
    args = bench.device_args(case, dev)
    t0 = time.perf_counter()
    compiled = score_chain(1, f"aot_{a.tag}", a.qs, a.mxu).lower(*args).compile()
    hlo = compiled.as_text()
    res = dict(
        tag=a.tag,
        qs=a.qs,
        mxu=a.mxu,
        compile_s=time.perf_counter() - t0,
        hlo_sha256=hashlib.sha256(
            re.sub(r"^HloModule [^\n]*\n", "", hlo).encode()
        ).hexdigest(),
        scoped=sorted(
            set(re.findall(r"used_scoped_memory_configs[^\]]{0,400}\]", hlo))
        ),
    )
    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(a.out) / f"aot_{a.tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res)[-2000:], flush=True)


def mode_bench(a):
    r1, indexer_chain, score_chain = setup()
    import bench
    import inputs
    import jax
    import numpy as np

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in (a.arms.split(",") if a.arms else ARMS)]
    dev = jax.devices()[0]
    res = dict(
        device=str(dev),
        jax=jax.__version__,
        sweeps=r1.SWEEPS,
        arms=arms,
        config=dict(MS=bench.MS, N_SAMPLES=bench.N_SAMPLES, WARMUP=bench.WARMUP),
        errors=[],
        arm={},
    )

    def save():
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))

    cases = {n: inputs.make_inputs(n) for n in r1.NUM_CASES}
    args = {n: bench.device_args(c, dev) for n, c in cases.items()}
    progs = {}
    for arm in arms:
        kind, chunk, qs, cc = ARMS[arm]
        info = res["arm"][arm] = dict(
            kind=kind, chunk=chunk, qs=qs, expected_cc=cc, compile={}
        )
        try:
            progs[arm] = {}
            for m in bench.MS:
                fn = (
                    indexer_chain(m, f"run_{arm}_M{m}", chunk, qs)
                    if kind == "indexer"
                    else score_chain(m, f"run_{arm}_M{m}", qs, arm.endswith("m"))
                )
                progs[arm][m], info["compile"][str(m)] = bench.compile_program(
                    fn, args[r1.PRIMARY], out, f"{arm}_M{m}"
                )
                r1.log(arm, m, round(info["compile"][str(m)]["compile_s"], 1))
            n = {m: bench.n_custom_calls(info["compile"][str(m)]) for m in bench.MS}
            info["custom_calls"] = n
            assert n[1] > 0 and all(n[mm] == n[1] * mm for mm in bench.MS), (
                f"{arm}: {n}"
            )
        except Exception:
            res["errors"].append(f"{arm}: " + traceback.format_exc())
            progs.pop(arm, None)
            r1.log("ARM FAILED", arm, res["errors"][-1][-1500:])
        save()

    arm_args = {arm: args[r1.PRIMARY] for arm in progs}
    for arm in progs:
        for m in bench.MS:
            for _ in range(bench.WARMUP):
                bench.timed(progs[arm], m, arm_args[arm])
    raw, fits = bench.sweep(progs, arm_args, r1.SWEEPS, seed=22)
    for arm in progs:
        info = res["arm"][arm]
        info["per_call"] = bench.per_call(raw[arm])
        info["slope_spread"] = bench.slope_spread([fits[arm]])
        r1.log(arm, "PER_CALL", json.dumps(info["per_call"]))
    (out / "raw_samples.json").write_text(json.dumps(raw))
    save()

    num = res["numerics"] = {}
    idx = [x for x in progs if ARMS[x][0] == "indexer"]
    for name in r1.NUM_CASES:
        outs = {}
        for arm in idx:
            try:
                _, o = bench.timed(progs[arm], 1, args[name])
                outs[arm] = np.asarray(o)
            except Exception:
                res["errors"].append(f"run {arm} {name}: " + traceback.format_exc())
        e = num[name] = {"sanity": {}, "vs": {}}
        for arm, o in outs.items():
            e["sanity"][arm] = bench.output_check(cases[name], o)
            for ref in ("arm0", "c128"):
                if ref in outs and ref != arm:
                    e["vs"][f"{arm}~{ref}"] = r1.compare_to_ref(outs[ref], o, None)
        try:
            e["oracle"] = r1.oracle_rows(cases[name], outs, r1.ORACLE_ROWS)
        except Exception:
            res["errors"].append(f"oracle {name}: " + traceback.format_exc())
        r1.log("NUMERICS", name, json.dumps(e["vs"]))
        save()
    if a.summary:
        write_summary(res, pathlib.Path(a.summary))
    r1.log("R2 BENCH DONE errors", len(res["errors"]))


def write_summary(res, path):
    arms = {}
    for arm, i in res["arm"].items():
        pc = i.get("per_call") or {}
        arms[arm] = dict(
            kind=i["kind"],
            chunk=i["chunk"],
            qs=i["qs"],
            cc=i.get("custom_calls"),
            med=pc.get("median_us"),
            p90=pc.get("p90_us"),
            n=pc.get("n"),
            slope_rel=(i.get("slope_spread") or {}).get("rel_range"),
            compile_s={m: round(c["compile_s"], 1) for m, c in i["compile"].items()},
        )
    num = {}
    for case, e in res.get("numerics", {}).items():
        num[case] = dict(
            sha={a: v["out_sha256"][:12] for a, v in e["sanity"].items()},
            rows_ok={a: v["rows_count_ok"] for a, v in e["sanity"].items()},
            vs={
                k: {
                    kk: v[kk]
                    for kk in (
                        "rows_set_equal",
                        "recall_min",
                        "recall_mean",
                        "rows_recall_lt_0_99",
                        "bitwise_equal",
                    )
                }
                for k, v in e["vs"].items()
            },
            oracle={
                a: dict(
                    ok=all(r["ok"] for r in rows),
                    recall_min=min(r["recall"] for r in rows),
                    score_def_max=max(r["score_deficit_rel"] for r in rows),
                    sum_def_max=max(r["sum_deficit_rel"] for r in rows),
                )
                for a, rows in e.get("oracle", {}).items()
            },
        )
    path.write_text(
        json.dumps(
            dict(arms=arms, numerics=num, errors=[x[-300:] for x in res["errors"]]),
            indent=0,
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("bench", "aot", "spill"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--qs", type=int, default=6)
    ap.add_argument("--dump", default="")
    ap.add_argument("--mxu", action="store_true")
    a = ap.parse_args()
    {"bench": mode_bench, "aot": mode_aot, "spill": mode_spill}[a.mode](a)


if __name__ == "__main__":
    main()
