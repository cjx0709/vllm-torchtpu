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
"""Round-3 streaming_topk config sweep (not for merge).

  python r3_bench.py --out DIR --arms u1b4,u2b4,...[,e2e_base,e2e_cand] [--summary F]

topk arms "u<U>b<B>[i]" run one streaming_topk call (k=2048, unordered, the
prefill call's kwargs) on a synthetic f32 [128, 1M] tile with the prod_1m row
lengths, with STREAMING_TOPK_CONFIG[(7, 1M, 2048)] = (U, B, bitonic=i). "b0"
keeps the framework default for that field; "e2e_u<U>b<B>[i]" applies the same
override to the full indexer. e2e arms run the full
glm52_dense_indexer on prod_1m: e2e_base forces the default StreamingTopKConfig,
e2e_cand uses the framework table as checked out. Each arm is traced right after
its config is installed (streaming_topk jit cache cleared), so arms in one
process differ only by config. Estimator reused from r1_bench (frozen bench v3).
"""

import argparse
import hashlib
import json
import pathlib
import re
import sys
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ARM = re.compile(r"^u(\d+)b(\d+)(i?)$")
WIDTH = 1 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--summary", default="")
    a = ap.parse_args()

    import bench
    import inputs
    import jax
    import jax.numpy as jnp
    import numpy as np
    import r1_bench as r1
    from jax import lax

    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import streaming_topk as st
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        streaming_topk_config as stc,
    )
    from vllm_torchtpu.kernels.deepseek_v41.index_selection import glm52_dense as gd

    key = (7, WIDTH, r1.TOPK)
    table = st.STREAMING_TOPK_CONFIG
    framework = table.get(key)
    default = stc.StreamingTopKConfig()

    def install(arm):
        if arm == "e2e_cand":
            cfg = framework
        elif arm == "e2e_base":
            cfg = None
        else:
            u, b, i = ARM.match(arm.removeprefix("e2e_")).groups()
            base = framework or default
            cfg = stc.StreamingTopKConfig(
                int(u) or base.loop_unroll,
                int(b) or base.bootstrap_multiplier,
                bool(i),
            )
        if cfg is None:
            table.pop(key, None)
        else:
            table[key] = cfg
        st.streaming_topk.clear_cache()
        return (
            None
            if cfg is None
            else [cfg.loop_unroll, cfg.bootstrap_multiplier, cfg.bitonic_ids]
        )

    def topk_chain(m, name):
        def run(tile, lens):
            out = jnp.full((tile.shape[0], r1.TOPK), -1, jnp.int32)
            for _ in range(m):
                out = st.streaming_topk(
                    tile,
                    valid_lengths=lens,
                    k=r1.TOPK,
                    exclude_neg_inf=True,
                    reconstruct_threshold=r1.topk_reconstruction_threshold(r1.TOPK),
                    unordered=True,
                )
                lens = jnp.where(out[:, 0] < -1, 0, lens)
            return out, lens

        run.__name__ = run.__qualname__ = name
        return jax.jit(run)

    def indexer_chain(m, name):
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
                )
                w = jnp.where(out[:, :1] < -1, jnp.zeros_like(w), w)
            return out, w

        run.__name__ = run.__qualname__ = name
        return jax.jit(run)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")
    dev = jax.devices()[0]
    res = dict(
        device=str(dev),
        framework_cfg=None if framework is None else str(framework),
        config=dict(MS=bench.MS, N_SAMPLES=bench.N_SAMPLES, WARMUP=bench.WARMUP),
        sweeps=r1.SWEEPS,
        errors=[],
        arm={},
    )

    def save():
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))

    e2e = any(x.startswith("e2e") for x in arms)
    cases = {n: inputs.make_inputs(n) for n in (r1.NUM_CASES if e2e else (r1.PRIMARY,))}
    args = {n: bench.device_args(c, dev) for n, c in cases.items()}
    lens = inputs.visible_lengths(cases[r1.PRIMARY])
    tile = r1.synth_tile(128, lens, WIDTH, dev)

    progs, arm_args = {}, {}
    for arm in arms:
        kind = "indexer" if arm.startswith("e2e") else "topk"
        info = res["arm"][arm] = dict(kind=kind, compile={})
        try:
            info["cfg"] = install(arm)
            targs = args[r1.PRIMARY] if kind == "indexer" else tile
            progs[arm] = {}
            for m in bench.MS:
                fn = (indexer_chain if kind == "indexer" else topk_chain)(
                    m, f"run_{arm}_M{m}"
                )
                progs[arm][m], info["compile"][str(m)] = bench.compile_program(
                    fn, targs, out, f"{arm}_M{m}"
                )
            n = {m: bench.n_custom_calls(info["compile"][str(m)]) for m in bench.MS}
            info["custom_calls"] = n
            assert n[1] > 0 and all(n[mm] == n[1] * mm for mm in bench.MS), (
                f"{arm}: {n}"
            )
            arm_args[arm] = targs
            r1.log(
                arm,
                info["cfg"],
                {m: round(c["compile_s"], 1) for m, c in info["compile"].items()},
            )
        except Exception:
            res["errors"].append(f"{arm}: " + traceback.format_exc())
            progs.pop(arm, None)
            r1.log("ARM FAILED", arm, res["errors"][-1][-1500:])
        save()

    for arm in progs:
        for m in bench.MS:
            for _ in range(bench.WARMUP):
                bench.timed(progs[arm], m, arm_args[arm])
    raw, fits = bench.sweep(progs, arm_args, r1.SWEEPS, seed=23)
    for arm in progs:
        info = res["arm"][arm]
        info["per_call"] = bench.per_call(raw[arm])
        info["slope_spread"] = bench.slope_spread([fits[arm]])
        r1.log(arm, "PER_CALL", json.dumps(info["per_call"]))
    (out / "raw_samples.json").write_text(json.dumps(raw))
    save()

    # Numerics: topk arms on the synthetic tile; e2e arms on the three prod_1m cases.
    num = res["numerics"] = {}
    topk = [x for x in progs if res["arm"][x]["kind"] == "topk"]
    if topk:
        outs = {x: np.asarray(bench.timed(progs[x], 1, tile)[1]) for x in topk}
        ref = topk[0]
        num["tile"] = {
            x: dict(
                sha=hashlib.sha256(o.tobytes()).hexdigest()[:16],
                bitwise_vs_first=bool(np.array_equal(o, outs[ref])),
                sets_equal_vs_first=int(
                    sum(
                        np.array_equal(np.sort(o[r]), np.sort(outs[ref][r]))
                        for r in range(o.shape[0])
                    )
                ),
            )
            for x, o in outs.items()
        }
        r1.log("TILE", json.dumps(num["tile"]))
    idx = [x for x in progs if res["arm"][x]["kind"] == "indexer"]
    for name in r1.NUM_CASES if idx else ():
        outs = {x: np.asarray(bench.timed(progs[x], 1, args[name])[1]) for x in idx}
        e = num[name] = {
            "sanity": {x: bench.output_check(cases[name], o) for x, o in outs.items()}
        }
        if "e2e_base" in outs:
            e["cand_vs_base"] = {
                x: r1.compare_to_ref(outs["e2e_base"], o, None)
                for x, o in outs.items()
                if x != "e2e_base"
            }
        try:
            e["oracle"] = r1.oracle_rows(cases[name], outs, r1.ORACLE_ROWS)
        except Exception:
            res["errors"].append(f"oracle {name}: " + traceback.format_exc())
        r1.log("NUMERICS", name, json.dumps(e.get("cand_vs_base")))
        save()

    if a.summary:
        small = dict(
            framework_cfg=res["framework_cfg"],
            arms={
                x: dict(
                    cfg=i.get("cfg"),
                    med=(i.get("per_call") or {}).get("median_us"),
                    p90=(i.get("per_call") or {}).get("p90_us"),
                    slope_rel=(i.get("slope_spread") or {}).get("rel_range"),
                    cc=i.get("custom_calls"),
                )
                for x, i in res["arm"].items()
            },
            numerics={
                n: (
                    v
                    if n == "tile"
                    else dict(
                        sha={x: s["out_sha256"][:12] for x, s in v["sanity"].items()},
                        cand_vs_base=v.get("cand_vs_base"),
                        oracle={
                            x: dict(
                                ok=all(r["ok"] for r in rows),
                                recall_min=min(r["recall"] for r in rows),
                            )
                            for x, rows in v.get("oracle", {}).items()
                        },
                    )
                )
                for n, v in num.items()
            },
            errors=[x[-300:] for x in res["errors"]],
        )
        pathlib.Path(a.summary).write_text(json.dumps(small, separators=(",", ":")))
    r1.log("R3 BENCH DONE errors", len(res["errors"]))


if __name__ == "__main__":
    main()
