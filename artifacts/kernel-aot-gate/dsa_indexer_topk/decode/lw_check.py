"""LOCAL_WINDOW HLO-hash check for Arm 0 at the target shape (compile only, never executed).

  python3 lw_check.py OUT_DIR

Lowers + compiles Arm 0 three times in ONE process, in the order the freeze bench used
(env unset, then 49152) plus a repeat with 49152, and saves the three optimized HLO texts.
The freeze recorded "hash differs" for (unset vs 49152); the repeat separates an env effect
from in-process compile-order differences (identifier counters, kernel names, ...).
"""
import difflib
import hashlib
import json
import os
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
import vllm_torchtpu  # noqa: F401
import arm0
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

T, S, pps, ps, npl = 48, 8, 512, 1024, 352
mesh = arm0.make_mesh(jax.devices()[:2])
rep, sh = NamedSharding(mesh, P()), NamedSharding(mesh, P(arm0.DCP_AXIS))
args = [jax.ShapeDtypeStruct((T, 32, 128), jnp.float8_e4m3fn, sharding=rep),
        jax.ShapeDtypeStruct((T, 32), jnp.float32, sharding=rep),
        jax.ShapeDtypeStruct((2 * npl, 33, 4, ps), jnp.uint8, sharding=sh),
        jax.ShapeDtypeStruct((S,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((S * pps,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((S + 1,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=rep)]
strip = lambda s: re.sub(r"^HloModule [^\n]*\n", "", s)
texts = {}
for label, val in (("unset", None), ("w49152", "49152"), ("w49152_repeat", "49152")):
    if val is None:
        os.environ.pop("TPU_DCP_INDEXER_LOCAL_WINDOW", None)
    else:
        os.environ["TPU_DCP_INDEXER_LOCAL_WINDOW"] = val
    from vllm_torchtpu import envs
    f, kw = arm0.arm0(mesh, T)
    hlo = jax.jit(f).lower(*args).compile().as_text()
    texts[label] = hlo
    (out / f"lw_{label}.optimized_hlo.txt").write_text(hlo)

res = {"sha256_no_header": {k: hashlib.sha256(strip(v).encode()).hexdigest() for k, v in texts.items()},
       "envs_reads_local_window": None}
try:
    from vllm_torchtpu import envs
    os.environ.pop("TPU_DCP_INDEXER_LOCAL_WINDOW", None)
    a = envs.TPU_DCP_INDEXER_LOCAL_WINDOW
    os.environ["TPU_DCP_INDEXER_LOCAL_WINDOW"] = "49152"
    b = envs.TPU_DCP_INDEXER_LOCAL_WINDOW
    res["envs_reads_local_window"] = {"unset": a, "set": b}
except Exception as e:
    res["envs_reads_local_window"] = repr(e)


def diff(a, b, n=60):
    d = list(difflib.unified_diff(strip(texts[a]).splitlines(), strip(texts[b]).splitlines(),
                                  lineterm="", n=0))
    changed = [l for l in d if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    return {"changed_lines": len(changed), "first": [l[:400] for l in changed[:n]]}


res["diff_unset_vs_w49152"] = diff("unset", "w49152")
res["diff_w49152_vs_repeat"] = diff("w49152", "w49152_repeat")
res["diff_unset_vs_repeat"] = diff("unset", "w49152_repeat")
(out / "lw_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: (v if not k.startswith("diff") else v["changed_lines"]) for k, v in res.items()}))
