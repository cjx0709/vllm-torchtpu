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
"""Round-3 decode bitwise probe (not for merge, untimed).

Runs the frozen decode bench's production DCP2 call (arm0.arm0, T=48) once per
input distribution with the framework on PYTHONPATH and writes the SHA-256 of
the merged top-k ids, so two framework commits can be compared bitwise.

  python r3_decode.py --out FILE.json
"""

import argparse
import hashlib
import json
import os
import re
import time

os.environ.setdefault("TPU_DCP_INDEXER_LOCAL_WINDOW", "49152")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import arm0
    import inputs
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    devs = jax.devices()
    mesh = arm0.make_mesh(devs[:2])
    rep = NamedSharding(mesh, P())
    dcp = NamedSharding(mesh, P(arm0.DCP_AXIS))

    def put(case):
        q, w, cache, sl, pi, cu, dist = inputs.global_arrays(case)
        return (
            jax.device_put(jnp.asarray(q), rep),
            jax.device_put(jnp.asarray(w), rep),
            jax.device_put(jnp.asarray(cache), dcp),
            jax.device_put(jnp.asarray(sl), rep),
            jax.device_put(jnp.asarray(pi), rep),
            jax.device_put(jnp.asarray(cu), rep),
            jax.device_put(jnp.asarray(dist), rep),
        )

    base = inputs.make("gaussian")
    t = base["q"].shape[0]
    f, kw = arm0.arm0(mesh, t)
    res = dict(tokens=t, kwargs={k: str(v) for k, v in kw.items()}, outputs={})
    arrs = put(base)
    t0 = time.perf_counter()
    compiled = jax.jit(f).lower(*arrs).compile()
    res["compile_s"] = time.perf_counter() - t0
    hlo = compiled.as_text()
    body = re.sub(r", metadata=\{[^}]*\}", "", hlo)
    body = re.sub(r"^HloModule [^\n]*\n", "", body)
    res["hlo_sha256_no_metadata"] = hashlib.sha256(body.encode()).hexdigest()
    res["custom_calls"] = len(re.findall(r"custom-call\(", hlo))
    for name in inputs.DISTRIBUTIONS:
        case = base if name == "gaussian" else inputs.make(name)
        out = np.asarray(compiled(*(arrs if name == "gaussian" else put(case))))
        res["outputs"][name] = dict(
            shape=list(out.shape),
            sha256=hashlib.sha256(out.tobytes()).hexdigest(),
            valid=int((out >= 0).sum()),
        )
        print(name, res["outputs"][name], flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("R3_DECODE_DONE", flush=True)


if __name__ == "__main__":
    main()
