"""Compile (never execute) one (variant, shape) of mla_sparse_attn_sc_gather/decode on TPU7x.

  python3 aot_one.py --variant arm0|cand|candabi --shape F|TP|B12|K1024 --out DIR

Run one process per call: LIBTPU_INIT_ARGS (LLO/SC dump dirs) is read once at backend init.
vllm_torchtpu is imported before jax starts a backend so env_override appends the framework's
libtpu defaults, as in Arm 0 / kernel-initial.

Variants
  arm0     frozen Arm 0 (kernel-eval-freeze arm0.py make_arm0): the public
           `sparse_mla_attention_dcp` (jit(shard_map(_local))) on a (1, 2) ("dcp_lane", "dcp")
           mesh over the 2 TensorCores of one chip; global-form inputs (caches [2P, ...] u32 and
           local_topk_indices [2T, K] sharded over "dcp", the rest replicated).
  cand     candidate commit d03b4c9 solution.py `_incumbent` -- the production `_local` path --
           with the native uint32 SparseCore caches of spec shape on one TC. The ABI layout glue
           (`_pack` / `_unpack`) and the spec derivation from the logical cache shape are
           replaced by identities / the given specs, because production keeps the caches in
           u32 and the timed region excludes the whole-cache re-layout. dcp_rank is a traced
           int32 parameter.
  candabi  the candidate ABI entry `solution.mla_sparse_attn_sc_gather` as shipped (logical
           fp8 caches, pack/unpack included), single TC. Recorded for the glue cost only.
  arm0 and cand donate both caches (production updates them in place inside the model jit);
  candabi is the shipped jit without donation.

Shapes (H=64, page_size=1024, dcp 2, interleave 4)
  F      frozen eval shape: T=48 (8 seq x 6 MTP5), K=2048, 1060 pages/rank, PPS=512, S=8
  TP     task-pack target: T=48, K=2048, 352 pages/rank, PPS=44, S=8
  B12    boundary decode bucket: T=12 (e.g. 2 seq x 6), K=2048, frozen page geometry
  K1024  boundary top-k width: T=48, K=1024, frozen page geometry
"""
import argparse
import functools
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

SHAPES = {
    "F": dict(T=48, K=2048, P=1060, PPS=512, S=8, sm_scale=1 / 16, k_scale=1.0),
    "TP": dict(T=48, K=2048, P=352, PPS=44, S=8, sm_scale=1 / 16, k_scale=1.0),
    "B12": dict(T=12, K=2048, P=1060, PPS=512, S=8, sm_scale=1 / 16, k_scale=1.0),
    "K1024": dict(T=48, K=1024, P=1060, PPS=512, S=8, sm_scale=1 / 16, k_scale=1.0),
}
H, LKV, ROPE, PAGE, DCP, IL = 64, 512, 64, 1024, 2, 4
COLLECTIVES = ("all-gather", "all-to-all", "all-reduce", "collective-permute", "reduce-scatter")
GLUE = ("copy", "copy-start", "copy-done", "transpose", "convert", "bitcast-convert", "bitcast",
        "reshape", "broadcast", "dynamic-slice", "dynamic-update-slice", "slice", "concatenate",
        "pad", "select", "fusion", "custom-call", "while", "conditional", "call", "async-start",
        "async-done", "call-start", "call-done")


def computations(txt):
    out, name, buf = {}, None, []
    for line in txt.splitlines():
        m = re.match(r"^(ENTRY\s+)?(%?[\w.\-]+)\s.*\{\s*$", line)
        if m and not line.startswith(" "):
            name, buf = ("ENTRY" if m.group(1) else m.group(2)), []
            continue
        if line.startswith("}") and name is not None:
            out[name] = "\n".join(buf)
            name = None
            continue
        if name is not None:
            buf.append(line)
    return out


def op_counts(body):
    ops = {}
    for m in re.finditer(r"=\s*(?:\([^=]*?\)|[^\s=]+)\s+([a-z][a-z0-9\-]*)\(", body):
        ops[m.group(1)] = ops.get(m.group(1), 0) + 1
    return ops


def custom_calls(txt):
    calls = []
    for line in txt.splitlines():
        if "custom_call_target=" not in line:
            continue
        m = re.match(r"\s*(?:ROOT\s+)?(%?[\w.\-]+)\s*=\s*(.*?)\s+custom-call\(", line)
        tgt = re.search(r'custom_call_target="([^"]+)"', line)
        kn = re.search(r'kernel_name\\?"?\s*[:=]\s*\\?"([A-Za-z0-9_.\-]+)', line)
        vm = re.search(r'vmem_limit_bytes\\?"?\s*[:=]\s*\\?"?(\d+)', line)
        sc = re.search(r"used_scoped_memory_configs=\{([^}]*)\}", line)
        calls.append(dict(name=m.group(1) if m else None, result=(m.group(2)[:240] if m else None),
                          target=tgt.group(1) if tgt else None,
                          kernel_name=kn.group(1) if kn else None,
                          vmem_limit_bytes=int(vm.group(1)) if vm else None,
                          used_scoped_memory=(sc.group(1)[:400] if sc else None)))
    return calls


def audit_hlo(txt):
    comps = computations(txt)
    entry = comps.get("ENTRY", "")
    eops = op_counts(entry)
    allops = op_counts(txt)
    lines = [l.strip() for l in entry.splitlines() if l.strip()]
    return {
        "entry_op_counts": dict(sorted(eops.items())),
        "entry_glue": {g: eops.get(g, 0) for g in GLUE},
        "entry_collectives": {c: eops.get(c, 0) + eops.get(c + "-start", 0) for c in COLLECTIVES},
        "all_op_counts": {g: allops.get(g, 0) for g in GLUE + COLLECTIVES},
        "custom_calls": custom_calls(txt),
        "kernel_tokens": {t: len(re.findall(re.escape(t), txt)) for t in (
            "MLA-sparsecore", "native_sc_gather", "scatter_nope", "scatter_rope",
            "gather_page_ids", "prepare_gather")},
        "used_scoped_memory_configs": sorted(set(re.findall(
            r"used_scoped_memory_configs=\{([^}]*)\}", txt)))[:20],
        "entry_params": [l[:300] for l in lines if " parameter(" in l],
        "entry_root": [l[:400] for l in lines if l.startswith("ROOT")],
        "entry_lines": [l[:240] for l in lines][:300],
        "num_computations": len(comps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=("arm0", "cand", "candabi"))
    ap.add_argument("--shape", required=True, choices=tuple(SHAPES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.variant}_{a.shape}"
    c = SHAPES[a.shape]
    res = dict(variant=a.variant, shape=a.shape, cfg=c,
               libtpu_init_args_before_import=os.environ.get("LIBTPU_INIT_ARGS", ""))

    import vllm_torchtpu  # noqa: F401  (env_override before backend init)
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding

    import arm0 as A
    from kernels.mla_sparse_attn_sc_gather.decode import solution as S

    res["libtpu_init_args_effective"] = os.environ.get("LIBTPU_INIT_ARGS", "")
    res["jax"] = jax.__version__
    info = pltpu.get_tpu_info()
    res["tpu_info"] = dict(
        generation=info.generation, vmem_capacity_bytes=getattr(info, "vmem_capacity_bytes", None),
        sc_vmem_capacity_bytes=getattr(info.sparse_core, "vmem_capacity_bytes", None)
        if info.sparse_core else None)

    T, K, Pg, PPS, Sq = c["T"], c["K"], c["P"], c["PPS"], c["S"]
    nspec, rspec = S._cache_specs(Pg, PAGE, LKV, ROPE)
    res["specs"] = dict(nope=[list(nspec.shape), str(nspec.jax_dtype), nspec.layout.value],
                        rope=[list(rspec.shape), str(rspec.jax_dtype), rspec.layout.value])
    bf16, fp8, i32, u32 = jnp.bfloat16, jnp.float8_e4m3fn, jnp.int32, jnp.uint32

    if a.variant == "arm0":
        devs = A.pick_dcp_devices()
        mesh = A.make_mesh(devs)
        res["devices"] = [dict(id=d.id, coords=list(getattr(d, "coords", [])),
                               core=getattr(d, "core_on_chip", None)) for d in devs]
        rep, dsh = NamedSharding(mesh, P()), NamedSharding(mesh, P("dcp"))
        sds = lambda shp, dt, s=rep: jax.ShapeDtypeStruct(shp, dt, sharding=s)
        args = [sds((T, H, LKV), bf16), sds((T, H, ROPE), bf16), sds((T, LKV), fp8),
                sds((T, ROPE), fp8), sds((DCP * nspec.shape[0],) + tuple(nspec.shape[1:]), u32, dsh),
                sds((DCP * rspec.shape[0],) + tuple(rspec.shape[1:]), u32, dsh),
                sds((DCP * T, K), i32, dsh), sds((Sq,), i32), sds((Sq * PPS,), i32),
                sds((Sq + 1,), i32), sds((3,), i32)]
        fn = jax.jit(A.make_arm0(mesh, nspec, rspec, c["sm_scale"], c["k_scale"]),
                     donate_argnums=(4, 5))
    else:
        dev = jax.devices()[0]
        res["devices"] = [dict(id=dev.id, coords=list(getattr(dev, "coords", [])),
                               core=getattr(dev, "core_on_chip", None))]
        sh = SingleDeviceSharding(dev)
        sds = lambda shp, dt: jax.ShapeDtypeStruct(shp, dt, sharding=sh)
        head = [sds((T, H, LKV), bf16), sds((T, H, ROPE), bf16), sds((T, LKV), fp8),
                sds((T, ROPE), fp8)]
        tail = [sds((T, K), i32), sds((Sq,), i32), sds((Sq * PPS,), i32), sds((Sq + 1,), i32),
                sds((3,), i32), sds((), i32)]
        if a.variant == "cand":
            args = head + [sds(tuple(nspec.shape), u32), sds(tuple(rspec.shape), u32)] + tail
            # Production layout: identities for the ABI re-layout, specs given directly.
            S._pack = lambda cache, spec: cache
            S._unpack = lambda words, spec, like: words
            S._cache_specs = lambda *_: (nspec, rspec)
            fn = jax.jit(functools.partial(S._incumbent, sm_scale=c["sm_scale"],
                                           k_scale=c["k_scale"], dcp_size=DCP,
                                           interleave_size=IL), donate_argnums=(4, 5))
        else:
            args = head + [sds((Pg, PAGE, LKV), fp8), sds((Pg, PAGE, ROPE), fp8)] + tail
            fn = jax.jit(lambda *x: S.mla_sparse_attn_sc_gather(
                *x, c["sm_scale"], c["k_scale"], DCP, IL))
            res["use_incumbent_static"] = bool(S.use_incumbent(
                args[4], args[5], args[6], dcp_size=DCP, interleave_size=IL))
    res["inputs"] = [[list(x.shape), str(x.dtype)] for x in args]

    try:
        t0 = time.perf_counter()
        lowered = fn.lower(*args)
        res["lower_s"] = time.perf_counter() - t0
        stable = lowered.as_text()
        (out / f"{stem}.stablehlo.mlir.txt").write_text(stable)
        res["stablehlo_sha256"] = hashlib.sha256(stable.encode()).hexdigest()
        t0 = time.perf_counter()
        compiled = lowered.compile()
        res["compile_s"] = time.perf_counter() - t0
    except Exception as e:  # recorded; the gate decides
        res["error"] = "".join(traceback.format_exception_only(type(e), e))[-4000:]
        res["traceback"] = traceback.format_exc()[-8000:]
        (out / f"{stem}.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(dict(variant=a.variant, shape=a.shape, error=res["error"][-600:])),
              flush=True)
        return 3
    if a.variant == "candabi":
        res["path"] = S.LAST_PATH[0]
    hlo = compiled.as_text()
    (out / f"{stem}.optimized_hlo.txt").write_text(hlo)
    res["optimized_hlo_sha256"] = hashlib.sha256(hlo.encode()).hexdigest()
    try:
        outs = jax.tree.leaves(jax.eval_shape(fn, *args))
    except Exception as e:  # noqa: BLE001
        outs, res["eval_shape_error"] = [], repr(e)
    res["outputs"] = [[list(o.shape), str(o.dtype)] for o in outs]
    try:
        ma = compiled.memory_analysis()
        res["memory_analysis"] = {k: int(getattr(ma, k)) for k in dir(ma)
                                  if k.endswith("_in_bytes") and not k.startswith("_")}
    except Exception as e:
        res["memory_analysis_error"] = repr(e)
    res["hlo_audit"] = audit_hlo(hlo)
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res.get(k) for k in ("variant", "shape", "lower_s", "compile_s",
                                              "outputs", "path", "optimized_hlo_sha256")},
                     default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
