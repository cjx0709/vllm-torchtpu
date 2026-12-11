"""kernel-aot-gate driver for mla_sparse_attn_sc_gather/prefill (job side).

Compiles (never executes) each config on the TPU in its own child process so
the LLO/HLO dump flags apply per config and the parent never imports jax
(`/tmp/libtpu_lockfile` rule). The parent then audits the dumps with the
TIL `llo_audit.py` and the compiled HLO text, without importing jax.

  python3 aot.py --out $OUT            # parent: all configs + audit
  python3 aot.py --child CFG --dump D  # child: one compile
"""

import argparse
import collections
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
CONFIGS = ["arm0_target", "cand_target", "cand_single_fresh", "cand_multi_seq_chunked",
           "cand_empty_rows", "cand_page_size_1024_chunk"]
OPS = ("copy", "transpose", "convert", "bitcast-convert", "custom-call", "fusion",
       "dynamic-update-slice", "pad", "slice", "concatenate", "while", "call",
       "reshape", "bitcast", "select", "broadcast")


def child(cfg, dump):
    dump = pathlib.Path(dump)
    for d in ("hlo", "llo", "mosaic"):
        (dump / d).mkdir(parents=True, exist_ok=True)
    os.environ["LIBTPU_INIT_ARGS"] = (
        os.environ.get("LIBTPU_INIT_ARGS", "")
        + f" --xla_jf_dump_to={dump}/llo --xla_jf_dump_hlo_text=true"
        f" --xla_jf_dump_llo_text=true --xla_jf_emit_annotations=true"
        f" --xla_mosaic_dump_to={dump}/mosaic"
        f" --xla_mosaic_enable_llo_source_annotations=true")
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                               + f" --xla_dump_to={dump}/hlo --xla_dump_hlo_as_text=true")
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    sys.path.insert(0, str(HERE / "tb"))
    sys.path.insert(0, str(HERE / "kef"))
    import jax
    import jax.numpy as jnp
    from kernels.mla_sparse_attn_sc_gather.prefill import solution, spec

    sds = jax.ShapeDtypeStruct
    rec = {"config": cfg, "device": jax.devices()[0].device_kind,
           "flags": {"LIBTPU_INIT_ARGS": os.environ["LIBTPU_INIT_ARGS"],
                     "XLA_FLAGS": os.environ["XLA_FLAGS"]}}
    if cfg == "arm0_target":
        import arm0
        structs = list(spec.target_shape_structs())
        nope_spec, rope_spec = arm0.cache_specs()
        structs[4] = sds(tuple(nope_spec.shape), jnp.uint32)
        structs[5] = sds(tuple(rope_spec.shape), jnp.uint32)
        mesh = arm0.make_mesh(jax.devices()[0])
        fn = arm0.make_arm0(mesh, nope_spec, rope_spec,
                            spec.TARGET_SM_SCALE, spec.TARGET_K_SCALE)
    else:
        name = cfg[len("cand_"):]
        if name == "target":
            structs = list(spec.target_shape_structs())
            sm, ks = spec.TARGET_SM_SCALE, spec.TARGET_K_SCALE
        else:
            args = spec.as_args(spec.make_case(spec.cases[name]))
            structs = [sds(a.shape, a.dtype) for a in args[:-2]]
            sm, ks = args[-2], args[-1]
        f = getattr(solution, spec.ENTRYPOINT)
        fn = lambda *a: f(*a, sm, ks)  # noqa: E731
    rec["input_avals"] = [[list(s.shape), str(s.dtype)] for s in structs]
    t0 = time.perf_counter()
    lowered = jax.jit(fn).lower(*structs)
    t1 = time.perf_counter()
    comp = lowered.compile()
    rec["lower_s"], rec["compile_s"] = t1 - t0, time.perf_counter() - t1
    rec["out_avals"] = [[list(x.shape), str(x.dtype)] for x in jax.tree.leaves(comp.out_info)]
    try:
        ma = comp.memory_analysis()
        rec["memory_analysis"] = {k: getattr(ma, k) for k in dir(ma)
                                  if k.endswith("_in_bytes") and not k.startswith("_")}
    except Exception as e:  # noqa: BLE001
        rec["memory_analysis"] = {"error": repr(e)}
    (dump / "compiled_hlo.txt").write_text(comp.as_text())
    (dump / "lowered.mlir").write_text(lowered.as_text())
    (dump / "child.json").write_text(json.dumps(rec, indent=2))
    print("CHILD_OK", cfg, json.dumps({k: rec[k] for k in ("lower_s", "compile_s", "out_avals")}),
          flush=True)


_OPC = re.compile(r"(?<![\w.%])([a-z][a-z0-9-]*)\(")


def _opcode(line):
    rhs = line.split("=", 1)[1]
    rhs = re.sub(r"/\*.*?\*/", "", rhs)
    m = _OPC.search(rhs)
    return m.group(1) if m else "?"


def entry_audit(hlo_text):
    lines = hlo_text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("ENTRY"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("}"))
    counts = collections.Counter()
    detail = []
    for l in lines[start + 1:end]:
        if "=" not in l:
            continue
        op = _opcode(l)
        counts[op] += 1
        if op in ("copy", "transpose", "convert", "bitcast-convert", "custom-call",
                  "fusion", "pad", "slice", "concatenate", "dynamic-update-slice",
                  "while", "call", "select", "broadcast"):
            name = l.split("=", 1)[0].strip().replace("ROOT ", "")
            shape = l.split("=", 1)[1].strip().split(" ")[0][:120]
            kind = re.search(r"kind=(k\w+)", l)
            tgt = re.search(r'custom_call_target="([^"]+)"', l)
            opn = re.search(r'op_name="([^"]+)"', l)
            calls = re.search(r"calls=(%[\w.\-]+)", l)
            detail.append({"name": name, "op": op, "shape": shape,
                           "kind": kind.group(1) if kind else None,
                           "target": tgt.group(1) if tgt else None,
                           "calls": calls.group(1) if calls else None,
                           "op_name": opn.group(1)[-220:] if opn else None})
    module = collections.Counter()
    for l in lines:
        if re.match(r"\s+(ROOT )?%\S+ = ", l):
            module[_opcode(l)] += 1
    kernels = {k: hlo_text.count(k) for k in (
        "sc_native_sc_gather", "MLA-sparsecore", "scatter_nope_sparsecore_cache",
        "scatter_rope_sparsecore_cache", "tpu_custom_call")}
    vmem = sorted(set(int(x) for x in re.findall(r'vmem_limit_bytes\\?"?\s*[:=]\s*(\d+)', hlo_text)))
    return {"entry_counts": {k: counts.get(k, 0) for k in OPS},
            "entry_counts_all": dict(counts),
            "entry_detail": detail,
            "module_counts": {k: module.get(k, 0) for k in OPS},
            "substring_counts": kernels,
            "vmem_limit_bytes_values": vmem}


def _strip_id(p):
    return re.sub(r"^\d+-", "", p.name)


def llo_audit_all(cand_dir, base_dir, out):
    sys.path.insert(0, str(HERE / "til"))
    import llo_audit
    cand = sorted(cand_dir.rglob("*-final_bundles.txt"))
    base = sorted(base_dir.rglob("*-final_bundles.txt")) if base_dir else []
    by_name = collections.defaultdict(list)
    for b in base:
        by_name[_strip_id(b)].append(b)
    rows, used = [], collections.Counter()
    for c in cand:
        n = _strip_id(c)
        bl = by_name.get(n, [])
        b = bl[used[n]] if used[n] < len(bl) else None
        used[n] += 1
        rep = llo_audit.audit_llo_files(c, baseline_path=b).to_dict()
        prof = rep.get("candidate") or rep.get("profile") or {}
        rows.append({
            "file": n, "baseline": _strip_id(b) if b else None,
            "bundles_total": prof.get("bundles_total"),
            "spill_total": prof.get("spill_total"),
            "steady_spill_total": prof.get("steady_spill_total"),
            "vmem_to_vmem_dma_count": prof.get("vmem_to_vmem_dma_count"),
            "shalt_err_count": prof.get("shalt_err_count"),
            "dma_ops": prof.get("dma_ops"), "mxu_ops": prof.get("mxu_ops"),
            "hard_redlines": [h.get("rule") or h.get("code") for h in rep.get("hard_redlines", [])],
            "advisories": [a.get("rule") or a.get("code") for a in rep.get("advisories", [])],
            "gate_passed": rep.get("gate_passed"),
        })
        (out / "llo_audit").mkdir(parents=True, exist_ok=True)
        (out / "llo_audit" / (n + ".json")).write_text(json.dumps(rep, indent=1))
    return rows


def vmem_evidence(dump):
    """Lines mentioning VMEM sizes in LLO/mosaic text dumps (raw evidence)."""
    hits = []
    pat = re.compile(r"(?i)(vmem[^\n]{0,40}(size|bytes|usage|limit|capacity)[^\n]{0,80})")
    for p in sorted(dump.rglob("*")):
        if not p.is_file() or p.stat().st_size > 64 << 20:
            continue
        if not any(s in p.name for s in ("memory", "vmem", "alloc", "final_bundles", "post-ra",
                                         "buffer", "scoped", "mosaic")):
            continue
        try:
            for m in pat.finditer(p.read_text(errors="replace")):
                hits.append(f"{p.relative_to(dump)}: {m.group(1)[:160]}")
                if len(hits) > 400:
                    return hits
        except Exception:  # noqa: BLE001
            pass
    return hits


def parent(out):
    out = pathlib.Path(out)
    work = pathlib.Path("/tmp/kaot/dumps")
    res = {"configs": {}}
    for cfg in CONFIGS:
        d = work / cfg
        t0 = time.time()
        p = subprocess.run([sys.executable, "-u", __file__, "--child", cfg, "--dump", str(d)],
                           capture_output=True, text=True)
        (out / f"{cfg}.child.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
        r = {"rc": p.returncode, "wall_s": time.time() - t0}
        if p.returncode == 0:
            r.update(json.loads((d / "child.json").read_text()))
            r["hlo"] = entry_audit((d / "compiled_hlo.txt").read_text())
            files = [x for x in d.rglob("*") if x.is_file()]
            r["dump_files"] = len(files)
            r["final_bundles_files"] = len(list(d.rglob("*-final_bundles.txt")))
            r["dump_bytes"] = sum(x.stat().st_size for x in files)
        else:
            r["stderr_tail"] = p.stderr[-4000:]
        res["configs"][cfg] = r
        print("CONFIG", cfg, "rc", p.returncode, json.dumps({k: r.get(k) for k in (
            "compile_s", "out_avals", "final_bundles_files")}), flush=True)
        if r.get("hlo"):
            print("ENTRY", cfg, json.dumps(r["hlo"]["entry_counts"]), flush=True)
    (out / "aot_result.json").write_text(json.dumps(res, indent=1))
    for cfg in CONFIGS:
        subprocess.run(["tar", "-czf", str(out / f"dump_{cfg}.tgz"), "-C", str(work), cfg])
    print("DUMPS_PACKED", flush=True)
    for cfg in CONFIGS:
        r = res["configs"][cfg]
        print("MEM", cfg, json.dumps(r.get("memory_analysis")), flush=True)
        names = sorted({re.sub(r"^\d+-", "", x.name) for x in (work / cfg).rglob("*-final_bundles.txt")})
        print("BUNDLE_FILES", cfg, len(names), json.dumps(names)[:3000], flush=True)
    if all(res["configs"][c]["rc"] == 0 for c in ("arm0_target", "cand_target")):
        a = res["configs"]["arm0_target"]["hlo"]["entry_detail"]
        c = res["configs"]["cand_target"]["hlo"]["entry_detail"]
        def sig(d):
            on = (d["op_name"] or "").split("/")
            return (d["op"], d["kind"], d["target"], "/".join(on[-3:]))
        ca, cc = collections.Counter(map(sig, a)), collections.Counter(map(sig, c))
        for k in sorted(set(ca) | set(cc), key=str):
            if ca[k] != cc[k]:
                print("ENTRY_DIFF", json.dumps({"sig": k, "arm0": ca[k], "cand": cc[k]}), flush=True)
        for d in c:
            if sig(d) not in ca or cc[sig(d)] != ca[sig(d)]:
                print("CAND_OP", json.dumps(d)[:700], flush=True)
        print("SUBSTR", json.dumps({k: res["configs"][k]["hlo"]["substring_counts"]
                                    for k in CONFIGS if res["configs"][k].get("hlo")}), flush=True)
    steps = [("llo_target", "cand_target", "arm0_target", "cand_vs_arm0"),
             ("llo_arm0_target", "arm0_target", None, "arm0")]
    steps += [(f"llo_{c}", c, None, c) for c in CONFIGS[2:]]
    for key, cdir, bdir, sub in steps:
        if res["configs"][cdir]["rc"] != 0:
            continue
        try:
            res[key] = llo_audit_all(work / cdir, (work / bdir) if bdir else None, out / sub)
        except Exception as e:  # noqa: BLE001
            res[key] = {"error": repr(e)}
    try:
        res["vmem_evidence_cand_target"] = vmem_evidence(work / "cand_target")
        res["vmem_evidence_arm0_target"] = vmem_evidence(work / "arm0_target")
    except Exception as e:  # noqa: BLE001
        res["vmem_evidence_error"] = repr(e)
    (out / "aot_result.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k.startswith("llo_") and isinstance(v, list):
            agg = {"files": len(v), "bundles": sum(x["bundles_total"] or 0 for x in v),
                   "spill": sum(x["spill_total"] or 0 for x in v),
                   "v2v_dma": sum(x["vmem_to_vmem_dma_count"] or 0 for x in v),
                   "hard": sorted({h for x in v for h in x["hard_redlines"] if h}),
                   "adv": dict(collections.Counter(a for x in v for a in x["advisories"] if a))}
            print("LLO", k, json.dumps(agg), flush=True)
            for x in v:
                if x["hard_redlines"] or x["spill_total"]:
                    print("LLO_FILE", k, json.dumps(x), flush=True)
            top = sorted(v, key=lambda x: -(x["bundles_total"] or 0))[:8]
            print("LLO_TOP", k, json.dumps([(x["file"], x["bundles_total"]) for x in top]), flush=True)
        elif k.startswith("llo_"):
            print("LLO_ERR", k, json.dumps(v), flush=True)
    for k in ("vmem_evidence_cand_target", "vmem_evidence_arm0_target"):
        ev = res.get(k) or []
        print("VMEM_EV", k, len(ev), flush=True)
        for line in ev[:25]:
            print("VMEM_LINE", k, line, flush=True)
    print("AOT_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--child")
    ap.add_argument("--dump")
    a = ap.parse_args()
    if a.child:
        child(a.child, a.dump)
    else:
        parent(a.out)
