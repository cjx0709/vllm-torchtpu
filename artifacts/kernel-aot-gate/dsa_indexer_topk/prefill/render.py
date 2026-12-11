"""Render the Falcon manifest for the kernel-aot-gate of dsa_indexer_topk/prefill (compile only).

  TIL_REPO=<til repo checkout> python3 render.py > manifest.json
  falcon workflow exp submit -f manifest.json --output json

Worker (POSIX sh): fetch vllm-torchtpu @ SHA, unpack the embedded files (task pack incl. the
candidate solution.py @ 2dec7c6, frozen arm0.py, TIL llo_audit.py, the scripts of this
directory), check every SHA-256 plus the framework files, then
  1. cpu_probe.py under JAX_PLATFORMS=cpu (does the incumbent lower/compile without a TPU?)
  2. aot_one.py for {arm0, cand} x {P0, S49, S61, B512, B128, B1000}, one process each.
     P0 and S49 runs set LIBTPU_INIT_ARGS dump flags (--xla_jf_dump_to/--xla_jf_dump_llo_text
     for TC LLO, --xla_sc_dump_bundles_to for SparseCore bundles); a failed dump run is retried
     once without the dump flags and the failure is recorded.
  3. audit_dumps.py (dump inventory + llo_audit.py with --baseline pairing)
Nothing is executed on device: every script only lowers and compiles.
"""
import base64
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TIL = Path(os.environ["TIL_REPO"])  # TIL repo checkout (tools/kernel_aot_gate/llo_audit.py)
FILES = {
    **{f"pack/{p}": REPO / "artifacts/target-breakdown" / p for p in (
        ["kernels/__init__.py", "kernels/dsa_indexer_topk/__init__.py"]
        + [f"kernels/dsa_indexer_topk/prefill/{f}" for f in (
            "__init__.py", "spec.py", "reference.py", "baseline_jnp.py", "solution.py",
            "test_dsa_indexer_topk.py")])},
    **{f"freeze/{f}": REPO / "artifacts/kernel-eval-freeze/dsa_indexer_topk/prefill" / f
       for f in ("arm0.py", "inputs.py", "spec.py", "reference.py")},
    "tools/llo_audit.py": TIL / "tools/kernel_aot_gate/llo_audit.py",
    **{f"gate/{f}": HERE / f for f in ("aot_one.py", "audit_dumps.py", "cpu_probe.py")},
}
IMAGE = "docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0"
CLUSTER = "gke-tpu-train-us-central1-2-prod"
GROUP = "infra/falcon-ai-infra"
SHA = "5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
FW = {f"src/vllm_torchtpu/{p}": h for p, h in {
    "kernels/deepseek_v41/index_selection/glm52_dense.py":
        "d44c886b093b7fa71be4d2fe68453f8526074360a77791facb9d0250a188cfde",
    "kernels/deepseek_v41/index_selection/fp8/dense_logits_v2.py":
        "f3849c3153ee2c296662bb7353712a714b81c110143e71ff8110412955c5d294",
    "kernels/deepseek_v41/index_selection/fp8/cache.py":
        "bc84d23a5b1b844e1a4a76d8630a8edb806a95572216fba700d724348005badd",
    "kernels/deepseek_v41/index_selection/fp8/tuned.py":
        "6498def36e1ed9dd39d8c118dc7e938dce1005dbc65a88bb546eb360fa09aaba",
    "kernels/deepseek_v41/index_selection/block_topk.py":
        "9dd782c0bb16e8c469e8851ea93c8b00fb745d52a020f25c8aad0284a50c33bd",
    "kernels/deepseek_v41/indexer.py":
        "5d2515d672d0ffdce2fe657578d231879e1c4df65c7e40f9f286f92607fd59d3",
    "kernels/deepseek_v4/streamindex_topk/streaming_topk.py":
        "3006b3f92654b0869fd24a9c7f8e2a297f5c6c6c67e787ad21825c7e70997581",
    "kernels/deepseek_v4/streamindex_topk/streamindex_topk.py":
        "58fbe8e4cbd98348dccbc3a84f01134f637816b600687f8914437cdefb95a834",
    "kernels/deepseek_v4/sparsecore_topk.py":
        "5329def90dda7aa4223794c2fd0f669fe69a24350bdd3a282d2281c2c8d63390",
    "layers/adapter/custom_ops/mla_attention_op.py":
        "eb4bc70cb9ff49ab36f4109ebdeaa4f900cebae676c148de73314077af1e0d6a",
    "envs.py": "8e66085ff56a539706e7ff40c575cb4af4020e2d53bab0fdac454920fa72dbd6",
}.items()}
ENV = {"TPU_GLM_DENSE_INDEXER_V2": "1", "TPU_SKIP_MDS_QUERY": "1"}
DUMP = ("--xla_jf_dump_to=/tmp/ag/dump/RUN/llo --xla_jf_dump_llo_text=true "
        "--xla_sc_dump_bundles_to=/tmp/ag/dump/RUN/sc")
DUMP_SHAPES = ("P0", "S49")
SHAPES = ("P0", "S49", "S61", "B512", "B128", "B1000")


def blobs():
    return {n: p.read_bytes() for n, p in FILES.items()}


def bundle(fs):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in fs.items():
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def command():
    fs = blobs()
    hashes = {n: hashlib.sha256(b).hexdigest() for n, b in fs.items()}
    exports = "\n".join(f"export {k}={v}" for k, v in ENV.items())
    runs = []
    for shape in SHAPES:
        for v in ("arm0", "cand"):
            run = f"{v}_{shape}"
            if shape in DUMP_SHAPES:
                flags = DUMP.replace("RUN", run)
                runs.append(f"""mkdir -p /tmp/ag/dump/{run}/llo /tmp/ag/dump/{run}/sc
echo "start {run} $(date -u +%H:%M:%S)"
LIBTPU_INIT_ARGS="{flags}" python3 /tmp/ag/x/gate/aot_one.py --variant {v} --shape {shape} --out "$OUT/aot" > "$OUT/logs/{run}.log" 2>&1
rc=$?
echo "{run}_dump_exit=$rc" >> "$OUT/exit_codes.txt"
if [ "$rc" -ne 0 ]; then
  python3 /tmp/ag/x/gate/aot_one.py --variant {v} --shape {shape} --out "$OUT/aot" --tag nodump > "$OUT/logs/{run}_nodump.log" 2>&1
  echo "{run}_nodump_exit=$?" >> "$OUT/exit_codes.txt"
fi
rm -f /tmp/libtpu_lockfile""")
            else:
                runs.append(f"""echo "start {run} $(date -u +%H:%M:%S)"
python3 /tmp/ag/x/gate/aot_one.py --variant {v} --shape {shape} --out "$OUT/aot" > "$OUT/logs/{run}.log" 2>&1
echo "{run}_exit=$?" >> "$OUT/exit_codes.txt"
rm -f /tmp/libtpu_lockfile""")
    run_block = "\n".join(runs)
    return f"""set -eu
ulimit -c 0
export TMPDIR=/tmp/tpu_logs/tmp PIP_CACHE_DIR=/tmp/tpu_logs/pip-cache
mkdir -p $TMPDIR /tmp/ag/x /tmp/ag/dump
OUT="${{ARTIFACT_LOCAL_DIR:?}}"
mkdir -p "$OUT/logs" "$OUT/aot" "$OUT/bundles"
cd /tmp/ag
python3 - <<'PY'
import io, pathlib, tarfile, time, urllib.request
url = "https://github.com/vllm-project/vllm-torchtpu/archive/{SHA}.tar.gz"
dest = pathlib.Path("/tmp/ag/src")
for attempt in range(5):
    try:
        data = urllib.request.urlopen(url, timeout=120).read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for m in tf.getmembers():
                parts = m.name.split("/", 1)
                if m.isfile() and len(parts) == 2 and parts[1].startswith("src/"):
                    p = dest / parts[1]
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(tf.extractfile(m).read())
        break
    except Exception as e:
        print("download failed", attempt, e, flush=True); time.sleep(3)
else:
    raise SystemExit("tarball download failed")
PY
if [ -d /workspace/vllm-torchtpu/src/vllm_torchtpu ]; then
  rm -rf /workspace/vllm-torchtpu/src/vllm_torchtpu
  cp -a /tmp/ag/src/src/vllm_torchtpu /workspace/vllm-torchtpu/src/vllm_torchtpu
fi
base64 -d > /tmp/ag/x.tgz <<'B64'
{bundle(fs)}
B64
tar -xzf /tmp/ag/x.tgz -C /tmp/ag/x
cp -r /tmp/ag/x/gate /tmp/ag/x/freeze /tmp/ag/x/tools "$OUT/"
cp /tmp/ag/x/pack/kernels/dsa_indexer_topk/prefill/solution.py "$OUT/solution.py"
export PYTHONPATH="/tmp/ag/x/pack:/tmp/ag/x/freeze:/tmp/ag/x/tools:/tmp/ag/src/src:${{PYTHONPATH:-}}"
{exports}
python3 - "$OUT" <<'PY'
import hashlib, importlib.metadata as md, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
want = {json.dumps(hashes)}
got = {{n: hashlib.sha256(pathlib.Path("/tmp/ag/x", n).read_bytes()).hexdigest() for n in want}}
assert got == want, ("embedded file hash mismatch", got, want)
root = pathlib.Path("/tmp/ag/src")
fw_want = {json.dumps(FW)}
fw = {{p: hashlib.sha256((root / p).read_bytes()).hexdigest() if (root / p).is_file() else None for p in fw_want}}
assert fw == fw_want, ("framework hash mismatch", fw)
import vllm_torchtpu
vt = pathlib.Path(vllm_torchtpu.__file__).resolve()
assert str(vt).startswith(("/tmp/ag/src/src/", "/workspace/vllm-torchtpu/src/")), vt
pk = {{}}
for k in ["jax", "jaxlib", "libtpu", "torch", "torch-tpu", "vllm", "numpy", "ml-dtypes"]:
    try: pk[k] = md.version(k)
    except Exception: pk[k] = None
meta = dict(framework_commit="{SHA}", image="{IMAGE}", framework_files_sha256=fw,
            embedded_files_sha256=got, packages=pk, env={json.dumps(ENV)},
            vllm_torchtpu_imported_from=str(vt))
(out / "runtime.json").write_text(json.dumps(meta, indent=1))
print("runtime", json.dumps(meta), flush=True)
PY
set +e
JAX_PLATFORMS=cpu python3 /tmp/ag/x/gate/cpu_probe.py "$OUT/cpu_probe.json" > "$OUT/logs/cpu_probe.log" 2>&1
echo "cpu_probe_exit=$?" >> "$OUT/exit_codes.txt"
rm -f /tmp/libtpu_lockfile
{run_block}
python3 /tmp/ag/x/gate/audit_dumps.py /tmp/ag/dump "$OUT/llo_audit.json" > "$OUT/logs/audit_dumps.log" 2>&1
echo "audit_dumps_exit=$?" >> "$OUT/exit_codes.txt"
cd /tmp/ag/dump && find . -type f | sort > "$OUT/dump_listing.txt"
find . -type f \\( -name '*final_bundles.txt' -o -name '*packed-bundles-post-ra.txt' \\) > /tmp/ag/bundle_list.txt
tar -czf "$OUT/bundles/bundles.tgz" -T /tmp/ag/bundle_list.txt
tar -czf "$OUT/bundles/sc_dumps.tgz" ./*/sc
cat "$OUT/exit_codes.txt"
for f in "$OUT"/logs/*.log; do echo "== $f"; tail -n 12 "$f" | cut -c1-1500; done
set -e
python3 - "$OUT" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
sums = {{str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.json"}}
(out / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1))
PY
echo "AG JOB COMPLETE"
test -s "$OUT/aot/cand_P0.json" || test -s "$OUT/aot/cand_P0_nodump.json"
"""


def manifest(name):
    return {
        "name": name, "exp_type": "TRAINING", "group": GROUP, "cluster_name": CLUSTER,
        "artifact_type": "metrics",
        "tags": ["kernel-aot-gate", "dsa_indexer_topk", "prefill"],
        "role_to_task_spec": {"worker": {
            "command": command(), "replica": 1, "image": IMAGE, "device_count": 8,
            "device_type": "v7x", "device_topo": "2x2x1", "shared_memory_size": "64Gi"}},
    }


if __name__ == "__main__":
    print(json.dumps(manifest("ag-dsa-indexer-prefill-v1"), indent=1))
