"""Render the Falcon manifest for the kernel-aot-gate of dsa_indexer_topk/decode (compile only).

  TIL_REPO=<til repo checkout> python3 render.py > manifest.json && falcon workflow exp submit -f manifest.json --output json

Worker (POSIX sh): fetch vllm-torchtpu @ SHA, unpack the embedded files (task pack incl. the
candidate solution.py, frozen arm0.py, TIL llo_audit.py, the scripts of this directory), check
every SHA-256 plus the framework files, then
  1. cpu_probe.py under JAX_PLATFORMS=cpu (does the incumbent lower/compile without a TPU?)
  2. aot_one.py for {arm0, cand_pack, cand_prod} x {S0, S1, S2}, one process each; S0 runs set
     LIBTPU_INIT_ARGS dump flags (--xla_jf_dump_to/--xla_jf_dump_llo_text for TC LLO,
     --xla_sc_dump_bundles_to for SparseCore bundles); if a dump run fails it is retried once
     without the dump flags and the failure is recorded.
  3. lw_check.py (Arm 0 HLO with TPU_DCP_INDEXER_LOCAL_WINDOW unset / 49152 / 49152 again)
  4. audit_dumps.py (dump inventory + llo_audit.py with --baseline pairing)
Nothing is executed on device: every script only lowers and compiles.
"""
import base64
import hashlib
import io
import os
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TIL = Path(os.environ["TIL_REPO"])  # TIL repo checkout (tools/kernel_aot_gate/llo_audit.py)
FILES = {
    **{f"pack/{p}": REPO / "artifacts/target-breakdown" / p for p in (
        ["kernels/__init__.py", "kernels/dsa_indexer_topk/__init__.py"]
        + [f"kernels/dsa_indexer_topk/decode/{f}" for f in (
            "__init__.py", "spec.py", "reference.py", "baseline_jnp.py", "solution.py",
            "test_dsa_indexer_topk.py")])},
    "freeze/arm0.py": REPO / "artifacts/kernel-eval-freeze/dsa_indexer_topk/decode/arm0.py",
    "tools/llo_audit.py": TIL / "tools/kernel_aot_gate/llo_audit.py",
    **{f"gate/{f}": HERE / f for f in ("aot_one.py", "lw_check.py", "audit_dumps.py",
                                       "cpu_probe.py")},
}
IMAGE = "docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0"
CLUSTER = "gke-tpu-train-us-central1-2-prod"
GROUP = "infra/falcon-ai-infra"
SHA = "5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
FW = {
    "src/vllm_torchtpu/kernels/deepseek_v41/index_selection/glm52_dense.py":
        "d44c886b093b7fa71be4d2fe68453f8526074360a77791facb9d0250a188cfde",
    "src/vllm_torchtpu/kernels/deepseek_v41/index_selection/block_topk.py":
        "9dd782c0bb16e8c469e8851ea93c8b00fb745d52a020f25c8aad0284a50c33bd",
    "src/vllm_torchtpu/kernels/deepseek_v4/sparsecore_topk.py":
        "5329def90dda7aa4223794c2fd0f669fe69a24350bdd3a282d2281c2c8d63390",
    "src/vllm_torchtpu/kernels/deepseek_v41/index_selection/fp8/dense_logits_v2.py":
        "f3849c3153ee2c296662bb7353712a714b81c110143e71ff8110412955c5d294",
    "src/vllm_torchtpu/kernels/deepseek_v41/index_selection/fp8/cache.py":
        "bc84d23a5b1b844e1a4a76d8630a8edb806a95572216fba700d724348005badd",
    "src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/streamindex_topk.py":
        "58fbe8e4cbd98348dccbc3a84f01134f637816b600687f8914437cdefb95a834",
    "src/vllm_torchtpu/layers/adapter/custom_ops/mla_attention_op.py":
        "eb4bc70cb9ff49ab36f4109ebdeaa4f900cebae676c148de73314077af1e0d6a",
}
ENV = {"TPU_DCP_INDEXER_LOCAL_WINDOW": "49152", "TPU_GLM_DENSE_INDEXER_V2": "1",
       "TPU_SKIP_MDS_QUERY": "1"}
DUMP = ("--xla_jf_dump_to=/tmp/ag/dump/RUN/llo --xla_jf_dump_llo_text=true "
        "--xla_sc_dump_bundles_to=/tmp/ag/dump/RUN/sc")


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
    for shape in ("S0", "S1", "S2"):
        for v in ("arm0", "cand_pack", "cand_prod"):
            run = f"{v}_{shape}"
            if shape == "S0":
                flags = DUMP.replace("RUN", run)
                runs.append(f"""mkdir -p /tmp/ag/dump/{run}/llo /tmp/ag/dump/{run}/sc
LIBTPU_INIT_ARGS="{flags}" python3 /tmp/ag/x/gate/aot_one.py --variant {v} --shape {shape} --out "$OUT/aot" > "$OUT/logs/{run}.log" 2>&1
rc=$?
echo "{run}_dump_exit=$rc" >> "$OUT/exit_codes.txt"
if [ "$rc" -ne 0 ]; then
  python3 /tmp/ag/x/gate/aot_one.py --variant {v} --shape {shape} --out "$OUT/aot" --tag nodump > "$OUT/logs/{run}_nodump.log" 2>&1
  echo "{run}_nodump_exit=$?" >> "$OUT/exit_codes.txt"
fi
rm -f /tmp/libtpu_lockfile""")
            else:
                runs.append(f"""python3 /tmp/ag/x/gate/aot_one.py --variant {v} --shape {shape} --out "$OUT/aot" > "$OUT/logs/{run}.log" 2>&1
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
base64 -d > /tmp/ag/x.tgz <<'B64'
{bundle(fs)}
B64
tar -xzf /tmp/ag/x.tgz -C /tmp/ag/x
cp -r /tmp/ag/x/gate /tmp/ag/x/freeze /tmp/ag/x/tools "$OUT/"
cp /tmp/ag/x/pack/kernels/dsa_indexer_topk/decode/solution.py "$OUT/solution.py"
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
pk = {{}}
for k in ["jax", "jaxlib", "libtpu", "torch", "torch-tpu", "vllm", "numpy", "ml-dtypes"]:
    try: pk[k] = md.version(k)
    except Exception: pk[k] = None
meta = dict(framework_commit="{SHA}", image="{IMAGE}", framework_files_sha256=fw,
            embedded_files_sha256=got, packages=pk, env={json.dumps(ENV)})
(out / "runtime.json").write_text(json.dumps(meta, indent=1))
print("runtime", json.dumps(meta), flush=True)
PY
set +e
JAX_PLATFORMS=cpu python3 /tmp/ag/x/gate/cpu_probe.py "$OUT/cpu_probe.json" > "$OUT/logs/cpu_probe.log" 2>&1
echo "cpu_probe_exit=$?" >> "$OUT/exit_codes.txt"
rm -f /tmp/libtpu_lockfile
{run_block}
python3 /tmp/ag/x/gate/lw_check.py "$OUT/lw" > "$OUT/logs/lw_check.log" 2>&1
echo "lw_check_exit=$?" >> "$OUT/exit_codes.txt"
rm -f /tmp/libtpu_lockfile
python3 /tmp/ag/x/gate/audit_dumps.py /tmp/ag/dump "$OUT/llo_audit.json" > "$OUT/logs/audit_dumps.log" 2>&1
echo "audit_dumps_exit=$?" >> "$OUT/exit_codes.txt"
cd /tmp/ag/dump && find . -type f | sort > "$OUT/dump_listing.txt"
find . -type f \\( -name '*final_bundles.txt' -o -name '*packed-bundles-post-ra.txt' \\) > /tmp/ag/bundle_list.txt
tar -czf "$OUT/bundles/bundles.tgz" -T /tmp/ag/bundle_list.txt
tar -czf "$OUT/bundles/sc_dumps.tgz" ./*/sc
cat "$OUT/exit_codes.txt"
for f in "$OUT"/logs/*.log; do echo "== $f"; tail -n 30 "$f"; done
set -e
python3 - "$OUT" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
sums = {{str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.json"}}
(out / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1))
PY
test -s "$OUT/aot/cand_pack_S0.json" || test -s "$OUT/aot/cand_pack_S0_nodump.json"
"""


def manifest(name):
    return {
        "name": name, "exp_type": "TRAINING", "group": GROUP, "cluster_name": CLUSTER,
        "artifact_type": "metrics",
        "tags": ["kernel-aot-gate", "dsa_indexer_topk", "decode"],
        "role_to_task_spec": {"worker": {
            "command": command(), "replica": 1, "image": IMAGE, "device_count": 8,
            "device_type": "v7x", "device_topo": "2x2x1"}},
    }


if __name__ == "__main__":
    print(json.dumps(manifest("ag-dsa-indexer-decode-v1"), indent=1))
