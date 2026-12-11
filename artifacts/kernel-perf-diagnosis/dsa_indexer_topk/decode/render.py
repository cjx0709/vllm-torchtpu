"""Render the Falcon manifest for kernel-perf-diagnosis round 0 of dsa_indexer_topk/decode.

  TIL_REPO=<til repo checkout> python3 render.py [--quick] > manifest.json
  falcon workflow exp submit -f manifest.json --output json

Worker (POSIX sh): fetch vllm-torchtpu @ SHA, unpack the embedded files (task pack incl. the
candidate solution.py, the frozen bench files of kernel-eval-freeze, the TIL xplane parser /
kernel_xprof_report, and the scripts of this directory), check every SHA-256 plus
the framework files, then
  1. perf_job.py   timed phases + xprof traces (traces written to /tmp/tpu_logs/profile first)
  2. cp -a the traces to $ARTIFACT_LOCAL_DIR/profile
  3. trace_split.py   per-arm op split / TC-SC timeline (pure Python)
  4. kernel_xprof_report on the counter trace (score kernel window), best effort
LIBTPU_INIT_ARGS gets Mechanism A (--xla_xprof_register_llo_debug_info=true) only.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TIL = Path(os.environ["TIL_REPO"])
FREEZE = REPO / "artifacts/kernel-eval-freeze/dsa_indexer_topk/decode"
FILES = {
    **{f"pack/{p}": REPO / "artifacts/target-breakdown" / p for p in (
        ["kernels/__init__.py", "kernels/dsa_indexer_topk/__init__.py"]
        + [f"kernels/dsa_indexer_topk/decode/{f}" for f in (
            "__init__.py", "baseline_jnp.py", "solution.py")])},
    **{f"freeze/{f}": FREEZE / f for f in ("bench.py", "arm0.py", "inputs.py", "spec.py")},
    "tools/xplane_parser.py": TIL / "tools/e2e_gap_analyzer/xplane_parser.py",
    **{f"tools/kernel_xprof_report/{f}": TIL / "tools/kernel_xprof_report" / f for f in (
        "__init__.py", "__main__.py", "cli.py", "classifier.py", "llo_bridge.py", "report.py",
        "xplane_tc.py", "xprof_plugin.py")},
    **{f"job/{f}": HERE / f for f in ("perf_job.py", "trace_split.py")},
}
# Frozen measurement files (kernel-eval-freeze FREEZE.md v1) and the candidate (kernel-initial).
EXPECT = {
    "freeze/bench.py": "f39a4e72c8e63006678b6f8796d42debfde447cc2475609d4b1902e3157900d1",
    "freeze/arm0.py": "be8b476494c525a601b8063a61a98e37c4a351334997f05c2d30af3748ab75d5",
    "freeze/inputs.py": "3133cfbe690755394f1aacaef225c9b42593421da56c90015a0d5da3edf93f5c",
    "freeze/spec.py": "4a5c5ed8fb2cc3b5f73e77923da7e6edb362698fb4d67824a41061f7a45ef706",
    "pack/kernels/dsa_indexer_topk/decode/solution.py":
        "cf72addc2bfc0d38d9fb5353d1d44e5ef3bfa351d2987a9611a6edcf4c24ea00",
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
MECH_A = "--xla_xprof_register_llo_debug_info=true"


def blobs():
    return {n: p.read_bytes() for n, p in FILES.items()}


def bundle(fs):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in sorted(fs.items()):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def command(quick):
    fs = blobs()
    hashes = {n: hashlib.sha256(b).hexdigest() for n, b in fs.items()}
    for n, h in EXPECT.items():
        assert hashes[n] == h, ("local file differs from the frozen / admitted hash", n)
    exports = "\n".join(f"export {k}={v}" for k, v in ENV.items())
    q = " --quick" if quick else ""
    return f"""set -eu
ulimit -c 0
export TMPDIR=/tmp/tpu_logs/tmp PIP_CACHE_DIR=/tmp/tpu_logs/pip-cache
mkdir -p $TMPDIR /tmp/pd/x /tmp/tpu_logs/profile
OUT="${{ARTIFACT_LOCAL_DIR:?}}"
mkdir -p "$OUT/logs"
cd /tmp/pd
python3 - <<'PY'
import io, pathlib, tarfile, time, urllib.request
url = "https://github.com/vllm-project/vllm-torchtpu/archive/{SHA}.tar.gz"
dest = pathlib.Path("/tmp/pd/src")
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
base64 -d > /tmp/pd/x.tgz <<'B64'
{bundle(fs)}
B64
tar -xzf /tmp/pd/x.tgz -C /tmp/pd/x
cp -r /tmp/pd/x/job /tmp/pd/x/freeze "$OUT/"
cp /tmp/pd/x/pack/kernels/dsa_indexer_topk/decode/solution.py "$OUT/solution.py"
export PYTHONPATH="/tmp/pd/x/pack:/tmp/pd/x/freeze:/tmp/pd/src/src:${{PYTHONPATH:-}}"
{exports}
export LIBTPU_INIT_ARGS="{MECH_A} ${{LIBTPU_INIT_ARGS:-}}"
python3 - "$OUT" <<'PY'
import hashlib, importlib.metadata as md, json, os, pathlib, sys
out = pathlib.Path(sys.argv[1])
want = {json.dumps(hashes)}
got = {{n: hashlib.sha256(pathlib.Path("/tmp/pd/x", n).read_bytes()).hexdigest() for n in want}}
assert got == want, ("embedded file hash mismatch", got, want)
root = pathlib.Path("/tmp/pd/src")
fw_want = {json.dumps(FW)}
fw = {{p: hashlib.sha256((root / p).read_bytes()).hexdigest() if (root / p).is_file() else None for p in fw_want}}
assert fw == fw_want, ("framework hash mismatch", fw)
pk = {{}}
for k in ["jax", "jaxlib", "libtpu", "torch", "torch-tpu", "vllm", "numpy", "ml-dtypes"]:
    try: pk[k] = md.version(k)
    except Exception: pk[k] = None
meta = dict(framework_commit="{SHA}", image="{IMAGE}", framework_files_sha256=fw,
            embedded_files_sha256=got, packages=pk, env={json.dumps(ENV)},
            libtpu_init_args=os.environ.get("LIBTPU_INIT_ARGS"))
(out / "runtime.json").write_text(json.dumps(meta, indent=1))
print("runtime", json.dumps(meta), flush=True)
PY
set +e
rm -f /tmp/libtpu_lockfile
cd /tmp/pd/x/job
python3 perf_job.py --out "$OUT" --prof-dir /tmp/tpu_logs/profile{q} > "$OUT/logs/perf_job.log" 2>&1
echo "perf_job_exit=$?" >> "$OUT/exit_codes.txt"
rm -f /tmp/libtpu_lockfile
cp -a /tmp/tpu_logs/profile "$OUT/profile"
echo "profile_copy_exit=$?" >> "$OUT/exit_codes.txt"
PYTHONPATH=/tmp/pd/x/tools python3 /tmp/pd/x/job/trace_split.py "$OUT/profile" "$OUT/trace_split.json" > "$OUT/logs/trace_split.log" 2>&1
echo "trace_split_exit=$?" >> "$OUT/exit_codes.txt"
cd /tmp/pd/x/tools
JAX_PLATFORMS=cpu python3 -m kernel_xprof_report --xplane "$OUT/profile/counters" --op-pattern fp8_paged_mqa_logits --measured-us 76.5 --no-xprof-cli --output-json "$OUT/xprof_l1_score.json" --output-md "$OUT/xprof_l1_score.md" > "$OUT/logs/xprof_l1.log" 2>&1
echo "xprof_l1_exit=$?" >> "$OUT/exit_codes.txt"
JAX_PLATFORMS=cpu python3 -m kernel_xprof_report --xplane "$OUT/profile/counters" --no-xprof-cli --output-json "$OUT/xprof_l1_dominant.json" --output-md "$OUT/xprof_l1_dominant.md" > "$OUT/logs/xprof_l1_dom.log" 2>&1
echo "xprof_l1_dom_exit=$?" >> "$OUT/exit_codes.txt"
cat "$OUT/exit_codes.txt"
for f in "$OUT"/logs/*.log; do echo "== $f"; tail -n 40 "$f"; done
set -e
python3 - "$OUT" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
sums = {{str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.json"}}
(out / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1))
PY
test -s "$OUT/result.json"
"""


def manifest(name, quick):
    return {
        "name": name, "exp_type": "TRAINING", "group": GROUP, "cluster_name": CLUSTER,
        "artifact_type": "metrics",
        "tags": ["kernel-perf-diagnosis", "dsa_indexer_topk", "decode"],
        "role_to_task_spec": {"worker": {
            "command": command(quick), "replica": 1, "image": IMAGE, "device_count": 8,
            "device_type": "v7x", "device_topo": "2x2x1"}},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="kpd-dsa-indexer-decode-r0")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print(json.dumps(manifest(a.name, a.quick), indent=1))
