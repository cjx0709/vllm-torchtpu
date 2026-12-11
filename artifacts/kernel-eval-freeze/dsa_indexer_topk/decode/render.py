"""Render the Falcon manifest for the dsa_indexer_topk / decode Arm 0 freeze baseline.

  python3 render.py [--name NAME] [--quick] > manifest.json
  falcon workflow exp submit -f manifest.json --output json

The worker downloads vllm-torchtpu at FRAMEWORK_COMMIT, replaces the image's editable
/workspace/vllm-torchtpu/src/vllm_torchtpu, checks the Arm 0 framework file hashes, unpacks
the frozen instrument files embedded below (each SHA-256 re-checked in the job), records
runtime.json and runs bench.py. Hardware: v7x 2x2x1 (smallest v7x slice Falcon offers;
the bench uses 2 of its 8 TensorCore devices for the DCP2 mesh). No model weights.
"""
import argparse
import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("bench.py", "arm0.py", "inputs.py", "spec.py")
IMAGE = "docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0"
CLUSTER = "gke-tpu-train-us-central1-2-prod"
GROUP = "infra/falcon-ai-infra"
SHA = "5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
ENV = {
    "TPU_DCP_INDEXER_LOCAL_WINDOW": "49152",
    "TPU_GLM_DENSE_INDEXER_V2": "1",
    "TPU_SKIP_MDS_QUERY": "1",
}


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in FILES:
            data = (HERE / f).read_bytes()
            ti = tarfile.TarInfo(f)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def command(quick):
    hashes = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES}
    exports = "\n".join(f"export {k}={v}" for k, v in ENV.items())
    return f"""set -euo pipefail
ulimit -c 0
export TMPDIR=/tmp/tpu_logs/tmp PIP_CACHE_DIR=/tmp/tpu_logs/pip-cache
mkdir -p $TMPDIR /tmp/kef/freeze
OUT="${{ARTIFACT_LOCAL_DIR:?}}"
mkdir -p "$OUT"
cd /tmp/kef
python3 - <<'PY'
import io, pathlib, tarfile, time, urllib.request
url = "https://github.com/vllm-project/vllm-torchtpu/archive/{SHA}.tar.gz"
dest = pathlib.Path("/tmp/kef/src")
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
if [[ -d /workspace/vllm-torchtpu/src/vllm_torchtpu ]]; then
  rm -rf /workspace/vllm-torchtpu/src/vllm_torchtpu
  cp -a /tmp/kef/src/src/vllm_torchtpu /workspace/vllm-torchtpu/src/vllm_torchtpu
fi
export PYTHONPATH="/tmp/kef/freeze:/tmp/kef/src/src:${{PYTHONPATH:-}}"
base64 -d > /tmp/kef/freeze.tgz <<'B64'
{bundle()}
B64
tar -xzf /tmp/kef/freeze.tgz -C /tmp/kef/freeze
cp /tmp/kef/freeze/*.py "$OUT/"
{exports}
python3 - "$OUT" <<'PY'
import hashlib, importlib.metadata as md, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
want = {json.dumps(hashes)}
got = {{f: hashlib.sha256(pathlib.Path("/tmp/kef/freeze", f).read_bytes()).hexdigest() for f in want}}
assert got == want, ("frozen file hash mismatch", got, want)
sys.path.insert(0, "/tmp/kef/freeze")
import arm0, vllm_torchtpu
root = pathlib.Path(vllm_torchtpu.__file__).resolve().parents[1]
fw = {{p: hashlib.sha256((root.parent / p).read_bytes()).hexdigest() if (root.parent / p).is_file() else None
      for p in arm0.FRAMEWORK_FILES_SHA256}}
assert fw == arm0.FRAMEWORK_FILES_SHA256, ("framework hash mismatch", fw)
pk = {{}}
for k in ["jax", "jaxlib", "libtpu", "libtpu-nightly", "torch", "torch-tpu", "vllm", "vllm-torchtpu", "numpy", "ml-dtypes"]:
    try: pk[k] = md.version(k)
    except Exception: pk[k] = None
meta = dict(framework_commit="{SHA}", image="{IMAGE}", vllm_torchtpu_file=vllm_torchtpu.__file__,
            framework_files_sha256=fw, frozen_files_sha256=got, packages=pk, env={json.dumps(ENV)})
(out / "runtime.json").write_text(json.dumps(meta, indent=1))
print("runtime", json.dumps(meta), flush=True)
PY
python3 -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || true
cd /tmp/kef/freeze
python3 bench.py --out "$OUT" {'--quick' if quick else ''} 2>&1 | tee "$OUT/bench.log"
test -s "$OUT/result.json"
python3 - "$OUT" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
sums = {{str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.json"}}
(out / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1))
PY
"""


def manifest(name, quick):
    return {
        "name": name,
        "exp_type": "TRAINING",
        "group": GROUP,
        "cluster_name": CLUSTER,
        "artifact_type": "metrics",
        "tags": ["kernel-eval-freeze", "dsa_indexer_topk", "decode"],
        "role_to_task_spec": {"worker": {
            "command": command(quick),
            "replica": 1,
            "image": IMAGE,
            "device_count": 8,
            "device_type": "v7x",
            "device_topo": "2x2x1",
        }},
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="kef-dsa-indexer-decode-arm0-v1")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print(json.dumps(manifest(a.name, a.quick), indent=1))
