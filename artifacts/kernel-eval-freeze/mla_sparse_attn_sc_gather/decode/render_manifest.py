"""Render the Falcon manifest for the frozen Arm 0 DCP decode benchmark.

    python3 render_manifest.py --run-id v1 > /tmp/mla_decode_freeze.json
    falcon workflow exp submit -f /tmp/mla_decode_freeze.json --output json

The manifest embeds bench.py / inputs.py / arm0.py (base64 tar) and checks
them against the SHA-256 listed in FREEZE.md, both here (refuses to render on
mismatch) and inside the job (`sha256sum -c`). The job also checks that the
framework tree is 5d6a8c6e and that two TPU TensorCores are visible. No model
weights are mounted.
"""

import argparse
import base64
import hashlib
import io
import json
import pathlib
import re
import sys
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
FRAMEWORK_SHA = "5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
IMAGE = "docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0"
CLUSTER = "gke-tpu-train-us-central1-2-prod"
GROUP = "infra/falcon-ai-infra"
# Smallest schedulable v7x unit on Falcon is one 4-chip host (v7x-8). The
# bench builds its DCP2 mesh on the 2 TensorCores of one chip; the other
# devices stay idle.
DEVICE = {"replica": 1, "device_count": 8, "device_type": "v7x", "device_topo": "2x2x1"}
BENCH_FILES = ("bench.py", "inputs.py", "arm0.py")
# Production decode job (exp-baxuyt6ftv) env: none of these touch the sparse
# MLA DCP path; every sparse-MLA knob keeps its framework default.
JOB_ENV = {
    "TPU_SKIP_MDS_QUERY": "1",
    "TPU_NUM_SPARSE_CORES_TO_TRACE": "1",
    "TPU_TRACE_MODE": "TRACE_COMPUTE",
}


def frozen_hashes():
    text = (HERE / "FREEZE.md").read_text()
    return dict(re.findall(r"\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`", text))


def check_frozen():
    frozen = frozen_hashes()
    for name in BENCH_FILES + ("render_manifest.py",):
        actual = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        if frozen.get(name) != actual:
            sys.exit(f"{name}: sha {actual} != FREEZE.md {frozen.get(name)}")
    return frozen


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in BENCH_FILES:
            data = (HERE / name).read_bytes()
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def command(frozen, extra_args):
    env = "\n".join(f"export {k}={v}" for k, v in JOB_ENV.items())
    sums = "\n".join(f"{frozen[n]}  {n}" for n in BENCH_FILES)
    body = f"""set -euo pipefail
ulimit -c 0
export TMPDIR=/tmp/tpu_logs/tmp PIP_CACHE_DIR=/tmp/tpu_logs/pip-cache
mkdir -p "$TMPDIR" /tmp/freeze/bench
OUT="${{ARTIFACT_LOCAL_DIR:?}}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
SHA={FRAMEWORK_SHA}
python3 - "$SHA" <<'PY'
import io, pathlib, sys, tarfile, time, urllib.request
sha = sys.argv[1]
url = f"https://github.com/vllm-project/vllm-torchtpu/archive/{{sha}}.tar.gz"
dest = pathlib.Path("/tmp/freeze/vllm-torchtpu-src")
for attempt in range(5):
    try:
        data = urllib.request.urlopen(url, timeout=120).read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for m in tf.getmembers():
                parts = m.name.split("/", 1)
                if m.isfile() and len(parts) == 2 and parts[1].startswith("src/"):
                    f = dest / parts[1]
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(tf.extractfile(m).read())
        break
    except Exception as e:
        print("download attempt", attempt + 1, "failed:", e, flush=True)
        time.sleep(3)
else:
    raise RuntimeError("framework tarball download failed")
assert (dest / "src/vllm_torchtpu/__init__.py").is_file()
PY
if [[ -d /workspace/vllm-torchtpu/src/vllm_torchtpu ]]; then
  rm -rf /workspace/vllm-torchtpu/src/vllm_torchtpu
  cp -a /tmp/freeze/vllm-torchtpu-src/src/vllm_torchtpu /workspace/vllm-torchtpu/src/vllm_torchtpu
fi
export PYTHONPATH="/tmp/freeze/vllm-torchtpu-src/src:${{PYTHONPATH:-}}"
cd /tmp/freeze/bench
echo '{bundle()}' | base64 -d | tar -xzf -
cat > SHA256SUMS <<'EOF_SUMS'
{sums}
EOF_SUMS
sha256sum -c SHA256SUMS
cp SHA256SUMS "$OUT/bench_SHA256SUMS"
echo "$SHA" > "$OUT/framework_sha.txt"
{env}
python3 -c "import vllm_torchtpu; print(vllm_torchtpu.__file__); assert vllm_torchtpu.__file__.startswith(('/tmp/freeze/vllm-torchtpu-src','/workspace/vllm-torchtpu/src'))"
python -m pip freeze > "$OUT/pip-freeze.txt" || true
python3 -u bench.py --out "$OUT" {extra_args}
( cd "$OUT" && find . -type f ! -name SHA256SUMS.artifact -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.artifact )
echo FREEZE_BENCH_COMPLETE
"""
    return ("cat > /tmp/freeze_main.sh <<'EOF_FREEZE_MAIN'\n" + body
            + "EOF_FREEZE_MAIN\nexec bash /tmp/freeze_main.sh\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--extra-args", default="")
    a = ap.parse_args()
    frozen = check_frozen()
    manifest = {
        "name": f"kef-mla-sc-gather-decode-arm0-{a.run_id}",
        "exp_type": "TRAINING",
        "group": GROUP,
        "cluster_name": CLUSTER,
        "artifact_type": "metrics",
        "tags": ["kernel-eval-freeze", "mla_sparse_attn_sc_gather", "decode"],
        "role_to_task_spec": {"worker": {
            "image": IMAGE,
            "shared_memory_size": "64Gi",
            **DEVICE,
            "command": command(frozen, a.extra_args),
        }},
    }
    json.dump(manifest, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
