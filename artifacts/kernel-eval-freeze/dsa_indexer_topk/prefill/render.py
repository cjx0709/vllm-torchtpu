"""Render the Falcon manifest for the frozen dsa_indexer_topk/prefill baseline job.

Only writes files; submit with
  falcon workflow exp submit -f <out>/manifest.json --output json

The frozen files listed in FREEZE.md are verified against their recorded SHA-256,
packed (with FREEZE.sha256) into a base64 tar.gz and embedded in the worker command,
so the job runs exactly the frozen bytes. run_job.sh re-checks the hashes on device.
"""
import argparse
import base64
import hashlib
import io
import json
import pathlib
import re
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
FRAMEWORK_SHA = "5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
IMAGE = "docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0"
CLUSTER = "gke-tpu-train-us-central1-2-prod"
GROUP = "infra/falcon-ai-infra"
# Smallest v7x offering (one 4-chip host); the benchmark uses only jax.devices()[0]
# (one TensorCore), matching the single-TC production call.
DEVICE = dict(replica=1, device_count=8, device_type="v7x", device_topo="2x2x1")


def frozen_table():
    # Only the first table (frozen files); the external-identity table follows "## ".
    text = (HERE / "FREEZE.md").read_text().split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|", text, re.M)
    if not rows:
        raise SystemExit("FREEZE.md has no file table")
    return dict(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/kef-dsa-prefill")
    ap.add_argument("--name", default="kef-dsa-indexer-prefill-arm0-v1")
    a = ap.parse_args()
    table = frozen_table()
    lines = []
    for name, want in table.items():
        got = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} != FREEZE.md {want}")
        lines.append(f"{got}  {name}\n")
    for required in ("run_job.sh", "bench.py", "arm0.py", "inputs.py", "spec.py", "reference.py"):
        assert required in table, f"{required} not frozen"
    sums = "".join(lines).encode()

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in list(table) + ["FREEZE.sha256"]:
            data = sums if name == "FREEZE.sha256" else (HERE / name).read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tf.addfile(info, io.BytesIO(data))
    blob = base64.b64encode(buf.getvalue()).decode()
    command = (
        "set -euo pipefail\n"
        "mkdir -p /tmp/kef/freeze\n"
        f"echo '{blob}' | base64 -d | tar -xz -C /tmp/kef/freeze\n"
        "export FREEZE_DIR=/tmp/kef/freeze\n"
        "exec bash /tmp/kef/freeze/run_job.sh\n"
    )
    manifest = dict(
        name=a.name, exp_type="TRAINING", group=GROUP, cluster_name=CLUSTER,
        artifact_type="metrics", tags=["kernel-eval-freeze", "dsa_indexer_topk", "prefill"],
        role_to_task_spec=dict(worker=dict(
            command=command, image=IMAGE, shared_memory_size="64Gi",
            envs=dict(KEF_IMAGE=IMAGE, KEF_FRAMEWORK_SHA=FRAMEWORK_SHA,
                      TPU_GLM_DENSE_INDEXER_V2="1", PYTHONUNBUFFERED="1",
                      TMPDIR="/tmp/tpu_logs/tmp", PIP_CACHE_DIR="/tmp/tpu_logs/pip-cache"),
            **DEVICE)),
    )
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "FREEZE.sha256").write_bytes(sums)
    print(json.dumps(dict(manifest=str(out / "manifest.json"), files=len(table),
                          payload_sha256=hashlib.sha256(buf.getvalue()).hexdigest(),
                          command_bytes=len(command)), indent=1))


if __name__ == "__main__":
    main()
