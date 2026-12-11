"""Render the single kernel-aot-gate job for mla_sparse_attn_sc_gather/decode (cluster-2, v7x 2x2x1).

    TIL_REPO=<til repo checkout> python3 render.py > manifest.json
    falcon workflow exp submit -f manifest.json --output json

Embeds (base64 tar) the candidate solution.py @ d03b4c9 + task-pack files, the frozen arm0.py /
inputs.py, TIL llo_audit.py and this directory's scripts; refuses to render when an embedded
file does not hash to the expected value, and the job re-checks with `sha256sum -c`. The job
downloads vllm-torchtpu 5d6a8c6e and checks the 11 FREEZE.md framework hashes. Body is POSIX sh.

Steps in the job
 1. identity: embedded + framework hashes, runtime versions
 2. 8 compiles in fresh processes with LLO/SC dump flags: {arm0, cand} x {F, TP, B12, K1024};
    plus candabi TP without dumps (ABI glue cost only)
 3. audit_dumps.py (llo_audit.py profiles + --baseline pairing)
 4. exec_checks.py (frozen-input bitwise vs Arm 0; k_scale=0.5 vs reference) -- not gating
"""
import base64
import hashlib
import io
import json
import os
import pathlib
import sys
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TB = ROOT / "artifacts/target-breakdown"
FZ = ROOT / "artifacts/kernel-eval-freeze/mla_sparse_attn_sc_gather/decode"
TIL = pathlib.Path(os.environ["TIL_REPO"])
FRAMEWORK_SHA = "5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
DEC = "tb/kernels/mla_sparse_attn_sc_gather/decode"
FILES = {
    "tb/kernels/__init__.py": TB / "kernels/__init__.py",
    "tb/kernels/mla_sparse_attn_sc_gather/__init__.py": TB / "kernels/mla_sparse_attn_sc_gather/__init__.py",
    **{f"{DEC}/{n}": TB / "kernels/mla_sparse_attn_sc_gather/decode" / n
       for n in ("__init__.py", "spec.py", "reference.py", "baseline_jnp.py", "solution.py")},
    "freeze/arm0.py": FZ / "arm0.py",
    "freeze/inputs.py": FZ / "inputs.py",
    "tools/llo_audit.py": TIL / "tools/kernel_aot_gate/llo_audit.py",
    **{f"gate/{n}": HERE / n for n in ("aot_one.py", "audit_dumps.py", "exec_checks.py")},
}
EXPECT = {  # identity pins: d03b4c9 solution, FREEZE.md, TIL llo_audit (8912562)
    f"{DEC}/solution.py": "5fadb67d479ff5d0032d1d18e2cc5903a0c5a61cd445f18c48f0baa1dc1990b1",
    "freeze/arm0.py": "fff7ebb8c0c59863434ab740d746e7b7a5e2d2b361e9da0eb7af9c6b8a7744a5",
    "freeze/inputs.py": "3779b3c0ac9f2b4cd9032e07fbbc575fcc979c81b279218433e27921e18ae542",
    "tools/llo_audit.py": "342c4c2eaa880fec9d9ef1e60f28cc53683162b723ea588b3f8878849613f108",
}
FW = {  # FREEZE.md frozen framework files
    "src/vllm_torchtpu/layers/core/attention_interface.py": "656947006ac96b0d589e041caee17902eb6139f014834eb36d56c197a9f0f648",
    "src/vllm_torchtpu/layers/adapter/attention.py": "7aaf1ad91cad3beb2a23835c2fad11e990367803f12c48aa9e80fa6f10c1eff1",
    "src/vllm_torchtpu/kernels/mla/sparse/kernel.py": "118c424250192133e0237627a77ddcf945fb4c890ec53961d593322b607ec59c",
    "src/vllm_torchtpu/kernels/mla/sparse/native_sc_gather.py": "663c63d343d947010b8666c9288dd9df67acf747ba32aff51f0b90fbfcbd2eec",
    "src/vllm_torchtpu/kernels/mla/sparse/dsa_gather.py": "20d38f91f69a4e2576d2552f7ae98e627ef6c4740f99c61c7b4137b5862e6773",
    "src/vllm_torchtpu/kernels/mla/kv_cache_utils.py": "ad2c2cefdf47b3b1a6aa9f7ee3d997ee1c4d3cc3f6bce554415eac8d80072933",
    "src/vllm_torchtpu/kernels/mla/scatter.py": "ce8caf5f73a07f511210e77427ce5d84b6ee0033d2e98383d6ca6c49242a4d21",
    "src/vllm_torchtpu/kernels/mla/scatter_utils.py": "ab23976f97f0a5307e786dd5aa6a001efc6d4bb0307af5f6de690a26bb175176",
    "src/vllm_torchtpu/distributed/dcp.py": "076724a8e308dc51975b18cdfe57b1737676d012fb247674ea2e4022608feb10",
    "src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/metadata.py": "c3985c09a323ba60b8559618be67bd23fc64f987f15e7dea7ccbd5571b2fdd2f",
    "src/vllm_torchtpu/envs.py": "8e66085ff56a539706e7ff40c575cb4af4020e2d53bab0fdac454920fa72dbd6",
}
SHAPES = ("F", "TP", "B12", "K1024")
DUMP = ("--xla_jf_dump_to=/tmp/ag/dump/RUN/llo --xla_jf_dump_llo_text=true "
        "--xla_sc_dump_bundles_to=/tmp/ag/dump/RUN/sc")


def hashes():
    got = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in FILES.items()}
    for n, want in EXPECT.items():
        if got[n] != want:
            sys.exit(f"{n}: sha {got[n]} != expected {want}")
    return got


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, p in FILES.items():
            data = p.read_bytes()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime = len(data), 0
            tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def command(got):
    sums = "\n".join(f"{h}  {n}" for n, h in got.items())
    fw_sums = "\n".join(f"{h}  {n}" for n, h in FW.items())
    runs = []
    for shape in SHAPES:
        for v in ("arm0", "cand"):
            run = f"{v}_{shape}"
            flags = DUMP.replace("RUN", run)
            runs.append(f"""mkdir -p /tmp/ag/dump/{run}/llo /tmp/ag/dump/{run}/sc
rc=0
LIBTPU_INIT_ARGS="{flags}" python3 /tmp/ag/x/gate/aot_one.py --variant {v} --shape {shape} --out "$OUT/aot" > "$OUT/logs/{run}.log" 2>&1 || rc=$?
echo "{run}_exit=$rc" >> "$OUT/exit_codes.txt"
tail -n 3 "$OUT/logs/{run}.log"
""")
    runs.append("""rc=0
python3 /tmp/ag/x/gate/aot_one.py --variant candabi --shape TP --out "$OUT/aot" > "$OUT/logs/candabi_TP.log" 2>&1 || rc=$?
echo "candabi_TP_exit=$rc" >> "$OUT/exit_codes.txt"
tail -n 3 "$OUT/logs/candabi_TP.log"
""")
    body = f"""set -eu
ulimit -c 0
export TMPDIR=/tmp/tpu_logs/tmp PIP_CACHE_DIR=/tmp/tpu_logs/pip-cache
mkdir -p "$TMPDIR" /tmp/ag/x /tmp/ag/dump
OUT="${{ARTIFACT_LOCAL_DIR:?}}"
mkdir -p "$OUT/aot" "$OUT/logs" "$OUT/bundles"
SHA={FRAMEWORK_SHA}
python3 - "$SHA" <<'PY'
import io, pathlib, sys, tarfile, time, urllib.request
sha = sys.argv[1]
url = f"https://github.com/vllm-project/vllm-torchtpu/archive/{{sha}}.tar.gz"
dest = pathlib.Path("/tmp/ag/fw")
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
PY
if [ -d /workspace/vllm-torchtpu/src/vllm_torchtpu ]; then
  rm -rf /workspace/vllm-torchtpu/src/vllm_torchtpu
  cp -a /tmp/ag/fw/src/vllm_torchtpu /workspace/vllm-torchtpu/src/vllm_torchtpu
fi
cd /tmp/ag/x
echo '{bundle()}' | base64 -d | tar -xzf -
cat > SHA256SUMS <<'EOF_SUMS'
{sums}
EOF_SUMS
sha256sum -c SHA256SUMS > "$OUT/embedded_sha_check.txt" 2>&1
cat "$OUT/embedded_sha_check.txt"
cp SHA256SUMS "$OUT/embedded_SHA256SUMS"
cat > /tmp/ag/fw/FW_SUMS <<'EOF_FW'
{fw_sums}
EOF_FW
( cd /tmp/ag/fw && sha256sum -c FW_SUMS ) > "$OUT/framework_sha_check.txt" 2>&1
cat "$OUT/framework_sha_check.txt"
echo "$SHA" > "$OUT/framework_sha.txt"
mkdir -p "$OUT/scripts" && cp gate/*.py "$OUT/scripts/"
export PYTHONPATH="/tmp/ag/fw/src:/tmp/ag/x/tb:/tmp/ag/x/freeze:/tmp/ag/x/tools:${{PYTHONPATH:-}}"
export TPU_SKIP_MDS_QUERY=1 JAX_ENABLE_COMPILATION_CACHE=false
python3 - > "$OUT/versions.json" 2>&1 <<'PY' || true
import importlib.metadata as m, json
v = {{}}
for p in ("jax", "jaxlib", "libtpu", "torch-tpu", "torch_tpu", "numpy", "ml_dtypes", "vllm"):
    try:
        v[p] = m.version(p)
    except Exception as e:
        v[p] = None
print(json.dumps(v))
PY
cat "$OUT/versions.json"
python -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || true
: > "$OUT/exit_codes.txt"
{''.join(runs)}
rc=0
python3 /tmp/ag/x/gate/audit_dumps.py /tmp/ag/dump "$OUT/llo_audit.json" > "$OUT/logs/audit_dumps.log" 2>&1 || rc=$?
echo "audit_dumps_exit=$rc" >> "$OUT/exit_codes.txt"
tail -c 6000 "$OUT/logs/audit_dumps.log"
( cd /tmp/ag/dump && find . -type f | sort ) > "$OUT/dump_listing.txt"
( cd /tmp/ag/dump && find . -name '*final_bundles.txt' -o -name '*packed-bundles-post-ra.txt' | tar -czf "$OUT/bundles/llo_bundles.tgz" -T - ) || true
( cd /tmp/ag/dump && tar -czf "$OUT/bundles/sc_dumps.tgz" ./*/sc ) || true
rc=0
python3 -u /tmp/ag/x/gate/exec_checks.py --out "$OUT" > "$OUT/logs/exec_checks.log" 2>&1 || rc=$?
echo "exec_checks_exit=$rc" >> "$OUT/exit_codes.txt"
grep -E '^(a_frozen|b_kscale)|EXEC_CHECKS_DONE' "$OUT/logs/exec_checks.log" | cut -c1-3000 || true
cat "$OUT/exit_codes.txt"
( cd "$OUT" && find . -type f ! -name SHA256SUMS.artifact -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.artifact )
echo AG_JOB_COMPLETE
test -s "$OUT/aot/cand_F.json" && test -s "$OUT/aot/arm0_F.json"
"""
    return "cat > /tmp/ag_main.sh <<'EOF_AG_MAIN'\n" + body + "EOF_AG_MAIN\nexec sh /tmp/ag_main.sh\n"


def main():
    got = hashes()
    manifest = {
        "name": "ag-mla-sc-gather-decode-v1",
        "exp_type": "TRAINING",
        "group": "infra/falcon-ai-infra",
        "cluster_name": "gke-tpu-train-us-central1-2-prod",
        "artifact_type": "metrics",
        "tags": ["kernel-aot-gate", "mla_sparse_attn_sc_gather", "decode"],
        "role_to_task_spec": {"worker": {
            "image": "docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0",
            "shared_memory_size": "64Gi",
            "replica": 1, "device_count": 8, "device_type": "v7x", "device_topo": "2x2x1",
            "command": command(got),
        }},
    }
    json.dump(manifest, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
