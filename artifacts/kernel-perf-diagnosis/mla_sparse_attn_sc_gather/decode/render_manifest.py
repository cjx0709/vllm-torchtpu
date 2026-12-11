"""Render the Falcon manifest for kernel-perf-diagnosis mla_sparse_attn_sc_gather/decode (round 0).

    python3 render_manifest.py --run-id v1 > "$TMPDIR/kpd_decode_manifest.json"
    falcon workflow exp submit -f "$TMPDIR/kpd_decode_manifest.json" --output json

The job embeds, unchanged, the frozen bench v4 files (bench.py / inputs.py / arm0.py,
SHA-256 checked against FREEZE.md before rendering and inside the job), the candidate
solution.py of commit d03b4c9 (SHA-256 pinned below), diag.py (this directory) and the TIL
kernel_xprof_report tool. It downloads vllm-torchtpu 5d6a8c6e and checks the 11 framework
file hashes listed in FREEZE.md before running anything.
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
ROOT = HERE.parents[2]
FREEZE = ROOT / "kernel-eval-freeze/mla_sparse_attn_sc_gather/decode"
SOLUTION = ROOT / "target-breakdown/kernels/mla_sparse_attn_sc_gather/decode/solution.py"
SOLUTION_SHA = "5fadb67d479ff5d0032d1d18e2cc5903a0c5a61cd445f18c48f0baa1dc1990b1"  # d03b4c9
XPROF_TOOL = pathlib.Path.home() / ".local/share/til/repo/tools/kernel_xprof_report"
FRAMEWORK_SHA = "5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
IMAGE = "docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0"
CLUSTER = "gke-tpu-train-us-central1-2-prod"
GROUP = "infra/falcon-ai-infra"
DEVICE = {"replica": 1, "device_count": 8, "device_type": "v7x", "device_topo": "2x2x1"}
JOB_ENV = {"TPU_SKIP_MDS_QUERY": "1", "TPU_NUM_SPARSE_CORES_TO_TRACE": "1",
           "TPU_TRACE_MODE": "TRACE_COMPUTE"}
FROZEN = ("bench.py", "inputs.py", "arm0.py")
# Diagnostic arms, one process each, in this order (arm0 first and last).
ARMS = [
    ("arm0", ""),
    ("cand", ""),
    ("cand_a2a", ""),
    ("live512", ""),
    ("live1024", ""),
    ("live2048", ""),
    ("mla_only", ""),
    ("gather_only", ""),
    ("split_q", "TPU_MLA_SPARSE_SPLIT_Q=1"),
    ("topkcap1024", "TPU_DCP_MLA_TOPK_CAP=1024"),
    ("topkcap512", "TPU_DCP_MLA_TOPK_CAP=512"),
    ("ring2", ""),
    ("ring8", ""),
    ("ring0", ""),
    ("atoms8", ""),
    ("k1024_a8", ""),
    ("bz8", ""),
    ("arm0_end", ""),
]


def freeze_hashes():
    text = (FREEZE / "FREEZE.md").read_text()
    bench = dict(re.findall(r"\|\s*`([^`/]+\.py)`\s*\|\s*`([0-9a-f]{64})`", text))
    fw = dict(re.findall(r"\|\s*`(src/[^`]+)`[^|]*\|\s*([0-9a-f]{64})\s*\|", text))
    assert len(fw) == 11, fw
    return bench, fw


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def bundle():
    buf = io.BytesIO()
    files = {f"bench/{n}": FREEZE / n for n in FROZEN}
    files["bench/diag.py"] = HERE / "diag.py"
    files["solution/solution.py"] = SOLUTION
    for p in sorted(XPROF_TOOL.glob("*.py")):
        files[f"tools/kernel_xprof_report/{p.name}"] = p
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, path in files.items():
            data = path.read_bytes()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime = len(data), 0
            tf.addfile(ti, io.BytesIO(data))
    return base64.encodebytes(buf.getvalue()).decode(), {k: sha(v) for k, v in files.items()}


def command(bench, fw):
    b64, shas = bundle()
    sums = "\n".join(f"{bench[n]}  bench/{n}" for n in FROZEN)
    sums += f"\n{SOLUTION_SHA}  solution/solution.py"
    fw_sums = "\n".join(f"{v}  {k}" for k, v in fw.items())
    env = "\n".join(f"export {k}={v}" for k, v in JOB_ENV.items())
    arms = "\n".join(
        f"run_step arm_{a} env {e + ' ' if e else ''}python3 -u bench/diag.py --mode arm "
        f"--arm {a} --solution-dir /tmp/kpd/solution --out \"$OUT/arms\"" for a, e in ARMS)
    body = f"""set -uo pipefail
ulimit -c 0
export TMPDIR=/tmp/tpu_logs/tmp
mkdir -p "$TMPDIR" /tmp/kpd /tmp/tpu_logs/profile
OUT="${{ARTIFACT_LOCAL_DIR:?}}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
python3 - {FRAMEWORK_SHA} <<'PY'
import io, pathlib, sys, tarfile, time, urllib.request
sha = sys.argv[1]
url = f"https://github.com/vllm-project/vllm-torchtpu/archive/{{sha}}.tar.gz"
dest = pathlib.Path("/tmp/kpd/vllm-torchtpu-src")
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
test -f /tmp/kpd/vllm-torchtpu-src/src/vllm_torchtpu/__init__.py || exit 3
if [[ -d /workspace/vllm-torchtpu/src/vllm_torchtpu ]]; then
  rm -rf /workspace/vllm-torchtpu/src/vllm_torchtpu
  cp -a /tmp/kpd/vllm-torchtpu-src/src/vllm_torchtpu /workspace/vllm-torchtpu/src/vllm_torchtpu
fi
( cd /tmp/kpd/vllm-torchtpu-src && cat > FW_SHA256SUMS <<'EOF_FW'
{fw_sums}
EOF_FW
sha256sum -c FW_SHA256SUMS ) || exit 4
cp /tmp/kpd/vllm-torchtpu-src/FW_SHA256SUMS "$OUT/framework_SHA256SUMS"
echo {FRAMEWORK_SHA} > "$OUT/framework_sha.txt"
export PYTHONPATH="/tmp/kpd/vllm-torchtpu-src/src:${{PYTHONPATH:-}}"
cd /tmp/kpd
base64 -d > bundle.tgz <<'EOF_B64'
{b64}EOF_B64
tar -xzf bundle.tgz
cat > BENCH_SHA256SUMS <<'EOF_SUMS'
{sums}
EOF_SUMS
sha256sum -c BENCH_SHA256SUMS || exit 5
find bench solution tools -type f | sort | xargs sha256sum > "$OUT/bundle_SHA256SUMS"
{env}
python3 -c "import vllm_torchtpu; print(vllm_torchtpu.__file__); assert vllm_torchtpu.__file__.startswith(('/tmp/kpd/vllm-torchtpu-src','/workspace/vllm-torchtpu/src'))" || exit 6
python -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || true
STATUS="$OUT/steps.tsv"
run_step() {{
  local name="$1"; shift
  local t0=$(date +%s)
  echo "=== STEP $name start $(date -u +%FT%TZ)"
  "$@"
  local rc=$?
  echo "=== STEP $name rc=$rc secs=$(( $(date +%s) - t0 ))"
  printf '%s\\t%s\\t%s\\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" >> "$STATUS"
}}
# 1. Frozen bench v4, unchanged: empty loop, M-sweep x 3 repeats, A/A, xprof, probes.
run_step freeze_bench bash -c 'cd /tmp/kpd/bench && python3 -u bench.py --out "$0/freeze_bench"' "$OUT"
# 2. Arm 0 deep profile: Mechanism A (LLO debug info) timeline + Mechanism C TC counters.
run_step deep env LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true" python3 -u bench/diag.py --mode deep --out "$OUT/deep"
# 3. Candidate production form + diagnostic arms (one process each).
{arms}
# 4. L1 counter report on the deep counter window.
XP=$(find "$OUT/deep/profile/deep_counters" -name '*.xplane.pb' | head -1)
if [[ -n "$XP" ]]; then
  for pat in MLA-sparsecore sc_native_sc_gather; do
    run_step "xprof_report_$pat" env PYTHONPATH=/tmp/kpd/tools python3 -m kernel_xprof_report --xplane "$XP" --op-pattern "$pat" --no-xprof-cli --output-json "$OUT/deep/l1_$pat.json" --output-md "$OUT/deep/l1_$pat.md"
  done
fi
cat "$STATUS"
( cd "$OUT" && find . -type f ! -name SHA256SUMS.artifact -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.artifact )
echo KPD_JOB_COMPLETE
"""
    return ("cat > /tmp/kpd_main.sh <<'EOF_KPD_MAIN'\n" + body
            + "EOF_KPD_MAIN\nexec bash /tmp/kpd_main.sh\n"), shas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--print-shas", action="store_true")
    a = ap.parse_args()
    bench, fw = freeze_hashes()
    for n in FROZEN:
        if sha(FREEZE / n) != bench.get(n):
            sys.exit(f"{n} differs from FREEZE.md")
    if sha(SOLUTION) != SOLUTION_SHA:
        sys.exit("solution.py differs from candidate d03b4c9")
    cmd, shas = command(bench, fw)
    if a.print_shas:
        json.dump({"command_bytes": len(cmd), "bundle": shas}, sys.stdout, indent=1)
        return
    manifest = {
        "name": f"kpd-mla-sc-gather-decode-{a.run_id}",
        "exp_type": "TRAINING",
        "group": GROUP,
        "cluster_name": CLUSTER,
        "artifact_type": "metrics",
        "tags": ["kernel-perf-diagnosis", "mla_sparse_attn_sc_gather", "decode"],
        "role_to_task_spec": {"worker": {
            "image": IMAGE, "shared_memory_size": "64Gi", **DEVICE, "command": cmd}},
    }
    json.dump(manifest, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
