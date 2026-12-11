"""Render the Falcon manifest for kernel-perf-diagnosis round 0, dsa_indexer_topk/prefill.

    python3 render_manifest.py --run-id v1 --out /tmp/kpd-dsa-prefill
    falcon workflow validate -f /tmp/kpd-dsa-prefill/manifest.json --output json
    falcon workflow exp submit -f /tmp/kpd-dsa-prefill/manifest.json --output json

Embeds, as one base64 tar.gz:
  freeze/   frozen bench v3 files (SHA-256 checked against FREEZE.md) + FREEZE.sha256
  kpd/      diag.py, trace_timeline.py (this directory)
  pack/     task-package solution.py @ candidate (+ baseline_jnp.py, package __init__s)
  tools/    TIL kernel_xprof_report/*.py and e2e_gap_analyzer/xplane_parser.py
Steps (one process each, results under $ARTIFACT_LOCAL_DIR):
  1 freeze   frozen run_job.sh unchanged (A/A M-sweep x5, empty, distributions, --profile);
             it downloads vllm-torchtpu 5d6a8c6e and checks the framework hashes
  2 deep     Arm 0, Mechanism A (LLO debug info) timeline + tpu_enable_kernel_profiling
  3-6        diag groups removal / width / visible / chunk (each re-carries Arm 0)
  7          trace_timeline.py over every profile, kernel_xprof_report on the counters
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
ROOT = HERE.parents[2]
FREEZE = ROOT / "kernel-eval-freeze/dsa_indexer_topk/prefill"
PACK = ROOT / "target-breakdown/kernels"
TIL_TOOLS = pathlib.Path.home() / ".local/share/til/repo/tools"
IMAGE = "docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0"
CLUSTER = "gke-tpu-train-us-central1-2-prod"
GROUP = "infra/falcon-ai-infra"
DEVICE = dict(replica=1, device_count=8, device_type="v7x", device_topo="2x2x1")
TRACE_ENV = "TPU_SKIP_MDS_QUERY=1 TPU_NUM_SPARSE_CORES_TO_TRACE=1 TPU_TRACE_MODE=TRACE_COMPUTE"
MECH_A = "--xla_xprof_register_llo_debug_info=true"
GROUPS = ("removal", "width", "visible", "chunk")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frozen_files():
    text = (FREEZE / "FREEZE.md").read_text().split("\n## ", 1)[0]
    table = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|", text, re.M))
    files = {}
    for name, want in table.items():
        data = (FREEZE / name).read_bytes()
        assert sha(data) == want, f"{name} differs from FREEZE.md"
        files[f"freeze/{name}"] = data
    files["freeze/FREEZE.sha256"] = "".join(
        f"{h}  {n}\n" for n, h in table.items()).encode()
    return files


def bundle_files():
    files = frozen_files()
    for n in ("diag.py", "trace_timeline.py"):
        files[f"kpd/{n}"] = (HERE / n).read_bytes()
    for rel in ("__init__.py", "dsa_indexer_topk/__init__.py",
                "dsa_indexer_topk/prefill/__init__.py", "dsa_indexer_topk/prefill/solution.py",
                "dsa_indexer_topk/prefill/baseline_jnp.py"):
        files[f"pack/kernels/{rel}"] = (PACK / rel).read_bytes()
    for p in sorted((TIL_TOOLS / "kernel_xprof_report").glob("*.py")):
        files[f"tools/kernel_xprof_report/{p.name}"] = p.read_bytes()
    files["tools/xplane_parser.py"] = (TIL_TOOLS / "e2e_gap_analyzer/xplane_parser.py").read_bytes()
    return files


def tgz(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in sorted(files.items()):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def command(files):
    blob = tgz(files)
    sums = "".join(f"{sha(d)}  {n}\n" for n, d in sorted(files.items()))
    groups = "\n".join(
        f'run_step {g} env {TRACE_ENV} python3 -u /tmp/kpd/kpd/diag.py --mode group '
        f'--group {g} --out "$OUT/{g}"' for g in GROUPS)
    body = f"""set -uo pipefail
ulimit -c 0
export TMPDIR=/tmp/tpu_logs/tmp PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" /tmp/kpd /tmp/kef /tmp/tpu_logs/profile
OUT="${{ARTIFACT_LOCAL_DIR:?}}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
cd /tmp/kpd
base64 -d > bundle.tgz <<'EOF_B64'
{base64.encodebytes(blob).decode()}EOF_B64
tar -xzf bundle.tgz
cat > BUNDLE_SHA256SUMS <<'EOF_SUMS'
{sums}EOF_SUMS
sha256sum -c BUNDLE_SHA256SUMS > "$OUT/bundle_check.txt" || exit 5
cp BUNDLE_SHA256SUMS "$OUT/bundle_SHA256SUMS"
rm -rf /tmp/kef/freeze && cp -a /tmp/kpd/freeze /tmp/kef/freeze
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
# 1. Frozen bench v3, unchanged (writes $OUT/dsa_indexer_topk_prefill, fetches framework).
run_step freeze env FREEZE_DIR=/tmp/kef/freeze bash /tmp/kef/freeze/run_job.sh
test -f /tmp/kef/vllm-torchtpu-src/src/vllm_torchtpu/__init__.py || exit 3
export PYTHONPATH="/tmp/kef/freeze:/tmp/kef/vllm-torchtpu-src/src:/tmp/kpd/pack:${{PYTHONPATH:-}}"
export TPU_GLM_DENSE_INDEXER_V2=1 KPD_FREEZE_DIR=/tmp/kef/freeze
python3 -c "import vllm_torchtpu as v; print(v.__file__); assert v.__file__.startswith('/tmp/kef/vllm-torchtpu-src')" || exit 6
# 2. Arm 0 deep profile.
run_step deep env {TRACE_ENV} LIBTPU_INIT_ARGS="{MECH_A}" python3 -u /tmp/kpd/kpd/diag.py --mode deep --out "$OUT/deep"
# 3-6. Diagnostic groups.
{groups}
# 7. Timeline split + L1 counter report.
mkdir -p "$OUT/analysis"
for d in dsa_indexer_topk_prefill/xprof deep/profile {' '.join(f'{g}/profile' for g in GROUPS)}; do
  if [ -d "$OUT/$d" ]; then
    tag=$(echo "$d" | tr '/' '_')
    run_step "timeline_$tag" env PYTHONPATH=/tmp/kpd/tools python3 /tmp/kpd/kpd/trace_timeline.py "$OUT/$d" "$OUT/analysis/timeline_$tag.json"
  fi
done
XP=$(find "$OUT/deep/profile/deep_counters" -name '*.xplane.pb' 2>/dev/null | head -1)
if [ -n "$XP" ]; then
  for pat in fp8_paged_mqa_logits streaming_topk; do
    run_step "l1_$pat" env PYTHONPATH=/tmp/kpd/tools python3 -m kernel_xprof_report --xplane "$XP" --op-pattern "$pat" --no-xprof-cli --output-json "$OUT/analysis/l1_$pat.json" --output-md "$OUT/analysis/l1_$pat.md"
  done
fi
cat "$STATUS"
( cd "$OUT" && find . -type f ! -name SHA256SUMS.artifact -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.artifact )
echo KPD_JOB_COMPLETE
"""
    cmd = ("cat > /tmp/kpd_main.sh <<'EOF_KPD_MAIN'\n" + body
           + "EOF_KPD_MAIN\nexec bash /tmp/kpd_main.sh\n")
    return cmd, sha(blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = bundle_files()
    cmd, blob_sha = command(files)
    assert len(cmd.encode()) < 120 * 1024, f"command {len(cmd)} B exceeds MAX_ARG_STRLEN margin"
    manifest = dict(
        name=f"kpd-dsa-indexer-prefill-r0-{a.run_id}", exp_type="TRAINING", group=GROUP,
        cluster_name=CLUSTER, artifact_type="metrics",
        tags=["kernel-perf-diagnosis", "dsa_indexer_topk", "prefill", "round0"],
        role_to_task_spec=dict(worker=dict(
            command=cmd, image=IMAGE, shared_memory_size="64Gi",
            envs=dict(KEF_IMAGE=IMAGE, PYTHONUNBUFFERED="1", TMPDIR="/tmp/tpu_logs/tmp"),
            **DEVICE)))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "bundle_SHA256SUMS").write_text(
        "".join(f"{sha(d)}  {n}\n" for n, d in sorted(files.items())))
    print(json.dumps(dict(manifest=str(out / "manifest.json"), command_bytes=len(cmd),
                          bundle_sha256=blob_sha, files=len(files)), indent=1))


if __name__ == "__main__":
    main()
