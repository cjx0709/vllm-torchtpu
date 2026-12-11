#!/usr/bin/env bash
# Worker entry for the frozen dsa_indexer_topk/prefill baseline job.
# Expects the frozen files in $FREEZE_DIR (unpacked by the manifest command) and
# FREEZE.sha256 listing them. Fails on any hash mismatch.
set -euo pipefail
ulimit -c 0
SHA="5d6a8c6e7ac05334acb87df40d0d639b050dfef5"
FREEZE_DIR="${FREEZE_DIR:-/tmp/kef/freeze}"
OUT="${ARTIFACT_LOCAL_DIR:?}/dsa_indexer_topk_prefill"
mkdir -p "$OUT" /tmp/tpu_logs/tmp
export TMPDIR=/tmp/tpu_logs/tmp
cd "$FREEZE_DIR"
sha256sum -c FREEZE.sha256 | tee "$OUT/freeze_check.txt"
cp -a "$FREEZE_DIR" "$OUT/freeze"

python3 - "$SHA" <<'PY'
import io, pathlib, sys, tarfile, time, urllib.request
sha = sys.argv[1]
url = f"https://github.com/vllm-project/vllm-torchtpu/archive/{sha}.tar.gz"
dest = pathlib.Path("/tmp/kef/vllm-torchtpu-src")
dest.mkdir(parents=True, exist_ok=True)
for attempt in range(5):
    try:
        data = urllib.request.urlopen(url, timeout=120).read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for m in tf.getmembers():
                parts = m.name.split("/", 1)
                if not m.isfile() or len(parts) < 2 or not parts[1].startswith("src/"):
                    continue
                f = dest / parts[1]
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(tf.extractfile(m).read())
        break
    except Exception as e:  # noqa: BLE001
        print(f"download attempt {attempt + 1} failed: {e}", flush=True)
        time.sleep(3)
else:
    raise RuntimeError("failed to download framework tarball")
assert (dest / "src/vllm_torchtpu/__init__.py").is_file()
PY
if [[ -d /workspace/vllm-torchtpu/src/vllm_torchtpu ]]; then
  rm -rf /workspace/vllm-torchtpu/src/vllm_torchtpu
  cp -a /tmp/kef/vllm-torchtpu-src/src/vllm_torchtpu /workspace/vllm-torchtpu/src/vllm_torchtpu
fi
export PYTHONPATH="$FREEZE_DIR:/tmp/kef/vllm-torchtpu-src/src:${PYTHONPATH:-}"
export TPU_GLM_DENSE_INDEXER_V2=1

python3 - "$OUT" "$SHA" <<'PY'
import hashlib, importlib.metadata as md, json, os, pathlib, sys
import vllm_torchtpu
root = pathlib.Path(vllm_torchtpu.__file__).parent
want = {
    "kernels/deepseek_v41/index_selection/glm52_dense.py": "d44c886b093b7fa71be4d2fe68453f8526074360a77791facb9d0250a188cfde",
    "kernels/deepseek_v41/index_selection/fp8/dense_logits_v2.py": "f3849c3153ee2c296662bb7353712a714b81c110143e71ff8110412955c5d294",
    "kernels/deepseek_v41/index_selection/fp8/cache.py": "bc84d23a5b1b844e1a4a76d8630a8edb806a95572216fba700d724348005badd",
    "kernels/deepseek_v4/streamindex_topk/streaming_topk.py": "3006b3f92654b0869fd24a9c7f8e2a297f5c6c6c67e787ad21825c7e70997581",
    "kernels/deepseek_v41/indexer.py": "5d2515d672d0ffdce2fe657578d231879e1c4df65c7e40f9f286f92607fd59d3",
    "layers/adapter/custom_ops/mla_attention_op.py": "eb4bc70cb9ff49ab36f4109ebdeaa4f900cebae676c148de73314077af1e0d6a",
}
got = {k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in want}
bad = {k: v for k, v in got.items() if v != want[k]}
assert not bad, f"framework source sha mismatch: {bad}"
pkgs = {}
for k in ["torch", "torch-tpu", "jax", "jaxlib", "libtpu", "vllm", "vllm-torchtpu", "numpy", "ml-dtypes"]:
    try:
        pkgs[k] = md.version(k)
    except Exception:  # noqa: BLE001
        pkgs[k] = None
meta = dict(git_sha=sys.argv[2], image=os.environ.get("KEF_IMAGE"),
            vllm_torchtpu_file=vllm_torchtpu.__file__, framework_source_sha256=got,
            packages=pkgs, env={k: v for k, v in os.environ.items()
                                if k.startswith(("TPU_", "LIBTPU", "XLA", "JAX"))})
(pathlib.Path(sys.argv[1]) / "runtime.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=1), flush=True)
PY
python3 -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || true

python3 -u "$FREEZE_DIR/bench.py" --out "$OUT" --profile 2>&1 | tee "$OUT/bench.log"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "KEF JOB COMPLETE"
