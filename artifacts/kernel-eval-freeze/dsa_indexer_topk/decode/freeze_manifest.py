"""Write FREEZE.md: SHA-256 of every frozen instrument file (the manifest itself excluded)."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = ("render.py", "bench.py", "inputs.py", "arm0.py", "spec.py", "freeze_manifest.py")
ROLE = {
    "render.py": "Falcon manifest renderer (embeds bench/inputs/arm0/spec; env, image, hardware)",
    "bench.py": "benchmark: M1-M4 / M6 protocol, A/A, noise algorithm, HLO inventory",
    "inputs.py": "deterministic synthetic inputs + distribution / context sweeps",
    "arm0.py": "Arm 0 wrapper: glm52_dense_indexer_dcp with production kwargs; framework hashes",
    "spec.py": "byte-identical copy of target-breakdown task-pack spec.py (shapes, make_case)",
    "freeze_manifest.py": "this generator",
}


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes()).hexdigest()


def table():
    return {f: sha(f) for f in FROZEN}


def framework_hashes():
    """FRAMEWORK_FILES_SHA256 from arm0.py, read with ast (no numpy/jax import needed)."""
    import ast
    tree = ast.parse((HERE / "arm0.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "FRAMEWORK_FILES_SHA256" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("FRAMEWORK_FILES_SHA256 not found in arm0.py")


if __name__ == "__main__":
    rows = "\n".join(f"| `{f}` | `{h}` | {ROLE[f]} |" for f, h in table().items())
    fw = "\n".join(f"| `{p}` | `{h}` |" for p, h in framework_hashes().items())
    body = sys.stdin.read() if not sys.stdin.isatty() else ""
    print(f"""# FREEZE — dsa_indexer_topk / decode（kernel-eval-freeze v1）

只读评测文件（本文件自身不计入）。基线 job 运行的就是这些文件：render.py 把
bench.py / arm0.py / inputs.py / spec.py 打包进 manifest，job 内逐文件重算 SHA-256 并与渲染时的值比对，
不一致即失败。

| 文件 | SHA-256 | 作用 |
|---|---|---|
{rows}

## Arm 0 身份（框架文件，vllm-torchtpu 5d6a8c6e7ac05334acb87df40d0d639b050dfef5）

job 内对实际 import 的源码重算并断言一致（见 `runtime.json`）。

| 路径 | SHA-256 |
|---|---|
{fw}

镜像 `docker.io/vllm/vllm-torchtpu:nightly-20261208-722b57f-v0.34.0`；env `TPU_DCP_INDEXER_LOCAL_WINDOW=49152`、
`TPU_GLM_DENSE_INDEXER_V2=1`、`TPU_SKIP_MDS_QUERY=1`，其余按框架默认。
spec.py 与任务包 `artifacts/target-breakdown/kernels/dsa_indexer_topk/decode/spec.py` 逐字节相同。
{body}""")
