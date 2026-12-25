# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Automated 4-chip E2E A/B harness for GLM-5.4 Loop1->Loop2 gathered-KV reuse."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
from http.client import HTTPConnection
from pathlib import Path
from typing import Any


def _cleanup_processes() -> None:
    me = os.getpid()
    pp = os.getppid()
    patterns = (
        "vllm.entrypoints",
        "scripts/glm54_bench/serve.py",
        "VLLM::EngineCore",
        "VLLM::Worker",
        "EngineCore_DP",
    )
    for path in sorted(glob.glob("/proc/[0-9]*/cmdline")):
        try:
            pid = int(path.split("/")[2])
            if pid in (1, me, pp):
                continue
            cmd = (
                Path(path)
                .read_bytes()
                .replace(b"\x00", b" ")
                .decode("utf-8", "replace")
            )
            if any(p in cmd for p in patterns):
                os.kill(pid, signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
            continue
    time.sleep(2.0)


def _wait_ready(proc: subprocess.Popen[Any], port: int, timeout_s: int, log_path: Path) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError(
                f"Server exited early with code {proc.returncode}:\n{tail}"
            )
        conn = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            if resp.status == 200:
                return round(time.monotonic() - t0, 2)
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(2.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    raise TimeoutError(f"Server did not become healthy within {timeout_s}s:\n{tail}")


def _parse_server_log(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    mem_stats = [
        line.strip()
        for line in text.splitlines()
        if "Memory statistics |" in line
    ]
    tpu_blocks = [
        int(m)
        for m in re.findall(r"(?:TPU blocks|num_gpu_blocks_override)[=:\s]+(\d+)", text)
    ]
    kv_tokens = [
        line.strip()
        for line in text.splitlines()
        if "TPU KV cache size" in line or "TPU blocks" in line or "num_gpu_blocks" in line
    ]
    verify_48_count = text.count("GLM Loop verify rows=48")
    return {
        "memory_statistics": mem_stats,
        "parsed_block_counts": tpu_blocks,
        "kv_cache_lines": kv_tokens[:16],
        "verify_rows_48_count": verify_48_count,
    }


def _run_variant(
    repo: Path,
    model: Path,
    mode: str,
    share_gather_kv: bool,
    out_dir: Path,
    decode_output_len: int,
    trials: int,
) -> dict[str, Any]:
    tag = "opt" if share_gather_kv else "base"
    log_path = out_dir / f"{mode}_{tag}.log"
    smoke_out = out_dir / f"{mode}_{tag}_smoke.json"
    long_out = out_dir / f"{mode}_{tag}_long.json"

    _cleanup_processes()
    env = os.environ.copy()
    env["TPU_GLM_LOOP_SHARE_GATHER_KV"] = "1" if share_gather_kv else "0"
    jax_cache = out_dir.parent / "jax-cache"
    jax_cache.mkdir(parents=True, exist_ok=True)
    env.setdefault("JAX_COMPILATION_CACHE_DIR", str(jax_cache))
    env.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    tcmalloc = Path("/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4")
    if tcmalloc.is_file() and "LD_PRELOAD" not in env:
        env["LD_PRELOAD"] = str(tcmalloc)

    serve_cmd = [
        sys.executable,
        str(repo / "scripts/glm54_bench/serve.py"),
        "--mode",
        mode,
        "--model",
        str(model),
    ]
    print(f"[{mode}:{tag}] Starting server: {' '.join(serve_cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            serve_cmd,
            cwd=str(repo),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            boot_s = _wait_ready(proc, 8000, timeout_s=1800, log_path=log_path)
            print(f"[{mode}:{tag}] Server ready in {boot_s}s", flush=True)

            smoke_cmd = [
                sys.executable,
                str(repo / "scripts/glm54_bench/smoke.py"),
                "--boundaries",
                "--output",
                str(smoke_out),
            ]
            if mode == "pp4":
                smoke_cmd.append("--pipeline")
            else:
                smoke_cmd.append("--decode-batch")
            print(f"[{mode}:{tag}] Running smoke: {' '.join(smoke_cmd)}", flush=True)
            subprocess.run(smoke_cmd, cwd=str(repo), env=env, check=True, timeout=420)

            long_result: dict[str, Any] | None = None
            if mode in ("pp4", "mtp5"):
                lc_mode = "prefill" if mode == "pp4" else "decode"
                long_cmd = [
                    sys.executable,
                    str(repo / "scripts/glm54_bench/smoke.py"),
                    "--long-context",
                    lc_mode,
                    "--trials",
                    str(trials),
                    "--output",
                    str(long_out),
                ]
                if lc_mode == "decode":
                    long_cmd.extend(["--output-len", str(decode_output_len)])
                print(
                    f"[{mode}:{tag}] Running long-context: {' '.join(long_cmd)}",
                    flush=True,
                )
                subprocess.run(
                    long_cmd, cwd=str(repo), env=env, check=True, timeout=600
                )
                long_result = json.loads(long_out.read_text(encoding="utf-8"))
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            _cleanup_processes()

    smoke_result = json.loads(smoke_out.read_text(encoding="utf-8"))
    log_summary = _parse_server_log(log_path)
    return {
        "boot_s": boot_s,
        "log": log_summary,
        "smoke": smoke_result,
        "long_context": long_result,
    }


def _compare_mode(mode: str, base: dict[str, Any], opt: dict[str, Any]) -> dict[str, Any]:
    b_smoke = base["smoke"]
    o_smoke = opt["smoke"]
    probe_match = b_smoke["probe"]["token_ids"] == o_smoke["probe"]["token_ids"]
    boundaries_match = [
        b["token_ids"] == o["token_ids"]
        for b, o in zip(b_smoke["boundaries"], o_smoke["boundaries"], strict=True)
    ]
    extra_match: dict[str, Any] = {}
    if mode == "pp4":
        extra_match["pipeline_single_match"] = (
            b_smoke["pipeline"]["single"] == o_smoke["pipeline"]["single"]
        )
        extra_match["pipeline_serial_match"] = (
            b_smoke["pipeline"]["serial"] == o_smoke["pipeline"]["serial"]
        )
        extra_match["pipeline_concurrent_match"] = (
            b_smoke["pipeline"]["concurrent"] == o_smoke["pipeline"]["concurrent"]
        )
    else:
        decode_matches = [
            b == o
            for b, o in zip(b_smoke["decode"], o_smoke["decode"], strict=True)
        ]
        extra_match["decode_batch_exact_matches"] = sum(decode_matches)
        extra_match["decode_batch_total"] = len(decode_matches)

    long_cmp: dict[str, Any] | None = None
    if base["long_context"] is not None and opt["long_context"] is not None:
        bl = base["long_context"]
        ol = opt["long_context"]
        lc_matches = [
            b == o for b, o in zip(bl["token_ids"], ol["token_ids"], strict=True)
        ]
        long_cmp = {
            "exact_seq_matches": sum(lc_matches),
            "total_seqs": len(lc_matches),
            "base_warm_wall_s": round(bl["warm_wall_s"], 4),
            "opt_warm_wall_s": round(ol["warm_wall_s"], 4),
            "base_hot_wall_s": round(bl["hot_wall_s"], 4),
            "opt_hot_wall_s": round(ol["hot_wall_s"], 4),
            "hot_delta_pct": round(
                (ol["hot_wall_s"] - bl["hot_wall_s"]) / bl["hot_wall_s"] * 100.0, 2
            ),
            "base_hot_tok_s_per_chip": round(bl["hot_tokens_per_s_per_chip"], 2),
            "opt_hot_tok_s_per_chip": round(ol["hot_tokens_per_s_per_chip"], 2),
        }

    return {
        "mode": mode,
        "probe_exact_match": probe_match,
        "boundaries_exact_matches": f"{sum(boundaries_match)}/{len(boundaries_match)}",
        **extra_match,
        "base_log": base["log"],
        "opt_log": opt["log"],
        "long_context": long_cmp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/tmp/rx/vllm-torchtpu"))
    parser.add_argument("--model", type=Path, default=Path("/tmp/rx/glm-loop"))
    parser.add_argument("--modes", nargs="+", default=["pp4", "dcp2", "mtp5"])
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/rx/e2e"))
    parser.add_argument("--decode-output-len", type=int, default=256)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}
    for mode in args.modes:
        base = _run_variant(
            args.repo,
            args.model,
            mode,
            share_gather_kv=False,
            out_dir=args.out_dir,
            decode_output_len=args.decode_output_len,
            trials=args.trials,
        )
        opt = _run_variant(
            args.repo,
            args.model,
            mode,
            share_gather_kv=True,
            out_dir=args.out_dir,
            decode_output_len=args.decode_output_len,
            trials=args.trials,
        )
        summary = _compare_mode(mode, base, opt)
        (args.out_dir / f"{mode}_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)
        summaries[mode] = summary

    (args.out_dir / "all_e2e_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
