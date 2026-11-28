#!/usr/bin/env python3
"""Submit the current workspace to the configured remote GPU worker."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    "wandb",
    "checkpoints",
    ".cache",
}
EXCLUDE_EXTS = {".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".pyc", ".pyo"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per source file


def build_tarball(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
            for fname in filenames:
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() in EXCLUDE_EXTS:
                    continue
                try:
                    if fpath.stat().st_size > MAX_FILE_BYTES:
                        continue
                except OSError:
                    continue
                rel = fpath.relative_to(root).as_posix()
                tar.add(fpath, arcname=rel)
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a command on a remote GPU worker.")
    parser.add_argument(
        "--gpu",
        default="l4",
        choices=["l4", "a10g", "a100", "h100", "h100-vllm", "h100x8", "cpp-build"],
        help="Target worker tier (default: l4)",
    )
    parser.add_argument(
        "--cmd",
        required=True,
        help="Shell command to execute inside the workspace on the remote GPU",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=480,
        help="Timeout in seconds (default: 480, max: 1200)",
    )
    parser.add_argument(
        "--workdir",
        default=".",
        help="Directory to upload (default: current directory)",
    )
    args = parser.parse_args()

    worker_url = os.environ.get("GPU_WORKER_URL", "http://127.0.0.1:18765").rstrip("/")
    root = Path(args.workdir).resolve()
    bundle = build_tarball(root)

    payload = json.dumps(
        {
            "gpu": args.gpu,
            "cmd": args.cmd,
            "timeout_s": min(max(args.timeout, 30), 1200),
            "workdir": str(root),
            "bundle_b64": base64.b64encode(bundle).decode("ascii"),
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{worker_url}/run",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=min(args.timeout + 180, 1400)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"[run_gpu] HTTP {e.code}: {body}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"[run_gpu] Request failed: {e}", file=sys.stderr)
        return 1

    gpu_name = data.get("gpu_name", args.gpu)
    duration = data.get("duration_s", 0.0)
    print(f"[run_gpu] GPU: {gpu_name} | duration: {duration:.2f}s | exit: {data.get('returncode')}")
    stdout = data.get("stdout", "")
    stderr = data.get("stderr", "")
    if stdout:
        sys.stdout.write(stdout)
        if not stdout.endswith("\n"):
            sys.stdout.write("\n")
    if stderr:
        sys.stderr.write(stderr)
        if not stderr.endswith("\n"):
            sys.stderr.write("\n")

    # Optionally write returned small artifact files (e.g. metrics.json) back to workdir
    for rel_path, b64_content in (data.get("output_files") or {}).items():
        target = (root / rel_path).resolve()
        if str(target).startswith(str(root)):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(b64_content))

    return int(data.get("returncode", 1))


if __name__ == "__main__":
    raise SystemExit(main())
