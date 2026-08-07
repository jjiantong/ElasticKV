"""Collect the small client-side provenance set used by quality runs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shlex
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_client_environment(
    repo_root: str | Path, command: list[str] | None = None
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    status = _git(root, "status", "--porcelain")
    cuda_version, cuda_reason = None, None
    try:
        import torch

        cuda_version = torch.version.cuda
        if not torch.cuda.is_available():
            cuda_reason = "torch.cuda.is_available() returned false"
    except Exception as exc:
        cuda_reason = f"{type(exc).__name__}: {exc}"
    return {
        "client_git_branch": _git(root, "branch", "--show-current"),
        "client_git_commit": _git(root, "rev-parse", "HEAD"),
        "client_git_dirty": bool(status) if status is not None else None,
        "client_hostname": socket.gethostname(),
        "client_platform": platform.platform(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": _version("torch"),
        "cuda_version": cuda_version,
        "cuda_unavailable_reason": cuda_reason,
        "triton_version": _version("triton"),
        "client_command": shlex.join(command or [sys.executable, *sys.argv]),
        "environment_collected_at": utc_now(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()
    print(
        json.dumps(
            collect_client_environment(args.repo_root),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
