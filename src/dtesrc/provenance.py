"""Provenance fields shared by corpus manifests and (later) experiment records."""

from __future__ import annotations

import datetime as dt
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

from .paths import REPO_ROOT


# What determines an output: code and settings. Generated outputs (manifests, statistics,
# splits, results) are excluded, so regenerating them does not mark later outputs dirty.
CODE_PATHS = ("src", "scripts", "configs", "tools", "pyproject.toml", "uv.lock", ".python-version")


def git_commit() -> str:
    """Current commit, suffixed with '-dirty' if code or settings differ from it
    (modified or new files under CODE_PATHS)."""
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        sha = run("rev-parse", "HEAD")
        dirty = run("status", "--porcelain", "--untracked-files=normal", "--", *CODE_PATHS)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def environment() -> dict:
    import numpy
    import zstandard
    return {
        "python": sys.version.split()[0],
        "zstandard": zstandard.__version__,
        "libzstd": ".".join(map(str, zstandard.ZSTD_VERSION)),
        "numpy": numpy.__version__,
        "platform": platform.platform(),
    }


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def provenance(script: str) -> dict:
    return {"script": script, "git_commit": git_commit(), "created_utc": now_utc(),
            "environment": environment()}


def hardware() -> dict:
    """CPU model, logical cores and RAM (Linux /proc; best effort elsewhere)."""
    import os
    info = {"logical_cpus": os.cpu_count(), "machine": platform.machine()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                info["mem_total_gib"] = round(int(line.split()[1]) / 2**20, 1)
                break
    except OSError:
        pass
    return info
