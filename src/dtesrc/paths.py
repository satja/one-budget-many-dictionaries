"""Repository and data locations.

Large data can live outside the repository: set ``DTESRC_DATA`` to a directory
that contains ``raw/`` and ``processed/``. Locations recorded in
``data/datasets.csv`` and in manifests are relative to that data root, so they
stay valid when the data moves to another disk or machine.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Tracked metadata always lives in the repository.
CATALOG = REPO_ROOT / "data" / "datasets.csv"
MANIFESTS = REPO_ROOT / "data" / "manifests"
CONFIGS = REPO_ROOT / "configs"
RESULTS = REPO_ROOT / "results"


def data_root() -> Path:
    return Path(os.environ.get("DTESRC_DATA", REPO_ROOT / "data")).resolve()


def raw_dir() -> Path:
    return data_root() / "raw"


def processed_dir() -> Path:
    return data_root() / "processed"


def rel_to_data(path: Path) -> str:
    """Path as recorded in the catalogue/manifests: relative to the data root."""
    return Path(path).resolve().relative_to(data_root()).as_posix()
