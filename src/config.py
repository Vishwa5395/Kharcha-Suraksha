"""Project paths, configuration loading, and lightweight resource guards."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import psutil
import yaml


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing `data/` and `configs/`."""
    candidate = (start or Path(__file__).resolve()).resolve()
    if candidate.is_file():
        candidate = candidate.parent

    for parent in [candidate, *candidate.parents]:
        if ((parent / "configs").exists() or (parent / "data").exists()) and (parent / "reports").exists():
            return parent
    raise FileNotFoundError(
        f"Could not locate Kharcha-Suraksha project root from {start or Path(__file__)}"
    )


PROJECT_ROOT = find_project_root()


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "experiment_config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(relative_or_abs: str | Path) -> Path:
    path = Path(relative_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path


def check_resources(label: str = "", min_disk_gb: float = 10.0) -> dict[str, float]:
    """Inspect current RAM and disk space; warn if approaching safety reserve."""
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(PROJECT_ROOT)
    stats = {
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_available_gb": round(vm.available / 1e9, 2),
        "ram_used_pct": round(vm.percent, 1),
        "disk_free_gb": round(disk.free / 1e9, 2),
    }
    prefix = f"[Resource Check - {label}] " if label else "[Resource Check] "
    print(
        f"{prefix}RAM avail: {stats['ram_available_gb']:.2f}/{stats['ram_total_gb']:.2f} GB "
        f"({stats['ram_used_pct']}% used) | Disk free: {stats['disk_free_gb']:.2f} GB"
    )
    if stats["disk_free_gb"] < min_disk_gb:
        raise RuntimeError(
            f"Free disk space ({stats['disk_free_gb']:.2f} GB) is below the "
            f"safety reserve ({min_disk_gb:.2f} GB)."
        )
    return stats
