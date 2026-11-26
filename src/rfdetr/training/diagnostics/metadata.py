# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""``run_metadata.json``: what a run was, written once at its start."""

from __future__ import annotations

import importlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUN_METADATA_NAME = "run_metadata.json"


def _version(module: str) -> str | None:
    try:
        return str(importlib.import_module(module).__version__)
    except Exception:
        return None


def package_git_state(package_dir: Path) -> dict[str, Any]:
    """Git commit and dirty flag of the checkout containing ``package_dir``; ``None`` values when unavailable."""
    state: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        base = ["git", "-C", str(package_dir)]
        state["commit"] = subprocess.run(
            [*base, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        status = subprocess.run(
            [*base, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        state["dirty"] = bool(status.strip())
    except Exception:
        pass
    return state


def library_versions() -> dict[str, str | None]:
    """Versions of torch, lightning, albumentations, numpy and pillow (plus python and CUDA)."""
    import torch

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None),
        "pytorch_lightning": _version("pytorch_lightning"),
        "lightning": _version("lightning"),
        "albumentations": _version("albumentations"),
        "numpy": _version("numpy"),
        "pillow": _version("PIL"),
    }


def gpu_info() -> dict[str, Any] | None:
    """Name, capability and memory of the current CUDA device, or ``None`` without one."""
    import torch

    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "name": props.name,
        "capability": f"{props.major}.{props.minor}",
        "total_memory_gb": round(props.total_memory / 1024**3, 2),
        "multi_processor_count": props.multi_processor_count,
    }


def build_run_metadata(
    *,
    train_config: dict[str, Any],
    model_config: dict[str, Any],
    group_rows: list[dict[str, Any]],
    runtime: dict[str, Any],
    package_dir: Path,
) -> dict[str, Any]:
    """Assemble the run metadata mapping.

    Args:
        train_config: Fully resolved training configuration (``model_dump``).
        model_config: Fully resolved model configuration.
        group_rows: Parameter-group table from :func:`rfdetr.training.diagnostics.train_stats.build_group_table`.
        runtime: Trainer-derived values (steps per epoch, micro-batch, accumulation, precision, ...).
        package_dir: Directory of this package, for the git state.
    """
    return {
        "schema_version": 1,
        "written_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_git": package_git_state(package_dir),
        "versions": library_versions(),
        "gpu": gpu_info(),
        "hostname": platform.node(),
        "pid": os.getpid(),
        "runtime": runtime,
        "train_config": train_config,
        "model_config": model_config,
        "parameter_groups": group_rows,
    }


def write_run_metadata(output_dir: Path, metadata: dict[str, Any], *, resumed: bool) -> Path:
    """Write ``run_metadata.json`` atomically.

    A resumed run keeps the original and writes ``run_metadata.resume_<UTC>.json`` instead.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / RUN_METADATA_NAME
    if resumed and path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = output_dir / f"run_metadata.resume_{stamp}.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path
