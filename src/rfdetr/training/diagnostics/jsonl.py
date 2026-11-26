# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Atomic, resume-safe ``epoch_diagnostics.jsonl`` writer."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
JSONL_NAME = "epoch_diagnostics.jsonl"


def _clean(value: Any) -> Any:
    """Make ``value`` strict-JSON safe: NaN and infinities become ``None``; numpy scalars and arrays become Python."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return _clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def append_epoch_record(path: Path, record: dict[str, Any]) -> None:
    """Append one self-describing JSON object as one line, never touching earlier lines.

    The line is written with a single ``write`` on a file opened in append mode and fsynced, so a reader sees either
    the whole line or none of it. If an earlier crash left the file without a trailing newline, a newline is written
    first so the torn fragment stays on its own (unparsable) line instead of corrupting this record. Resumed runs
    append: an epoch that is re-run after resuming from an older checkpoint appears twice, and the later line wins.

    Args:
        path: ``epoch_diagnostics.jsonl`` path; the parent directory is created.
        record: JSON-serialisable mapping. ``schema_version`` is added if missing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"schema_version": SCHEMA_VERSION, **record}
    line = json.dumps(_clean(body), separators=(",", ":"), allow_nan=False) + "\n"
    needs_break = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            needs_break = handle.read(1) != b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (("\n" if needs_break else "") + line).encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def read_epoch_records(path: Path) -> list[dict[str, Any]]:
    """Read every parseable line; torn lines are skipped.

    Later lines for the same epoch come later in the list.
    """
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records
