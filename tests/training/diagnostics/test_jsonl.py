# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the resume-safe ``epoch_diagnostics.jsonl`` writer."""

import json

from rfdetr.training.diagnostics.jsonl import SCHEMA_VERSION, append_epoch_record, read_epoch_records


def test_each_record_is_one_schema_versioned_line(tmp_path) -> None:
    path = tmp_path / "epoch_diagnostics.jsonl"
    append_epoch_record(path, {"epoch": 0, "x": 1})
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"schema_version": SCHEMA_VERSION, "epoch": 0, "x": 1}


def test_resume_appends_and_never_rewrites_earlier_epochs(tmp_path) -> None:
    path = tmp_path / "epoch_diagnostics.jsonl"
    for epoch in range(3):
        append_epoch_record(path, {"epoch": epoch})
    before = path.read_bytes()
    # a "resumed process" appends epochs 3 and 4 through a fresh call
    append_epoch_record(path, {"epoch": 3, "resumed_run": True})
    append_epoch_record(path, {"epoch": 4, "resumed_run": True})
    after = path.read_bytes()
    assert after.startswith(before)
    assert [r["epoch"] for r in read_epoch_records(path)] == [0, 1, 2, 3, 4]


def test_epoch_rerun_after_resume_appears_twice_later_line_last(tmp_path) -> None:
    path = tmp_path / "epoch_diagnostics.jsonl"
    append_epoch_record(path, {"epoch": 2, "v": "first"})
    append_epoch_record(path, {"epoch": 2, "v": "rerun"})
    assert [r["v"] for r in read_epoch_records(path)] == ["first", "rerun"]


def test_torn_trailing_line_is_isolated_not_merged_with_the_next_record(tmp_path) -> None:
    path = tmp_path / "epoch_diagnostics.jsonl"
    append_epoch_record(path, {"epoch": 0})
    with path.open("ab") as handle:
        handle.write(b'{"epoch":1,"trunc')  # crash mid-write, no newline
    append_epoch_record(path, {"epoch": 2})
    assert [r["epoch"] for r in read_epoch_records(path)] == [0, 2]


def test_non_finite_floats_and_numpy_values_become_valid_json(tmp_path) -> None:
    import numpy as np

    path = tmp_path / "epoch_diagnostics.jsonl"
    append_epoch_record(path, {"a": float("nan"), "b": float("inf"), "c": np.float32(1.5), "d": np.arange(2)})
    line = path.read_text().splitlines()[0]
    assert "NaN" not in line and "Infinity" not in line
    rec = json.loads(line)
    assert (rec["a"], rec["b"], rec["c"], rec["d"]) == (None, None, 1.5, [0, 1])
