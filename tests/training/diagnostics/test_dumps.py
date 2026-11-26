# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the per-epoch COCO-results prediction dumps."""

import gzip
import json

import numpy as np

from rfdetr.training.diagnostics import dumps
from rfdetr.training.diagnostics.metrics import ImageDet, ImageGT


def _dets() -> dict[int, ImageDet]:
    """Detections of image 7 (three boxes) and of an empty image 9.

    Examples:
        >>> sorted(_dets())
        [7, 9]
    """
    return {
        7: ImageDet(
            np.array([[10.0, 20.0, 30.0, 60.0], [0.0, 0.0, 5.0, 5.0], [1.0, 1.0, 2.0, 2.0]]),
            np.array([0.5, 0.9, 0.005]),
            np.array([0, 1, 0]),
        ),
        9: ImageDet(np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64)),
    }


def test_path_is_zero_padded_epoch_and_track(tmp_path) -> None:
    assert dumps.dump_path(tmp_path, 7, "ema") == tmp_path / "val_predictions" / "epoch_007_ema.json.gz"


def test_dump_is_gzip_coco_results_with_floor_ordering_and_category_mapping(tmp_path) -> None:
    path = dumps.write_prediction_dump(tmp_path, 3, "raw", _dets(), {0: 11, 1: 22}, score_floor=0.01, max_per_image=100)
    with gzip.open(path, "rt") as handle:
        records = json.load(handle)
    assert records == [
        {"image_id": 7, "category_id": 22, "bbox": [0.0, 0.0, 5.0, 5.0], "score": 0.9},
        {"image_id": 7, "category_id": 11, "bbox": [10.0, 20.0, 20.0, 40.0], "score": 0.5},
    ]


def test_max_per_image_keeps_the_highest_scores(tmp_path) -> None:
    path = dumps.write_prediction_dump(tmp_path, 0, "ema", _dets(), {}, score_floor=0.0, max_per_image=2)
    with gzip.open(path, "rt") as handle:
        scores = [r["score"] for r in json.load(handle)]
    assert scores == [0.9, 0.5]


def test_dump_leaves_no_temporary_file(tmp_path) -> None:
    dumps.write_prediction_dump(tmp_path, 0, "raw", _dets(), {}, score_floor=0.0, max_per_image=100)
    assert [p.name for p in (tmp_path / "val_predictions").iterdir()] == ["epoch_000_raw.json.gz"]


def test_ground_truth_is_written_once_with_the_input_scale(tmp_path) -> None:
    gts = {5: ImageGT(5, np.array([[0.0, 0.0, 10.0, 20.0]]), np.array([1]), (0.5, 0.25), (480, 640))}
    path = dumps.write_ground_truth_once(tmp_path, gts, {1: 22}, {1: "ball"})
    first = path.read_bytes()
    dumps.write_ground_truth_once(tmp_path, {}, {}, {})  # a later call must not overwrite
    assert path.read_bytes() == first
    with gzip.open(path, "rt") as handle:
        data = json.load(handle)
    assert data["classes"] == {"22": "ball"}
    assert data["images"][0] == {
        "image_id": 5,
        "orig_size_hw": [480, 640],
        "input_scale_xy": [0.5, 0.25],
        "bbox": [[0.0, 0.0, 10.0, 20.0]],
        "category_id": [22],
    }
