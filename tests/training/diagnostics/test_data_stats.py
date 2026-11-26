# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the batch statistics."""

import numpy as np
import pytest

from rfdetr.training.diagnostics import data_stats


def test_percentiles_fractions_and_shapes_with_known_values() -> None:
    stats = data_stats.DataStats()
    stats.add_batch_shape(736, 1280)
    stats.add_batch_shape(736, 1280)
    stats.add_batch_shape(640, 640)
    # one 100x100 batch; normalised cx,cy,w,h,label: short sides 2, 4, 6, 8, 10 px for class 0
    rows = np.array([[0.5, 0.5, s / 100, s / 100, 0] for s in (2, 4, 6, 8, 10)])
    stats.add_sampled_boxes(rows, n_images=4, n_empty_images=1, height=100, width=100)
    out = stats.summary({0: "cone", 1: "ball"})
    cone = out["classes"]["cone"]
    assert cone["boxes_seen"] == 5
    assert cone["short_side_percentiles"]["p50"] == pytest.approx(6.0)
    assert cone["short_side_percentiles"]["p5"] == pytest.approx(2.4)
    assert cone["frac_short_lt3"] == pytest.approx(0.2)
    assert cone["frac_short_lt6"] == pytest.approx(0.4)
    assert out["frac_images_without_boxes"] == pytest.approx(0.25)
    assert out["batch_shape_counts"] == {"640x640": 1, "736x1280": 2}
    assert out["classes"]["ball"]["short_side_percentiles"] is None


def test_width_is_measured_in_input_pixels_on_a_non_square_batch() -> None:
    stats = data_stats.DataStats()
    stats.add_sampled_boxes(np.array([[0.5, 0.5, 0.1, 0.5, 0]]), 1, 0, height=100, width=200)
    cone = stats.summary({0: "cone"})["classes"]["cone"]
    assert cone["width_percentiles"]["p50"] == pytest.approx(20.0)
    assert cone["short_side_percentiles"]["p50"] == pytest.approx(20.0)


def test_reset_clears_everything() -> None:
    stats = data_stats.DataStats()
    stats.add_batch_shape(10, 10)
    stats.reset()
    assert stats.summary({})["batch_shape_counts"] == {}


def test_flatten_scalars_names() -> None:
    stats = data_stats.DataStats()
    stats.add_sampled_boxes(np.array([[0.5, 0.5, 0.05, 0.05, 0]]), 1, 0, height=100, width=100)
    flat = data_stats.flatten_scalars(stats.summary({0: "cone"}))
    assert flat["data_diag/boxes_seen/cone"] == 1.0
    assert flat["data_diag/frac_short_lt6/cone"] == 1.0
