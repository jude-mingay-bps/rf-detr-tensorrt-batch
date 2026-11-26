# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Known-answer tests for the diagnostics detection metrics (pure numpy)."""

import numpy as np
import pytest

from rfdetr.training.diagnostics import metrics as m

NAMES = {0: "cone", 1: "ball"}


def _box(x: float, y: float, size: float) -> list[float]:
    """Return a square ``xyxy`` box with top-left corner ``(x, y)``.

    Examples:
        >>> _box(1, 2, 3)
        [1, 2, 4, 5]
    """
    return [x, y, x + size, y + size]


def _gt(image_id: int, boxes: list, labels: list, scale=(1.0, 1.0)) -> m.ImageGT:
    """Build ground truth for one image.

    Examples:
        >>> _gt(1, [[0, 0, 2, 2]], [0]).boxes.shape
        (1, 4)
    """
    return m.ImageGT(image_id, np.array(boxes, float).reshape(-1, 4), np.array(labels, np.int64), scale, (100, 100))


def _det(boxes: list, scores: list, labels: list) -> m.ImageDet:
    """Build detections for one image.

    Examples:
        >>> _det([], [], []).boxes.shape
        (0, 4)
    """
    return m.ImageDet(np.array(boxes, float).reshape(-1, 4), np.array(scores, float), np.array(labels, np.int64))


def _evaluate(gts, dets, **kwargs):
    """Run ``evaluate_track`` on a list of ground-truth records and a dict of detections.

    Examples:
        >>> gt = _gt(1, [_box(0, 0, 20)], [0])
        >>> _evaluate([gt], {1: _det([_box(0, 0, 20)], [0.9], [0])})["classes"]["cone"]["ap50"]
        1.0
    """
    return m.evaluate_track({g.image_id: g for g in gts}, dets, NAMES, **kwargs)


class TestBandRanges:
    def test_default_edges_give_four_named_bands(self) -> None:
        assert list(m.band_ranges([6, 10, 16])) == ["lt6", "6to10", "10to16", "ge16"]

    def test_bands_are_half_open(self) -> None:
        assert m.band_ranges([6, 10])["6to10"] == (6.0, 10.0)

    def test_short_side_uses_the_smaller_scaled_side(self) -> None:
        assert m.short_side(np.array([[0, 0, 40.0, 20.0]]), (0.25, 1.0)).tolist() == [10.0]


class TestAveragePrecision:
    def test_perfect_detection_has_ap_one_everywhere(self) -> None:
        gt = _gt(1, [_box(10, 10, 20)], [0])
        out = _evaluate([gt], {1: _det([_box(10, 10, 20)], [0.9], [0])})
        c = out["classes"]["cone"]
        assert (c["ap"], c["ap50"], c["ap75"], c["ar100"]) == (1.0, 1.0, 1.0, 1.0)

    def test_false_positive_ranked_first_halves_ap(self) -> None:
        gt = _gt(1, [_box(10, 10, 20)], [0])
        dets = {1: _det([_box(60, 60, 20), _box(10, 10, 20)], [0.9, 0.8], [0, 0])}
        assert _evaluate([gt], dets)["classes"]["cone"]["ap50"] == pytest.approx(0.5)

    def test_ap75_drops_when_overlap_is_only_loose(self) -> None:
        gt = _gt(1, [_box(0, 0, 20)], [0])
        # IoU of a 20x20 box shifted by 5 px along x is 15*20 / (400+400-300) = 0.6
        dets = {1: _det([_box(5, 0, 20)], [0.9], [0])}
        c = _evaluate([gt], dets)["classes"]["cone"]
        assert (c["ap50"], c["ap75"]) == (1.0, 0.0)

    def test_class_without_ground_truth_reports_none(self) -> None:
        gt = _gt(1, [_box(10, 10, 20)], [0])
        assert _evaluate([gt], {1: _det([], [], [])})["classes"]["ball"]["ap"] is None


class TestSizeBands:
    def test_small_object_found_large_object_missed(self) -> None:
        gt = _gt(1, [_box(10, 10, 4), _box(50, 50, 30)], [0, 0])  # 4 px and 30 px
        dets = {1: _det([_box(10, 10, 4)], [0.9], [0])}
        bands = _evaluate([gt], dets)["classes"]["cone"]["bands"]
        assert bands["lt6"] == {"n_gt": 1, "ap50": 1.0, "recall": 1.0}
        assert bands["ge16"] == {"n_gt": 1, "ap50": 0.0, "recall": 0.0}
        assert bands["6to10"]["n_gt"] == 0 and bands["6to10"]["ap50"] is None

    def test_band_uses_model_input_scale_not_original_pixels(self) -> None:
        # 20 px in the original image at scale 0.25 is 5 px at model input -> the "<6" band.
        gt = _gt(1, [_box(0, 0, 20)], [0], scale=(0.25, 0.25))
        bands = _evaluate([gt], {1: _det([_box(0, 0, 20)], [0.9], [0])})["classes"]["cone"]["bands"]
        assert bands["lt6"]["n_gt"] == 1

    def test_detection_of_another_band_is_ignored_not_a_false_positive(self) -> None:
        # The only false alarm is a large box; it must not lower the <6 band's AP.
        gt = _gt(1, [_box(10, 10, 4)], [0])
        dets = {1: _det([_box(60, 60, 30), _box(10, 10, 4)], [0.95, 0.9], [0, 0])}
        assert _evaluate([gt], dets)["classes"]["cone"]["bands"]["lt6"]["ap50"] == 1.0

    def test_edges_are_configurable(self) -> None:
        gt = _gt(1, [_box(10, 10, 4)], [0])
        out = _evaluate([gt], {1: _det([_box(10, 10, 4)], [0.9], [0])}, size_band_edges=[3, 5])
        assert list(out["classes"]["cone"]["bands"]) == ["lt3", "3to5", "ge5"]
        assert out["classes"]["cone"]["bands"]["3to5"]["n_gt"] == 1


class TestOperatingPoint:
    @staticmethod
    def _scenario():
        """Three ground-truth cones and four detections, one of them a false positive.

        Examples:
            >>> TestOperatingPoint._scenario()[1][1].scores.tolist()
            [0.9, 0.8, 0.7, 0.3]
        """
        # three ground-truth cones; detections: TP 0.9, FP 0.8, TP 0.7 (loose but >= 0.5 IoU), TP 0.3
        gts = [_gt(1, [_box(0, 0, 20), _box(40, 0, 20), _box(80, 0, 20)], [0, 0, 0])]
        boxes = [_box(0, 0, 20), _box(0, 60, 20), _box(40, 0, 20), _box(80, 0, 20)]
        return gts, {1: _det(boxes, [0.9, 0.8, 0.7, 0.3], [0, 0, 0, 0])}

    def test_counts_at_the_operating_confidence(self) -> None:
        gts, dets = self._scenario()
        op = _evaluate(gts, dets, operating_confidence=0.25)["classes"]["cone"]["op"]
        assert (op["tp"], op["fp"], op["fn"]) == (3, 1, 0)
        assert op["precision"] == pytest.approx(0.75) and op["recall"] == 1.0
        assert op["f1"] == pytest.approx(6 / 7)
        assert op["mean_iou"] == pytest.approx(1.0)

    def test_higher_confidence_drops_matches(self) -> None:
        gts, dets = self._scenario()
        op = _evaluate(gts, dets, operating_confidence=0.75)["classes"]["cone"]["op"]
        assert (op["tp"], op["fp"], op["fn"]) == (1, 1, 2)

    def test_best_f1_threshold_is_the_score_that_maximises_f1(self) -> None:
        gts, dets = self._scenario()
        op = _evaluate(gts, dets)["classes"]["cone"]["op"]
        assert op["best_f1"] == pytest.approx(6 / 7)
        assert op["best_f1_conf"] == pytest.approx(0.3)

    def test_mean_iou_averages_matched_boxes_only(self) -> None:
        gts = [_gt(1, [_box(0, 0, 20)], [0])]
        # shifted by 5 px: IoU 0.6; the second detection is a false positive and must not count
        dets = {1: _det([_box(5, 0, 20), _box(70, 70, 20)], [0.9, 0.8], [0, 0])}
        op = _evaluate(gts, dets)["classes"]["cone"]["op"]
        assert op["mean_iou"] == pytest.approx(0.6)

    def test_no_ground_truth_gives_undefined_ratios(self) -> None:
        op = _evaluate([_gt(1, [], [])], {1: _det([_box(0, 0, 5)], [0.9], [0])})["classes"]["cone"]["op"]
        assert (op["tp"], op["fp"], op["fn"]) == (0, 1, 0)
        assert op["recall"] is None and op["f1"] is None and op["best_f1"] is None


class TestConfusionMatrix:
    def test_known_matrix_with_background_row_and_column(self) -> None:
        gts = [_gt(1, [_box(0, 0, 20), _box(40, 0, 20), _box(80, 0, 20)], [0, 1, 0])]
        dets = {
            1: _det(
                [_box(0, 0, 20), _box(40, 0, 20), _box(0, 70, 20)],
                [0.9, 0.8, 0.7],
                [0, 0, 1],  # right class; wrong class (ball seen as cone); false alarm of class ball
            )
        }
        cm = m.confusion_matrix({1: gts[0]}, dets, [0, 1], confidence=0.25, iou=0.5)
        # rows: true cone, ball, background; cols: pred cone, ball, background
        assert cm.tolist() == [
            [1, 0, 1],  # cone: one found, one missed
            [1, 0, 0],  # ball predicted as cone
            [0, 1, 0],  # background predicted as ball (false alarm)
        ]

    def test_detections_below_the_confidence_do_not_count(self) -> None:
        gt = _gt(1, [_box(0, 0, 20)], [0])
        cm = m.confusion_matrix({1: gt}, {1: _det([_box(0, 0, 20)], [0.1], [0])}, [0, 1], confidence=0.25, iou=0.5)
        assert cm.tolist() == [[0, 0, 1], [0, 0, 0], [0, 0, 0]]

    def test_report_carries_labels_and_orientation(self) -> None:
        gt = _gt(1, [_box(0, 0, 20)], [0])
        conf = _evaluate([gt], {1: _det([_box(0, 0, 20)], [0.9], [0])})["confusion"]
        assert conf["labels"] == ["cone", "ball", "background"]
        assert (conf["rows"], conf["cols"]) == ("true", "predicted")


class TestFlatten:
    def test_scalar_names_and_dropped_undefined(self) -> None:
        gt = _gt(1, [_box(0, 0, 20)], [0])
        report = _evaluate([gt], {1: _det([_box(0, 0, 20)], [0.9], [0])})
        flat = m.flatten_scalars("val_diag/raw", report)
        assert flat["val_diag/raw/AP50/cone"] == 1.0
        assert "val_diag/raw/AP50/ball" not in flat  # no ground truth -> undefined -> dropped
        assert flat["val_diag/raw/op_tp/cone"] == 1.0
        assert flat["val_diag/raw/band_AP50_ge16/cone"] == 1.0
