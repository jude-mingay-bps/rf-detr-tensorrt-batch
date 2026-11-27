# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Statistics of the batches actually fed to the model (after augmentation and resizing)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

PERCENTILES = (5, 25, 50, 75, 95)


class DataStats:
    """Accumulate per-epoch box-size and batch-shape statistics.

    Batch input shapes are counted for every batch; box statistics for the batches the caller samples. All sizes are
    model-input pixels.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget everything accumulated so far."""
        self._shapes: Counter[str] = Counter()
        self._widths: dict[int, list[NDArray[Any]]] = {}
        self._shorts: dict[int, list[NDArray[Any]]] = {}
        self._images_sampled = 0
        self._images_empty = 0
        self._batches_sampled = 0
        self._batches_total = 0

    def add_batch_shape(self, height: int, width: int) -> None:
        """Count one batch whose input tensor is ``height`` x ``width``."""
        self._batches_total += 1
        self._shapes[f"{int(height)}x{int(width)}"] += 1

    def add_sampled_boxes(
        self, rows: NDArray[Any], n_images: int, n_empty_images: int, height: int, width: int
    ) -> None:
        """Add the boxes of one sampled batch.

        Args:
            rows: ``(N, 5)`` array of normalised ``cx, cy, w, h`` and the class label, one row per box.
            n_images: Images in the batch.
            n_empty_images: Images in the batch without any box.
            height: Batch input height in pixels.
            width: Batch input width in pixels.
        """
        self._batches_sampled += 1
        self._images_sampled += int(n_images)
        self._images_empty += int(n_empty_images)
        if len(rows) == 0:
            return
        w_px = rows[:, 2].astype(np.float64) * width
        h_px = rows[:, 3].astype(np.float64) * height
        short = np.minimum(w_px, h_px)
        labels = rows[:, 4].astype(np.int64)
        for label in np.unique(labels):
            m = labels == label
            self._widths.setdefault(int(label), []).append(w_px[m])
            self._shorts.setdefault(int(label), []).append(short[m])

    def summary(self, class_names: Mapping[int, str]) -> dict[str, Any]:
        """Structured summary for the epoch JSONL.

        Returns:
            ``images_sampled``, ``frac_images_without_boxes``, ``batches_total``, ``batches_sampled``,
            ``batch_shape_counts`` and ``classes`` (per class ``boxes_seen``, ``short_side_percentiles``,
            ``width_percentiles``, ``frac_short_lt3``, ``frac_short_lt6``). Percentiles are ``None`` for a class with no
            boxes.
        """
        classes: dict[str, Any] = {}
        labels = sorted(set(class_names) | set(self._shorts))
        for label in labels:
            name = class_names.get(label, str(label))
            shorts = np.concatenate(self._shorts[label]) if label in self._shorts else np.zeros(0)
            widths = np.concatenate(self._widths[label]) if label in self._widths else np.zeros(0)
            n = len(shorts)
            classes[name] = {
                "boxes_seen": int(n),
                "short_side_percentiles": _percentiles(shorts),
                "width_percentiles": _percentiles(widths),
                "frac_short_lt3": float((shorts < 3).mean()) if n else None,
                "frac_short_lt6": float((shorts < 6).mean()) if n else None,
            }
        return {
            "images_sampled": self._images_sampled,
            "frac_images_without_boxes": (self._images_empty / self._images_sampled) if self._images_sampled else None,
            "batches_total": self._batches_total,
            "batches_sampled": self._batches_sampled,
            "batch_shape_counts": dict(sorted(self._shapes.items())),
            "classes": classes,
        }


def _percentiles(values: NDArray[Any]) -> dict[str, float] | None:
    if len(values) == 0:
        return None
    return {f"p{p}": float(v) for p, v in zip(PERCENTILES, np.percentile(values, PERCENTILES))}


def flatten_scalars(summary: Mapping[str, Any], prefix: str = "data_diag") -> dict[str, float]:
    """Scalar columns for the loggers: counts, empty-image fraction, per-class size fractions and median short side."""
    out: dict[str, float] = {f"{prefix}/images_sampled": float(summary["images_sampled"])}
    if summary["frac_images_without_boxes"] is not None:
        out[f"{prefix}/frac_images_without_boxes"] = float(summary["frac_images_without_boxes"])
    out[f"{prefix}/n_distinct_batch_shapes"] = float(len(summary["batch_shape_counts"]))
    for name, c in summary["classes"].items():
        out[f"{prefix}/boxes_seen/{name}"] = float(c["boxes_seen"])
        for key in ("frac_short_lt3", "frac_short_lt6"):
            if c[key] is not None:
                out[f"{prefix}/{key}/{name}"] = float(c[key])
        if c["short_side_percentiles"] is not None:
            out[f"{prefix}/short_side_p50/{name}"] = c["short_side_percentiles"]["p50"]
    switch = summary.get("aug_switch")
    if switch is not None:
        out[f"{prefix}/aug_switch_off"] = float(bool(switch["off"]))
        for name, counts in switch["entries"].items():
            out[f"{prefix}/aug_switch_applied/{name}"] = float(counts["applied"])
            out[f"{prefix}/aug_switch_passed_through/{name}"] = float(counts["passed_through"])
    return out
