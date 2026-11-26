# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Per-epoch prediction dumps in COCO-results format."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rfdetr.training.diagnostics.metrics import ImageDet, ImageGT

DUMP_DIR = "val_predictions"


def dump_path(output_dir: Path, epoch: int, track: str) -> Path:
    """Path ``<output_dir>/val_predictions/epoch_<NNN>_<track>.json.gz`` for a 0-based ``epoch``."""
    return Path(output_dir) / DUMP_DIR / f"epoch_{epoch:03d}_{track}.json.gz"


def _atomic_gzip_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as handle:
        handle.write(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    os.replace(tmp, path)


def coco_results(
    dets: Mapping[int, ImageDet],
    label_to_category_id: Mapping[int, int],
    *,
    score_floor: float,
    max_per_image: int,
) -> list[dict[str, Any]]:
    """COCO-results records, highest score first per image, ``score >= score_floor``, at most ``max_per_image`` each.

    ``bbox`` is ``[x, y, width, height]`` in original-image pixels rounded to 2 decimals; ``score`` is rounded to 4.
    """
    out: list[dict[str, Any]] = []
    for image_id in sorted(dets):
        det = dets[image_id]
        ranked = np.argsort(-det.scores, kind="stable")
        keep = [int(i) for i in ranked if det.scores[i] >= score_floor][:max_per_image]
        for i in keep:
            x1, y1, x2, y2 = (float(v) for v in det.boxes[i])
            label = int(det.labels[i])
            out.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(label_to_category_id.get(label, label)),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(float(det.scores[i]), 4),
                }
            )
    return out


def write_prediction_dump(
    output_dir: Path,
    epoch: int,
    track: str,
    dets: Mapping[int, ImageDet],
    label_to_category_id: Mapping[int, int],
    *,
    score_floor: float,
    max_per_image: int,
) -> Path:
    """Write one epoch's dump atomically and return its path."""
    path = dump_path(output_dir, epoch, track)
    _atomic_gzip_json(
        path, coco_results(dets, label_to_category_id, score_floor=score_floor, max_per_image=max_per_image)
    )
    return path


def write_ground_truth_once(
    output_dir: Path,
    gts: Mapping[int, ImageGT],
    label_to_category_id: Mapping[int, int],
    class_names: Mapping[int, str],
) -> Path:
    """Write ``val_predictions/val_ground_truth.json.gz`` if absent: boxes, classes and the model-input scale per image.

    The scale (model-input pixels per original pixel, x and y) is what lets a dump be re-analysed by object size without
    the dataset.
    """
    path = Path(output_dir) / DUMP_DIR / "val_ground_truth.json.gz"
    if path.exists():
        return path
    images = []
    for image_id in sorted(gts):
        gt = gts[image_id]
        boxes = [
            [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2), round(float(b[3] - b[1]), 2)]
            for b in gt.boxes
        ]
        images.append(
            {
                "image_id": int(image_id),
                "orig_size_hw": [int(gt.orig_size[0]), int(gt.orig_size[1])],
                "input_scale_xy": [round(float(gt.scale[0]), 6), round(float(gt.scale[1]), 6)],
                "bbox": boxes,
                "category_id": [int(label_to_category_id.get(int(c), int(c))) for c in gt.labels],
            }
        )
    _atomic_gzip_json(
        path,
        {
            "classes": {str(label_to_category_id.get(int(k), int(k))): v for k, v in class_names.items()},
            "images": images,
        },
    )
    return path
