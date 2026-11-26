# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Detection metrics for the per-epoch diagnostics: pure numpy, no torch, no global state.

Everything here works on :class:`ImageGT` / :class:`ImageDet` records (boxes in original-image pixels, ``xyxy``) and the
image's ``scale`` (model-input pixels per original pixel along x and y). Object-size bands use the box short side in
model-input pixels, ``min(width * sx, height * sy)``.

Matching follows the COCO evaluator: detections are visited by descending score and each takes the unmatched ground-
truth box of the same class with the highest IoU above the threshold. Because the visit order is by score, the matching
of the detections above a confidence ``c`` is the prefix of the matching of all detections, so one matching pass answers
every confidence threshold (operating point and best-F1 sweep).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


@dataclass
class ImageGT:
    """Ground truth of one validation image.

    Attributes:
        image_id: Dataset image id.
        boxes: ``(M, 4)`` ``xyxy`` boxes in original-image pixels.
        labels: ``(M,)`` integer class labels.
        scale: ``(sx, sy)`` model-input pixels per original-image pixel.
        orig_size: ``(height, width)`` of the original image.
    """

    image_id: int
    boxes: NDArray[Any]
    labels: NDArray[Any]
    scale: tuple[float, float] = (1.0, 1.0)
    orig_size: tuple[int, int] = (0, 0)


@dataclass
class ImageDet:
    """Detections of one validation image from one set of weights.

    Attributes:
        boxes: ``(N, 4)`` ``xyxy`` boxes in original-image pixels.
        scores: ``(N,)`` confidences.
        labels: ``(N,)`` integer class labels.
    """

    boxes: NDArray[Any]
    scores: NDArray[Any]
    labels: NDArray[Any]


@dataclass
class _ClassItem:
    """Detections and ground truth of one class in one image, detections sorted by descending score."""

    det_boxes: NDArray[Any]
    det_scores: NDArray[Any]
    det_short: NDArray[Any]
    gt_boxes: NDArray[Any]
    gt_short: NDArray[Any]
    ious: NDArray[Any] = field(default_factory=lambda: np.zeros((0, 0)))


def box_iou(a: NDArray[Any], b: NDArray[Any]) -> NDArray[Any]:
    """Pairwise IoU of two ``xyxy`` box arrays, shape ``(len(a), len(b))``.

    Examples:
        >>> box_iou(np.array([[0.0, 0.0, 2.0, 2.0]]), np.array([[1.0, 0.0, 3.0, 2.0]])).round(3).tolist()
        [[0.333]]
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def short_side(boxes: NDArray[Any], scale: tuple[float, float]) -> NDArray[Any]:
    """Short side of ``xyxy`` boxes in model-input pixels.

    Examples:
        >>> short_side(np.array([[0.0, 0.0, 10.0, 4.0]]), (0.5, 1.0)).tolist()
        [4.0]
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.minimum((boxes[:, 2] - boxes[:, 0]) * scale[0], (boxes[:, 3] - boxes[:, 1]) * scale[1])


def _fmt_edge(edge: float) -> str:
    return str(int(edge)) if float(edge).is_integer() else str(edge)


def band_ranges(edges: Sequence[float]) -> dict[str, tuple[float, float]]:
    """Name and ``[lo, hi)`` range of every short-side band for ascending ``edges``.

    Examples:
        >>> band_ranges([6, 10])
        {'lt6': (0.0, 6.0), '6to10': (6.0, 10.0), 'ge10': (10.0, inf)}
    """
    bounds = [0.0, *[float(e) for e in edges], float("inf")]
    out: dict[str, tuple[float, float]] = {}
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        if i == 0:
            name = f"lt{_fmt_edge(hi)}"
        elif hi == float("inf"):
            name = f"ge{_fmt_edge(lo)}"
        else:
            name = f"{_fmt_edge(lo)}to{_fmt_edge(hi)}"
        out[name] = (lo, hi)
    return out


def _class_items(
    gts: Mapping[int, ImageGT], dets: Mapping[int, ImageDet], label: int, max_dets: int | None
) -> list[_ClassItem]:
    items: list[_ClassItem] = []
    for image_id, gt in gts.items():
        det = dets.get(image_id)
        gmask = gt.labels == label
        if det is not None and len(det.labels):
            dmask = det.labels == label
            d_boxes, d_scores = det.boxes[dmask], det.scores[dmask]
            order = np.argsort(-d_scores, kind="stable")
            if max_dets is not None:
                order = order[:max_dets]
            d_boxes, d_scores = d_boxes[order], d_scores[order]
        else:
            d_boxes, d_scores = np.zeros((0, 4)), np.zeros(0)
        g_boxes = gt.boxes[gmask]
        if len(d_boxes) == 0 and len(g_boxes) == 0:
            continue
        items.append(
            _ClassItem(
                det_boxes=d_boxes,
                det_scores=d_scores,
                det_short=short_side(d_boxes, gt.scale),
                gt_boxes=g_boxes,
                gt_short=short_side(g_boxes, gt.scale),
                ious=box_iou(d_boxes, g_boxes),
            )
        )
    return items


def _greedy_match(ious: NDArray[Any], gt_ignore: NDArray[Any], threshold: float) -> tuple[NDArray[Any], NDArray[Any]]:
    """COCO greedy matching of score-sorted detections.

    Returns ``(matched_gt_index, matched_iou)`` per detection.
    """
    n_det, n_gt = ious.shape
    matched_gt = np.full(n_det, -1, dtype=np.int64)
    matched_iou = np.zeros(n_det)
    if n_det == 0 or n_gt == 0:
        return matched_gt, matched_iou
    taken = np.zeros(n_gt, dtype=bool)
    order = np.argsort(gt_ignore, kind="stable")  # non-ignored ground truth first
    floor = min(threshold, 1 - 1e-10)
    candidates = np.nonzero(ious.max(axis=1) >= floor)[0]
    for d in candidates:
        best_iou, best = floor, -1
        for g in order:
            if taken[g]:
                continue
            if best > -1 and not gt_ignore[best] and gt_ignore[g]:
                break
            if ious[d, g] < best_iou:
                continue
            best_iou, best = ious[d, g], g
        if best > -1:
            taken[best] = True
            matched_gt[d] = best
            matched_iou[d] = best_iou
    return matched_gt, matched_iou


def _pr_curve(scores: NDArray[Any], tp: NDArray[Any], n_pos: int) -> tuple[float, float]:
    """101-point interpolated AP and final recall from non-ignored detections."""
    if n_pos == 0:
        return float("nan"), float("nan")
    if len(scores) == 0:
        return 0.0, 0.0
    order = np.argsort(-scores, kind="stable")
    tp_sorted = tp[order].astype(np.float64)
    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(1.0 - tp_sorted)
    recall = tp_cum / n_pos
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    q = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(q.mean()), float(recall[-1])


def _ignore_masks(item: _ClassItem, lo: float | None, hi: float | None) -> tuple[NDArray[Any], NDArray[Any]]:
    if lo is None or hi is None:
        return np.zeros(len(item.gt_boxes), bool), np.zeros(len(item.det_boxes), bool)
    return (item.gt_short < lo) | (item.gt_short >= hi), (item.det_short < lo) | (item.det_short >= hi)


def _ap_recall(
    items: Sequence[_ClassItem], thresholds: Sequence[float], lo: float | None = None, hi: float | None = None
) -> tuple[NDArray[Any], NDArray[Any], int]:
    """AP and final recall per IoU threshold for one class, optionally within a short-side band ``[lo, hi)``.

    Inside a band, ground truth outside the band is ignored, and so is every detection that is unmatched (or matched to
    ignored ground truth) and itself outside the band, as in the COCO area ranges.

    Returns:
        ``(ap_per_threshold, recall_per_threshold, n_positive)``; the arrays are NaN when the class has no ground
        truth in the band.
    """
    masks = [_ignore_masks(item, lo, hi) for item in items]
    n_pos = int(sum((~g).sum() for g, _ in masks))
    aps = np.full(len(thresholds), np.nan)
    recalls = np.full(len(thresholds), np.nan)
    for k, thr in enumerate(thresholds):
        k_scores: list[NDArray[Any]] = []
        k_tp: list[NDArray[Any]] = []
        for item, (gt_ignore, det_out) in zip(items, masks):
            matched, _ = _greedy_match(item.ious, gt_ignore, thr)
            is_matched = matched >= 0
            matched_ignored = gt_ignore[np.maximum(matched, 0)] if len(gt_ignore) else np.zeros(len(matched), bool)
            keep = ~np.where(is_matched, matched_ignored, det_out)
            k_scores.append(item.det_scores[keep])
            k_tp.append(is_matched[keep])
        scores = np.concatenate(k_scores) if k_scores else np.zeros(0)
        tp = np.concatenate(k_tp) if k_tp else np.zeros(0, bool)
        aps[k], recalls[k] = _pr_curve(scores, tp, n_pos)
    return aps, recalls, n_pos


def _operating_point(items: Sequence[_ClassItem], confidence: float, iou: float) -> dict[str, Any]:
    """Operating-point counts and the F1-maximising confidence for one class (no size ignoring).

    Returns:
        Dict with ``tp, fp, fn, precision, recall, f1, mean_iou`` at ``confidence`` and ``best_f1`` / ``best_f1_conf``
        over every distinct detection score. Undefined ratios are ``None``.
    """
    scores_l: list[NDArray[Any]] = []
    tp_l: list[NDArray[Any]] = []
    iou_l: list[NDArray[Any]] = []
    n_pos = 0
    for item in items:
        n_pos += len(item.gt_boxes)
        matched, matched_iou = _greedy_match(item.ious, np.zeros(len(item.gt_boxes), bool), iou)
        scores_l.append(item.det_scores)
        tp_l.append(matched >= 0)
        iou_l.append(matched_iou)
    scores = np.concatenate(scores_l) if scores_l else np.zeros(0)
    tp = np.concatenate(tp_l) if tp_l else np.zeros(0, bool)
    ious = np.concatenate(iou_l) if iou_l else np.zeros(0)
    sel = scores >= confidence
    n_tp = int((tp & sel).sum())
    n_fp = int((~tp & sel).sum())
    n_fn = n_pos - n_tp
    precision = n_tp / (n_tp + n_fp) if n_tp + n_fp else None
    recall = n_tp / n_pos if n_pos else None
    f1 = 2 * n_tp / (2 * n_tp + n_fp + n_fn) if (2 * n_tp + n_fp + n_fn) and n_pos else None
    mean_iou = float(ious[tp & sel].mean()) if n_tp else None
    best_f1: float | None = None
    best_conf: float | None = None
    if n_pos and len(scores):
        order = np.argsort(-scores, kind="stable")
        s_sorted = scores[order]
        tp_cum = np.cumsum(tp[order].astype(np.float64))
        fp_cum = np.cumsum((~tp[order]).astype(np.float64))
        last_of_tie = np.r_[s_sorted[1:] != s_sorted[:-1], True]
        f1_curve = 2 * tp_cum / (2 * tp_cum + fp_cum + (n_pos - tp_cum))
        f1_curve = np.where(last_of_tie, f1_curve, -1.0)
        best = int(np.argmax(f1_curve))
        best_f1, best_conf = float(f1_curve[best]), float(s_sorted[best])
    elif n_pos:
        best_f1, best_conf = 0.0, None
    return {
        "tp": n_tp,
        "fp": n_fp,
        "fn": n_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": mean_iou,
        "best_f1": best_f1,
        "best_f1_conf": best_conf,
    }


def confusion_matrix(
    gts: Mapping[int, ImageGT],
    dets: Mapping[int, ImageDet],
    labels: Sequence[int],
    confidence: float,
    iou: float,
) -> NDArray[Any]:
    """Confusion matrix with a background row and column at an operating confidence.

    Detections with ``score >= confidence`` are visited by descending score; each takes the unmatched ground-truth box
    with the highest IoU of at least ``iou``, whatever the classes. A matched pair counts at
    ``[true class, predicted class]``; an unmatched ground-truth box counts at ``[true class, background]`` (missed);
    an unmatched detection counts at ``[background, predicted class]`` (false alarm). Rows are the true class, columns
    the predicted class, the last row and column the background. This is class-agnostic matching, so its diagonal can
    differ from the per-class TP counts, which match within a class.

    Returns:
        ``(K + 1, K + 1)`` integer matrix, ``K = len(labels)``. Labels not in ``labels`` are ignored.
    """
    index = {int(label): i for i, label in enumerate(labels)}
    k = len(index)
    cm = np.zeros((k + 1, k + 1), dtype=np.int64)
    for image_id, gt in gts.items():
        det = dets.get(image_id)
        g_keep = np.array([int(label) in index for label in gt.labels], bool)
        g_boxes, g_labels = gt.boxes[g_keep], gt.labels[g_keep]
        if det is not None and len(det.scores):
            d_keep = (det.scores >= confidence) & np.array([int(label) in index for label in det.labels], bool)
            order = np.argsort(-det.scores[d_keep], kind="stable")
            d_boxes, d_labels = det.boxes[d_keep][order], det.labels[d_keep][order]
        else:
            d_boxes, d_labels = np.zeros((0, 4)), np.zeros(0, dtype=np.int64)
        ious = box_iou(d_boxes, g_boxes)
        taken = np.zeros(len(g_boxes), bool)
        for d in range(len(d_boxes)):
            row = np.where(taken, -1.0, ious[d]) if len(g_boxes) else np.zeros(0)
            g = int(np.argmax(row)) if len(row) else -1
            if g >= 0 and row[g] >= iou:
                taken[g] = True
                cm[index[int(g_labels[g])], index[int(d_labels[d])]] += 1
            else:
                cm[k, index[int(d_labels[d])]] += 1
        for g in np.nonzero(~taken)[0]:
            cm[index[int(g_labels[g])], k] += 1
    return cm


def evaluate_track(
    gts: Mapping[int, ImageGT],
    dets: Mapping[int, ImageDet],
    class_names: Mapping[int, str],
    *,
    size_band_edges: Sequence[float] = (6.0, 10.0, 16.0),
    operating_confidence: float = 0.25,
    iou_match: float = 0.5,
    ap_max_dets: int = 100,
) -> dict[str, Any]:
    """Evaluate one set of weights over the validation set.

    Args:
        gts: Ground truth by image id (the same for every set of weights).
        dets: Detections by image id for this set of weights.
        class_names: Class label to name; every listed class is reported, with ``None`` for ratios without ground
            truth.
        size_band_edges: Ascending short-side band edges in model-input pixels.
        operating_confidence: Confidence of the operating-point metrics and the confusion matrix.
        iou_match: IoU of the operating-point matching and the confusion matrix.
        ap_max_dets: Detections per image and class used by the AP/AR evaluation.

    Returns:
        ``{"classes": {name: {...}}, "overall": {...}, "confusion": {...}, "settings": {...}}``. Per class: ``n_gt``,
        ``n_det``, ``ap`` (IoU 0.50:0.95), ``ap50``, ``ap75``, ``ar100``, ``bands`` (per band ``n_gt``, ``ap50``,
        ``recall``) and ``op`` (see :func:`_operating_point`). ``overall`` holds the mean over classes with ground
        truth. Values that are undefined are ``None``.
    """
    bands = band_ranges(size_band_edges)
    classes: dict[str, Any] = {}
    for label, name in class_names.items():
        items = _class_items(gts, dets, int(label), ap_max_dets)
        n_gt = int(sum(len(i.gt_boxes) for i in items))
        n_det = int(sum(len(i.det_boxes) for i in items))
        entry: dict[str, Any] = {"label": int(label), "n_gt": n_gt, "n_det": n_det}
        if n_gt:
            aps, recalls, _ = _ap_recall(items, IOU_THRESHOLDS.tolist())
            entry.update(ap=float(np.mean(aps)), ap50=float(aps[0]), ap75=float(aps[5]), ar100=float(np.mean(recalls)))
        else:
            entry.update(ap=None, ap50=None, ap75=None, ar100=None)
        entry["bands"] = {}
        for band, (lo, hi) in bands.items():
            aps, recalls, n_pos = _ap_recall(items, [iou_match], lo, hi) if n_gt else (np.array([np.nan]),) * 2 + (0,)
            entry["bands"][band] = {
                "n_gt": n_pos,
                "ap50": None if not n_pos or np.isnan(aps[0]) else float(aps[0]),
                "recall": None if not n_pos or np.isnan(recalls[0]) else float(recalls[0]),
            }
        entry["op"] = _operating_point(items, operating_confidence, iou_match)
        classes[name] = entry
    with_gt = [c for c in classes.values() if c["n_gt"]]
    overall: dict[str, Any] = {
        key: (float(np.mean([c[key] for c in with_gt])) if with_gt else None) for key in ("ap", "ap50", "ap75", "ar100")
    }
    for key in ("precision", "recall", "f1"):
        vals = [c["op"][key] for c in with_gt if c["op"][key] is not None]
        overall[f"op_{key}"] = float(np.mean(vals)) if vals else None
    labels = [int(label) for label in class_names]
    cm = confusion_matrix(gts, dets, labels, operating_confidence, iou_match)
    return {
        "classes": classes,
        "overall": overall,
        "confusion": {
            "labels": [class_names[label] for label in labels] + ["background"],
            "matrix": cm.tolist(),
            "rows": "true",
            "cols": "predicted",
        },
        "settings": {
            "size_band_edges": [float(e) for e in size_band_edges],
            "bands": {name: [lo, None if hi == float("inf") else hi] for name, (lo, hi) in bands.items()},
            "operating_confidence": operating_confidence,
            "iou_match": iou_match,
            "ap_max_dets": ap_max_dets,
        },
    }


def flatten_scalars(prefix: str, report: Mapping[str, Any]) -> dict[str, float]:
    """Flatten an :func:`evaluate_track` report into ``{prefix}/{metric}/{class}`` scalars, dropping ``None``.

    The confusion matrix is not flattened (it goes to the epoch JSONL). Class-mean values use the class ``mean``.
    """
    out: dict[str, float] = {}

    def put(metric: str, cls: str, value: Any) -> None:
        if value is not None and np.isfinite(value):
            out[f"{prefix}/{metric}/{cls}"] = float(value)

    for name, c in report["classes"].items():
        for key, metric in (("ap", "AP"), ("ap50", "AP50"), ("ap75", "AP75"), ("ar100", "AR100")):
            put(metric, name, c[key])
        for band, b in c["bands"].items():
            put(f"band_AP50_{band}", name, b["ap50"])
            put(f"band_recall_{band}", name, b["recall"])
        op = c["op"]
        for key in ("tp", "fp", "fn", "precision", "recall", "f1", "mean_iou", "best_f1", "best_f1_conf"):
            put(f"op_{key}", name, op[key])
    for key, value in report["overall"].items():
        put(key, "mean", value)
    return out
