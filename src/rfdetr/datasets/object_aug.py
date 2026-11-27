# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Object-aware training augmentations for small objects (Albumentations backend, detection only).

Three transforms, selectable by name in ``aug_config`` like any Albumentations transform, all off unless named:

``ZoomOut``
    Shrinks the whole frame and places it on a frame of the original size, so every object gets smaller as if the
    camera were further away. The shrink factor is limited so the smallest labelled object stays above a size floor
    measured in model-input pixels.
``ObjectMotionBlur``
    Smears chosen objects (a fast ball) into a linear streak over an otherwise sharp background and grows the label to
    the union of the start and end boxes.
``SmallObjectCopyPaste``
    Copies small objects to new positions of the same image with a feathered mask and adds their labels.

Class selection
---------------
``class_ids`` and ``floor_class_ids`` are compared with the label ids that :class:`~rfdetr.datasets.transforms.
AlbumentationsWrapper` passes in ``category_ids``, which are the values of ``target["labels"]``. With the Roboflow COCO
path (``remap_category_ids=True``) these are contiguous indices into the category list left after unannotated grouping
categories are dropped (for an export whose annotated categories are ``a, b, c`` they are 0, 1 and 2). On
the plain COCO path they are the raw ``category_id`` values.

Pipeline position
-----------------
The transforms work on whatever image the Albumentations list hands them; the position decides what ``input_scale``
(dataset-image pixels to model-input pixels) must be.

* Square mode: the Albumentations resize stack runs *before* the ``aug_config`` transforms, so they see the image
  already resized to a square training scale. Use ``input_scale=1.0``. Multi-scale training may later shrink the batch
  further; that is not included (it is at most about 1.0 to 0.6 of the largest scale, so the floor is then a margin).
* Canvas mode: ``CanvasRandomCrop`` runs first, the ``aug_config`` transforms see the source-resolution frame and
  ``FitToCanvas`` follows. Use ``input_scale`` equal to the fit scale (1.0 for a canvas the frame fits at scale 1.0;
  ``canvas / frame`` otherwise). A pair ``(scale_x, scale_y)`` is accepted when the two axes differ (for example a
  1280x720 frame stretched to a square 896 input would be ``(0.7, 1.2444)`` if the transform ran before the resize).
  The fit is to the canvas itself with or without multi-scale; the per-step batch resize (about 0.78 to 1.22 of the
  canvas with the expanded scales) is not included.
* Within ``aug_config`` put ``ZoomOut`` before ``SmallObjectCopyPaste`` and ``ObjectMotionBlur`` (so pasted and blurred
  objects keep their sharp or smeared look instead of being resampled) and after any crop. Photometric transforms may
  follow. Random flips may go anywhere.

Detection only: with masks or keypoints in the target every transform here raises ``ValueError`` instead of
corrupting them.

All randomness comes from ``self.random_generator`` / ``self.py_random``, the generators Albumentations seeds through
``Compose.set_random_seed``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache
from typing import Any

import numpy as np

try:
    import albumentations as alb
except ImportError:  # pragma: no cover - exercised only without the augment extra
    alb = None

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

OBJECT_AUG_NAMES = frozenset({"ZoomOut", "ObjectMotionBlur", "SmallObjectCopyPaste"})

# Columns of the box array Albumentations hands to transforms: x1, y1, x2, y2 (normalised) then the label fields of
# AlbumentationsWrapper in order (``category_ids``, ``idxs``).
_COL_LABEL = 4
_COL_IDX = 5


def _scale_pair(input_scale: float | Sequence[float]) -> tuple[float, float]:
    """Return ``(scale_x, scale_y)`` from a float or a pair, rejecting non-positive values."""
    if isinstance(input_scale, (int, float)):
        pair = (float(input_scale), float(input_scale))
    else:
        values = [float(v) for v in input_scale]
        if len(values) != 2:
            raise ValueError(f"input_scale must be a number or (scale_x, scale_y), got {input_scale!r}")
        pair = (values[0], values[1])
    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f"input_scale must be positive, got {input_scale!r}")
    return pair


def _class_set(class_ids: Sequence[int] | None, name: str, required: bool) -> frozenset[int] | None:
    if class_ids is None:
        if required:
            raise ValueError(f"{name} is required: name the label ids the transform may act on")
        return None
    if isinstance(class_ids, (int, float)):
        class_ids = [class_ids]
    chosen = frozenset(int(c) for c in class_ids)
    if not chosen:
        raise ValueError(f"{name} must not be empty")
    return chosen


def _short_sides(boxes_px: np.ndarray, scale: tuple[float, float]) -> np.ndarray:
    """Short side of each ``xyxy`` pixel box after scaling to model-input pixels."""
    if len(boxes_px) == 0:
        return np.zeros(0)
    widths = (boxes_px[:, 2] - boxes_px[:, 0]) * scale[0]
    heights = (boxes_px[:, 3] - boxes_px[:, 1]) * scale[1]
    return np.minimum(widths, heights)


def _intersection(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Intersection area of one ``xyxy`` box with each row of ``others``."""
    if len(others) == 0:
        return np.zeros(0)
    iw = np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])
    ih = np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])
    return np.clip(iw, 0, None) * np.clip(ih, 0, None)


def _make_classes() -> dict[str, type]:
    """Build the transform classes.

    Deferred so importing this module never requires Albumentations.
    """
    if alb is None or cv2 is None:
        raise ImportError(
            "Object-aware augmentations require the optional augmentation extra. "
            "Install with: pip install 'rfdetr[augment]'"
        )

    class _ObjectAug(alb.DualTransform):
        """Shared plumbing: box decoding, detection-only guard and the box-only target mapping."""

        def __init__(self, p: float = 0.5) -> None:
            super().__init__(p=p)

        # -- detection only ------------------------------------------------------------------------------------
        def _refuse_non_detection(self, data: dict[str, Any]) -> None:
            masks = data.get("masks")
            keypoints = data.get("keypoints")
            has_masks = masks is not None and len(masks) > 0
            has_keypoints = keypoints is not None and len(keypoints) > 0
            if has_masks or has_keypoints or data.get("mask") is not None:
                raise ValueError(
                    f"{type(self).__name__} supports detection targets only (boxes and labels); "
                    "masks or keypoints are present and would be corrupted. Remove it from aug_config for this dataset."
                )

        def apply_to_keypoints(self, keypoints: np.ndarray, *args: Any, **params: Any) -> np.ndarray:
            if len(keypoints) > 0:
                raise ValueError(f"{type(self).__name__} does not support keypoints")
            return keypoints

        def apply_to_mask(self, mask: np.ndarray, *args: Any, **params: Any) -> np.ndarray:
            raise ValueError(f"{type(self).__name__} does not support masks")

        def apply_to_masks(self, masks: Any, *args: Any, **params: Any) -> Any:
            raise ValueError(f"{type(self).__name__} does not support masks")

        # -- box decoding --------------------------------------------------------------------------------------
        @staticmethod
        def _decode(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
            height, width = data["image"].shape[:2]
            raw = np.asarray(data.get("bboxes", np.zeros((0, 6))), dtype=np.float64)
            if raw.size == 0:
                return np.zeros((0, 4)), np.zeros(0), np.zeros(0), height, width
            raw = raw.reshape(len(raw), -1)
            if raw.shape[1] < 6:
                raise ValueError("object-aware augmentations need the category_ids and idxs label fields on the boxes")
            boxes = raw[:, :4] * np.array([width, height, width, height])
            return boxes, raw[:, _COL_LABEL], raw[:, _COL_IDX], height, width

    class ZoomOut(_ObjectAug):
        """Shrink the whole frame and place it on a frame of the original size (camera moves away).

        The factor ``f`` is drawn uniformly from ``scale_range``. Labelled objects of ``floor_class_ids`` must keep a
        short side of at least ``min_side_px`` model-input pixels, so ``f`` is raised to the smallest value that keeps
        the smallest such object at the floor. If that value is above the top of ``scale_range`` (or at 1.0) the image
        is left unchanged: an image whose smallest object is already at the floor is not shrunk.

        The frame is downscaled with ``cv2.INTER_AREA`` (antialiased). It is placed at a random offset inside the
        original-size frame (not pinned to a corner). The surround is built from the image itself: the shrunk frame is
        reflect-padded to full size, blurred with a Gaussian of ``surround_blur`` times the long side (so mirrored
        objects melt into colour blobs and cannot be mistaken for unlabelled objects), and the frame is composited over
        it with a ``feather_px`` ramp, so there is no hard rectangle edge.

        A plain zoom-out puts the shrunk image in a corner of a canvas filled with one flat colour, with a hard edge.
        A held-out robustness set is often built that way, and a model trained on the same artefact would be flattered
        by it. Here the offset is random, the surround is a blurred reflection of the frame and the seam is feathered.

        Args:
            scale_range: ``(low, high)`` of the shrink factor, ``0 < low <= high <= 1``.
            input_scale: Image pixels to model-input pixels, a number or ``(scale_x, scale_y)``. Square mode (resize
                runs first): ``1.0``. Canvas mode: the canvas fit scale (``1.0`` at scale 1.0). See the module
                docstring.
            min_side_px: Floor for the short side, in model-input pixels, of the smallest object of
                ``floor_class_ids``.
            floor_class_ids: Label ids the floor applies to; ``None`` applies it to every labelled object.
            surround_blur: Gaussian sigma of the surround as a fraction of the long side.
            feather_px: Width of the seam ramp inside the shrunk frame, in pixels of the output frame.
            p: Probability of applying the transform to an image.
        """

        def __init__(
            self,
            scale_range: Sequence[float] = (0.6, 1.0),
            input_scale: float | Sequence[float] = 1.0,
            min_side_px: float = 3.0,
            floor_class_ids: Sequence[int] | None = None,
            surround_blur: float = 0.02,
            feather_px: int = 4,
            p: float = 0.5,
        ) -> None:
            super().__init__(p=p)
            low, high = (float(v) for v in scale_range)
            if not 0 < low <= high <= 1.0:
                raise ValueError(f"scale_range must satisfy 0 < low <= high <= 1, got {scale_range!r}")
            self.scale_range = (low, high)
            self.input_scale = _scale_pair(input_scale)
            self.min_side_px = float(min_side_px)
            self.floor_class_ids = _class_set(floor_class_ids, "floor_class_ids", required=False)
            self.surround_blur = float(surround_blur)
            self.feather_px = int(feather_px)

        def get_transform_init_args_names(self) -> tuple[str, ...]:
            return (
                "scale_range",
                "input_scale",
                "min_side_px",
                "floor_class_ids",
                "surround_blur",
                "feather_px",
            )

        def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
            self._refuse_non_detection(data)
            boxes, labels, _, height, width = self._decode(data)
            low, high = self.scale_range
            if self.floor_class_ids is not None and len(labels):
                keep = np.isin(labels.astype(np.int64), list(self.floor_class_ids))
                floor_boxes = boxes[keep]
            else:
                floor_boxes = boxes
            sides = _short_sides(floor_boxes, self.input_scale)
            f_min = self.min_side_px / float(sides.min()) if len(sides) and sides.min() > 0 else 0.0
            f_low = max(low, f_min)
            if f_low > high or f_low >= 1.0:
                return {"zoom": None}
            factor = float(self.random_generator.uniform(f_low, high))
            # Round the size up so the realised factor never undercuts the floor.
            new_w = min(width, max(1, math.ceil(width * factor)))
            new_h = min(height, max(1, math.ceil(height * factor)))
            off_x = int(self.random_generator.integers(0, width - new_w + 1))
            off_y = int(self.random_generator.integers(0, height - new_h + 1))
            return {"zoom": (new_w, new_h, off_x, off_y)}

        def apply(self, img: np.ndarray, zoom: tuple[int, int, int, int] | None = None, **params: Any) -> np.ndarray:
            if zoom is None:
                return img
            new_w, new_h, off_x, off_y = zoom
            height, width = img.shape[:2]
            small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            if small.ndim == 2:
                small = small[:, :, None]
            # Surround: reflect the shrunk frame out to full size, then blur it (done at quarter resolution).
            padded = cv2.copyMakeBorder(
                small,
                off_y,
                height - new_h - off_y,
                off_x,
                width - new_w - off_x,
                cv2.BORDER_REFLECT_101,
            )
            if padded.ndim == 2:
                padded = padded[:, :, None]
            sigma = max(1.0, self.surround_blur * max(height, width))
            down = max(1, int(sigma // 4))
            if down > 1:
                tiny = cv2.resize(padded, (max(1, width // down), max(1, height // down)), interpolation=cv2.INTER_AREA)
                tiny = cv2.GaussianBlur(tiny, (0, 0), sigma / down)
                surround = cv2.resize(tiny, (width, height), interpolation=cv2.INTER_LINEAR)
            else:
                surround = cv2.GaussianBlur(padded, (0, 0), sigma)
            if surround.ndim == 2:
                surround = surround[:, :, None]
            # Feathered alpha: 1 inside the frame, ramping to 0 over feather_px at its border.
            alpha = np.zeros((height, width), dtype=np.float32)
            alpha[off_y : off_y + new_h, off_x : off_x + new_w] = 1.0
            if self.feather_px > 0:
                ramp = float(self.feather_px)
                ys = np.arange(height, dtype=np.float32)[:, None]
                xs = np.arange(width, dtype=np.float32)[None, :]
                dist = np.minimum(
                    np.minimum(ys - off_y + 0.5, off_y + new_h - ys - 0.5),
                    np.minimum(xs - off_x + 0.5, off_x + new_w - xs - 0.5),
                )
                alpha = np.clip(dist / ramp, 0.0, 1.0).astype(np.float32)
            frame = surround.astype(np.float32)
            frame[off_y : off_y + new_h, off_x : off_x + new_w] = small.astype(np.float32)
            out = surround.astype(np.float32) * (1.0 - alpha[:, :, None]) + frame * alpha[:, :, None]
            out = np.clip(np.rint(out), 0, 255).astype(img.dtype)
            return out if img.ndim == 3 else out[:, :, 0]

        def apply_to_bboxes(
            self, bboxes: np.ndarray, zoom: tuple[int, int, int, int] | None = None, **params: Any
        ) -> np.ndarray:
            if zoom is None or len(bboxes) == 0:
                return bboxes
            height, width = params["shape"][:2]
            new_w, new_h, off_x, off_y = zoom
            out = np.array(bboxes, dtype=np.float32, copy=True)
            out[:, [0, 2]] = (out[:, [0, 2]] * new_w + off_x) / width
            out[:, [1, 3]] = (out[:, [1, 3]] * new_h + off_y) / height
            return out

    class ObjectMotionBlur(_ObjectAug):
        """Render chosen objects as a linear streak over a sharp background (a fast-moving ball).

        For every box of ``class_ids`` (each independently with probability ``object_p``) a direction is drawn
        uniformly and a streak length uniformly in ``[min_length_ratio, max_length_ratio]`` times the box width (at
        least 2 px). The object (a soft inscribed ellipse of the box) is averaged over shifted positions along the
        path, the original object is inpainted out of the background, and the streak is blended over that
        background with the averaged coverage as alpha, so only the neighbourhood of the object changes. The label
        becomes the union of the start box and the end box, clipped to the image.

        An object is skipped when its new label box would cover another labelled box (any class) by more than
        ``max_overlap`` of that box's area.

        Args:
            class_ids: Label ids to blur (required).
            object_p: Per-object probability, given the image was selected by ``p``.
            max_length_ratio: Longest streak as a multiple of the box width.
            min_length_ratio: Shortest streak as a multiple of the box width.
            max_overlap: Largest tolerated fraction of another box covered by the new label box.
            p: Per-image probability.
        """

        def __init__(
            self,
            class_ids: Sequence[int] | None = None,
            object_p: float = 0.5,
            max_length_ratio: float = 1.5,
            min_length_ratio: float = 0.3,
            max_overlap: float = 0.1,
            p: float = 0.3,
        ) -> None:
            super().__init__(p=p)
            self.class_ids = _class_set(class_ids, "class_ids", required=True)
            if not 0 <= object_p <= 1:
                raise ValueError(f"object_p must be in [0, 1], got {object_p}")
            if not 0 < min_length_ratio <= max_length_ratio:
                raise ValueError("need 0 < min_length_ratio <= max_length_ratio")
            self.object_p = float(object_p)
            self.max_length_ratio = float(max_length_ratio)
            self.min_length_ratio = float(min_length_ratio)
            self.max_overlap = float(max_overlap)

        def get_transform_init_args_names(self) -> tuple[str, ...]:
            return ("class_ids", "object_p", "max_length_ratio", "min_length_ratio", "max_overlap")

        def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
            self._refuse_non_detection(data)
            boxes, labels, _, height, width = self._decode(data)
            current = boxes.copy()
            streaks: list[tuple[int, np.ndarray, tuple[float, float]]] = []
            chosen = np.flatnonzero(np.isin(labels.astype(np.int64), list(self.class_ids)))
            for i in chosen:
                if self.random_generator.random() >= self.object_p:
                    continue
                box = current[i]
                box_w = box[2] - box[0]
                if box_w < 2.0 or box[3] - box[1] < 2.0:
                    continue
                length = max(
                    2.0, float(self.random_generator.uniform(self.min_length_ratio, self.max_length_ratio)) * box_w
                )
                angle = float(self.random_generator.uniform(0.0, 2.0 * math.pi))
                vec = (length * math.cos(angle), length * math.sin(angle))
                end = box + np.array([vec[0], vec[1], vec[0], vec[1]])
                union = np.array(
                    [
                        max(0.0, min(box[0], end[0])),
                        max(0.0, min(box[1], end[1])),
                        min(float(width), max(box[2], end[2])),
                        min(float(height), max(box[3], end[3])),
                    ]
                )
                if union[2] - union[0] < 1.0 or union[3] - union[1] < 1.0:
                    continue
                others = np.delete(current, i, axis=0)
                if len(others):
                    other_area = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
                    covered = _intersection(union, others) / np.maximum(other_area, 1e-6)
                    if (covered > self.max_overlap).any():
                        continue
                streaks.append((int(i), box.copy(), vec))
                current[i] = union
            return {"streaks": streaks, "new_boxes": current}

        def apply(self, img: np.ndarray, streaks: list | None = None, **params: Any) -> np.ndarray:
            if not streaks:
                return img
            out = img.copy()
            for _, box, vec in streaks:
                _smear(out, box, vec)
            return out

        def apply_to_bboxes(self, bboxes: np.ndarray, new_boxes: np.ndarray | None = None, **params: Any) -> np.ndarray:
            if new_boxes is None or len(bboxes) == 0:
                return bboxes
            height, width = params["shape"][:2]
            out = np.array(bboxes, dtype=np.float32, copy=True)
            out[:, :4] = (new_boxes / np.array([width, height, width, height])).astype(np.float32)
            return out

    class SmallObjectCopyPaste(_ObjectAug):
        """Copy small objects of chosen classes to new places in the same image.

        With probability ``p`` per image, up to ``max_pastes`` (drawn uniformly from 1..``max_pastes``) crops of
        ``class_ids`` boxes are pasted with a feathered mask and their labels (same class) are added.

        Rules: a paste never intersects an existing box (any class) or an earlier paste; it only shrinks the
        object (scale at most 1); its short side stays at or above ``min_side_px`` model-input pixels (a source
        already below that is not pasted); its bottom edge lies inside the band of bottom-edge rows of the existing
        objects of ``class_ids``. Size follows the image's perspective: when at least two existing objects of
        ``class_ids`` have bottom edges at least ``min_row_gap`` px apart, a line ``height = a * bottom_y + b`` is
        fitted
        and the paste height is read off it at the chosen row (clamped to the allowed scale range); with a non-positive
        slope or fewer than two distinct rows, the paste is placed near the source row (within one source height) at
        0.8 to 1.0 times the source size and, if the band is degenerate, the band is widened by half a source height.

        Args:
            class_ids: Label ids to copy (required).
            max_pastes: Maximum pastes per image.
            min_side_px: Floor of the pasted short side, in model-input pixels.
            input_scale: Image pixels to model-input pixels, as in :class:`ZoomOut`.
            feather: Mask ramp inside the pasted box as a fraction of its short side (at least 1 px).
            min_row_gap: Minimum bottom-edge spread in pixels for the perspective fit.
            attempts: Placement tries per paste before the paste is dropped.
            p: Probability that an image gets any paste (default 0.3).
        """

        def __init__(
            self,
            class_ids: Sequence[int] | None = None,
            max_pastes: int = 3,
            min_side_px: float = 3.0,
            input_scale: float | Sequence[float] = 1.0,
            feather: float = 0.2,
            min_row_gap: float = 8.0,
            attempts: int = 20,
            p: float = 0.3,
        ) -> None:
            super().__init__(p=p)
            self.class_ids = _class_set(class_ids, "class_ids", required=True)
            if max_pastes < 1:
                raise ValueError("max_pastes must be at least 1")
            self.max_pastes = int(max_pastes)
            self.min_side_px = float(min_side_px)
            self.input_scale = _scale_pair(input_scale)
            self.feather = float(feather)
            self.min_row_gap = float(min_row_gap)
            self.attempts = int(attempts)

        def get_transform_init_args_names(self) -> tuple[str, ...]:
            return ("class_ids", "max_pastes", "min_side_px", "input_scale", "feather", "min_row_gap", "attempts")

        def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
            self._refuse_non_detection(data)
            boxes, labels, idxs, height, width = self._decode(data)
            sources = np.flatnonzero(np.isin(labels.astype(np.int64), list(self.class_ids)))
            if len(sources) == 0:
                return {"pastes": [], "new_rows": None}
            ground = boxes[sources]
            bottoms = ground[:, 3]
            heights = ground[:, 3] - ground[:, 1]
            fit = None
            if bottoms.max() - bottoms.min() >= self.min_row_gap and len(ground) >= 2:
                slope, intercept = np.polyfit(bottoms, heights, 1)
                if slope > 0 and np.ptp(heights) > 0:
                    fit = (float(slope), float(intercept))
            band_lo, band_hi = float(bottoms.min()), float(bottoms.max())
            occupied = [b for b in boxes]
            pastes: list[tuple[np.ndarray, np.ndarray]] = []
            new_rows: list[tuple[float, float]] = []
            n_target = int(self.random_generator.integers(1, self.max_pastes + 1))
            for _ in range(n_target):
                k = int(self.random_generator.integers(0, len(sources)))
                src = boxes[sources[k]]
                src_w, src_h = src[2] - src[0], src[3] - src[1]
                short = float(_short_sides(src[None], self.input_scale)[0])
                if src_w < 2.0 or src_h < 2.0 or short < self.min_side_px:
                    continue
                min_scale = self.min_side_px / short  # <= 1 because short >= min_side_px
                for _attempt in range(self.attempts):
                    if fit is not None:
                        y_bottom = float(self.random_generator.uniform(band_lo, band_hi))
                        scale = (fit[0] * y_bottom + fit[1]) / src_h
                    else:
                        lo = band_lo - (0.5 * src_h if band_hi - band_lo < src_h else 0.0)
                        hi = band_hi + (0.5 * src_h if band_hi - band_lo < src_h else 0.0)
                        y_bottom = float(
                            np.clip(
                                src[3] + self.random_generator.uniform(-src_h, src_h),
                                lo,
                                hi,
                            )
                        )
                        scale = float(self.random_generator.uniform(0.8, 1.0))
                    scale = float(np.clip(scale, min_scale, 1.0))
                    new_w = max(2, int(round(src_w * scale)))
                    new_h = max(2, int(round(src_h * scale)))
                    if new_w > width or new_h > height:
                        continue
                    if min(new_w * self.input_scale[0], new_h * self.input_scale[1]) < self.min_side_px:
                        # rounding pushed it under the floor; use the larger integer sizes
                        new_w = max(new_w, math.ceil(self.min_side_px / self.input_scale[0]))
                        new_h = max(new_h, math.ceil(self.min_side_px / self.input_scale[1]))
                        if new_w > src_w + 1e-6 or new_h > src_h + 1e-6:
                            break
                    x0 = float(self.random_generator.uniform(0, width - new_w))
                    x0 = int(round(x0))
                    y1 = int(round(y_bottom))
                    y0 = y1 - new_h
                    if y0 < 0 or y1 > height or x0 < 0 or x0 + new_w > width:
                        continue
                    dst = np.array([x0, y0, x0 + new_w, y1], dtype=np.float64)
                    pad = 1.0
                    padded = dst + np.array([-pad, -pad, pad, pad])
                    if np.any(_intersection(padded, np.array(occupied)) > 0):
                        continue
                    pastes.append((np.rint(src).astype(np.int64), dst.astype(np.int64)))
                    occupied.append(dst)
                    new_rows.append((float(labels[sources[k]]), float(idxs[sources[k]])))
                    break
            return {"pastes": pastes, "new_rows": np.array(new_rows, dtype=np.float32).reshape(-1, 2)}

        def apply(self, img: np.ndarray, pastes: list | None = None, **params: Any) -> np.ndarray:
            if not pastes:
                return img
            out = img.copy()
            reference = img  # sources are read from the untouched image
            for src, dst in pastes:
                sx0, sy0, sx1, sy1 = (int(v) for v in src)
                dx0, dy0, dx1, dy1 = (int(v) for v in dst)
                crop = reference[max(sy0, 0) : sy1, max(sx0, 0) : sx1]
                if crop.size == 0:
                    continue
                new_w, new_h = dx1 - dx0, dy1 - dy0
                interp = cv2.INTER_AREA if (new_w < crop.shape[1] or new_h < crop.shape[0]) else cv2.INTER_LINEAR
                patch = cv2.resize(crop, (new_w, new_h), interpolation=interp).astype(np.float32)
                if patch.ndim == 2:
                    patch = patch[:, :, None]
                ramp = max(1.0, self.feather * min(new_w, new_h))
                ys = np.arange(new_h, dtype=np.float32)[:, None] + 0.5
                xs = np.arange(new_w, dtype=np.float32)[None, :] + 0.5
                edge = np.minimum(np.minimum(ys, new_h - ys), np.minimum(xs, new_w - xs))
                alpha = np.clip(edge / ramp, 0.0, 1.0)[:, :, None]
                region = out[dy0:dy1, dx0:dx1].astype(np.float32)
                if region.ndim == 2:
                    region = region[:, :, None]
                blended = region * (1.0 - alpha) + patch * alpha
                result = np.clip(np.rint(blended), 0, 255).astype(out.dtype)
                out[dy0:dy1, dx0:dx1] = result if out.ndim == 3 else result[:, :, 0]
            return out

        def apply_to_bboxes(
            self, bboxes: np.ndarray, pastes: list | None = None, new_rows: np.ndarray | None = None, **params: Any
        ) -> np.ndarray:
            if not pastes:
                return bboxes
            height, width = params["shape"][:2]
            added = np.zeros((len(pastes), bboxes.shape[1]), dtype=np.float32)
            for row, (_, dst) in enumerate(pastes):
                added[row, :4] = dst / np.array([width, height, width, height])
                added[row, _COL_LABEL : _COL_IDX + 1] = new_rows[row]
            return np.concatenate([np.asarray(bboxes, dtype=np.float32).reshape(-1, bboxes.shape[1]), added], axis=0)

    return {"ZoomOut": ZoomOut, "ObjectMotionBlur": ObjectMotionBlur, "SmallObjectCopyPaste": SmallObjectCopyPaste}


def _smear(image: np.ndarray, box: np.ndarray, vec: tuple[float, float]) -> None:
    """Replace the object in ``box`` by a linear streak along ``vec``, in place (uint8 image).

    The object is a soft inscribed-ellipse alpha over the box. The original object is inpainted out of the
    background, then ``alpha`` and ``object * alpha`` are averaged over positions along the path (``steps`` evenly
    spaced shifts), and the result is composited as ``streak_colour * coverage + background * (1 - coverage)``.
    Only a region-of-interest around the swept path is read or written.
    """
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    margin = 3
    rx0 = max(0, int(math.floor(min(x0, x0 + vec[0]))) - margin)
    ry0 = max(0, int(math.floor(min(y0, y0 + vec[1]))) - margin)
    rx1 = min(width, int(math.ceil(max(x1, x1 + vec[0]))) + margin)
    ry1 = min(height, int(math.ceil(max(y1, y1 + vec[1]))) + margin)
    if rx1 - rx0 < 2 or ry1 - ry0 < 2:
        return
    roi = np.ascontiguousarray(image[ry0:ry1, rx0:rx1])
    roi_h, roi_w = roi.shape[:2]
    gray_roi = roi if roi.ndim == 3 else roi[:, :, None]
    # Soft inscribed ellipse alpha of the object, in ROI coordinates.
    cx, cy = (x0 + x1) / 2.0 - rx0, (y0 + y1) / 2.0 - ry0
    ax, ay = max((x1 - x0) / 2.0, 0.5), max((y1 - y0) / 2.0, 0.5)
    ys = np.arange(roi_h, dtype=np.float32)[:, None] + 0.5
    xs = np.arange(roi_w, dtype=np.float32)[None, :] + 0.5
    radial = np.sqrt(((xs - cx) / ax) ** 2 + ((ys - cy) / ay) ** 2)
    alpha0 = np.clip((1.0 - radial) / 0.25 + 0.5, 0.0, 1.0).astype(np.float32)  # 1 inside, soft ramp at the rim
    # Background without the object.
    hole = (radial < 1.15).astype(np.uint8) * 255
    background = cv2.inpaint(np.ascontiguousarray(gray_roi), hole, 3, cv2.INPAINT_TELEA)
    if background.ndim == 2:
        background = background[:, :, None]
    obj = gray_roi.astype(np.float32) * alpha0[:, :, None]
    length = math.hypot(*vec)
    steps = int(min(24, max(3, math.ceil(length) + 1)))
    acc_obj = np.zeros_like(obj)
    acc_alpha = np.zeros_like(alpha0)
    for t in np.linspace(0.0, 1.0, steps):
        shift = np.float32([[1, 0, vec[0] * t], [0, 1, vec[1] * t]])
        acc_obj += cv2.warpAffine(
            obj, shift, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        ).reshape(obj.shape)
        acc_alpha += cv2.warpAffine(
            alpha0, shift, (roi_w, roi_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
    acc_obj /= steps
    acc_alpha /= steps
    blended = acc_obj + background.astype(np.float32) * (1.0 - acc_alpha[:, :, None])
    result = np.clip(np.rint(blended), 0, 255).astype(image.dtype)
    image[ry0:ry1, rx0:rx1] = result if image.ndim == 3 else result[:, :, 0]


@cache
def object_aug_classes() -> dict[str, type]:
    """Return the object-aware transform classes by name (built once, on first use)."""
    return _make_classes()
