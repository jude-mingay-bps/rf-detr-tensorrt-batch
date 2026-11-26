# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Rectangular ("canvas") training: routing, fit-and-pad, scale-jitter crop and per-canvas batching.

A canvas is a fixed ``(height, width)`` input shape. Each image is routed to the canvas with the closest aspect ratio,
placed at its top-left corner (scaled by :func:`fit_scale`) and padded with :data:`CANVAS_FILL_RGB`. Serving code that
must match training should mirror :func:`fit_scale`, :func:`fitted_size`, :data:`CANVAS_FILL_RGB` and the top-left
placement; the resize of a scaled image uses PIL bilinear resampling.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Sampler

from rfdetr.datasets._aug_utils import IMAGE_LEVEL_TARGET_FIELDS

# Rounded ImageNet mean in RGB; about zero after normalisation.
CANVAS_FILL_RGB: tuple[int, int, int] = (124, 116, 104)
# An image that needs 1.0 <= scale <= FIT_SNAP_MAX is padded without resampling.
FIT_SNAP_MAX: float = 1.05
# Scale-jitter crop covers a uniform fraction of the largest canvas-aspect window, at least this much (by area).
CROP_MIN_AREA_FRACTION: float = 0.64
CROP_PROBABILITY: float = 0.5

# Target keys written by the canvas transforms. All are image-level (see ``IMAGE_LEVEL_TARGET_FIELDS``).
CANVAS_INDEX_KEY = "canvas_index"
FIT_SCALE_KEY = "fit_scale"


def fit_scale(image_hw: tuple[int, int], canvas_hw: tuple[int, int]) -> float:
    """Return the scale that fits an image into a canvas, preserving aspect ratio.

    Args:
        image_hw: Image ``(height, width)``.
        canvas_hw: Canvas ``(height, width)``.

    Returns:
        ``min(Hc / h, Wc / w)``, except exactly ``1.0`` when that lies in ``[1.0, FIT_SNAP_MAX]`` (no resampling).

    Examples:
        >>> fit_scale((720, 1280), (736, 1280))
        1.0
        >>> fit_scale((1440, 2560), (736, 1280))
        0.5
    """
    scale = min(canvas_hw[0] / image_hw[0], canvas_hw[1] / image_hw[1])
    return 1.0 if 1.0 <= scale <= FIT_SNAP_MAX else scale


def fitted_size(image_hw: tuple[int, int], canvas_hw: tuple[int, int]) -> tuple[int, int]:
    """Return the ``(height, width)`` of the image after fitting, clipped to the canvas.

    Examples:
        >>> fitted_size((1080, 1920), (736, 1280))
        (720, 1280)
    """
    scale = fit_scale(image_hw, canvas_hw)
    return (
        min(canvas_hw[0], round(image_hw[0] * scale)),
        min(canvas_hw[1], round(image_hw[1] * scale)),
    )


def route_canvas(image_hw: tuple[int, int], canvases: Sequence[tuple[int, int]]) -> int:
    """Return the index of the canvas whose aspect ratio is closest to the image's, in log space.

    Ties go to the first canvas listed.

    Examples:
        >>> route_canvas((720, 1280), [(736, 1280), (1280, 736)])
        0
        >>> route_canvas((1280, 720), [(736, 1280), (1280, 736)])
        1
    """
    image_log = math.log(image_hw[1] / image_hw[0])
    best_index, best_distance = 0, math.inf
    for index, (height, width) in enumerate(canvases):
        distance = abs(math.log(width / height) - image_log)
        if distance < best_distance - 1e-9:  # tolerance keeps float-symmetric ties on the first canvas
            best_index, best_distance = index, distance
    return best_index


def validate_canvas_shapes(canvas_shapes: Sequence[Sequence[int]], block_size: int | None = None) -> list[tuple[int, int]]:
    """Validate canvas ``(height, width)`` pairs and return them as a list of int tuples.

    Args:
        canvas_shapes: Candidate pairs.
        block_size: When given, every side must be divisible by it (``patch_size * num_windows``).

    Raises:
        ValueError: If there is no pair, a pair is malformed, a side is not a positive int, or a side is not divisible
            by ``block_size``.

    Examples:
        >>> validate_canvas_shapes([[736, 1280]], block_size=32)
        [(736, 1280)]
    """
    if len(canvas_shapes) == 0:
        raise ValueError("canvas_shapes needs at least one (height, width) pair.")
    shapes: list[tuple[int, int]] = []
    for pair in canvas_shapes:
        if len(pair) != 2:
            raise ValueError(f"canvas_shapes entries must be (height, width) pairs, got {tuple(pair)!r}.")
        for side in pair:
            if isinstance(side, bool) or not isinstance(side, int):
                raise ValueError(f"canvas_shapes sides must be int, got {side!r} in {tuple(pair)!r}.")
            if side <= 0:
                raise ValueError(f"canvas_shapes sides must be positive, got {side} in {tuple(pair)!r}.")
            if block_size is not None and side % block_size != 0:
                raise ValueError(
                    f"canvas_shapes sides must be divisible by {block_size} (patch_size * num_windows), "
                    f"got {side} in {tuple(pair)!r}."
                )
        shapes.append((int(pair[0]), int(pair[1])))
    return shapes


def validate_canvas_config(model_config: Any, train_config: Any) -> None:
    """Validate ``train_config.canvas_shapes`` against the model: block divisibility and unsupported heads.

    Does nothing when ``canvas_shapes`` is ``None``.

    Raises:
        ValueError: If a side is not divisible by ``patch_size * num_windows``, or the model has a segmentation or
            keypoint head (the canvas transforms do not transform masks or keypoints).
    """
    if getattr(train_config, "canvas_shapes", None) is None:
        return
    validate_canvas_shapes(train_config.canvas_shapes, model_config.patch_size * model_config.num_windows)
    if getattr(model_config, "segmentation_head", False):
        raise ValueError("canvas_shapes does not support segmentation models (masks are not fitted to the canvas).")
    if getattr(model_config, "use_grouppose_keypoints", False):
        raise ValueError("canvas_shapes does not support keypoint models (keypoints are not fitted to the canvas).")


def _resolve_canvas(image: Image.Image, target: dict[str, Any], canvases: Sequence[tuple[int, int]]) -> int:
    """Return the canvas index stored in ``target``, routing the image (and storing the result) when absent."""
    if CANVAS_INDEX_KEY not in target:
        width, height = image.size
        target[CANVAS_INDEX_KEY] = torch.tensor([route_canvas((height, width), canvases)], dtype=torch.int64)
    return int(target[CANVAS_INDEX_KEY].item())


def _keep_instances(target: dict[str, Any], num_boxes: int, keep: Tensor) -> None:
    """Filter every per-instance tensor of ``target`` in place by the boolean mask ``keep``."""
    for key, value in list(target.items()):
        if key in IMAGE_LEVEL_TARGET_FIELDS or key == "boxes":
            continue
        if torch.is_tensor(value) and value.ndim >= 1 and value.shape[0] == num_boxes:
            target[key] = value[keep]


def _clip_and_filter(target: dict[str, Any], width: int, height: int) -> None:
    """Clip ``target['boxes']`` to the ``width`` x ``height`` image, drop empty boxes and refresh ``area``."""
    boxes = target["boxes"]
    num_boxes = boxes.shape[0]
    boxes = torch.stack(
        [
            boxes[:, 0].clamp(0, width),
            boxes[:, 1].clamp(0, height),
            boxes[:, 2].clamp(0, width),
            boxes[:, 3].clamp(0, height),
        ],
        dim=1,
    )
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    _keep_instances(target, num_boxes, keep)
    target["boxes"] = boxes[keep]
    if "area" in target:
        kept = target["boxes"]
        target["area"] = (kept[:, 2] - kept[:, 0]) * (kept[:, 3] - kept[:, 1])


class CanvasRandomCrop:
    """Route the image to a canvas and, with some probability, crop a canvas-aspect window from it.

    The window covers a uniform random area fraction in ``[min_area_fraction, 1]`` of the largest canvas-aspect rectangle
    that fits inside the image, at a uniform random position. It is a plain slice (no resampling); the later
    :class:`FitToCanvas` step resamples once. Boxes are clipped to the window and boxes with no remaining area are
    dropped.

    Args:
        canvases: Canvas ``(height, width)`` pairs used for routing and for the window aspect ratio.
        probability: Chance of cropping; otherwise the image only gets routed.
        min_area_fraction: Lower bound of the area fraction.
    """

    def __init__(
        self,
        canvases: Sequence[tuple[int, int]],
        probability: float = CROP_PROBABILITY,
        min_area_fraction: float = CROP_MIN_AREA_FRACTION,
    ) -> None:
        self.canvases = list(canvases)
        self.probability = probability
        self.min_area_fraction = min_area_fraction

    def __call__(self, image: Image.Image, target: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        """Route (and maybe crop) one ``(image, target)`` pair."""
        target = dict(target)
        index = _resolve_canvas(image, target, self.canvases)
        if self.probability <= 0.0 or random.random() >= self.probability:
            return image, target
        width, height = image.size
        canvas_h, canvas_w = self.canvases[index]
        aspect = canvas_w / canvas_h
        if width / height >= aspect:
            max_h, max_w = float(height), height * aspect
        else:
            max_h, max_w = width / aspect, float(width)
        linear = math.sqrt(random.uniform(self.min_area_fraction, 1.0))
        crop_h = max(1, min(height, round(max_h * linear)))
        crop_w = max(1, min(width, round(max_w * linear)))
        left = random.randint(0, width - crop_w)
        top = random.randint(0, height - crop_h)
        cropped = image.crop((left, top, left + crop_w, top + crop_h))
        boxes = target["boxes"] - torch.tensor([left, top, left, top], dtype=target["boxes"].dtype)
        target["boxes"] = boxes
        _clip_and_filter(target, crop_w, crop_h)
        return cropped, target


class FitToCanvas:
    """Fit the image onto its canvas (top-left, aspect preserved) and pad the rest with :data:`CANVAS_FILL_RGB`.

    Must be the last geometric step. Writes ``size`` (the fitted-to shape), ``fit_scale`` and ``canvas_index`` to the
    target; ``orig_size`` is left unchanged. Masks and keypoints are not supported.

    Args:
        canvases: Canvas ``(height, width)`` pairs used for routing.
        fit_shapes: Shape actually fitted to for each canvas (same length). ``None`` means the canvases themselves;
            multi-scale training passes the largest multi-scale shape of each canvas.
    """

    def __init__(
        self, canvases: Sequence[tuple[int, int]], fit_shapes: Sequence[tuple[int, int]] | None = None
    ) -> None:
        self.canvases = list(canvases)
        self.fit_shapes = list(fit_shapes) if fit_shapes is not None else list(canvases)
        if len(self.fit_shapes) != len(self.canvases):
            raise ValueError("fit_shapes must have one entry per canvas.")

    def __call__(self, image: Image.Image, target: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        """Fit one ``(image, target)`` pair."""
        target = dict(target)
        index = _resolve_canvas(image, target, self.canvases)
        canvas_h, canvas_w = self.fit_shapes[index]
        width, height = image.size
        scale = fit_scale((height, width), (canvas_h, canvas_w))
        new_h, new_w = fitted_size((height, width), (canvas_h, canvas_w))
        if scale != 1.0:
            image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (canvas_w, canvas_h), CANVAS_FILL_RGB)
        canvas.paste(image, (0, 0))
        if "boxes" in target:
            target["boxes"] = target["boxes"] * scale
            _clip_and_filter(target, new_w, new_h)
        target["size"] = torch.tensor([canvas_h, canvas_w], dtype=torch.int64)
        target[FIT_SCALE_KEY] = torch.tensor([scale], dtype=torch.float32)
        return canvas, target


def compute_multi_scale_shapes(
    canvas_hw: tuple[int, int],
    expanded_scales: bool = False,
    patch_size: int = 16,
    num_windows: int = 4,
) -> list[tuple[int, int]]:
    """Return the ``(height, width)`` multi-scale shapes of a canvas, keeping its aspect ratio and orientation.

    The short side takes the offsets of :func:`compute_multi_scale_scales`; the long side follows the canvas aspect
    ratio, rounded to a multiple of ``patch_size * num_windows``. For a square canvas this equals
    ``[(s, s) for s in compute_multi_scale_scales(...)]``.

    Examples:
        >>> compute_multi_scale_shapes((736, 1280), expanded_scales=True, patch_size=16, num_windows=2)[5]
        (736, 1280)
        >>> compute_multi_scale_shapes((64, 64), False, 16, 2)[0]
        (64, 64)
    """
    block = patch_size * num_windows
    short, long = min(canvas_hw), max(canvas_hw)
    offsets = [-3, -2, -1, 0, 1, 2, 3, 4] if not expanded_scales else [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
    shapes: list[tuple[int, int]] = []
    for offset in offsets:
        new_short = (short // block + offset) * block
        if new_short < 2 * block:
            continue
        new_long = max(2 * block, math.floor(new_short * long / short / block + 0.5) * block)
        shapes.append((new_short, new_long) if canvas_hw[0] <= canvas_hw[1] else (new_long, new_short))
    return shapes


def canvas_fit_shapes(
    canvases: Sequence[tuple[int, int]],
    *,
    multi_scale: bool,
    expanded_scales: bool,
    patch_size: int,
    num_windows: int,
) -> list[tuple[int, int]]:
    """Return the shape each canvas is fitted to in the dataset transform.

    Without multi-scale this is the canvas. With multi-scale it is the largest-area multi-scale shape of the canvas, and
    ``on_train_batch_start`` later downsizes the batch to a randomly chosen shape of the same list.
    """
    if not multi_scale:
        return list(canvases)
    return [
        max(compute_multi_scale_shapes(canvas, expanded_scales, patch_size, num_windows), key=lambda s: s[0] * s[1])
        for canvas in canvases
    ]


def dataset_image_sizes(dataset: Any) -> list[tuple[int, int]]:
    """Return ``(height, width)`` per dataset index from the COCO index, without decoding pixels."""
    return [(int(dataset.coco.imgs[i]["height"]), int(dataset.coco.imgs[i]["width"])) for i in dataset.ids]


def eval_target_sizes(targets: Sequence[dict[str, Tensor]]) -> Tensor:
    """Return the ``(height, width)`` sizes that map normalised boxes back to original-image pixels.

    Plain targets give ``orig_size`` unchanged. Canvas targets give ``size / fit_scale`` (float), so that
    ``normalised * size`` equals ``canvas_px / scale``. Clip the result with :func:`clip_boxes_to_original`.

    Examples:
        >>> eval_target_sizes([{"orig_size": torch.tensor([480, 640])}]).tolist()
        [[480, 640]]
    """
    if len(targets) > 0 and FIT_SCALE_KEY in targets[0]:
        sizes = torch.stack([t["size"] for t in targets]).float()
        scales = torch.stack([t[FIT_SCALE_KEY].reshape(()) for t in targets]).float()
        return sizes / scales[:, None]
    return torch.stack([t["orig_size"] for t in targets])


def clip_boxes_to_original(boxes: Tensor, orig_size: Tensor) -> Tensor:
    """Clip ``xyxy`` pixel boxes to an original image of ``orig_size = (height, width)``.

    Examples:
        >>> clip_boxes_to_original(torch.tensor([[-5.0, 2.0, 700.0, 500.0]]), torch.tensor([480, 640])).tolist()
        [[0.0, 2.0, 640.0, 480.0]]
    """
    limit = boxes.new_tensor([orig_size[1], orig_size[0], orig_size[1], orig_size[0]])
    return torch.minimum(boxes.clamp_min(0.0), limit)


class CanvasBatchSampler(Sampler[list[int]]):
    """Batch sampler whose batches never mix canvas groups.

    Indices are grouped by ``group_ids``. With ``shuffle`` the indices are shuffled within each group and the batches
    across groups, every epoch. An unseeded sampler draws its seed from the global torch RNG on each epoch (as
    ``RandomSampler`` does); a seeded one replays the same sequence of epochs.

    Args:
        group_ids: Canvas index of every dataset index.
        batch_size: Samples per batch.
        shuffle: Shuffle within and across groups.
        seed: Optional explicit seed.
        pad_partial: Fill each group's last batch with random repeats from that group (training), mirroring
            ``GradAccumAlignedDataset``. Otherwise the last batch of a group is short and each index appears once.
        batch_multiple: Append extra full batches (random group, sampled with replacement) until the batch count is a
            multiple of this value. Used for gradient accumulation. Implies full batches.
        min_batches: Append extra full batches until at least this many exist.
    """

    def __init__(
        self,
        group_ids: Sequence[int],
        batch_size: int,
        *,
        shuffle: bool,
        seed: int | None = None,
        pad_partial: bool = False,
        batch_multiple: int = 1,
        min_batches: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.pad_partial = pad_partial
        self.batch_multiple = max(1, batch_multiple)
        self.min_batches = min_batches
        self._groups: dict[int, list[int]] = {}
        for index, group in enumerate(group_ids):
            self._groups.setdefault(int(group), []).append(index)
        self._epoch = 0

    def _natural_count(self) -> int:
        return sum(math.ceil(len(indices) / self.batch_size) for indices in self._groups.values())

    def __len__(self) -> int:
        count = self._natural_count()
        if self.pad_partial or self.min_batches or self.batch_multiple > 1:
            count = max(count, self.min_batches)
            count = math.ceil(count / self.batch_multiple) * self.batch_multiple
        return count

    def __iter__(self) -> Iterator[list[int]]:
        if self.seed is not None:
            rng = random.Random(self.seed + self._epoch)
        else:
            rng = random.Random(int(torch.empty((), dtype=torch.int64).random_().item()))
        self._epoch += 1
        batches: list[list[int]] = []
        for group in sorted(self._groups):
            indices = list(self._groups[group])
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size]
                if self.pad_partial and len(batch) < self.batch_size:
                    batch += rng.choices(self._groups[group], k=self.batch_size - len(batch))
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        target_count = len(self)
        group_keys = sorted(self._groups)
        weights = [len(self._groups[g]) for g in group_keys]
        while len(batches) < target_count:
            group = rng.choices(group_keys, weights=weights)[0]
            batches.append(rng.choices(self._groups[group], k=self.batch_size))
        return iter(batches)
