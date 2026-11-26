# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for rectangular ("canvas") training: shape maths, routing, fit-and-pad, crop, sampler, validation mapping."""

import math
import random

import numpy as np
import pytest
import torch
from PIL import Image

from rfdetr.datasets.canvas import (
    CANVAS_FILL_RGB,
    CROP_MIN_AREA_FRACTION,
    FIT_SNAP_MAX,
    CanvasBatchSampler,
    CanvasRandomCrop,
    FitToCanvas,
    canvas_fit_shapes,
    clip_boxes_to_original,
    dataset_image_sizes,
    eval_target_sizes,
    fit_scale,
    fitted_size,
    route_canvas,
    validate_canvas_shapes,
)
from rfdetr.datasets.coco import (
    compute_multi_scale_scales,
    compute_multi_scale_shapes,
    draft_size_for_transforms,
    make_canvas_transforms,
)
from rfdetr.models.postprocess import PostProcess

LANDSCAPE = (736, 1280)
PORTRAIT = (1280, 736)
CANVASES = [LANDSCAPE, PORTRAIT]


def _noise_image(height: int, width: int, seed: int = 0) -> Image.Image:
    """Return a deterministic random RGB image.

    Examples:
        >>> _noise_image(4, 6).size
        (6, 4)
    """
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8))


def _target(boxes: list[list[float]], height: int, width: int) -> dict[str, torch.Tensor]:
    """Return a minimal detection target for an image of the given size.

    Examples:
        >>> _target([[1, 2, 3, 4]], 10, 20)["orig_size"].tolist()
        [10, 20]
    """
    n = len(boxes)
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.arange(n, dtype=torch.int64),
        "image_id": torch.tensor([7]),
        "area": torch.ones(n),
        "iscrowd": torch.zeros(n, dtype=torch.int64),
        "orig_size": torch.tensor([height, width]),
        "size": torch.tensor([height, width]),
    }


class TestFitScale:
    """``fit_scale`` is the single scale rule serving code must mirror."""

    @pytest.mark.parametrize(
        "image_hw,canvas_hw,expected",
        [
            pytest.param((720, 1280), LANDSCAPE, 1.0, id="1280x720-pad-only"),
            pytest.param((720, 1272), LANDSCAPE, 1.0, id="1272x720-snaps-to-one"),
            pytest.param((1280, 712), PORTRAIT, 1.0, id="712x1280-portrait-snaps-to-one"),
            pytest.param((736, 1280), LANDSCAPE, 1.0, id="exact-fit"),
            pytest.param((1440, 2560), LANDSCAPE, 0.5, id="downscale"),
            pytest.param((360, 640), LANDSCAPE, 2.0, id="upscale"),
            pytest.param((700, 1200), LANDSCAPE, 736 / 700, id="just-above-snap-band"),
            pytest.param((740, 1280), LANDSCAPE, 736 / 740, id="slight-downscale-is-not-snapped"),
        ],
    )
    def test_scale(self, image_hw, canvas_hw, expected):
        assert fit_scale(image_hw, canvas_hw) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "image_hw",
        [
            pytest.param((720, 1272), id="below-snap-band-top"),
            pytest.param((700, 1230), id="inside-snap-band"),
        ],
    )
    def test_snap_band_returns_exactly_one(self, image_hw):
        assert fit_scale(image_hw, LANDSCAPE) == 1.0

    def test_snap_limit_constant(self):
        assert FIT_SNAP_MAX == 1.05

    def test_fitted_size_unscaled(self):
        assert fitted_size((720, 1280), LANDSCAPE) == (720, 1280)

    def test_fitted_size_is_rounded(self):
        # 1920x1080 on (736, 1280): scale = min(0.6815, 0.6667) = 0.6667 -> (720, 1280)
        assert fitted_size((1080, 1920), LANDSCAPE) == (720, 1280)

    def test_fitted_size_is_clipped_to_canvas(self):
        height, width = fitted_size((101, 1001), (100, 1000))
        assert height <= 100
        assert width <= 1000


class TestRouteCanvas:
    """Each image goes to the canvas with the closest aspect ratio in log space; ties go to the first."""

    @pytest.mark.parametrize(
        "image_hw,expected",
        [
            pytest.param((720, 1280), 0, id="landscape"),
            pytest.param((1280, 720), 1, id="portrait"),
            pytest.param((1000, 1000), 0, id="square-tie-goes-to-first"),
        ],
    )
    def test_landscape_portrait_canvases(self, image_hw, expected):
        assert route_canvas(image_hw, CANVASES) == expected

    def test_tie_goes_to_first_when_order_is_reversed(self):
        assert route_canvas((1000, 1000), [PORTRAIT, LANDSCAPE]) == 0

    def test_distance_is_measured_in_log_space(self):
        # aspect 1.45 between canvases of aspect 1.0 and 2.0: linear midpoint is 1.5 (-> square canvas),
        # log midpoint is 1.414 (-> wide canvas).
        assert route_canvas((100, 145), [(64, 64), (64, 128)]) == 1

    def test_single_canvas(self):
        assert route_canvas((10, 500), [(64, 64)]) == 0


class TestValidateCanvasShapes:
    """Config validation of canvas pairs."""

    def test_returns_list_of_int_pairs(self):
        assert validate_canvas_shapes([(736, 1280), [1280, 736]], block_size=32) == [(736, 1280), (1280, 736)]

    @pytest.mark.parametrize(
        "shapes,message",
        [
            pytest.param([], "at least one", id="empty"),
            pytest.param([(736,)], "pair", id="not-a-pair"),
            pytest.param([(0, 64)], "positive", id="zero"),
            pytest.param([(-32, 64)], "positive", id="negative"),
            pytest.param([(64.0, 64)], "int", id="float"),
            pytest.param([(True, 64)], "int", id="bool"),
            pytest.param([(720, 1280)], "divisible by 32", id="not-divisible-height"),
            pytest.param([(736, 1281)], "divisible by 32", id="not-divisible-width"),
        ],
    )
    def test_invalid(self, shapes, message):
        with pytest.raises(ValueError, match=message):
            validate_canvas_shapes(shapes, block_size=32)

    def test_divisibility_is_skipped_without_block_size(self):
        assert validate_canvas_shapes([(720, 1280)]) == [(720, 1280)]


class TestComputeMultiScaleShapes:
    """``compute_multi_scale_shapes`` keeps the canvas aspect while varying the short side."""

    def test_expanded_landscape_table(self):
        shapes = compute_multi_scale_shapes(LANDSCAPE, expanded_scales=True, patch_size=16, num_windows=2)
        assert [s for s, _ in shapes] == [576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896]
        assert [w for _, w in shapes] == [992, 1056, 1120, 1184, 1216, 1280, 1344, 1376, 1440, 1504, 1568]
        assert all(h < w for h, w in shapes)

    def test_expanded_portrait_swaps_the_pairs(self):
        landscape = compute_multi_scale_shapes(LANDSCAPE, True, 16, 2)
        portrait = compute_multi_scale_shapes(PORTRAIT, True, 16, 2)
        assert portrait == [(w, h) for h, w in landscape]

    def test_non_expanded_has_eight_entries(self):
        shapes = compute_multi_scale_shapes(LANDSCAPE, expanded_scales=False, patch_size=16, num_windows=2)
        assert [h for h, _ in shapes] == [640, 672, 704, 736, 768, 800, 832, 864]

    @pytest.mark.parametrize("expanded", [pytest.param(True, id="expanded"), pytest.param(False, id="plain")])
    @pytest.mark.parametrize("resolution", [pytest.param(576, id="576"), pytest.param(896, id="896")])
    def test_square_canvas_matches_square_scales(self, resolution, expanded):
        shapes = compute_multi_scale_shapes((resolution, resolution), expanded, 16, 2)
        scales = compute_multi_scale_scales(resolution, expanded, 16, 2)
        assert shapes == [(s, s) for s in scales]

    def test_every_side_is_divisible_by_the_block(self):
        for height, width in compute_multi_scale_shapes(LANDSCAPE, True, 16, 2):
            assert height % 32 == 0
            assert width % 32 == 0

    def test_small_canvas_drops_entries_under_two_blocks(self):
        shapes = compute_multi_scale_shapes((64, 96), expanded_scales=True, patch_size=16, num_windows=2)
        assert shapes[0][0] >= 64
        assert all(w >= 64 for _, w in shapes)

    def test_fit_shapes_without_multi_scale_are_the_canvases(self):
        assert canvas_fit_shapes(CANVASES, multi_scale=False, expanded_scales=True, patch_size=16, num_windows=2) == (
            CANVASES
        )

    def test_fit_shapes_with_multi_scale_are_the_largest_per_canvas(self):
        fit = canvas_fit_shapes(CANVASES, multi_scale=True, expanded_scales=True, patch_size=16, num_windows=2)
        assert fit == [(896, 1568), (1568, 896)]


class TestFitToCanvasPixels:
    """The image sits top-left, unscaled when ``fit_scale`` is 1.0, on a canvas filled with the mean colour."""

    @pytest.mark.parametrize(
        "height,width,canvas_hw",
        [
            pytest.param(720, 1280, LANDSCAPE, id="1280x720-landscape"),
            pytest.param(720, 1272, LANDSCAPE, id="1272x720-landscape"),
            pytest.param(1280, 712, PORTRAIT, id="712x1280-portrait"),
        ],
    )
    def test_no_resample_is_bit_identical(self, height, width, canvas_hw):
        image = _noise_image(height, width)
        out, _ = FitToCanvas(CANVASES)(image, _target([[1, 1, 10, 10]], height, width))
        assert out.size == (canvas_hw[1], canvas_hw[0])
        np.testing.assert_array_equal(np.array(out)[:height, :width], np.array(image))

    def test_padding_uses_the_fill_colour(self):
        image = _noise_image(720, 1280)
        out, _ = FitToCanvas(CANVASES)(image, _target([[1, 1, 10, 10]], 720, 1280))
        pad = np.array(out)[720:]
        assert pad.shape == (16, 1280, 3)
        assert (pad == np.array(CANVAS_FILL_RGB, dtype=np.uint8)).all()

    def test_fill_colour_constant(self):
        assert CANVAS_FILL_RGB == (124, 116, 104)

    def test_upscaled_image_is_top_left_with_fill_elsewhere(self):
        image = _noise_image(180, 320)
        out, target = FitToCanvas(CANVASES)(image, _target([[10, 10, 50, 50]], 180, 320))
        array = np.array(out)
        assert target["fit_scale"].item() == pytest.approx(4.0)
        assert (array[720:] == np.array(CANVAS_FILL_RGB, dtype=np.uint8)).all()
        assert not (array[:720] == np.array(CANVAS_FILL_RGB, dtype=np.uint8)).all()

    def test_downscaled_image_is_resampled_to_the_rounded_size(self):
        image = _noise_image(1080, 1920)
        out, target = FitToCanvas(CANVASES)(image, _target([[0, 0, 1920, 1080]], 1080, 1920))
        array = np.array(out)
        assert (array[720:] == np.array(CANVAS_FILL_RGB, dtype=np.uint8)).all()
        assert target["fit_scale"].item() == pytest.approx(2 / 3)

    def test_input_image_is_not_modified(self):
        image = _noise_image(720, 1280)
        before = np.array(image)
        FitToCanvas(CANVASES)(image, _target([], 720, 1280))
        np.testing.assert_array_equal(np.array(image), before)


class TestFitToCanvasTarget:
    """Boxes follow the image; bookkeeping fields describe the canvas and scale."""

    def test_unscaled_boxes_are_unchanged(self):
        _, target = FitToCanvas(CANVASES)(_noise_image(720, 1280), _target([[100, 100, 200, 240]], 720, 1280))
        assert target["boxes"].tolist() == [[100.0, 100.0, 200.0, 240.0]]

    def test_scaled_boxes_are_multiplied_by_the_scale(self):
        _, target = FitToCanvas(CANVASES)(_noise_image(360, 640), _target([[10, 20, 30, 50]], 360, 640))
        assert target["boxes"].tolist() == [[20.0, 40.0, 60.0, 100.0]]

    def test_area_is_recomputed(self):
        _, target = FitToCanvas(CANVASES)(_noise_image(360, 640), _target([[10, 20, 30, 50]], 360, 640))
        assert target["area"].tolist() == [40.0 * 60.0]

    def test_size_scale_and_canvas_index(self):
        _, target = FitToCanvas(CANVASES)(_noise_image(1280, 720), _target([[1, 1, 9, 9]], 1280, 720))
        assert target["size"].tolist() == [1280, 736]
        assert target["fit_scale"].tolist() == [1.0]
        assert target["canvas_index"].tolist() == [1]
        assert target["orig_size"].tolist() == [1280, 720]

    def test_fit_to_larger_shape_than_canvas(self):
        fit = FitToCanvas(CANVASES, fit_shapes=[(896, 1568), (1568, 896)])
        out, target = fit(_noise_image(720, 1280), _target([[0, 0, 1280, 720]], 720, 1280))
        assert out.size == (1568, 896)
        assert target["size"].tolist() == [896, 1568]
        assert target["fit_scale"].item() == pytest.approx(min(896 / 720, 1568 / 1280))

    def test_existing_canvas_index_is_respected(self):
        target = _target([[1, 1, 9, 9]], 720, 1280)
        target["canvas_index"] = torch.tensor([1])
        out, out_target = FitToCanvas(CANVASES)(_noise_image(720, 1280), target)
        assert out.size == (736, 1280)
        assert out_target["canvas_index"].tolist() == [1]

    def test_fields_are_filtered_with_dropped_boxes(self):
        # the second box lies completely in the area that is cropped away by the clip to the resized image
        target = _target([[10, 10, 50, 50], [0, 0, 0, 0]], 360, 640)
        _, out = FitToCanvas(CANVASES)(_noise_image(360, 640), target)
        assert out["boxes"].shape == (1, 4)
        assert out["labels"].tolist() == [0]
        assert out["iscrowd"].shape == (1,)
        assert out["area"].shape == (1,)

    def test_empty_target(self):
        _, out = FitToCanvas(CANVASES)(_noise_image(720, 1280), _target([], 720, 1280))
        assert out["boxes"].shape == (0, 4)
        assert out["fit_scale"].tolist() == [1.0]

    def test_single_box_image_level_fields_are_not_sliced(self):
        _, out = FitToCanvas(CANVASES)(_noise_image(720, 1280), _target([[1, 1, 9, 9]], 720, 1280))
        assert out["image_id"].tolist() == [7]
        assert out["orig_size"].tolist() == [720, 1280]


class TestCanvasRandomCrop:
    """Scale-jitter crop: a canvas-aspect window covering 64-100 percent of the largest such window."""

    @staticmethod
    def _crop_window(image_hw, target_boxes, seed):
        """Run the crop at probability 1 and return the cropped size and the target.

        Examples:
            >>> size, _ = TestCanvasRandomCrop._crop_window((720, 1280), [[0, 0, 5, 5]], seed=1)
            >>> size[0] <= 1280 and size[1] <= 720
            True
        """
        random.seed(seed)
        height, width = image_hw
        crop = CanvasRandomCrop(CANVASES, probability=1.0)
        out, target = crop(_noise_image(height, width), _target(target_boxes, height, width))
        return out.size, target

    @pytest.mark.parametrize("seed", [pytest.param(s, id=f"seed{s}") for s in range(8)])
    @pytest.mark.parametrize(
        "image_hw",
        [pytest.param((720, 1280), id="landscape"), pytest.param((1280, 720), id="portrait")],
    )
    def test_window_is_inside_the_image_with_canvas_aspect(self, image_hw, seed):
        (crop_w, crop_h), _ = self._crop_window(image_hw, [[0, 0, 5, 5]], seed)
        height, width = image_hw
        assert 1 <= crop_w <= width
        assert 1 <= crop_h <= height
        canvas_h, canvas_w = CANVASES[route_canvas(image_hw, CANVASES)]
        assert crop_w / crop_h == pytest.approx(canvas_w / canvas_h, rel=0.01)

    @pytest.mark.parametrize(
        "uniform_value,expected_fraction",
        [
            pytest.param(CROP_MIN_AREA_FRACTION, CROP_MIN_AREA_FRACTION, id="minimum"),
            pytest.param(1.0, 1.0, id="maximum"),
        ],
    )
    def test_area_fraction_bounds(self, monkeypatch, uniform_value, expected_fraction):
        monkeypatch.setattr(random, "uniform", lambda a, b: uniform_value)
        (crop_w, crop_h), _ = self._crop_window((720, 1280), [[0, 0, 5, 5]], seed=0)
        # largest landscape-canvas window inside 1280x720 is 1252.17x720 (aspect 1.739)
        largest_area = 720 * (720 * 1280 / 736)
        assert crop_w * crop_h / largest_area == pytest.approx(expected_fraction, rel=0.02)

    def test_fraction_constant(self):
        assert CROP_MIN_AREA_FRACTION == 0.64

    def test_boxes_are_shifted_and_clipped_to_the_window(self):
        random.seed(3)
        crop = CanvasRandomCrop(CANVASES, probability=1.0)
        target = _target([[0, 0, 1280, 720]], 720, 1280)
        out, new = crop(_noise_image(720, 1280), target)
        width, height = out.size
        box = new["boxes"][0].tolist()
        assert 0 <= box[0] < box[2] <= width
        assert 0 <= box[1] < box[3] <= height

    def test_boxes_outside_the_window_are_dropped_with_their_fields(self):
        crop = CanvasRandomCrop(CANVASES, probability=1.0)
        # a full-image box and a tiny box in the far corner; force the window to the opposite corner
        random.seed(0)
        target = _target([[0, 0, 4, 4], [1270, 710, 1280, 720]], 720, 1280)
        out, new = crop(_noise_image(720, 1280), target)
        kept = new["boxes"].shape[0]
        assert new["labels"].shape == (kept,)
        assert new["area"].shape == (kept,)
        assert new["iscrowd"].shape == (kept,)

    def test_probability_zero_is_identity_but_routes(self):
        image = _noise_image(1280, 720)
        out, target = CanvasRandomCrop(CANVASES, probability=0.0)(image, _target([[1, 1, 9, 9]], 1280, 720))
        assert out.size == image.size
        assert target["canvas_index"].tolist() == [1]
        assert target["boxes"].tolist() == [[1.0, 1.0, 9.0, 9.0]]

    def test_default_probability_is_one_half(self, monkeypatch):
        draws = iter([0.49, 0.5])
        monkeypatch.setattr(random, "random", lambda: next(draws))
        crop = CanvasRandomCrop(CANVASES)
        image = _noise_image(720, 1280)
        cropped, _ = crop(image, _target([[1, 1, 9, 9]], 720, 1280))
        untouched, _ = crop(image, _target([[1, 1, 9, 9]], 720, 1280))
        assert cropped.size != image.size
        assert untouched.size == image.size


class TestMakeCanvasTransforms:
    """The pipeline builder wires crop, augmentation, fit and normalisation in the required order."""

    def test_val_pipeline_normalises_boxes_by_the_canvas(self):
        transforms = make_canvas_transforms(
            "val", CANVASES, multi_scale=False, expanded_scales=True, patch_size=16, num_windows=2
        )
        image = _noise_image(720, 1280)
        out, target = transforms(image, _target([[100, 100, 200, 240]], 720, 1280))
        assert out.shape == (3, 736, 1280)
        expected = torch.tensor([150 / 1280, 170 / 736, 100 / 1280, 140 / 736])
        torch.testing.assert_close(target["boxes"][0], expected)

    def test_val_padding_is_about_zero_after_normalisation(self):
        transforms = make_canvas_transforms(
            "val", CANVASES, multi_scale=False, expanded_scales=True, patch_size=16, num_windows=2
        )
        out, _ = transforms(_noise_image(720, 1280), _target([], 720, 1280))
        assert out[:, 730:, :].abs().max() < 0.05

    @pytest.mark.parametrize("image_set", [pytest.param("val", id="val"), pytest.param("test", id="test")])
    def test_eval_splits_do_not_augment(self, image_set):
        transforms = make_canvas_transforms(
            image_set, CANVASES, multi_scale=False, expanded_scales=True, patch_size=16, num_windows=2
        )
        a, _ = transforms(_noise_image(720, 1280), _target([], 720, 1280))
        b, _ = transforms(_noise_image(720, 1280), _target([], 720, 1280))
        torch.testing.assert_close(a, b)

    def test_train_pipeline_output_is_the_canvas(self):
        pytest.importorskip("albumentations")
        transforms = make_canvas_transforms(
            "train",
            CANVASES,
            multi_scale=False,
            expanded_scales=True,
            patch_size=16,
            num_windows=2,
            aug_config={},
            scale_jitter=False,
        )
        out, target = transforms(_noise_image(720, 1280), _target([[100, 100, 200, 240]], 720, 1280))
        assert out.shape == (3, 736, 1280)
        assert target["canvas_index"].tolist() == [0]

    def test_train_multi_scale_targets_the_largest_shape(self):
        pytest.importorskip("albumentations")
        transforms = make_canvas_transforms(
            "train",
            CANVASES,
            multi_scale=True,
            expanded_scales=True,
            patch_size=16,
            num_windows=2,
            aug_config={},
            scale_jitter=False,
        )
        landscape, _ = transforms(_noise_image(720, 1280), _target([], 720, 1280))
        portrait, _ = transforms(_noise_image(1280, 720), _target([], 1280, 720))
        assert landscape.shape == (3, 896, 1568)
        assert portrait.shape == (3, 1568, 896)

    def test_train_fit_is_the_last_geometric_step(self):
        pytest.importorskip("albumentations")
        # a flip is geometric; boxes must still end up inside the fitted image after it
        transforms = make_canvas_transforms(
            "train",
            CANVASES,
            multi_scale=False,
            expanded_scales=True,
            patch_size=16,
            num_windows=2,
            aug_config={"HorizontalFlip": {"p": 1.0}},
            scale_jitter=False,
        )
        out, target = transforms(_noise_image(720, 1280), _target([[0, 0, 100, 100]], 720, 1280))
        # flipped box sits at the right edge of the image, then normalised by the canvas width 1280
        expected_cx = (1280 - 50) / 1280
        assert target["boxes"][0, 0].item() == pytest.approx(expected_cx, abs=1e-4)
        assert out.shape == (3, 736, 1280)

    def test_train_jitter_branch_still_outputs_the_canvas(self):
        pytest.importorskip("albumentations")
        transforms = make_canvas_transforms(
            "train",
            CANVASES,
            multi_scale=False,
            expanded_scales=True,
            patch_size=16,
            num_windows=2,
            aug_config={},
            scale_jitter=True,
        )
        random.seed(11)
        for _ in range(6):
            out, _ = transforms(_noise_image(720, 1280), _target([[100, 100, 200, 240]], 720, 1280))
            assert out.shape == (3, 736, 1280)

    def test_unknown_split_raises(self):
        with pytest.raises(ValueError, match="unknown"):
            make_canvas_transforms("nope", CANVASES, multi_scale=False, expanded_scales=True, patch_size=16, num_windows=2)


class TestDraftSize:
    """JPEG draft decoding must not drop below what the largest canvas shape needs."""

    def test_non_train_is_none(self):
        assert draft_size_for_transforms("val", 896, canvas_shapes=CANVASES) is None

    def test_masks_are_none(self):
        assert draft_size_for_transforms("train", 896, include_masks=True, canvas_shapes=CANVASES) is None

    def test_covers_the_longest_canvas_side(self):
        assert draft_size_for_transforms("train", 896, canvas_shapes=CANVASES) >= 1280

    def test_covers_the_largest_multi_scale_side(self):
        size = draft_size_for_transforms(
            "train", 896, multi_scale=True, expanded_scales=True, patch_size=16, num_windows=2, canvas_shapes=CANVASES
        )
        assert size >= 1568

    def test_scale_jitter_adds_headroom_for_the_crop(self):
        plain = draft_size_for_transforms("train", 896, canvas_shapes=CANVASES)
        jitter = draft_size_for_transforms("train", 896, canvas_shapes=CANVASES, scale_jitter=True)
        assert jitter >= math.ceil(plain / math.sqrt(CROP_MIN_AREA_FRACTION))

    def test_none_canvas_shapes_is_unchanged(self):
        assert draft_size_for_transforms("train", 512) == 512
        assert draft_size_for_transforms("train", 512, multi_scale=True) == 768


class TestCanvasBatchSampler:
    """Batches never mix canvases; every index is covered; epochs are shuffled and reproducible."""

    GROUPS = [0] * 11 + [1] * 7 + [2] * 4

    def test_no_batch_mixes_groups(self):
        sampler = CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True, seed=1)
        for batch in sampler:
            assert len({self.GROUPS[i] for i in batch}) == 1

    def test_every_index_is_used_exactly_once_without_padding(self):
        sampler = CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True, seed=1)
        used = sorted(i for batch in sampler for i in batch)
        assert used == list(range(len(self.GROUPS)))

    def test_partial_batches_are_short_without_padding(self):
        sizes = sorted(len(b) for b in CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=False))
        assert sizes == [3, 3, 4, 4, 4, 4]

    def test_pad_partial_makes_every_batch_full_and_covers_all_indices(self):
        sampler = CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True, seed=1, pad_partial=True)
        batches = list(sampler)
        assert all(len(b) == 4 for b in batches)
        assert set(i for b in batches for i in b) == set(range(len(self.GROUPS)))
        for batch in batches:
            assert len({self.GROUPS[i] for i in batch}) == 1

    def test_len_matches_iteration(self):
        for kwargs in (
            dict(shuffle=False),
            dict(shuffle=True, pad_partial=True),
            dict(shuffle=True, pad_partial=True, batch_multiple=4),
            dict(shuffle=True, pad_partial=True, min_batches=20),
        ):
            sampler = CanvasBatchSampler(self.GROUPS, batch_size=4, seed=0, **kwargs)
            assert len(sampler) == len(list(sampler)), kwargs

    def test_batch_multiple_rounds_the_batch_count_up(self):
        sampler = CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True, seed=0, pad_partial=True, batch_multiple=4)
        assert len(sampler) % 4 == 0
        assert len(sampler) == 8

    def test_min_batches_extends_a_small_dataset(self):
        sampler = CanvasBatchSampler([0, 0, 1], batch_size=2, shuffle=True, seed=0, pad_partial=True, min_batches=5)
        batches = list(sampler)
        assert len(batches) == 5
        for batch in batches:
            assert len({[0, 0, 1][i] for i in batch}) == 1

    def test_same_seed_reproduces_the_epoch(self):
        a = list(CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True, seed=5))
        b = list(CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True, seed=5))
        assert a == b

    def test_epochs_differ_but_replay_is_deterministic(self):
        first = CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True, seed=5)
        epoch0, epoch1 = list(first), list(first)
        assert epoch0 != epoch1
        replay = CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True, seed=5)
        assert [list(replay), list(replay)] == [epoch0, epoch1]

    def test_unseeded_sampler_follows_the_torch_global_seed(self):
        torch.manual_seed(123)
        a = list(CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True))
        torch.manual_seed(123)
        b = list(CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=True))
        assert a == b

    def test_shuffle_mixes_groups_across_the_epoch(self):
        orders = {tuple(self.GROUPS[b[0]] for b in CanvasBatchSampler(self.GROUPS, 4, shuffle=True, seed=s)) for s in range(8)}
        assert len(orders) > 1

    def test_no_shuffle_is_sequential_within_groups(self):
        batches = list(CanvasBatchSampler(self.GROUPS, batch_size=4, shuffle=False))
        assert batches[0] == [0, 1, 2, 3]
        assert [i for b in batches for i in b] == sorted(i for b in batches for i in b)

    def test_invalid_batch_size(self):
        with pytest.raises(ValueError, match="batch_size"):
            CanvasBatchSampler([0], batch_size=0, shuffle=False)


class TestDatasetImageSizes:
    """Image sizes for grouping come from the COCO index, not from decoding pixels."""

    def test_reads_height_and_width_in_dataset_order(self):
        class _Coco:
            imgs = {10: {"height": 720, "width": 1280}, 11: {"height": 1280, "width": 720}}

        class _Dataset:
            ids = [11, 10]
            coco = _Coco()

        assert dataset_image_sizes(_Dataset()) == [(1280, 720), (720, 1280)]


class TestEvalMapping:
    """Predictions normalised to the canvas map back to original pixels with the fit scale."""

    @staticmethod
    def _round_trip(image_hw, box_xyxy):
        """Push one image through the val transform and a stub model that echoes the target boxes.

        Returns the postprocessed box in original-image pixels.

        Examples:
            >>> box = TestEvalMapping._round_trip((720, 1280), [100, 100, 200, 240])
            >>> [round(v) for v in box]
            [100, 100, 200, 240]
        """
        height, width = image_hw
        transforms = make_canvas_transforms(
            "val", CANVASES, multi_scale=False, expanded_scales=True, patch_size=16, num_windows=2
        )
        _, target = transforms(_noise_image(height, width), _target([box_xyxy], height, width))
        logits = torch.full((1, 1, 2), -10.0)
        logits[0, 0, 1] = 10.0
        outputs = {"pred_logits": logits, "pred_boxes": target["boxes"].unsqueeze(0)}
        sizes = eval_target_sizes([target])
        result = PostProcess(num_select=1)(outputs, sizes)[0]
        return clip_boxes_to_original(result["boxes"], target["orig_size"])[0].tolist()

    @pytest.mark.parametrize(
        "image_hw,box",
        [
            pytest.param((720, 1280), [100.0, 100.0, 200.0, 240.0], id="landscape-pad-only"),
            pytest.param((1280, 720), [30.0, 50.0, 330.0, 700.0], id="portrait-pad-only"),
            pytest.param((180, 320), [10.0, 20.0, 150.0, 90.0], id="small-upscaled"),
            pytest.param((1080, 1920), [300.0, 200.0, 1800.0, 1000.0], id="large-downscaled"),
            pytest.param((720, 1272), [5.0, 6.0, 1270.0, 710.0], id="snapped-to-one"),
        ],
    )
    def test_round_trip_within_half_a_pixel(self, image_hw, box):
        out = self._round_trip(image_hw, box)
        assert out == pytest.approx(box, abs=0.5)

    def test_sizes_for_plain_targets_are_the_original_sizes(self):
        targets = [{"orig_size": torch.tensor([480, 640])}, {"orig_size": torch.tensor([100, 200])}]
        sizes = eval_target_sizes(targets)
        assert sizes.tolist() == [[480, 640], [100, 200]]
        assert sizes.dtype == torch.int64

    def test_sizes_for_canvas_targets_divide_the_canvas_by_the_scale(self):
        target = {
            "orig_size": torch.tensor([360, 640]),
            "size": torch.tensor([736, 1280]),
            "fit_scale": torch.tensor([2.0]),
        }
        assert eval_target_sizes([target]).tolist() == [[368.0, 640.0]]

    def test_clip_to_original(self):
        boxes = torch.tensor([[-5.0, 2.0, 700.0, 500.0]])
        assert clip_boxes_to_original(boxes, torch.tensor([480, 640])).tolist() == [[0.0, 2.0, 640.0, 480.0]]
