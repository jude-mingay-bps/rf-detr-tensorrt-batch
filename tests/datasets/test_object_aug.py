# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the object-aware augmentations (ZoomOut, ObjectMotionBlur, SmallObjectCopyPaste) on synthetic images."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("albumentations")

from rfdetr.datasets.transforms import AlbumentationsWrapper

W, H = 320, 180
CONE, BALL, OTHER = 0, 1, 2


def make_scene(
    boxes: list[tuple[float, float, float, float, int]], seed: int = 0
) -> tuple[Image.Image, dict[str, Any]]:
    """Build a textured synthetic frame with one flat coloured patch per box and its detection target.

    Examples:
        >>> image, target = make_scene([(10, 10, 20, 20, 0)])
        >>> image.size, target["boxes"].shape
        ((320, 180), torch.Size([1, 4]))
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack([60 + xx * 0.2, 90 + yy * 0.3, 70 + 0 * xx], axis=-1) + rng.normal(0, 6, (H, W, 3))
    image = np.clip(base, 0, 255).astype(np.uint8)
    for k, (x0, y0, x1, y1, _) in enumerate(boxes):
        image[int(y0) : int(y1), int(x0) : int(x1)] = (250 - 20 * k, 40 + 30 * k, 30 + 40 * k)
    target = {
        "boxes": torch.tensor([b[:4] for b in boxes], dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor([b[4] for b in boxes], dtype=torch.int64),
        "area": torch.tensor([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes], dtype=torch.float32),
        "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
    }
    return Image.fromarray(image), target


def run(config: dict[str, Any], image: Image.Image, target: dict[str, Any], seed: int = 0, **kw: Any):
    """Apply a one-transform config through the wrapper with a fixed seed.

    Examples:
        >>> image, target = make_scene([(10, 10, 20, 20, 0)])
        >>> out_image, out_target = run({"ZoomOut": {"p": 1.0}}, image, target)  # doctest: +ELLIPSIS
        [...] [INFO] rf-detr - Built 1 Albumentations transforms from config
        >>> out_image.size
        (320, 180)
    """
    (wrapper,) = AlbumentationsWrapper.from_config(config, **kw)
    wrapper.transform.set_random_seed(seed)
    return wrapper(image, target)


def sides(boxes: torch.Tensor) -> torch.Tensor:
    """Short side of each box.

    Examples:
        >>> sides(torch.tensor([[0.0, 0.0, 4.0, 9.0]])).tolist()
        [4.0]
    """
    return torch.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])


def overlap_area(a: torch.Tensor, b: torch.Tensor) -> float:
    """Intersection area of two xyxy boxes.

    Examples:
        >>> overlap_area(torch.tensor([0.0, 0.0, 2.0, 2.0]), torch.tensor([1.0, 1.0, 3.0, 3.0]))
        1.0
    """
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    return float(max(iw, 0) * max(ih, 0))


class TestZoomOut:
    def test_boxes_follow_the_shrunk_frame(self) -> None:
        image, target = make_scene([(100, 60, 140, 100, CONE)])
        out_image, out = run({"ZoomOut": {"scale_range": [0.5, 0.5], "p": 1.0}}, image, target)
        assert out_image.size == image.size
        box = out["boxes"][0]
        assert box[2] - box[0] == pytest.approx(20, abs=1.0)
        assert box[3] - box[1] == pytest.approx(20, abs=1.0)
        assert out["labels"].tolist() == [CONE]

    def test_box_pixels_sit_under_the_new_box(self) -> None:
        image, target = make_scene([(100, 60, 140, 100, CONE)])
        out_image, out = run({"ZoomOut": {"scale_range": [0.5, 0.5], "p": 1.0}}, image, target)
        x0, y0, x1, y1 = (int(round(float(v))) for v in out["boxes"][0])
        patch = np.asarray(out_image)[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3].reshape(-1, 3).astype(int)
        assert np.abs(patch - np.array([250, 40, 30])).max() <= 2

    def test_floor_limits_the_factor_on_every_seed(self) -> None:
        image, target = make_scene([(100, 60, 110, 70, CONE), (200, 100, 240, 140, CONE)])
        for seed in range(30):
            _, out = run({"ZoomOut": {"scale_range": [0.1, 1.0], "min_side_px": 3.0, "p": 1.0}}, image, target, seed)
            assert sides(out["boxes"]).min() >= 3.0 - 1e-3

    def test_floor_uses_input_scale(self) -> None:
        image, target = make_scene([(100, 60, 110, 70, CONE)])
        config = {"ZoomOut": {"scale_range": [0.1, 1.0], "min_side_px": 3.0, "input_scale": 0.5, "p": 1.0}}
        for seed in range(20):
            _, out = run(config, image, target, seed)
            assert sides(out["boxes"]).min() * 0.5 >= 3.0 - 1e-3

    def test_image_already_at_floor_is_unchanged(self) -> None:
        image, target = make_scene([(100, 60, 103, 63, CONE)])
        out_image, out = run({"ZoomOut": {"p": 1.0}}, image, target)
        assert np.array_equal(np.asarray(out_image), np.asarray(image))
        assert torch.allclose(out["boxes"], target["boxes"], atol=1e-3)

    def test_floor_applies_only_to_chosen_classes(self) -> None:
        image, target = make_scene([(100, 60, 102, 62, OTHER), (200, 100, 240, 140, CONE)])
        config = {"ZoomOut": {"scale_range": [0.5, 0.5], "floor_class_ids": [CONE], "p": 1.0}}
        _, out = run(config, image, target)
        assert sides(out["boxes"])[1] == pytest.approx(20, abs=1.0)

    def test_surround_is_not_flat_and_placement_varies(self) -> None:
        image, target = make_scene([(100, 60, 140, 100, CONE)])
        offsets = set()
        for seed in range(8):
            out_image, out = run({"ZoomOut": {"scale_range": [0.5, 0.5], "p": 1.0}}, image, target, seed)
            offsets.add(round(float(out["boxes"][0][0])))
            arr = np.asarray(out_image).astype(float)
            colours = {tuple(c) for c in np.asarray(out_image).reshape(-1, 3)[::37]}
            assert len(colours) > 50, "surround looks flat"
            assert arr.std() > 5
        assert len(offsets) > 3

    def test_downscale_is_antialiased(self) -> None:
        checker = (np.indices((H, W)).sum(axis=0) % 2 * 255).astype(np.uint8)
        image = Image.fromarray(np.stack([checker] * 3, axis=-1))
        target = {
            "boxes": torch.tensor([[10.0, 10.0, 60.0, 60.0]]),
            "labels": torch.tensor([CONE]),
        }
        out_image, _ = run({"ZoomOut": {"scale_range": [0.5, 0.5], "feather_px": 0, "p": 1.0}}, image, target)
        centre = np.asarray(out_image)[H // 2 - 10 : H // 2 + 10, W // 2 - 10 : W // 2 + 10].astype(int)
        assert np.abs(centre - 127.5).max() <= 3  # nearest-neighbour sampling would give 0 or 255

    def test_same_seed_same_output(self) -> None:
        image, target = make_scene([(100, 60, 140, 100, CONE)])
        a_image, a = run({"ZoomOut": {"p": 1.0}}, image, target, seed=5)
        b_image, b = run({"ZoomOut": {"p": 1.0}}, image, target, seed=5)
        assert np.array_equal(np.asarray(a_image), np.asarray(b_image))
        assert a["boxes"].tolist() == b["boxes"].tolist()

    def test_no_boxes_is_fine(self) -> None:
        image, target = make_scene([])
        out_image, out = run({"ZoomOut": {"p": 1.0}}, image, target)
        assert out_image.size == image.size
        assert out["boxes"].shape == (0, 4)

    def test_invalid_scale_range_rejected(self) -> None:
        from rfdetr.datasets.object_aug import object_aug_classes

        with pytest.raises(ValueError, match="scale_range"):
            object_aug_classes()["ZoomOut"](scale_range=(0.5, 1.5))


class TestObjectMotionBlur:
    CONFIG = {"ObjectMotionBlur": {"class_ids": [BALL], "object_p": 1.0, "p": 1.0}}

    def test_only_the_neighbourhood_changes_and_label_is_the_union(self) -> None:
        image, target = make_scene([(150, 80, 162, 92, BALL)])
        out_image, out = run(self.CONFIG, image, target)
        diff = np.abs(np.asarray(out_image).astype(int) - np.asarray(image).astype(int)).sum(-1) > 0
        ys, xs = np.nonzero(diff)
        assert len(xs) > 0
        box = out["boxes"][0]
        assert xs.min() >= box[0] - 5 and xs.max() <= box[2] + 5
        assert ys.min() >= box[1] - 5 and ys.max() <= box[3] + 5
        # far from the ball nothing moved
        far = diff.copy()
        far[60:115, 125:190] = False
        assert not far.any()
        # the label contains the original box and is longer than it
        assert box[0] <= 150 + 1e-3 and box[1] <= 80 + 1e-3 and box[2] >= 162 - 1e-3 and box[3] >= 92 - 1e-3
        assert (box[2] - box[0]) * (box[3] - box[1]) > 144

    def test_label_is_union_of_start_and_end_box(self) -> None:
        image, target = make_scene([(150, 80, 162, 92, BALL)])
        out_image, out = run(self.CONFIG, image, target)
        box = out["boxes"][0].tolist()
        length_x, length_y = box[2] - box[0] - 12, box[3] - box[1] - 12
        assert max(length_x, length_y) <= 12 * 1.5 + 1e-3
        assert out["labels"].tolist() == [BALL]

    def test_streak_length_cap(self) -> None:
        image, target = make_scene([(150, 80, 162, 92, BALL)])
        for seed in range(20):
            _, out = run(self.CONFIG, image, target, seed)
            box = out["boxes"][0]
            assert box[2] - box[0] <= 12 + 12 * 1.5 + 1e-3
            assert box[3] - box[1] <= 12 + 12 * 1.5 + 1e-3

    def test_other_objects_untouched(self) -> None:
        image, target = make_scene([(150, 80, 162, 92, BALL), (30, 30, 50, 50, CONE)])
        out_image, out = run(self.CONFIG, image, target)
        before, after = np.asarray(image), np.asarray(out_image)
        assert np.array_equal(before[30:50, 30:50], after[30:50, 30:50])
        assert torch.allclose(out["boxes"][1], target["boxes"][1], atol=1e-3)

    def test_streak_over_neighbour_is_skipped(self) -> None:
        image, target = make_scene([(150, 80, 162, 92, BALL), (160, 80, 182, 92, CONE)])
        out_image, out = run(self.CONFIG, image, target)
        assert np.array_equal(np.asarray(out_image), np.asarray(image))
        assert torch.allclose(out["boxes"], target["boxes"], atol=1e-3)

    def test_object_p_zero_changes_nothing(self) -> None:
        image, target = make_scene([(150, 80, 162, 92, BALL)])
        config = {"ObjectMotionBlur": {"class_ids": [BALL], "object_p": 0.0, "p": 1.0}}
        out_image, out = run(config, image, target)
        assert np.array_equal(np.asarray(out_image), np.asarray(image))
        assert torch.allclose(out["boxes"], target["boxes"], atol=1e-3)

    def test_unchosen_class_untouched(self) -> None:
        image, target = make_scene([(150, 80, 162, 92, CONE)])
        out_image, _ = run(self.CONFIG, image, target)
        assert np.array_equal(np.asarray(out_image), np.asarray(image))

    def test_box_at_border_is_clipped(self) -> None:
        image, target = make_scene([(0, 0, 12, 12, BALL)])
        for seed in range(10):
            _, out = run(self.CONFIG, image, target, seed)
            box = out["boxes"][0]
            assert box[0] >= 0 and box[1] >= 0 and box[2] <= W and box[3] <= H

    def test_same_seed_same_output(self) -> None:
        image, target = make_scene([(150, 80, 162, 92, BALL)])
        a_image, a = run(self.CONFIG, image, target, seed=3)
        b_image, b = run(self.CONFIG, image, target, seed=3)
        assert np.array_equal(np.asarray(a_image), np.asarray(b_image))
        assert a["boxes"].tolist() == b["boxes"].tolist()

    def test_class_ids_required(self) -> None:
        from rfdetr.datasets.object_aug import object_aug_classes

        with pytest.raises(ValueError, match="class_ids"):
            object_aug_classes()["ObjectMotionBlur"]()


class TestSmallObjectCopyPaste:
    CONFIG = {"SmallObjectCopyPaste": {"class_ids": [CONE, BALL], "max_pastes": 3, "p": 1.0}}

    @staticmethod
    def scene() -> tuple[Image.Image, dict[str, Any]]:
        """Three ground objects at different rows whose heights grow with y (perspective).

        Examples:
            >>> TestSmallObjectCopyPaste.scene()[1]["boxes"].shape
            torch.Size([3, 4])
        """
        return make_scene([(40, 60, 50, 72, CONE), (150, 100, 166, 120, CONE), (250, 140, 274, 170, BALL)])

    def test_adds_labels_and_pixels_match(self) -> None:
        image, target = self.scene()
        out_image, out = run(self.CONFIG, image, target)
        n_old = len(target["boxes"])
        assert 1 <= len(out["boxes"]) - n_old <= 3
        arr, ref = np.asarray(out_image), np.asarray(image)
        for k in range(n_old, len(out["boxes"])):
            x0, y0, x1, y1 = (int(round(float(v))) for v in out["boxes"][k])
            cls = int(out["labels"][k])
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            pixel = arr[cy, cx].astype(int)
            # the paste centre carries the source object's flat colour
            colours = [tuple(ref[int((b[1] + b[3]) // 2), int((b[0] + b[2]) // 2)]) for b in target["boxes"]]
            assert min(np.abs(pixel - np.array(c)).max() for c in colours) <= 2
            assert cls in (CONE, BALL)

    def test_nothing_outside_pasted_boxes_changes(self) -> None:
        image, target = self.scene()
        out_image, out = run(self.CONFIG, image, target)
        changed = np.abs(np.asarray(out_image).astype(int) - np.asarray(image).astype(int)).sum(-1) > 0
        mask = np.zeros_like(changed)
        for box in out["boxes"][len(target["boxes"]) :]:
            x0, y0, x1, y1 = (int(round(float(v))) for v in box)
            mask[y0:y1, x0:x1] = True
        assert not (changed & ~mask).any()

    def test_boxes_never_overlap(self) -> None:
        image, target = self.scene()
        for seed in range(40):
            _, out = run(self.CONFIG, image, target, seed)
            boxes = out["boxes"]
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    assert overlap_area(boxes[i], boxes[j]) == 0.0, (seed, i, j)

    def test_count_cap_and_probability(self) -> None:
        image, target = self.scene()
        config = {"SmallObjectCopyPaste": {"class_ids": [CONE, BALL], "max_pastes": 2, "p": 0.3}}
        (wrapper,) = AlbumentationsWrapper.from_config(config)
        wrapper.transform.set_random_seed(1)
        pasted = []
        for _ in range(300):
            _, out = wrapper(image, target)
            pasted.append(len(out["boxes"]) - 3)
        assert max(pasted) <= 2
        assert 0.2 < np.mean([n > 0 for n in pasted]) < 0.4

    def test_only_shrinks_and_respects_floor(self) -> None:
        image, target = make_scene([(40, 60, 46, 66, CONE), (150, 100, 166, 120, CONE)])
        config = {"SmallObjectCopyPaste": {"class_ids": [CONE], "min_side_px": 5.0, "p": 1.0}}
        src_sides = sides(target["boxes"])
        for seed in range(40):
            _, out = run(config, image, target, seed)
            new = sides(out["boxes"][2:])
            if len(new):
                assert new.min() >= 5.0 - 1e-3
                assert new.max() <= src_sides.max() + 1.0

    def test_rows_stay_in_the_ground_band(self) -> None:
        image, target = self.scene()
        bottoms = target["boxes"][:, 3]
        for seed in range(40):
            _, out = run(self.CONFIG, image, target, seed)
            new_bottoms = out["boxes"][3:, 3]
            if len(new_bottoms):
                assert new_bottoms.min() >= bottoms.min() - 1.0
                assert new_bottoms.max() <= bottoms.max() + 1.0

    def test_size_follows_perspective(self) -> None:
        # heights 12 -> 30 as the bottom edge goes 72 -> 170: pastes near the top are smaller
        image, target = make_scene([(40, 60, 50, 72, CONE), (250, 140, 274, 170, CONE)])
        config = {"SmallObjectCopyPaste": {"class_ids": [CONE], "min_side_px": 1.0, "p": 1.0}}
        ratios = []
        for seed in range(60):
            _, out = run(config, image, target, seed)
            for box in out["boxes"][2:]:
                h = float(box[3] - box[1])
                expected = 12 + (float(box[3]) - 72) * (30 - 12) / (170 - 72)
                ratios.append(h / expected)
        assert ratios
        assert 0.8 < np.median(ratios) < 1.2

    def test_copied_per_instance_fields_stay_aligned(self) -> None:
        image, target = self.scene()
        _, out = run(self.CONFIG, image, target)
        assert len(out["area"]) == len(out["boxes"]) == len(out["labels"]) == len(out["iscrowd"])
        widths = out["boxes"][:, 2] - out["boxes"][:, 0]
        heights = out["boxes"][:, 3] - out["boxes"][:, 1]
        assert torch.allclose(out["area"], widths * heights, atol=1e-3)

    def test_same_seed_same_output(self) -> None:
        image, target = self.scene()
        a_image, a = run(self.CONFIG, image, target, seed=9)
        b_image, b = run(self.CONFIG, image, target, seed=9)
        assert np.array_equal(np.asarray(a_image), np.asarray(b_image))
        assert a["boxes"].tolist() == b["boxes"].tolist()

    def test_no_chosen_objects_is_a_no_op(self) -> None:
        image, target = make_scene([(40, 60, 50, 72, OTHER)])
        out_image, out = run(self.CONFIG, image, target)
        assert np.array_equal(np.asarray(out_image), np.asarray(image))
        assert len(out["boxes"]) == 1


class TestDetectionOnly:
    @pytest.mark.parametrize(
        "config",
        [
            pytest.param({"ZoomOut": {"p": 1.0}}, id="zoom"),
            pytest.param({"ObjectMotionBlur": {"class_ids": [BALL], "p": 1.0}}, id="blur"),
            pytest.param({"SmallObjectCopyPaste": {"class_ids": [BALL], "p": 1.0}}, id="paste"),
        ],
    )
    @pytest.mark.parametrize("extra", ["keypoints", "masks"])
    def test_refuses_keypoints_and_masks(self, config: dict[str, Any], extra: str) -> None:
        image, target = make_scene([(150, 80, 162, 92, BALL)])
        if extra == "keypoints":
            target["keypoints"] = torch.tensor([[[155.0, 85.0, 2.0]]])
        else:
            target["masks"] = torch.ones((1, H, W), dtype=torch.bool)
        with pytest.raises(ValueError, match="detection targets only|does not support"):
            run(config, image, target)


class TestWrapperSwitches:
    def test_names_build_and_are_geometric(self) -> None:
        wrappers = AlbumentationsWrapper.from_config(
            {
                "ZoomOut": {},
                "ObjectMotionBlur": {"class_ids": [1]},
                "SmallObjectCopyPaste": {"class_ids": [0, 1]},
            }
        )
        assert len(wrappers) == 3
        assert all(w._is_geometric for w in wrappers)

    def test_nested_in_sequential(self) -> None:
        wrappers = AlbumentationsWrapper.from_config(
            {"Sequential": {"transforms": [{"ZoomOut": {"p": 1.0}}, {"SmallObjectCopyPaste": {"class_ids": [0]}}]}}
        )
        assert len(wrappers) == 1 and wrappers[0]._is_geometric

    def test_min_visibility_default_is_zero(self) -> None:
        (wrapper,) = AlbumentationsWrapper.from_config({"HorizontalFlip": {"p": 1.0}})
        assert wrapper.transform.processors["bboxes"].params.min_visibility == 0.0

    def test_min_visibility_entry_sets_the_filter(self) -> None:
        wrappers = AlbumentationsWrapper.from_config({"BboxParams": {"min_visibility": 0.4}, "HorizontalFlip": {}})
        assert len(wrappers) == 1
        assert wrappers[0].transform.processors["bboxes"].params.min_visibility == 0.4

    def test_min_visibility_drops_slivers_of_a_crop(self) -> None:
        image = Image.fromarray(np.zeros((100, 100, 3), np.uint8))
        target = {"boxes": torch.tensor([[0.0, 0.0, 50.0, 50.0]]), "labels": torch.tensor([0])}
        crop = {"Crop": {"x_min": 40, "y_min": 0, "x_max": 100, "y_max": 100, "p": 1.0}}
        _, kept = run(crop, image, target)
        assert len(kept["boxes"]) == 1  # a 10 px sliver of a 50 px box survives by default
        _, dropped = run({"BboxParams": {"min_visibility": 0.5}, **crop}, image, target)
        assert len(dropped["boxes"]) == 0

    def test_bad_bbox_params_rejected(self) -> None:
        with pytest.raises(ValueError, match="BboxParams"):
            AlbumentationsWrapper.from_config({"BboxParams": {"clip": False}, "HorizontalFlip": {}})


class TestDefaultsUnchanged:
    def test_pipeline_without_new_names_matches_a_plain_compose(self) -> None:
        import albumentations as alb

        image, target = make_scene([(100, 60, 140, 100, CONE), (20, 20, 40, 50, BALL)])
        config = {
            "HorizontalFlip": {"p": 0.5},
            "RandomSizedCrop": {"min_max_height": [100, 180], "height": 160, "width": 160, "p": 0.7},
        }
        wrappers = AlbumentationsWrapper.from_config(config)
        reference = [
            alb.Compose(
                [t],
                bbox_params=alb.BboxParams(
                    format="pascal_voc", label_fields=["category_ids", "idxs"], min_visibility=0.0, clip=True
                ),
                keypoint_params=alb.KeypointParams(
                    format="xy",
                    label_fields=["keypoint_instance_ids", "keypoint_point_ids", "keypoint_visibility"],
                    remove_invisible=False,
                ),
            )
            for t in (alb.HorizontalFlip(p=0.5), alb.RandomSizedCrop(min_max_height=(100, 180), size=(160, 160), p=0.7))
        ]
        for seed in range(10):
            img, tgt = image, target
            for wrapper in wrappers:
                wrapper.transform.set_random_seed(seed)
                img, tgt = wrapper(img, tgt)
            ref_img = np.asarray(image)
            ref_boxes = target["boxes"].numpy()
            labels = target["labels"].tolist()
            idxs = list(range(len(labels)))
            for compose in reference:
                compose.set_random_seed(seed)
                res = compose(
                    image=ref_img,
                    bboxes=ref_boxes,
                    category_ids=labels,
                    idxs=idxs,
                    keypoints=[],
                    keypoint_instance_ids=[],
                    keypoint_point_ids=[],
                    keypoint_visibility=[],
                )
                ref_img, ref_boxes, labels, idxs = (
                    res["image"],
                    np.asarray(res["bboxes"]),
                    res["category_ids"],
                    res["idxs"],
                )
            assert np.array_equal(np.asarray(img), ref_img)
            assert np.allclose(tgt["boxes"].numpy().reshape(-1, 4), ref_boxes.reshape(-1, 4))
