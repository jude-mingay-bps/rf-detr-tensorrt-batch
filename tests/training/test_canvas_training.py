# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for rectangular ("canvas") training: config, data module, per-step resize, auto-batch and evaluation."""

import random
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from rfdetr.config import RFDETRMediumConfig, RFDETRSegMediumConfig, TrainConfig
from rfdetr.datasets.canvas import validate_canvas_config
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.utilities.tensors import NestedTensor

CANVASES = [(736, 1280), (1280, 736)]


def _train_config(tmp_path, **overrides) -> TrainConfig:
    """Return a minimal CPU-friendly ``TrainConfig`` rooted in ``tmp_path``.

    Examples:
        >>> import pathlib, tempfile
        >>> _train_config(pathlib.Path(tempfile.gettempdir()), batch_size=3).batch_size
        3
    """
    defaults = dict(
        dataset_dir=str(tmp_path / "dataset"),
        output_dir=str(tmp_path / "output"),
        epochs=1,
        batch_size=2,
        multi_scale=False,
        expanded_scales=False,
        do_random_resize_via_padding=False,
        grad_accum_steps=1,
        num_workers=0,
        tensorboard=False,
    )
    defaults.update(overrides)
    return TrainConfig(**defaults)


def _medium(**overrides) -> RFDETRMediumConfig:
    """Return a Medium config (patch 16, 2 windows) with no pretrained weights.

    Examples:
        >>> _medium().patch_size
        16
    """
    return RFDETRMediumConfig(pretrain_weights=None, device="cpu", num_classes=3, **overrides)


class TestTrainConfigCanvasShapes:
    """``TrainConfig.canvas_shapes`` validation."""

    def test_default_is_none(self, tmp_path):
        assert _train_config(tmp_path).canvas_shapes is None

    def test_pairs_are_kept_in_height_width_order(self, tmp_path):
        assert _train_config(tmp_path, canvas_shapes=CANVASES).canvas_shapes == CANVASES

    @pytest.mark.parametrize(
        "shapes",
        [
            pytest.param([], id="empty"),
            pytest.param([(736,)], id="single-side"),
            pytest.param([(0, 1280)], id="zero-side"),
            pytest.param([(-736, 1280)], id="negative-side"),
        ],
    )
    def test_invalid_shapes_raise_value_error(self, tmp_path, shapes):
        with pytest.raises(ValueError, match="canvas_shapes"):
            _train_config(tmp_path, canvas_shapes=shapes)

    @pytest.mark.parametrize(
        "overrides,message",
        [
            pytest.param({"do_random_resize_via_padding": True}, "do_random_resize_via_padding", id="padding-resize"),
            pytest.param({"augmentation_backend": "torchvision"}, "Albumentations", id="torchvision"),
            pytest.param({"augmentation_backend": "kornia"}, "Albumentations", id="kornia"),
            pytest.param({"devices": 2}, "single device", id="two-devices"),
            pytest.param({"devices": "auto"}, "single device", id="auto-devices"),
            pytest.param({"num_nodes": 2}, "single device", id="two-nodes"),
            pytest.param({"strategy": "ddp"}, "single device", id="ddp"),
        ],
    )
    def test_unsupported_combinations_raise(self, tmp_path, overrides, message):
        with pytest.raises(ValueError, match=message):
            _train_config(tmp_path, canvas_shapes=CANVASES, **overrides)

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"do_random_resize_via_padding": True}, id="padding-resize"),
            pytest.param({"augmentation_backend": "torchvision"}, id="torchvision"),
            pytest.param({"devices": 2}, id="two-devices"),
        ],
    )
    def test_same_options_stay_valid_without_canvas_shapes(self, tmp_path, overrides):
        assert _train_config(tmp_path, **overrides).canvas_shapes is None

    def test_default_dump_has_the_field_set_to_none(self, tmp_path):
        assert _train_config(tmp_path).model_dump()["canvas_shapes"] is None


class TestValidateCanvasConfig:
    """Checks that need the model config (block size, heads)."""

    def test_valid_config_passes(self, tmp_path):
        validate_canvas_config(_medium(), _train_config(tmp_path, canvas_shapes=CANVASES))

    def test_none_is_a_no_op(self, tmp_path):
        validate_canvas_config(_medium(), _train_config(tmp_path))

    def test_side_not_divisible_by_the_block(self, tmp_path):
        with pytest.raises(ValueError, match="divisible by 32"):
            validate_canvas_config(_medium(), _train_config(tmp_path, canvas_shapes=[(720, 1280)]))

    def test_segmentation_is_rejected(self, tmp_path):
        model_config = RFDETRSegMediumConfig(pretrain_weights=None, device="cpu", num_classes=3)
        with pytest.raises(ValueError, match="segmentation"):
            validate_canvas_config(model_config, _train_config(tmp_path, canvas_shapes=[(432, 768)]))

    def test_keypoints_are_rejected(self, tmp_path):
        model_config = SimpleNamespace(
            patch_size=16, num_windows=2, segmentation_head=False, use_grouppose_keypoints=True
        )
        with pytest.raises(ValueError, match="keypoint"):
            validate_canvas_config(model_config, _train_config(tmp_path, canvas_shapes=CANVASES))

    def test_data_module_validates_on_construction(self, tmp_path):
        with pytest.raises(ValueError, match="divisible by 32"):
            RFDETRDataModule(_medium(), _train_config(tmp_path, canvas_shapes=[(720, 1280)]))


class _GroupedDataset(torch.utils.data.Dataset):
    """Dataset exposing the COCO index that canvas grouping reads.

    Examples:
        >>> len(_GroupedDataset([(720, 1280), (1280, 720)]))
        2
    """

    def __init__(self, sizes):
        self.ids = list(range(len(sizes)))
        self.coco = SimpleNamespace(imgs={i: {"height": h, "width": w} for i, (h, w) in enumerate(sizes)})

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return idx


class TestDataModuleCanvasLoaders:
    """Loaders in canvas mode use the per-canvas batch sampler."""

    SIZES = [(720, 1280)] * 9 + [(1280, 720)] * 6

    def _module(self, tmp_path, **overrides):
        data_module = RFDETRDataModule(_medium(), _train_config(tmp_path, canvas_shapes=CANVASES, **overrides))
        data_module._dataset_train = _GroupedDataset(self.SIZES)
        data_module._dataset_val = _GroupedDataset(self.SIZES)
        return data_module

    def test_train_batches_never_mix_canvases(self, tmp_path):
        loader = self._module(tmp_path, batch_size=2).train_dataloader()
        for batch in loader.batch_sampler:
            assert len({0 if i < 9 else 1 for i in batch}) == 1

    def test_train_batches_are_full_and_cover_the_dataset(self, tmp_path):
        loader = self._module(tmp_path, batch_size=2).train_dataloader()
        batches = list(loader.batch_sampler)
        assert all(len(b) == 2 for b in batches)
        assert {i for b in batches for i in b} == set(range(15))

    def test_train_batch_count_is_a_multiple_of_grad_accum(self, tmp_path):
        loader = self._module(tmp_path, batch_size=2, grad_accum_steps=3).train_dataloader()
        assert len(loader.batch_sampler) % 3 == 0

    def test_small_dataset_still_gets_the_minimum_number_of_steps(self, tmp_path):
        data_module = self._module(tmp_path, batch_size=4, grad_accum_steps=2)
        data_module._dataset_train = _GroupedDataset([(720, 1280)] * 3)
        assert len(data_module.train_dataloader().batch_sampler) >= 10

    def test_val_is_ordered_complete_and_grouped(self, tmp_path):
        loader = self._module(tmp_path, batch_size=4).val_dataloader()
        batches = list(loader.batch_sampler)
        assert [i for b in batches for i in b] == list(range(15))
        assert [len(b) for b in batches] == [4, 4, 1, 4, 2]

    @pytest.mark.parametrize("name", ["test_dataloader", "predict_dataloader"])
    def test_test_and_predict_use_the_same_grouping(self, tmp_path, name):
        data_module = self._module(tmp_path, batch_size=4)
        data_module._dataset_test = _GroupedDataset(self.SIZES)
        batches = list(getattr(data_module, name)().batch_sampler)
        assert sorted(i for b in batches for i in b) == list(range(15))

    def test_without_canvas_shapes_the_loader_is_untouched(self, tmp_path):
        data_module = RFDETRDataModule(_medium(), _train_config(tmp_path))
        data_module._dataset_train = _GroupedDataset(self.SIZES * 3)
        loader = data_module.train_dataloader()
        assert not hasattr(loader.batch_sampler, "_groups")


class TestOnTrainBatchStartCanvas:
    """``on_train_batch_start`` resizes the batch to a (height, width) pair of its canvas."""

    def _module(self, tmp_path, canvas_index, step=0, multi_scale=True):
        from rfdetr.training.module_model import RFDETRModelModule

        tc = _train_config(tmp_path, canvas_shapes=CANVASES, multi_scale=multi_scale, expanded_scales=True)
        with (
            patch("rfdetr.training.module_model.build_model_from_config", return_value=MagicMock()),
            patch("rfdetr.training.module_model.build_criterion_from_config", return_value=(MagicMock(), MagicMock())),
        ):
            module = RFDETRModelModule(_medium(), tc)
        module._trainer = SimpleNamespace(global_step=step)
        type(module).trainer = property(lambda self: self._trainer)
        h, w = CANVASES[canvas_index]  # the dataset fits every sample to its canvas
        pixels = torch.rand(2, 3, h, w, generator=torch.Generator().manual_seed(0))
        samples = NestedTensor(pixels, torch.zeros(2, h, w, dtype=torch.bool))
        targets = [{"canvas_index": torch.tensor([canvas_index]), "orig_size": torch.tensor([h, w])} for _ in range(2)]
        return module, (samples, targets)

    @pytest.mark.parametrize("canvas_index", [pytest.param(0, id="landscape"), pytest.param(1, id="portrait")])
    @pytest.mark.parametrize("step", [pytest.param(s, id=f"step{s}") for s in range(6)])
    def test_resized_shape_is_one_of_the_canvas_shapes(self, tmp_path, canvas_index, step):
        from rfdetr.datasets.coco import compute_multi_scale_shapes

        module, batch = self._module(tmp_path, canvas_index, step)
        module.on_train_batch_start(batch, 0)
        shape = tuple(batch[0].tensors.shape[-2:])
        assert shape in compute_multi_scale_shapes(CANVASES[canvas_index], True, 16, 2)
        assert tuple(batch[0].mask.shape[-2:]) == shape

    def test_choice_is_deterministic_per_step(self, tmp_path):
        shapes = []
        for _ in range(2):
            module, batch = self._module(tmp_path, 0, step=4)
            module.on_train_batch_start(batch, 0)
            shapes.append(tuple(batch[0].tensors.shape[-2:]))
        assert shapes[0] == shapes[1]

    def test_different_steps_reach_different_shapes(self, tmp_path):
        seen = set()
        for step in range(30):
            module, batch = self._module(tmp_path, 0, step=step)
            module.on_train_batch_start(batch, 0)
            seen.add(tuple(batch[0].tensors.shape[-2:]))
        assert len(seen) > 3

    def test_multi_scale_off_leaves_the_batch_alone(self, tmp_path):
        module, batch = self._module(tmp_path, 0, multi_scale=False)
        module.on_train_batch_start(batch, 0)
        assert tuple(batch[0].tensors.shape[-2:]) == (736, 1280)

    @pytest.mark.parametrize("canvas_index", [pytest.param(0, id="landscape"), pytest.param(1, id="portrait")])
    def test_step_that_draws_the_canvas_does_not_resample(self, tmp_path, canvas_index):
        """At the native shape the batch tensor is passed on as it is: no interpolation, not even an identity one."""
        from rfdetr.datasets.coco import compute_multi_scale_shapes

        shapes = compute_multi_scale_shapes(CANVASES[canvas_index], True, 16, 2)
        step = next(s for s in range(500) if random.Random(s).choice(shapes) == CANVASES[canvas_index])
        module, batch = self._module(tmp_path, canvas_index, step=step)
        tensors, mask = batch[0].tensors, batch[0].mask
        module.on_train_batch_start(batch, 0)
        assert batch[0].tensors is tensors
        assert batch[0].mask is mask

    def test_other_steps_resample_the_canvas_once(self, tmp_path):
        """Any other shape is one bilinear resize of the canvas-sized batch."""
        from rfdetr.datasets.coco import compute_multi_scale_shapes

        shapes = compute_multi_scale_shapes(CANVASES[0], True, 16, 2)
        step = next(s for s in range(500) if random.Random(s).choice(shapes) != CANVASES[0])
        module, batch = self._module(tmp_path, 0, step=step)
        source = batch[0].tensors.clone()
        module.on_train_batch_start(batch, 0)
        shape = random.Random(step).choice(shapes)
        expected = torch.nn.functional.interpolate(source, size=shape, mode="bilinear", align_corners=False)
        torch.testing.assert_close(batch[0].tensors, expected)


def _canvas_target(orig_hw, size_hw, scale, boxes):
    """Return a target dict as the canvas transforms write it.

    Examples:
        >>> _canvas_target((360, 640), (736, 1280), 2.0, [[0.5, 0.5, 0.1, 0.1]])["fit_scale"].tolist()
        [2.0]
    """
    return {
        "boxes": torch.tensor(boxes),
        "labels": torch.zeros(len(boxes), dtype=torch.int64),
        "orig_size": torch.tensor(orig_hw),
        "size": torch.tensor(size_hw),
        "fit_scale": torch.tensor([scale]),
    }


class TestEvaluationTargets:
    """Ground truth is mapped to original pixels with the same rule as predictions."""

    def test_convert_targets_uses_canvas_and_scale(self):
        callback = COCOEvalCallback.__new__(COCOEvalCallback)
        # original 640x360 image upscaled x2 onto a 1280x736 canvas, box covering the whole image
        target = _canvas_target((360, 640), (736, 1280), 2.0, [[0.5, 360 / 736, 1.0, 720 / 736]])
        out = callback._convert_targets([target])[0]["boxes"][0].tolist()
        assert out == pytest.approx([0.0, 0.0, 640.0, 360.0], abs=0.01)

    def test_convert_targets_clips_to_the_original_image(self):
        callback = COCOEvalCallback.__new__(COCOEvalCallback)
        target = _canvas_target((360, 640), (736, 1280), 2.0, [[0.6, 0.6, 0.9, 0.9]])
        out = callback._convert_targets([target])[0]["boxes"][0].tolist()
        assert out[2] <= 640.0 and out[3] <= 360.0

    def test_convert_targets_for_plain_targets_is_unchanged(self):
        callback = COCOEvalCallback.__new__(COCOEvalCallback)
        target = {"boxes": torch.tensor([[0.5, 0.5, 1.0, 1.0]]), "labels": torch.zeros(1, dtype=torch.int64)}
        target["orig_size"] = torch.tensor([480, 640])
        assert callback._convert_targets([target])[0]["boxes"][0].tolist() == [0.0, 0.0, 640.0, 480.0]


class TestAutoBatchProbeShape:
    """The probe uses the worst-case (largest area) shape over all canvases and scales."""

    def test_worst_case_shape_for_canvases_with_multi_scale(self, tmp_path):
        from rfdetr.training.auto_batch import probe_shape

        tc = _train_config(tmp_path, canvas_shapes=CANVASES, multi_scale=True, expanded_scales=True)
        assert probe_shape(_medium(), tc) in {(896, 1568), (1568, 896)}

    def test_worst_case_shape_without_multi_scale(self, tmp_path):
        from rfdetr.training.auto_batch import probe_shape

        tc = _train_config(tmp_path, canvas_shapes=[(736, 1280), (1280, 1280)], multi_scale=False)
        assert probe_shape(_medium(), tc) == (1280, 1280)

    def test_square_path_is_unchanged(self, tmp_path):
        from rfdetr.training.auto_batch import probe_shape

        tc = _train_config(tmp_path, multi_scale=True, expanded_scales=True)
        assert probe_shape(_medium(), tc) == 736

    def test_synthetic_batch_accepts_a_pair(self):
        from rfdetr.training.auto_batch import _make_synthetic_batch

        samples, targets = _make_synthetic_batch(2, (96, 64), torch.device("cpu"), num_classes=3)
        assert samples.tensors.shape == (2, 3, 96, 64)
        assert targets[0]["size"].tolist() == [96, 64]
