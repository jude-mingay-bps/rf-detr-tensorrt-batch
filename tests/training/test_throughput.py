# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CPU tests for the throughput helpers, the float32 loss option and the weight-decay parameter groups."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from rfdetr.config import RFDETRMediumConfig, RFDETRNanoConfig, TrainConfig
from rfdetr.models import build_model_from_config
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.training.param_groups import get_param_dict
from rfdetr.training.throughput import (
    OOM_EXIT_CODE,
    OOM_RECORD_NAME,
    TrainingOutOfMemoryError,
    allocator_advice,
    cast_floating_to_float32,
    collated_batch_shape,
    compile_shape_count,
    exit_on_oom,
    is_cuda_oom,
    oom_guard,
    recommend_dataloader_settings,
    training_shapes,
    warn_if_small_shm,
)
from rfdetr.utilities.tensors import NestedTensor

GIB = 2**30


def _train_config(**overrides) -> TrainConfig:
    return TrainConfig(**{"dataset_dir": ".", "output_dir": ".", "batch_size": 1, **overrides})


class TestOutOfMemory:
    """A simulated CUDA out-of-memory error becomes one named exception and exit code."""

    def test_message_based_detection(self) -> None:
        assert is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))

    def test_other_runtime_errors_are_not_oom(self) -> None:
        assert not is_cuda_oom(RuntimeError("size mismatch"))

    def test_guard_raises_distinct_exception_and_writes_record(self, tmp_path) -> None:
        with pytest.raises(TrainingOutOfMemoryError) as caught:
            with oom_guard(batch_size=48, output_dir=tmp_path):
                raise RuntimeError("CUDA out of memory.")
        assert caught.value.batch_size == 48
        assert json.loads((tmp_path / OOM_RECORD_NAME).read_text())["batch_size"] == 48
        assert isinstance(caught.value.__cause__, RuntimeError)

    def test_guard_passes_other_errors_through(self, tmp_path) -> None:
        with pytest.raises(ValueError):
            with oom_guard(batch_size=1, output_dir=tmp_path):
                raise ValueError("unrelated")
        assert not (tmp_path / OOM_RECORD_NAME).exists()

    def test_exit_on_oom_uses_the_dedicated_exit_code(self) -> None:
        def fail() -> None:
            raise TrainingOutOfMemoryError("out of memory")

        with pytest.raises(SystemExit) as caught:
            exit_on_oom(fail)
        assert caught.value.code == OOM_EXIT_CODE

    def test_exit_on_oom_returns_the_result(self) -> None:
        assert exit_on_oom(lambda: 7) == 7


class TestDataLoaderRecommendation:
    """Workers and prefetch follow the CPU count and the shared-memory budget."""

    def test_twenty_cpus_with_plenty_of_memory(self) -> None:
        result = recommend_dataloader_settings(
            cpu_count=20, batch_size=33, height=896, width=896, shm_bytes=64 * GIB, host_bytes=80 * GIB
        )
        assert (result.num_workers, result.prefetch_factor) == (16, 4)
        assert result.eval_num_workers == 8
        assert result.notes == ()

    def test_small_shared_memory_lowers_prefetch_then_workers(self) -> None:
        result = recommend_dataloader_settings(
            cpu_count=20, batch_size=33, height=896, width=896, shm_bytes=8 * GIB, host_bytes=80 * GIB
        )
        assert result.in_flight_bytes <= 0.4 * 8 * GIB
        assert result.prefetch_factor < 4
        assert result.notes

    def test_one_cpu_still_gets_a_worker(self) -> None:
        result = recommend_dataloader_settings(
            cpu_count=1, batch_size=2, height=64, width=64, shm_bytes=None, host_bytes=None
        )
        assert result.num_workers == 1

    def test_batch_that_cannot_fit_is_reported(self) -> None:
        result = recommend_dataloader_settings(
            cpu_count=8, batch_size=64, height=896, width=896, shm_bytes=GIB, host_bytes=None
        )
        assert (result.num_workers, result.prefetch_factor) == (1, 1)
        assert any("Lower the batch size" in note for note in result.notes)

    def test_small_shm_warning(self) -> None:
        message = warn_if_small_shm(num_workers=8, prefetch_factor=2, batch_bytes=GIB, shm_bytes=64 * 2**20)
        assert message is not None and "/dev/shm" in message

    def test_no_warning_without_workers(self) -> None:
        assert warn_if_small_shm(num_workers=0, prefetch_factor=None, batch_bytes=GIB, shm_bytes=1) is None


class TestAllocatorAdvice:
    def test_silent_when_expandable_segments_is_set(self) -> None:
        assert allocator_advice({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}) is None

    def test_advises_when_unset(self) -> None:
        assert "expandable_segments:True" in (allocator_advice({}) or "")


class TestShapes:
    def test_multi_scale_shapes_are_square_and_distinct(self) -> None:
        shapes = training_shapes(
            RFDETRMediumConfig(pretrain_weights=None, device="cpu"), _train_config(multi_scale=True)
        )
        assert len(shapes) == len(set(shapes)) >= 5
        assert all(height == width for height, width in shapes)

    def test_canvas_shapes_include_the_canvas_itself(self) -> None:
        train_config = _train_config(multi_scale=True, canvas_shapes=[(896, 1568)])
        shapes = training_shapes(RFDETRMediumConfig(pretrain_weights=None, device="cpu"), train_config)
        assert (896, 1568) in shapes
        assert compile_shape_count(RFDETRMediumConfig(pretrain_weights=None, device="cpu"), train_config) == len(shapes)

    def test_single_shape_without_multi_scale(self) -> None:
        config = RFDETRMediumConfig(pretrain_weights=None, device="cpu")
        assert training_shapes(config, _train_config(multi_scale=False)) == [(config.resolution, config.resolution)]

    def test_canvas_batches_are_collated_at_the_canvas(self) -> None:
        """Multi-scale resizes a canvas batch on the device, so a worker never hands over more than the canvas."""
        config = RFDETRMediumConfig(pretrain_weights=None, device="cpu")
        train_config = _train_config(multi_scale=True, expanded_scales=True, canvas_shapes=[(736, 1280), (1280, 736)])
        assert collated_batch_shape(config, train_config) == (736, 1280)
        assert max(training_shapes(config, train_config), key=lambda shape: shape[0] * shape[1])[0] > 736

    def test_square_batches_are_collated_at_up_to_the_largest_scale(self) -> None:
        config = RFDETRMediumConfig(pretrain_weights=None, device="cpu")
        train_config = _train_config(multi_scale=True)
        assert collated_batch_shape(config, train_config) == training_shapes(config, train_config)[-1]


class TestFloat32Loss:
    """The float32 option computes the loss as if the predictions had never been rounded to bf16."""

    @staticmethod
    def _module(float32_loss: bool) -> RFDETRModelModule:
        module = RFDETRModelModule.__new__(RFDETRModelModule)
        module.train_config = SimpleNamespace(float32_loss=float32_loss)

        def criterion(outputs, targets, **kwargs):
            boxes = outputs["pred_boxes"]
            return {"dtype": torch.tensor(float(boxes.dtype == torch.float32)), "l1": (boxes - targets).abs().mean()}

        module.criterion = criterion
        return module

    def test_cast_only_touches_low_precision_floats(self) -> None:
        out = cast_floating_to_float32(
            {"a": torch.ones(2, dtype=torch.bfloat16), "b": [torch.zeros(1, dtype=torch.long)], "c": 3}
        )
        assert out["a"].dtype == torch.float32 and out["b"][0].dtype == torch.long and out["c"] == 3

    def test_float32_option_matches_computation_on_float32_predictions(self) -> None:
        exact = torch.tensor([[0.5001, 0.3333, 0.0123, 0.0456]])
        predicted = exact.to(torch.bfloat16)
        target = exact + 0.001
        loss = self._module(True)._run_criterion({"pred_boxes": predicted}, target)
        assert loss["dtype"].item() == 1.0
        reference = (predicted.float() - target).abs().mean()
        assert torch.equal(loss["l1"], reference)

    def test_default_leaves_predictions_in_low_precision(self) -> None:
        predicted = torch.tensor([[0.5001, 0.3333, 0.0123, 0.0456]]).to(torch.bfloat16)
        loss = self._module(False)._run_criterion({"pred_boxes": predicted}, torch.zeros(1, 4))
        assert loss["dtype"].item() == 0.0


class TestChannelsLast:
    def test_images_become_channels_last_only_when_requested(self) -> None:
        module = RFDETRModelModule.__new__(RFDETRModelModule)
        module.train_config = SimpleNamespace(channels_last=True)
        samples = NestedTensor(torch.zeros(2, 3, 8, 8), torch.zeros(2, 8, 8, dtype=torch.bool))
        module._apply_input_memory_format(samples)
        assert samples.tensors.is_contiguous(memory_format=torch.channels_last)
        module.train_config = SimpleNamespace(channels_last=False)
        plain = NestedTensor(torch.zeros(2, 3, 8, 8), torch.zeros(2, 8, 8, dtype=torch.bool))
        module._apply_input_memory_format(plain)
        assert plain.tensors.is_contiguous()


@pytest.fixture(scope="module")
def tiny_model():
    """Return a randomly initialised nano model on CPU (no weights, no downloads) with its configs."""
    model_config = RFDETRNanoConfig(pretrain_weights=None, device="cpu", num_classes=1)
    train_config = _train_config()
    return build_model_from_config(model_config, train_config), model_config, train_config


class TestWeightDecayGroups:
    """Excluding norms, biases and position embeddings only adds ``weight_decay=0`` to matching groups."""

    @staticmethod
    def _groups(tiny_model, exclude: bool):
        from rfdetr._namespace import _namespace_from_configs

        model, model_config, train_config = tiny_model
        return get_param_dict(
            _namespace_from_configs(model_config, train_config), model, exclude_norm_bias_from_weight_decay=exclude
        ), model

    def test_default_adds_no_weight_decay_key_outside_the_backbone(self, tiny_model) -> None:
        groups, model = self._groups(tiny_model, False)
        non_backbone = [g for g in groups if not any(g["params"] is p for p in model.backbone.parameters())]
        assert non_backbone and all("weight_decay" not in g for g in non_backbone)

    def test_option_zeroes_decay_for_biases_and_norms_only(self, tiny_model) -> None:
        groups, model = self._groups(tiny_model, True)
        names = {id(p): n for n, p in model.named_parameters()}
        decayed = [
            g
            for g in groups
            if g.get("weight_decay") == 0.0 and not any(g["params"] is p for p in model.backbone.parameters())
        ]
        assert decayed
        for group in decayed:
            name = names[id(group["params"])]
            assert "bias" in name or "norm" in name or "pos_embed" in name or "gamma" in name or "rel_pos" in name

    def test_option_keeps_group_count_and_learning_rates(self, tiny_model) -> None:
        plain, _ = self._groups(tiny_model, False)
        excluded, _ = self._groups(tiny_model, True)
        assert [g["lr"] for g in plain] == [g["lr"] for g in excluded]
        assert [id(g["params"]) for g in plain] == [id(g["params"]) for g in excluded]


class TestAutoWorkers:
    """num_workers="auto" is resolved from the CPU count and shared memory when the dataloaders are first built."""

    @staticmethod
    def _datamodule(monkeypatch, shm_bytes: int, **overrides):
        from rfdetr.training import module_data

        monkeypatch.setattr(module_data, "effective_cpu_count", lambda: 20)
        monkeypatch.setattr(module_data, "read_shm_bytes", lambda: shm_bytes)
        monkeypatch.setattr(module_data, "read_available_host_bytes", lambda: 80 * GIB)
        model_config = RFDETRNanoConfig(pretrain_weights=None, device="cpu", num_classes=1)
        return module_data.RFDETRDataModule(model_config, _train_config(num_workers="auto", **overrides))

    def test_auto_uses_sixteen_workers_and_deep_prefetch_with_ample_memory(self, monkeypatch) -> None:
        datamodule = self._datamodule(monkeypatch, 64 * GIB, batch_size=8)
        datamodule._apply_dataloader_recommendation()
        assert (datamodule._num_workers, datamodule._prefetch_factor) == (16, 4)
        assert datamodule._persistent_workers and datamodule._eval_num_workers == 8

    def test_auto_shrinks_to_fit_a_small_shm(self, monkeypatch) -> None:
        datamodule = self._datamodule(monkeypatch, GIB, batch_size=8)
        datamodule._apply_dataloader_recommendation()
        assert datamodule._num_workers * datamodule._prefetch_factor < 16 * 4

    def test_explicit_prefetch_wins_over_the_recommendation(self, monkeypatch) -> None:
        datamodule = self._datamodule(monkeypatch, 64 * GIB, batch_size=8, prefetch_factor=3)
        datamodule._apply_dataloader_recommendation()
        assert datamodule._prefetch_factor == 3

    def test_integer_workers_are_untouched(self, monkeypatch) -> None:
        from rfdetr.training import module_data

        monkeypatch.setattr(module_data, "read_shm_bytes", lambda: 64 * GIB)
        model_config = RFDETRNanoConfig(pretrain_weights=None, device="cpu", num_classes=1)
        datamodule = module_data.RFDETRDataModule(model_config, _train_config(num_workers=3, batch_size=2))
        datamodule._apply_dataloader_recommendation()
        assert datamodule._num_workers == 3 and datamodule._eval_num_workers == 3
