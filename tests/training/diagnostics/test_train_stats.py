# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the training-side diagnostics: groups, gradient norm, update ratio, loss accumulation, invariance."""

import math
import random

import numpy as np
import pytest
import torch
from torch import nn

from rfdetr.training.diagnostics.train_stats import (
    TrainStats,
    build_group_table,
    classify_param,
    group_lrs,
    lowest_highest_backbone,
)


def _tiny_model() -> nn.Module:
    """Return a model with parameters named like the backbone, projector, decoder and head of RF-DETR.

    Examples:
        >>> sorted(n for n, _ in _tiny_model().named_parameters())[:2]
        ['backbone.0.encoder.layer.0.weight', 'backbone.0.encoder.layer.1.weight']
    """
    root = nn.Module()
    root.backbone = nn.ModuleList([nn.Module()])
    root.backbone[0].encoder = nn.Module()
    root.backbone[0].encoder.layer = nn.ModuleList([nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)])
    root.backbone[0].projector = nn.Linear(2, 2, bias=False)
    root.transformer = nn.Module()
    root.transformer.decoder = nn.Linear(2, 2, bias=False)
    root.class_embed = nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        for p in root.parameters():
            p.fill_(1.0)
    return root


def _optimizer(model: nn.Module) -> torch.optim.Optimizer:
    """Return SGD with one parameter group per tensor and distinct learning rates.

    Examples:
        >>> [g["lr"] for g in _optimizer(_tiny_model()).param_groups][:2]
        [0.1, 0.2]
    """
    # one optimizer group per tensor, as get_param_dict builds them, each with its own lr
    groups = [{"params": p, "lr": 0.1 * (i + 1)} for i, p in enumerate(model.parameters())]
    return torch.optim.SGD(groups, lr=0.1)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param("model.backbone.0.encoder.encoder.layer.3.attn.weight", "backbone.layer03", id="block"),
        pytest.param("backbone.0.encoder.embeddings.cls_token", "backbone.embeddings", id="embeddings"),
        pytest.param("backbone.0.encoder.layernorm.weight", "backbone.other", id="final-norm"),
        pytest.param("backbone.0.projector.stages.0.weight", "projector", id="projector"),
        pytest.param("transformer.decoder.layers.0.weight", "decoder", id="decoder"),
        pytest.param("transformer.decoder.bbox_embed.layers.0.weight", "heads", id="shared-box-head"),
        pytest.param("class_embed.weight", "heads", id="class-head"),
        pytest.param("transformer.enc_out_class_embed.0.weight", "heads", id="two-stage-head"),
        pytest.param("refpoint_embed.weight", "queries", id="queries"),
        pytest.param("transformer.enc_output.0.weight", "other", id="other"),
    ],
)
def test_classify_param(name: str, expected: str) -> None:
    assert classify_param(name) == expected


class TestGroupTable:
    def test_groups_rows_and_lrs(self) -> None:
        model = _tiny_model()
        opt = _optimizer(model)
        table = build_group_table(model, opt)
        assert table.group_names == ["backbone.layer00", "backbone.layer01", "decoder", "heads", "projector"]
        rows = {r["group"]: r for r in table.rows}
        assert rows["backbone.layer00"]["n_params"] == 4 and rows["heads"]["n_params"] == 6
        assert rows["backbone.layer00"]["lr"] == pytest.approx(0.1)
        lrs = group_lrs(table, opt)
        assert lrs["backbone.layer01"] == pytest.approx(0.2)

    def test_lowest_and_highest_backbone_group(self) -> None:
        assert lowest_highest_backbone(["backbone.layer00", "backbone.layer11", "heads"]) == (
            "backbone.layer00",
            "backbone.layer11",
        )
        assert lowest_highest_backbone(["heads"]) == (None, None)


class TestGradientStats:
    def _stats(self):
        model = _tiny_model()
        table = build_group_table(model, _optimizer(model))
        return model, TrainStats(table, torch.device("cpu"))

    @staticmethod
    def _set_grad(model: nn.Module, value: float) -> None:
        for p in model.parameters():
            p.grad = torch.full_like(p, value)

    def test_norm_mean_max_and_clip_fraction(self) -> None:
        model, stats = self._stats()
        n_params = sum(p.numel() for p in model.parameters())  # 4+4+4+4+6 = 22
        for value in (0.01, 0.1):  # norms sqrt(22)*value
            self._set_grad(model, value)
            stats.on_before_step(clip_val=0.3, snapshot_step=None)
        out = stats.summary()
        small, big = math.sqrt(n_params) * 0.01, math.sqrt(n_params) * 0.1
        assert out["grad_norm_mean"] == pytest.approx((small + big) / 2, rel=1e-5)
        assert out["grad_norm_max"] == pytest.approx(big, rel=1e-5)
        assert out["clip_fraction"] == pytest.approx(0.5)  # only the second exceeds 0.3

    def test_non_finite_gradient_is_counted_and_excluded_from_the_mean(self) -> None:
        model, stats = self._stats()
        self._set_grad(model, 0.1)
        stats.on_before_step(0.1, None)
        self._set_grad(model, float("inf"))
        stats.on_before_step(0.1, None)
        out = stats.summary()
        assert out["nonfinite_grad_steps"] == 1 and out["grad_steps"] == 2
        assert math.isfinite(out["grad_norm_mean"])

    def test_update_ratio_and_weight_norm_per_group(self) -> None:
        model, stats = self._stats()
        self._set_grad(model, 0.1)
        stats.on_before_step(0.1, snapshot_step=0)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1)  # the "optimizer step": delta 0.1 on every weight of weight 1.0
        stats.on_after_step(global_step=1)
        out = stats.summary()
        assert out["update_ratio"]["heads"] == pytest.approx(0.1, rel=1e-5)
        assert out["weight_norm"]["heads"] == pytest.approx(math.sqrt(6), rel=1e-5)
        assert out["group_samples"] == 1

    def test_sample_is_not_completed_before_the_optimizer_stepped(self) -> None:
        model, stats = self._stats()
        self._set_grad(model, 0.1)
        stats.on_before_step(0.1, snapshot_step=5)
        stats.on_after_step(global_step=5)  # step counter has not advanced yet
        assert stats.summary()["group_samples"] == 0

    def test_loss_components_are_averaged_including_auxiliary_layers(self) -> None:
        _, stats = self._stats()
        for ce in (1.0, 3.0):
            losses = {
                "loss_ce": torch.tensor(ce),
                "loss_ce_0": torch.tensor(ce * 2),
                "loss_giou_enc": torch.tensor(5.0),
            }
            stats.on_losses(torch.tensor(1.0), losses)
        stats.on_losses(
            torch.tensor(float("nan")),
            {"loss_ce": torch.tensor(0.0), "loss_ce_0": torch.tensor(0.0), "loss_giou_enc": torch.tensor(0.0)},
        )
        out = stats.summary()
        assert out["nonfinite_loss_batches"] == 1
        assert out["loss"]["loss_ce_0"] == pytest.approx((2 + 6 + 0) / 3)
        assert set(out["loss"]) == {"loss_ce", "loss_ce_0", "loss_giou_enc"}


class TestDoesNotPerturbTraining:
    def test_no_random_draws_and_no_writes_to_weights_or_grads(self) -> None:
        model = _tiny_model()
        stats = TrainStats(build_group_table(model, _optimizer(model)), torch.device("cpu"))
        for p in model.parameters():
            p.grad = torch.full_like(p, 0.2)
        before = ([p.detach().clone() for p in model.parameters()], [p.grad.clone() for p in model.parameters()])
        rng = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())

        stats.on_before_step(0.1, snapshot_step=0)
        stats.on_after_step(global_step=1)
        stats.on_losses(torch.tensor(1.0), {"loss_ce": torch.tensor(0.5)})
        stats.summary()

        assert torch.equal(torch.get_rng_state(), rng[0])
        assert random.getstate() == rng[1]
        assert np.array_equal(np.random.get_state()[1], rng[2])
        for p, w, g in zip(model.parameters(), *before):
            assert torch.equal(p.detach(), w) and torch.equal(p.grad, g)
