# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""EMA settings expressed in epochs are resolved from the real number of updates per epoch."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from rfdetr.config import TrainConfig
from rfdetr.training.callbacks.ema import RFDETREMACallback, resolve_ema_settings
from rfdetr.utilities.logger import get_logger


def _trainer(batches: float = 345, accumulate: int = 1) -> SimpleNamespace:
    return SimpleNamespace(num_training_batches=batches, accumulate_grad_batches=accumulate, global_step=0)


def _start(callback: RFDETREMACallback, trainer: SimpleNamespace) -> None:
    callback.on_train_start(trainer, None)  # type: ignore[arg-type]


class TestResolveArithmetic:
    def test_horizon_gives_one_minus_inverse_window(self) -> None:
        decay, _ = resolve_ema_settings(0.9997, 2000, 10.0, None, 345)
        assert decay == pytest.approx(1 - 1 / 3450)

    def test_tau_scales_with_updates_per_epoch(self) -> None:
        _, tau = resolve_ema_settings(0.9997, 2000, None, 2.0, 345)
        assert tau == 690

    def test_each_field_overrides_only_its_own_twin(self) -> None:
        assert resolve_ema_settings(0.9, 50, 10.0, None, 100) == (pytest.approx(0.999), 50)
        assert resolve_ema_settings(0.9, 50, None, 1.0, 100) == (0.9, 100)

    def test_both_unset_changes_nothing(self) -> None:
        assert resolve_ema_settings(0.9997, 2000, None, None, 345) == (0.9997, 2000)

    def test_window_shorter_than_one_update_gives_zero_decay(self) -> None:
        assert resolve_ema_settings(0.9, 5, 0.001, None, 10)[0] == 0.0


class TestCallbackResolution:
    def test_resolves_at_train_start_from_the_trainer(self) -> None:
        callback = RFDETREMACallback(decay=0.9997, tau=2000, horizon_epochs=10, tau_epochs=2)
        _start(callback, _trainer(batches=345))
        assert callback.updates_per_epoch == 345
        assert callback.resolved_decay == pytest.approx(1 - 1 / 3450)
        assert callback.resolved_tau == 690
        assert callback._effective_decay(10**9) == pytest.approx(callback.resolved_decay * (1 - 0.0))

    def test_gradient_accumulation_reduces_updates_per_epoch(self) -> None:
        callback = RFDETREMACallback(horizon_epochs=10)
        _start(callback, _trainer(batches=345, accumulate=4))
        assert callback.updates_per_epoch == 87  # ceil(345 / 4)

    def test_update_interval_divides_updates_per_epoch(self) -> None:
        callback = RFDETREMACallback(horizon_epochs=10, update_interval_steps=5)
        _start(callback, _trainer(batches=350))
        assert callback.updates_per_epoch == 70

    def test_unset_leaves_step_based_values(self) -> None:
        callback = RFDETREMACallback(decay=0.9997, tau=2000)
        _start(callback, _trainer())
        assert (callback._decay, callback._tau, callback.updates_per_epoch) == (0.9997, 2000, None)

    def test_resumed_run_resolves_the_same_values(self) -> None:
        first = RFDETREMACallback(horizon_epochs=10, tau_epochs=2)
        _start(first, _trainer())
        resumed = RFDETREMACallback(horizon_epochs=10, tau_epochs=2)
        resumed_trainer = _trainer()
        resumed_trainer.global_step = 3450  # a restored run starts mid-training; the settings do not depend on it
        _start(resumed, resumed_trainer)
        assert (resumed.resolved_decay, resumed.resolved_tau) == (first.resolved_decay, first.resolved_tau)

    def test_logs_the_resolved_values_once_at_info(self, monkeypatch, caplog) -> None:
        monkeypatch.setattr(get_logger(), "propagate", True)
        callback = RFDETREMACallback(horizon_epochs=10)
        with caplog.at_level(logging.INFO, logger="rf-detr"):
            _start(callback, _trainer())
        assert sum("[ema]" in record.message for record in caplog.records) == 1

    def test_unknown_epoch_length_is_ignored_with_a_warning(self, monkeypatch, caplog) -> None:
        monkeypatch.setattr(get_logger(), "propagate", True)
        callback = RFDETREMACallback(decay=0.99, horizon_epochs=10)
        with caplog.at_level(logging.WARNING, logger="rf-detr"):
            _start(callback, _trainer(batches=float("inf")))
        assert callback._decay == 0.99 and caplog.records


class TestConfig:
    def test_defaults_are_unset(self) -> None:
        config = TrainConfig(dataset_dir=".", output_dir=".")
        assert config.ema_horizon_epochs is None and config.ema_tau_epochs is None

    @pytest.mark.parametrize("field", ["ema_horizon_epochs", "ema_tau_epochs"])
    @pytest.mark.parametrize("value", [0, -1.5])
    def test_non_positive_values_are_rejected(self, field: str, value: float) -> None:
        with pytest.raises(ValidationError):
            TrainConfig(dataset_dir=".", output_dir=".", **{field: value})
