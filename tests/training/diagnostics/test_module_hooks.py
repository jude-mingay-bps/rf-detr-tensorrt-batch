# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""The module-side hooks of the diagnostics: loss reporting and the validation-loss policy."""

from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import torch

from tests.training.test_module_model import _base_train_config, _build_module, _make_batch


def _module(tmp_path, **overrides):
    """Build a module with a mocked model, criterion and diagnostics hook.

    Examples:
        >>> _module  # doctest: +SKIP
        <function _module ...>
    """
    tc = _base_train_config(tmp_path, **overrides)
    module, fake_model, fake_criterion, _ = _build_module(train_config=tc, tmp_path=tmp_path)
    fake_model.return_value = {}
    fake_criterion.return_value = {"loss_ce": torch.tensor(1.0), "loss_ce_0": torch.tensor(2.0)}
    fake_criterion.weight_dict = {"loss_ce": 1.0, "loss_ce_0": 1.0}
    module.log = MagicMock()
    module.log_dict = MagicMock()
    module._diagnostics_hook = MagicMock(name="hook")
    return module, fake_model


class TestTrainingStepReportsLosses:
    def test_every_component_reaches_the_hook_even_with_compact_logging(self, tmp_path) -> None:
        module, _ = _module(tmp_path, diagnostics={"enabled": True}, compact_train_metrics=True)
        module.optimizers = MagicMock(return_value=torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1))
        samples, targets = _make_batch()
        trainer = MagicMock(accumulate_grad_batches=1)

        with patch.object(type(module), "trainer", new_callable=PropertyMock, return_value=trainer):
            module.training_step((samples, targets), batch_idx=0)

        loss, loss_dict = module._diagnostics_hook.record_losses.call_args.args
        assert float(loss) == 3.0 and set(loss_dict) == {
            "loss_ce",
            "loss_ce_0",
        }  # per-layer term, not just the aggregate


class TestValidationStep:
    def test_loss_is_computed_under_auto_policy_when_diagnostics_are_on(self, tmp_path) -> None:
        module, _ = _module(tmp_path, diagnostics={"enabled": True}, compute_val_loss="auto")
        assert module._resolve_should_compute_val_loss() is True

    def test_auto_policy_still_skips_the_loss_without_diagnostics(self, tmp_path) -> None:
        module, _ = _module(tmp_path, diagnostics={"enabled": False}, compute_val_loss="auto")
        assert module._resolve_should_compute_val_loss() is False

    def test_explicit_false_is_respected_even_with_diagnostics(self, tmp_path) -> None:
        module, _ = _module(tmp_path, diagnostics={"enabled": True}, compute_val_loss=False)
        assert module._resolve_should_compute_val_loss() is False

    def test_raw_forward_is_labelled_raw_and_forwards_the_raw_weights_by_default(self, tmp_path) -> None:
        module, fake_model = _module(tmp_path, diagnostics={"enabled": True}, use_ema=True)
        ema_model = MagicMock(name="ema_model", return_value={})
        module.trainer = SimpleNamespace(
            callbacks=[SimpleNamespace(_average_model=SimpleNamespace(module=SimpleNamespace(model=ema_model)))]
        )
        module._resolved_compute_val_loss = True

        module.validation_step(_make_batch(), batch_idx=0)

        fake_model.assert_called_once()
        ema_model.assert_not_called()
        assert module._diagnostics_hook.record_val_loss.call_args.args[0] == "raw"

    def test_legacy_ema_forward_is_labelled_ema(self, tmp_path) -> None:
        module, fake_model = _module(tmp_path, diagnostics={"enabled": False}, use_ema=True, compute_val_loss=True)
        ema_model = MagicMock(name="ema_model", return_value={})
        module.trainer = SimpleNamespace(
            callbacks=[SimpleNamespace(_average_model=SimpleNamespace(module=SimpleNamespace(model=ema_model)))]
        )

        module.validation_step(_make_batch(), batch_idx=0)

        ema_model.assert_called_once()
        assert module._diagnostics_hook.record_val_loss.call_args.args[0] == "ema"
