# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Item A: ``val/mAP_*`` used to be a copy of ``val/ema_mAP_*``; raw and EMA weights must be reported separately.

With the legacy policy (``eval_base_model=False``) validation forwards only the EMA weights, routes those predictions to
the EMA track and mirrors the EMA scores onto the primary ``val/mAP_*`` keys, so the two sets of columns are identical
and the raw weights are never evaluated. The default policy now evaluates both.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from rfdetr.config import TrainConfig
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback


def _targets() -> list[dict]:
    """Return one 200 x 100 image with a single 40 x 20 px box of class 1.

    Examples:
        >>> _targets()[0]["labels"].tolist()
        [1]
    """
    return [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),  # 40 x 20 px box at (80, 40) of a 200 x 100 image
            "labels": torch.tensor([1]),
            "orig_size": torch.tensor([100, 200]),
            "image_id": torch.tensor(1),
        }
    ]


def _preds(box: list[float]) -> list[dict]:
    """Return one prediction of class 1 with score 0.9 at ``box`` (original pixels).

    Examples:
        >>> _preds([0.0, 0.0, 1.0, 1.0])[0]["scores"].tolist()
        [0.8999999761581421]
    """
    return [{"boxes": torch.tensor([box]), "scores": torch.tensor([0.9]), "labels": torch.tensor([1])}]


GOOD, BAD = [80.0, 40.0, 120.0, 60.0], [0.0, 0.0, 10.0, 10.0]


def _run_validation_epoch(eval_base_model: bool) -> dict[str, float]:
    """Run one validation epoch through ``COCOEvalCallback`` and return every logged ``val/`` scalar.

    Examples:
        >>> _run_validation_epoch(True)["val/mAP_50"]  # doctest: +SKIP
        1.0
    """
    """Raw weights predict the box exactly; EMA weights miss it.

    Return every logged scalar.
    """
    ema_net = MagicMock(name="ema_net", return_value={"ema": True})
    ema_cb = MagicMock(name="ema_callback")
    ema_cb.get_ema_model_state_dict = MagicMock()
    ema_cb._average_model = SimpleNamespace(module=SimpleNamespace(model=ema_net))
    trainer = MagicMock(name="trainer")
    trainer.callbacks = [ema_cb]
    trainer.datamodule = None
    trainer.callback_metrics = {}
    module = MagicMock(name="module")
    module.device = torch.device("cpu")
    module.postprocess = MagicMock(return_value=_preds(BAD))

    cb = COCOEvalCallback(eval_base_model=eval_base_model)
    cb.setup(trainer, module, stage="fit")
    cb.on_validation_epoch_start(trainer, module)
    # validation_step forwards the raw weights when the policy evaluates them, else the EMA weights
    forwarded = _preds(GOOD) if eval_base_model else _preds(BAD)
    outputs = {"results": forwarded, "targets": _targets()}
    cb.on_validation_batch_end(trainer, module, outputs, (torch.zeros(1), None), 0)
    cb.on_validation_epoch_end(trainer, module)
    return {c.args[0]: float(c.args[1]) for c in module.log.call_args_list if c.args[0].startswith("val/")}


class TestOldBehaviour:
    def test_legacy_primary_columns_are_exact_copies_of_the_ema_columns(self) -> None:
        logged = _run_validation_epoch(eval_base_model=False)
        for name in ("mAP_50_95", "mAP_50", "mAP_75", "mAR"):
            assert logged[f"val/{name}"] == logged[f"val/ema_{name}"]


class TestRawAndEmaReportedSeparately:
    def test_primary_columns_report_the_raw_weights_and_ema_columns_the_ema_weights(self) -> None:
        logged = _run_validation_epoch(eval_base_model=True)
        assert logged["val/mAP_50"] == pytest.approx(1.0)  # raw weights found the box
        assert logged["val/ema_mAP_50"] == pytest.approx(0.0)  # EMA weights missed it
        assert logged["val/mAP_50_95"] != logged["val/ema_mAP_50_95"]

    def test_default_training_config_end_to_end_no_longer_aliases_primary_to_ema(self, tmp_path) -> None:
        """Fails on the old default (``eval_base_model=False`` -> primary columns copy the EMA columns)."""
        tc = TrainConfig(dataset_dir=str(tmp_path), output_dir=str(tmp_path))
        logged = _run_validation_epoch(eval_base_model=tc.evaluates_base_model)
        assert logged["val/mAP_50_95"] != logged["val/ema_mAP_50_95"]

    def test_default_config_selects_the_policy_that_evaluates_both(self, tmp_path) -> None:
        tc = TrainConfig(dataset_dir=str(tmp_path), output_dir=str(tmp_path))
        assert tc.eval_base_model is False  # the user-facing flag is untouched
        assert tc.evaluates_base_model is True  # but the resolved policy evaluates the raw weights too

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"diagnostics": {"enabled": False}}, id="diagnostics-off"),
            pytest.param({"diagnostics": {"evaluate_raw_weights": False}}, id="raw-not-requested"),
            pytest.param({"use_ema": False}, id="no-ema-nothing-to-add"),
        ],
    )
    def test_legacy_single_model_policy_is_still_available(self, tmp_path, overrides) -> None:
        tc = TrainConfig(dataset_dir=str(tmp_path), output_dir=str(tmp_path), **overrides)
        assert tc.evaluates_base_model is False
