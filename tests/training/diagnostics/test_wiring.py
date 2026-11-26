# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""``build_trainer`` wiring of the diagnostics callback and the raw-plus-EMA validation policy."""

from rfdetr.training.callbacks.best_model import BestModelCallback
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
from rfdetr.training.diagnostics.callback import DiagnosticsCallback
from rfdetr.training.trainer import build_trainer
from tests.training.test_build_trainer import _mc, _tc


class TestWiring:
    def test_build_trainer_wires_the_policy_to_every_consumer(self, tmp_path) -> None:
        trainer = build_trainer(_tc(tmp_path, use_ema=True, diagnostics={"enabled": True}), _mc())
        coco_cb = next(cb for cb in trainer.callbacks if isinstance(cb, COCOEvalCallback))
        best_cb = next(cb for cb in trainer.callbacks if isinstance(cb, BestModelCallback))
        diag_cb = next(cb for cb in trainer.callbacks if isinstance(cb, DiagnosticsCallback))
        assert coco_cb._eval_base_model is True
        assert best_cb._evaluates_base_model is True
        assert trainer.callbacks.index(diag_cb) > trainer.callbacks.index(coco_cb)

    def test_diagnostics_off_builds_no_callback_and_keeps_the_legacy_policy(self, tmp_path) -> None:
        trainer = build_trainer(_tc(tmp_path, use_ema=True, diagnostics={"enabled": False}), _mc())
        assert not any(isinstance(cb, DiagnosticsCallback) for cb in trainer.callbacks)
        coco_cb = next(cb for cb in trainer.callbacks if isinstance(cb, COCOEvalCallback))
        assert coco_cb._eval_base_model is False
