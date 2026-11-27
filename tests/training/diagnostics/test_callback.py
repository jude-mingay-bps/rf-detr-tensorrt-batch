# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Lifecycle tests for ``DiagnosticsCallback`` driven by hand, without a Trainer, on tiny synthetic data."""

import gzip
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from rfdetr.config import RFDETRBaseConfig, TrainConfig
from rfdetr.diagnostics_config import DiagnosticsConfig
from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
from rfdetr.training.diagnostics.callback import DiagnosticsCallback
from rfdetr.training.diagnostics.jsonl import read_epoch_records


def _model() -> nn.Module:
    """Return a two-layer model whose parameters fall into the ``heads`` and ``decoder`` groups.

    Examples:
        >>> sorted(n for n, _ in _model().named_parameters())
        ['class_embed.bias', 'class_embed.weight', 'transformer.decoder.bias', 'transformer.decoder.weight']
    """
    root = nn.Module()
    root.class_embed = nn.Linear(2, 2)
    root.transformer = nn.Module()
    root.transformer.decoder = nn.Linear(2, 2)
    return root


def _targets() -> list[dict]:
    """Return two images: one with a 40 x 20 px cone, one empty.

    Examples:
        >>> [int(t["image_id"]) for t in _targets()]
        [1, 2]
    """
    return [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
            "labels": torch.tensor([0]),
            "orig_size": torch.tensor([100, 200]),
            "image_id": torch.tensor(1),
        },
        {
            "boxes": torch.zeros(0, 4),
            "labels": torch.zeros(0, dtype=torch.long),
            "orig_size": torch.tensor([100, 200]),
            "image_id": torch.tensor(2),
        },
    ]


def _converted(targets: list[dict]) -> list[dict]:
    """Convert ``_targets()`` to original-pixel ``xyxy`` boxes as ``COCOEvalCallback`` does.

    Examples:
        >>> [len(t["boxes"]) for t in _converted(_targets())]
        [1, 0]
    """
    box = torch.tensor([[80.0, 40.0, 120.0, 60.0]])
    return [{"boxes": box if len(t["labels"]) else torch.zeros(0, 4), "labels": t["labels"]} for t in targets]


class _Harness:
    """Drive a ``DiagnosticsCallback`` through Lightning's hooks by hand on tiny synthetic data.

    Examples:
        >>> import tempfile
        >>> _Harness(tempfile.mkdtemp()).callback.config.enabled  # doctest: +SKIP
        True
    """

    def __init__(self, tmp_path, *, resumed: bool = False, **diag) -> None:
        self.tmp_path = tmp_path
        self.model = _model()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.coco = COCOEvalCallback()
        self.coco._cat_id_to_name = {0: "cone"}
        self.callback = DiagnosticsCallback(DiagnosticsConfig(**diag), tmp_path, resumed=resumed)
        self.trainer = MagicMock(name="trainer")
        self.trainer.callbacks = [self.coco, self.callback]
        self.trainer.optimizers = [self.optimizer]
        self.trainer.gradient_clip_val = 0.1
        self.trainer.max_epochs = 5
        self.trainer.num_training_batches = 4
        self.trainer.accumulate_grad_batches = 1
        self.trainer.world_size = 1
        self.trainer.global_rank = 0
        self.trainer.sanity_checking = False
        self.trainer.datamodule = None
        self.trainer.current_epoch = 0
        self.trainer.global_step = 0
        self.module = MagicMock(name="module")
        self.module.model = self.model
        self.module.device = torch.device("cpu")
        self.module.train_config = TrainConfig(dataset_dir=str(tmp_path), output_dir=str(tmp_path))
        self.module.model_config = RFDETRBaseConfig(pretrain_weights=None, device="cpu", num_classes=1)
        self.logged: dict[str, float] = {}
        self.module.log_dict.side_effect = lambda values, **kw: self.logged.update(values)
        self.callback.setup(self.trainer, self.module, "fit")

    def run_epoch(self, epoch: int) -> None:
        t, m, cb = self.trainer, self.module, self.callback
        t.current_epoch = epoch
        cb.on_train_start(t, m)
        cb.on_train_epoch_start(t, m)
        samples = SimpleNamespace(tensors=torch.zeros(2, 3, 64, 128))
        for i in range(2):
            cb.on_train_batch_start(t, m, (samples, _targets()), i)
            for p in self.model.parameters():
                p.grad = torch.full_like(p, 0.5)
            m.train_config  # touch
            cb.record_losses(torch.tensor(1.0), {"loss_ce": torch.tensor(0.5), "loss_ce_0": torch.tensor(0.7)})
            cb.on_before_optimizer_step(t, m, self.optimizer)
            with torch.no_grad():
                for p in self.model.parameters():
                    p.sub_(0.01)
            t.global_step += 1
            cb.on_train_batch_end(t, m, None, (samples, _targets()), i)
        cb.on_validation_epoch_start(t, m)
        targets = _targets()
        good = [
            {
                "boxes": torch.tensor([[80.0, 40.0, 120.0, 60.0]]),
                "scores": torch.tensor([0.9]),
                "labels": torch.tensor([0]),
            },
            {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)},
        ]
        cb.observe_predictions("raw", good, targets, _converted(targets), (samples, targets))
        cb.observe_predictions("ema", good, targets, _converted(targets), (samples, targets))
        cb.record_val_loss("raw", torch.tensor(2.0), {"loss_ce": torch.tensor(1.0)}, {"loss_ce": 1.0})
        cb.on_validation_epoch_end(t, m)
        cb.on_train_epoch_end(t, m)


def test_epoch_writes_jsonl_dumps_metadata_and_scalars(tmp_path) -> None:
    h = _Harness(tmp_path)
    h.run_epoch(0)

    rec = read_epoch_records(tmp_path / "epoch_diagnostics.jsonl")[0]
    assert rec["schema_version"] == 1 and rec["epoch"] == 0
    assert set(rec) >= {"validation", "training", "data", "performance", "diagnostics_overhead_s"}
    raw = rec["validation"]["raw"]
    assert raw["metrics"]["classes"]["cone"]["ap50"] == 1.0
    assert raw["metrics"]["confusion"]["matrix"] == [[1, 0], [0, 0]]
    assert raw["loss"]["total"] == 2.0 and "loss" not in rec["validation"]["ema"]
    assert rec["validation"]["raw_vs_ema"]["cone"]["better"] == "tie"
    assert rec["data"]["batch_shape_counts"] == {"64x128": 2}
    assert rec["data"]["classes"]["cone"]["short_side_percentiles"]["p50"] == pytest.approx(12.8)  # 0.2 * 64 px
    assert rec["training"]["clip_fraction"] == 1.0 and rec["training"]["loss"]["loss_ce_0"] == pytest.approx(0.7)
    assert rec["training"]["lr"]["heads"] == pytest.approx(0.1)

    for track in ("raw", "ema"):
        with gzip.open(tmp_path / "val_predictions" / f"epoch_000_{track}.json.gz", "rt") as handle:
            assert json.load(handle) == [
                {"image_id": 1, "category_id": 0, "bbox": [80.0, 40.0, 40.0, 20.0], "score": 0.9}
            ]
    assert (tmp_path / "val_predictions" / "val_ground_truth.json.gz").exists()

    meta = json.loads((tmp_path / "run_metadata.json").read_text())
    assert {g["group"] for g in meta["parameter_groups"]} == {"decoder", "heads"}
    assert (
        meta["runtime"]["train_batches_per_epoch"] == 4
        and meta["train_config"]["batch_size"] == h.module.train_config.batch_size
    )
    assert meta["versions"]["torch"] == torch.__version__

    assert h.logged["val_diag/raw/AP50/cone"] == 1.0
    assert h.logged["val_diag/raw/loss/total"] == 2.0
    assert h.logged["train_diag/clip_fraction"] == 1.0
    assert h.logged["train_diag/grad_norm_max"] > 0
    assert "perf_diag/images_per_s" in h.logged and "data_diag/boxes_seen/cone" in h.logged


def test_aug_switch_counts_are_recorded_when_a_callback_reports_them(tmp_path) -> None:
    h = _Harness(tmp_path)
    summary = {"off": True, "entries": {"ZoomOut": {"applied": 0, "passed_through": 4}}}
    h.trainer.callbacks.append(SimpleNamespace(aug_switch_summary=lambda: summary))
    h.run_epoch(0)

    rec = read_epoch_records(tmp_path / "epoch_diagnostics.jsonl")[0]
    assert rec["data"]["aug_switch"] == summary
    assert h.logged["data_diag/aug_switch_off"] == 1.0
    assert h.logged["data_diag/aug_switch_applied/ZoomOut"] == 0.0
    assert h.logged["data_diag/aug_switch_passed_through/ZoomOut"] == 4.0


def test_no_aug_switch_block_without_such_a_callback(tmp_path) -> None:
    h = _Harness(tmp_path)
    h.run_epoch(0)

    rec = read_epoch_records(tmp_path / "epoch_diagnostics.jsonl")[0]
    assert "aug_switch" not in rec["data"]
    assert not [key for key in h.logged if "aug_switch" in key]


def test_resumed_run_appends_records_and_keeps_the_original_metadata(tmp_path) -> None:
    _Harness(tmp_path).run_epoch(0)
    first_meta = (tmp_path / "run_metadata.json").read_text()
    first_lines = (tmp_path / "epoch_diagnostics.jsonl").read_bytes()

    _Harness(tmp_path, resumed=True).run_epoch(1)

    assert (tmp_path / "run_metadata.json").read_text() == first_meta
    assert list(tmp_path.glob("run_metadata.resume_*.json"))
    assert (tmp_path / "epoch_diagnostics.jsonl").read_bytes().startswith(first_lines)
    assert [r["epoch"] for r in read_epoch_records(tmp_path / "epoch_diagnostics.jsonl")] == [0, 1]


def test_dump_every_n_epochs_and_switch(tmp_path) -> None:
    h = _Harness(tmp_path, dump_every_n_epochs=2)
    h.run_epoch(0)
    h.run_epoch(1)
    names = sorted(p.name for p in (tmp_path / "val_predictions").glob("epoch_*"))
    assert names == ["epoch_000_ema.json.gz", "epoch_000_raw.json.gz"]
    off = _Harness(tmp_path / "off", dump_predictions=False)
    off.run_epoch(0)
    assert not (tmp_path / "off" / "val_predictions").exists()


def test_disabled_callback_does_nothing(tmp_path) -> None:
    h = _Harness(tmp_path, enabled=False)
    h.run_epoch(0)
    assert list(tmp_path.iterdir()) == [] and h.logged == {}
    assert not hasattr(h.coco._diagnostics_sink, "observe_predictions")


def test_eval_interval_skips_non_metric_epochs(tmp_path) -> None:
    h = _Harness(tmp_path)
    h.coco._eval_interval = 2
    h.trainer.max_epochs = 10
    h.run_epoch(0)  # epoch 1 of 10: not a metric epoch
    rec = read_epoch_records(tmp_path / "epoch_diagnostics.jsonl")[0]
    assert "validation" not in rec or rec["validation"] == {}
    assert not (tmp_path / "val_predictions").exists()


def test_callback_does_not_touch_global_random_state_or_model(tmp_path) -> None:
    import random

    import numpy as np

    h = _Harness(tmp_path)
    h.run_epoch(0)  # warm everything, then compare a second epoch
    state = (torch.get_rng_state().clone(), random.getstate(), np.random.get_state()[1].copy())
    snapshot = {k: v.clone() for k, v in h.model.state_dict().items()}
    h.callback.on_validation_epoch_start(h.trainer, h.module)
    h.callback.on_validation_epoch_end(h.trainer, h.module)
    h.callback.on_train_epoch_end(h.trainer, h.module)
    assert torch.equal(torch.get_rng_state(), state[0])
    assert random.getstate() == state[1] and np.array_equal(np.random.get_state()[1], state[2])
    assert all(torch.equal(v, h.model.state_dict()[k]) for k, v in snapshot.items())
