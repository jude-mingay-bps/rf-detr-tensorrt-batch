# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Real ``Trainer.fit`` on CPU with a tiny fake model: columns, files and the no-numerics-change guarantee."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import torch
from pytorch_lightning import seed_everything

from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.training.diagnostics.jsonl import read_epoch_records
from tests.training.helpers import _fake_postprocess, _FakeCriterion, _FakeDataset, _make_param_dicts, _TinyModel


def _fit(mc, tc, epochs: int = 2) -> tuple[RFDETRModelModule, Path]:
    """Run a real CPU ``Trainer.fit`` on the tiny fake model and return the module and the output directory.

    Examples:
        >>> _fit  # doctest: +SKIP
        <function _fit ...>
    """
    seed_everything(123)
    model = _TinyModel()
    with (
        patch("rfdetr.training.module_model.build_model_from_config", return_value=model),
        patch(
            "rfdetr.training.module_model.build_criterion_from_config",
            return_value=(_FakeCriterion(), MagicMock(side_effect=_fake_postprocess)),
        ),
        patch("rfdetr.training.module_data.build_dataset", return_value=_FakeDataset(length=20)),
        patch("rfdetr.training.module_model.get_param_dict", side_effect=lambda args, m: _make_param_dicts(m)),
    ):
        module = RFDETRModelModule(mc, tc)
        datamodule = RFDETRDataModule(mc, tc)
        trainer = build_trainer(
            tc,
            mc,
            accelerator="cpu",
            max_epochs=epochs,
            limit_train_batches=3,
            limit_val_batches=2,
            log_every_n_steps=1,
        )
        trainer.fit(module, datamodule=datamodule)
    return module, Path(tc.output_dir)


def test_fit_with_diagnostics_writes_columns_files_and_leaves_weights_unchanged(
    base_model_config, base_train_config, tmp_path
) -> None:
    mc = base_model_config()
    on_module, on_dir = _fit(
        mc, base_train_config(use_ema=True, run_test=False, output_dir=str(tmp_path / "on"), seed=7)
    )
    off_module, off_dir = _fit(
        mc,
        base_train_config(
            use_ema=True, run_test=False, output_dir=str(tmp_path / "off"), seed=7, diagnostics={"enabled": False}
        ),
    )

    # numerics: identical weights after identical seeds, diagnostics on or off
    for key, value in on_module.model.state_dict().items():
        assert torch.equal(value, off_module.model.state_dict()[key]), key

    df = pd.read_csv(on_dir / "metrics.csv")
    legacy_columns = set(pd.read_csv(off_dir / "metrics.csv").columns)
    assert legacy_columns <= set(df.columns), "every existing column must keep working"
    new_columns = set(df.columns) - legacy_columns
    for expected in (
        "val_diag/raw/AP50/1",
        "val_diag/ema/AP50/1",
        "val_diag/raw/op_f1/1",
        "val_diag/raw/loss/total",
        "val_diag/ema/loss/total",
        "train_diag/grad_norm_mean",
        "train_diag/clip_fraction",
        "train_diag/ema_decay",
        "train_diag/loss/loss_ce",
        "data_diag/boxes_seen/1",
        "perf_diag/images_per_s",
        "val/loss",
    ):
        assert expected in new_columns, expected

    records = read_epoch_records(on_dir / "epoch_diagnostics.jsonl")
    assert [r["epoch"] for r in records] == [0, 1]
    assert {"validation", "training", "data", "performance"} <= set(records[0])
    assert set(records[0]["validation"]) >= {"raw", "ema"}
    assert (on_dir / "val_predictions" / "epoch_001_ema.json.gz").exists()
    meta = json.loads((on_dir / "run_metadata.json").read_text())
    assert meta["runtime"]["evaluates_raw_weights"] is True and meta["parameter_groups"]
    assert not (off_dir / "epoch_diagnostics.jsonl").exists() and not (off_dir / "run_metadata.json").exists()
