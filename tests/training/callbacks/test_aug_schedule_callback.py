# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for switching named augmentations off for the last epochs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

pytest.importorskip("albumentations")

from rfdetr.config import TrainConfig
from rfdetr.datasets._torchvision import Compose
from rfdetr.datasets.transforms import AlbumentationsWrapper
from rfdetr.training.callbacks.aug_schedule import AugOffLastEpochsCallback
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule

from ..helpers import _fake_postprocess, _FakeCriterion, _make_param_dicts, _TinyModel


def make_trainer(wrappers: list[AlbumentationsWrapper], max_epochs: int) -> SimpleNamespace:
    """Fake trainer whose datamodule holds a train dataset with the given pipeline.

    Examples:
        >>> make_trainer([], 3).max_epochs
        3
    """
    dataset = SimpleNamespace(_transforms=Compose(wrappers))
    return SimpleNamespace(datamodule=SimpleNamespace(_dataset_train=dataset), max_epochs=max_epochs, current_epoch=0)


def build_wrappers() -> list[AlbumentationsWrapper]:
    """A flip (kept on) and a ZoomOut (switched off), both with probability 1.

    Examples:
        >>> [w.config_name for w in build_wrappers()]  # doctest: +ELLIPSIS
        [...] [INFO] rf-detr - Built 2 Albumentations transforms from config
        ['HorizontalFlip', 'ZoomOut']
    """
    return AlbumentationsWrapper.from_config(
        {"HorizontalFlip": {"p": 1.0}, "ZoomOut": {"scale_range": [0.5, 0.5], "p": 1.0}}
    )


def apply(wrapper: AlbumentationsWrapper) -> tuple[Image.Image, dict]:
    """Run a wrapper on a small frame with one box.

    Examples:
        >>> apply(build_wrappers()[0])[0].size  # doctest: +ELLIPSIS
        [...] [INFO] rf-detr - Built 2 Albumentations transforms from config
        (64, 48)
    """
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8))
    target = {"boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]), "labels": torch.tensor([0])}
    return wrapper(image, target)


class ZoomWidth(torch.utils.data.Dataset):
    """Items carry the box width the ``ZoomOut`` wrapper left: 10 when it was applied, 20 when it passed through.

    Examples:
        >>> len(ZoomWidth(build_wrappers()))  # doctest: +ELLIPSIS
        [...] [INFO] rf-detr - Built 2 Albumentations transforms from config
        8
    """

    def __init__(self, wrappers: list[AlbumentationsWrapper], length: int = 8) -> None:
        self._transforms = Compose(wrappers)
        self._zoom = wrappers[1]
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, target = apply(self._zoom)
        width = target["boxes"][0][2] - target["boxes"][0][0]
        return torch.zeros(3, 32, 32), {
            "boxes": torch.tensor([[0.5, 0.5, 0.1, 0.1]]),
            "labels": torch.tensor([1]),
            "image_id": torch.tensor(index),
            "orig_size": torch.tensor([32, 32]),
            "size": torch.tensor([32, 32]),
            "zoom_width": width.reshape(1),
        }


class WidthRecorder(Callback):
    """Collect the ``zoom_width`` of every training item, by epoch.

    Examples:
        >>> WidthRecorder().widths
        {}
    """

    def __init__(self) -> None:
        super().__init__()
        self.widths: dict[int, list[int]] = {}

    def on_train_batch_start(self, trainer: Trainer, pl_module: Any, batch: Any, batch_idx: int) -> None:
        """Record the widths of one batch."""
        _, targets = batch
        seen = self.widths.setdefault(trainer.current_epoch, [])
        seen.extend(round(float(target["zoom_width"])) for target in targets)


class StopAfterEpoch(Callback):
    """End the fit when one epoch has finished and its checkpoint is written, where a crash would leave a run.

    Examples:
        >>> StopAfterEpoch(0).epoch
        0
    """

    def __init__(self, epoch: int) -> None:
        super().__init__()
        self.epoch = epoch

    def on_train_epoch_end(self, trainer: Trainer, pl_module: Any) -> None:
        """Ask the trainer to stop after this epoch."""
        if trainer.current_epoch == self.epoch:
            trainer.should_stop = True


def fit_recording(
    mc: Any,
    tc: TrainConfig,
    output_dir: Any,
    *,
    stop_after_epoch: int | None = None,
    ckpt_path: str | None = None,
) -> dict[int, list[int]]:
    """Fit the real module and data module on ``ZoomWidth`` items and return the ``zoom_width`` seen in each epoch.

    The trainer has the switch callback built from ``tc`` and writes ``last.ckpt`` to ``output_dir`` every epoch.

    Examples:
        >>> fit_recording(None, None, None)  # doctest: +SKIP
        {0: [10, 10, 10, 10]}
    """
    recorder = WidthRecorder()
    callbacks: list[Callback] = [AugOffLastEpochsCallback(tc.aug_off_names, tc.aug_off_last_epochs), recorder]
    if stop_after_epoch is not None:
        callbacks.append(StopAfterEpoch(stop_after_epoch))
    callbacks.append(
        ModelCheckpoint(
            dirpath=output_dir, filename="last", every_n_epochs=1, save_top_k=1, enable_version_counter=False
        )
    )
    trainer = Trainer(
        max_epochs=tc.epochs,
        limit_train_batches=2,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        callbacks=callbacks,
    )
    with (
        patch("rfdetr.training.module_model.build_model_from_config", return_value=_TinyModel()),
        patch(
            "rfdetr.training.module_model.build_criterion_from_config",
            return_value=(_FakeCriterion(), MagicMock(side_effect=_fake_postprocess)),
        ),
        patch("rfdetr.training.module_data.build_dataset", return_value=ZoomWidth(build_wrappers(), length=20)),
        patch(
            "rfdetr.training.module_model.get_param_dict",
            side_effect=lambda args, model: _make_param_dicts(model),
        ),
    ):
        trainer.fit(RFDETRModelModule(mc, tc), RFDETRDataModule(mc, tc), ckpt_path=ckpt_path)
    return recorder.widths


class TestAugOffLastEpochs:
    def test_off_only_in_the_last_epochs_and_only_for_named_entries(self) -> None:
        wrappers = build_wrappers()
        flip, zoom = wrappers
        trainer = make_trainer(wrappers, max_epochs=5)
        callback = AugOffLastEpochsCallback(["ZoomOut"], last_epochs=2)
        callback.on_fit_start(trainer, None)
        sizes = []
        for epoch in range(5):
            trainer.current_epoch = epoch
            callback.on_train_epoch_start(trainer, None)
            _, target = apply(zoom)
            sizes.append(float(target["boxes"][0][2] - target["boxes"][0][0]))
        assert [round(s) for s in sizes] == [10, 10, 10, 20, 20]  # zoomed to half, then untouched
        _, flipped = apply(flip)
        assert float(flipped["boxes"][0][0]) == pytest.approx(64 - 30)  # the flip stayed on

    def test_default_never_switches_anything(self) -> None:
        config = TrainConfig(dataset_dir="x", output_dir="y")
        assert config.aug_off_names == []
        assert config.aug_off_last_epochs == 0

    def test_names_that_match_nothing_are_an_error(self) -> None:
        trainer = make_trainer(build_wrappers(), max_epochs=3)
        callback = AugOffLastEpochsCallback(["Nope"], last_epochs=1)
        with pytest.raises(ValueError, match="matched no"):
            callback.on_fit_start(trainer, None)

    def test_a_name_missing_beside_a_matched_one_only_warns(self) -> None:
        wrappers = build_wrappers()
        trainer = make_trainer(wrappers, max_epochs=3)
        callback = AugOffLastEpochsCallback(["ZoomOut", "Nope"], last_epochs=1)
        callback.on_fit_start(trainer, None)
        assert callback._wrappers == [wrappers[1]]

    def test_set_active_needs_a_switch(self) -> None:
        wrapper = build_wrappers()[0]
        with pytest.raises(RuntimeError, match="enable_switch"):
            wrapper.set_active(False)

    def test_switch_reaches_persistent_workers(self) -> None:
        zoom = build_wrappers()[1]
        zoom.enable_switch()

        class Data(torch.utils.data.Dataset):
            def __len__(self) -> int:
                return 2

            def __getitem__(self, index: int) -> float:
                _, target = apply(zoom)
                return float(target["boxes"][0][2] - target["boxes"][0][0])

        loader = torch.utils.data.DataLoader(Data(), batch_size=1, num_workers=1, persistent_workers=True)
        first = [float(v) for v in loader]
        zoom.set_active(False)
        second = [float(v) for v in loader]
        assert [round(v) for v in first] == [10, 10]
        assert [round(v) for v in second] == [20, 20]


class TestSwitchCounts:
    def test_calls_are_counted_by_state(self) -> None:
        zoom = build_wrappers()[1]
        assert zoom.has_switch is False and zoom.switch_counts() == (0, 0)
        zoom.enable_switch()
        apply(zoom)
        apply(zoom)
        zoom.set_active(False)
        apply(zoom)
        assert zoom.has_switch is True and zoom.is_active is False
        assert zoom.switch_counts() == (2, 1)
        zoom.set_active(True)
        assert zoom.is_active is True

    def test_calls_made_in_workers_are_counted(self) -> None:
        wrappers = build_wrappers()
        zoom = wrappers[1]
        zoom.enable_switch()
        loader = torch.utils.data.DataLoader(
            ZoomWidth(wrappers, length=6), batch_size=2, num_workers=2, persistent_workers=True
        )
        assert sum(len(images) for images, _ in loader) == 6
        assert zoom.switch_counts() == (6, 0)
        zoom.set_active(False)
        assert sum(len(images) for images, _ in loader) == 6
        assert zoom.switch_counts() == (6, 6)

    def test_summary_reports_the_calls_of_the_epoch(self) -> None:
        wrappers = build_wrappers()
        zoom = wrappers[1]
        trainer = make_trainer(wrappers, max_epochs=2)
        callback = AugOffLastEpochsCallback(["ZoomOut"], last_epochs=1)
        callback.on_fit_start(trainer, None)
        callback.on_train_epoch_start(trainer, None)
        apply(zoom)
        apply(zoom)
        assert callback.aug_switch_summary() == {
            "off": False,
            "entries": {"ZoomOut": {"applied": 2, "passed_through": 0}},
        }
        trainer.current_epoch = 1
        callback.on_train_epoch_start(trainer, None)
        apply(zoom)
        assert callback.aug_switch_summary() == {
            "off": True,
            "entries": {"ZoomOut": {"applied": 0, "passed_through": 1}},
        }


class TestWorkersThatStartBeforeFitStart:
    """Lightning loads the training dataloader, and starts its workers, before ``on_fit_start``.

    ``configure_optimizers`` reads ``trainer.estimated_stepping_batches``, which loads the dataloader and creates its
    iterator. A switch allocated in ``on_fit_start`` is then missing from the persistent workers for the whole run.
    """

    def test_setup_allocates_the_switches_of_the_named_entries(self, base_model_config, base_train_config) -> None:
        wrappers = build_wrappers()
        tc = base_train_config(aug_off_names=["ZoomOut"], aug_off_last_epochs=1)
        with patch("rfdetr.training.module_data.build_dataset", return_value=ZoomWidth(wrappers)):
            RFDETRDataModule(base_model_config(), tc).setup("fit")
        assert [wrapper.has_switch for wrapper in wrappers] == [False, True]

    def test_setup_allocates_nothing_by_default(self, base_model_config, base_train_config) -> None:
        wrappers = build_wrappers()
        with patch("rfdetr.training.module_data.build_dataset", return_value=ZoomWidth(wrappers)):
            RFDETRDataModule(base_model_config(), base_train_config()).setup("fit")
        assert [wrapper.has_switch for wrapper in wrappers] == [False, False]

    def test_a_dataloader_loaded_before_the_switch_is_refused(self) -> None:
        trainer = make_trainer(build_wrappers(), max_epochs=3)
        trainer.train_dataloader = object()  # Lightning has already loaded it
        callback = AugOffLastEpochsCallback(["ZoomOut"], last_epochs=1)
        with pytest.raises(RuntimeError, match="before the switch"):
            callback.on_fit_start(trainer, None)

    def test_workers_that_do_not_share_the_switch_fail_the_first_batch(self) -> None:
        wrappers = build_wrappers()
        loader = torch.utils.data.DataLoader(ZoomWidth(wrappers), batch_size=2, num_workers=1, persistent_workers=True)
        next(iter(loader))  # the worker starts here, without a switch
        trainer = make_trainer(wrappers, max_epochs=2)
        callback = AugOffLastEpochsCallback(["ZoomOut"], last_epochs=1)
        callback.on_fit_start(trainer, None)
        callback.on_train_epoch_start(trainer, None)
        batch = next(iter(loader))
        with pytest.raises(RuntimeError, match="do not share"):
            callback.on_train_batch_end(trainer, None, None, batch, 0)

    def test_workers_that_share_the_switch_pass_the_first_batch(self) -> None:
        wrappers = build_wrappers()
        trainer = make_trainer(wrappers, max_epochs=2)
        callback = AugOffLastEpochsCallback(["ZoomOut"], last_epochs=1)
        callback.on_fit_start(trainer, None)
        loader = torch.utils.data.DataLoader(ZoomWidth(wrappers), batch_size=2, num_workers=1, persistent_workers=True)
        callback.on_train_epoch_start(trainer, None)
        batch = next(iter(loader))
        callback.on_train_batch_end(trainer, None, None, batch, 0)

    def test_a_real_fit_switches_the_workers_off(self, tmp_path, base_model_config, base_train_config) -> None:
        tc = base_train_config(
            epochs=3,
            num_workers=2,
            persistent_workers=True,
            pack_targets=False,
            aug_off_names=["ZoomOut"],
            aug_off_last_epochs=2,
        )
        widths = fit_recording(base_model_config(), tc, tmp_path)
        assert set(widths[0]) == {10}  # zoomed to half
        assert set(widths[1]) == {20} and set(widths[2]) == {20}  # passed through


class TestFirstEpochOfAFitIsOff:
    """The first epoch of a fit is fed by the iterator Lightning made before any epoch hook ran.

    Its workers prepared batches ahead with the entries still on. When that first epoch is one of the off epochs (a
    resumed run, or a run short enough to be off from the start) those batches must not be trained on.
    """

    def test_a_resume_into_the_off_epochs_starts_them_off(self, tmp_path, base_model_config, base_train_config) -> None:
        mc = base_model_config()
        tc = base_train_config(
            epochs=3,
            num_workers=2,
            persistent_workers=True,
            pack_targets=False,
            aug_off_names=["ZoomOut"],
            aug_off_last_epochs=2,
        )
        first = fit_recording(mc, tc, tmp_path, stop_after_epoch=0)
        assert sorted(first) == [0] and set(first[0]) == {10}

        resumed = fit_recording(mc, tc, tmp_path, ckpt_path=str(tmp_path / "last.ckpt"))
        assert sorted(resumed) == [1, 2]
        assert set(resumed[1]) == {20} and set(resumed[2]) == {20}

    def test_a_loaded_dataloader_that_cannot_be_restarted_is_refused(self) -> None:
        wrappers = build_wrappers()
        wrappers[1].enable_switch()
        trainer = make_trainer(wrappers, max_epochs=1)
        trainer.train_dataloader = object()  # loaded, and this stand-in trainer has no data fetcher
        callback = AugOffLastEpochsCallback(["ZoomOut"], last_epochs=1)
        callback.on_fit_start(trainer, None)
        with pytest.raises(RuntimeError, match="data fetcher"):
            callback.on_train_epoch_start(trainer, None)

    def test_a_first_epoch_that_keeps_the_state_restarts_nothing(self) -> None:
        wrappers = build_wrappers()
        wrappers[1].enable_switch()
        trainer = make_trainer(wrappers, max_epochs=3)
        trainer.train_dataloader = object()
        callback = AugOffLastEpochsCallback(["ZoomOut"], last_epochs=1)
        callback.on_fit_start(trainer, None)
        callback.on_train_epoch_start(trainer, None)  # epoch 0 stays on: no restart, so no error
        assert wrappers[1].is_active is True

    def test_a_run_that_is_off_from_its_first_epoch(self, tmp_path, base_model_config, base_train_config) -> None:
        tc = base_train_config(
            epochs=2,
            num_workers=2,
            persistent_workers=True,
            pack_targets=False,
            aug_off_names=["ZoomOut"],
            aug_off_last_epochs=2,
        )
        widths = fit_recording(base_model_config(), tc, tmp_path)
        assert set(widths[0]) == {20} and set(widths[1]) == {20}
