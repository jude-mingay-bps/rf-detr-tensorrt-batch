# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for switching named augmentations off for the last epochs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("albumentations")

from rfdetr.config import TrainConfig
from rfdetr.datasets._torchvision import Compose
from rfdetr.datasets.transforms import AlbumentationsWrapper
from rfdetr.training.callbacks.aug_schedule import AugOffLastEpochsCallback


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

    def test_unmatched_name_warns_and_does_nothing(self) -> None:
        trainer = make_trainer(build_wrappers(), max_epochs=3)
        callback = AugOffLastEpochsCallback(["Nope"], last_epochs=1)
        callback.on_fit_start(trainer, None)
        trainer.current_epoch = 2
        callback.on_train_epoch_start(trainer, None)
        assert callback._wrappers == []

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
