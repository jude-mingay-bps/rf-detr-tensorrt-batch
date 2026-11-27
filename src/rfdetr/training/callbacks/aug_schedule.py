# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Switch chosen Albumentations transforms off for the last epochs of training."""

from __future__ import annotations

from typing import Any

from pytorch_lightning import Callback, Trainer

from rfdetr.datasets.transforms import AlbumentationsWrapper
from rfdetr.utilities.logger import get_logger

logger = get_logger()


def find_wrappers(transform: Any, names: set[str]) -> list[AlbumentationsWrapper]:
    """Return the :class:`AlbumentationsWrapper` objects of a transform pipeline whose config name is in ``names``.

    Args:
        transform: A pipeline object with a ``transforms`` list (or any object; unknown objects yield nothing).
        names: Wanted ``aug_config`` entry names.

    Returns:
        Matching wrappers in pipeline order.

    Examples:
        >>> find_wrappers(object(), {"ZoomOut"})
        []
    """
    found: list[AlbumentationsWrapper] = []
    for step in getattr(transform, "transforms", None) or []:
        if isinstance(step, AlbumentationsWrapper) and step.config_name in names:
            found.append(step)
    return found


class AugOffLastEpochsCallback(Callback):
    """Turn the named ``aug_config`` entries off for the last ``last_epochs`` epochs.

    The switch is a one-byte shared-memory tensor on each matching wrapper, installed in ``on_fit_start`` (after the
    datamodule built the datasets, before any DataLoader worker exists) and written at every epoch start, so it also
    reaches persistent workers. Epochs are counted from ``trainer.max_epochs``; with ``last_epochs=2`` and
    ``max_epochs=10``, epochs 8 and 9 (0-based) run with the entries off.

    Args:
        names: Top-level ``aug_config`` entry names to switch off (for example ``["ZoomOut"]``).
        last_epochs: Number of final epochs to switch them off for.
    """

    def __init__(self, names: list[str], last_epochs: int) -> None:
        super().__init__()
        self._names = set(names)
        self._last_epochs = int(last_epochs)
        self._wrappers: list[AlbumentationsWrapper] = []

    def on_fit_start(self, trainer: Trainer, pl_module: Any) -> None:
        """Find the wrappers and allocate their switches."""
        dataset = getattr(getattr(trainer, "datamodule", None), "_dataset_train", None)
        self._wrappers = find_wrappers(getattr(dataset, "_transforms", None), self._names)
        for wrapper in self._wrappers:
            wrapper.enable_switch()
        if not self._wrappers:
            logger.warning(
                "aug_off_names %s matched no Albumentations entry of the training pipeline; nothing is switched off.",
                sorted(self._names),
            )

    def on_train_epoch_start(self, trainer: Trainer, pl_module: Any) -> None:
        """Set every switch for the epoch that is starting."""
        max_epochs = trainer.max_epochs
        off = max_epochs is not None and max_epochs > 0 and trainer.current_epoch >= max_epochs - self._last_epochs
        for wrapper in self._wrappers:
            wrapper.set_active(not off)
