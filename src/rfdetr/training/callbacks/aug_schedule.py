# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Switch chosen Albumentations transforms off for the last epochs of training."""

from __future__ import annotations

from typing import Any

from pytorch_lightning import Callback, Trainer

from rfdetr.datasets.transforms import AlbumentationsWrapper, find_wrappers
from rfdetr.utilities.logger import get_logger

logger = get_logger()

__all__ = ["AugOffLastEpochsCallback", "find_wrappers"]


class AugOffLastEpochsCallback(Callback):
    """Turn the named ``aug_config`` entries off for the last ``last_epochs`` epochs.

    The switch is a one-byte shared-memory tensor on each matching wrapper, written at every epoch start. Epochs are
    counted from ``trainer.max_epochs``; with ``last_epochs=2`` and ``max_epochs=10``, epochs 8 and 9 (0-based) run
    with the entries off.

    A DataLoader worker only shares a switch that existed when the worker started, and Lightning starts the training
    workers before ``on_fit_start`` (``configure_optimizers`` loads the dataloader through
    ``trainer.estimated_stepping_batches``). ``RFDETRDataModule.setup`` therefore allocates the switches when it builds
    the training dataset. This callback refuses to run when it finds the dataloader loaded and a switch missing, and
    it checks after the first batch of every epoch that the processes producing the batches counted their calls on
    the shared counters, so a switch that does not reach the workers stops the run instead of silently doing nothing.

    The first epoch of a fit, fresh or resumed, is fed by the iterator Lightning created before any epoch hook ran,
    and its workers have prepared batches ahead in the state the switches had then. When this callback changes a
    switch at the start of that epoch (a resume into the off epochs, or ``last_epochs`` covering the whole run), it
    restarts the iterator so those batches are dropped. The restart draws a new sampler order, as every later epoch
    does. For later epochs Lightning creates the iterator after this hook.

    Args:
        names: Top-level ``aug_config`` entry names to switch off (for example ``["ZoomOut"]``).
        last_epochs: Number of final epochs to switch them off for.
    """

    def __init__(self, names: list[str], last_epochs: int) -> None:
        super().__init__()
        self._names = set(names)
        self._last_epochs = int(last_epochs)
        self._wrappers: list[AlbumentationsWrapper] = []
        self._off: bool | None = None
        self._epoch_start: list[tuple[int, int]] = []
        self._first_epoch_of_fit = True

    def on_fit_start(self, trainer: Trainer, pl_module: Any) -> None:
        """Find the wrappers and make sure every one has a switch the workers can share.

        Raises:
            ValueError: If no entry of the training pipeline has one of the names.
            RuntimeError: If a switch is missing although the training dataloader is already loaded.
        """
        dataset = getattr(getattr(trainer, "datamodule", None), "_dataset_train", None)
        self._wrappers = find_wrappers(getattr(dataset, "_transforms", None), self._names)
        if not self._wrappers:
            raise ValueError(
                f"aug_off_names {sorted(self._names)} matched no Albumentations entry of the training pipeline, so "
                "nothing would be switched off. Name top-level aug_config entries of the Albumentations backend."
            )
        missing = sorted(self._names - {wrapper.config_name for wrapper in self._wrappers})
        if missing:
            logger.warning("aug_off_names %s matched no Albumentations entry of the training pipeline.", missing)
        late = [wrapper for wrapper in self._wrappers if not wrapper.has_switch]
        if late and getattr(trainer, "train_dataloader", None) is not None:
            raise RuntimeError(
                f"The training dataloader was loaded before the switch of {[w.config_name for w in late]} was "
                "allocated, so its worker processes cannot see it and the entries would stay on. Allocate the "
                "switches when the training dataset is built (RFDETRDataModule.setup does it for aug_off_names)."
            )
        for wrapper in late:
            wrapper.enable_switch()
        self._off = None
        self._first_epoch_of_fit = True
        self._epoch_start = [wrapper.switch_counts() for wrapper in self._wrappers]

    def on_train_epoch_start(self, trainer: Trainer, pl_module: Any) -> None:
        """Set every switch for the epoch that is starting.

        Raises:
            RuntimeError: If batches prepared in the other state have to be dropped and the iterator is not found.
        """
        max_epochs = trainer.max_epochs
        off = max_epochs is not None and max_epochs > 0 and trainer.current_epoch >= max_epochs - self._last_epochs
        changed = [wrapper for wrapper in self._wrappers if wrapper.is_active == off]
        for wrapper in self._wrappers:
            wrapper.set_active(not off)
        if self._first_epoch_of_fit and changed:
            self._restart_training_iterator(trainer)
        self._first_epoch_of_fit = False
        if off != self._off and (off or self._off is not None):
            logger.info(
                "Epoch %d: %s switched %s (aug_off_last_epochs=%d of %s epochs).",
                trainer.current_epoch,
                [wrapper.config_name for wrapper in self._wrappers],
                "off" if off else "on",
                self._last_epochs,
                max_epochs,
            )
        self._off = off
        self._epoch_start = [wrapper.switch_counts() for wrapper in self._wrappers]

    @staticmethod
    def _restart_training_iterator(trainer: Trainer) -> None:
        """Drop the batches the workers prepared before the switches changed, by restarting the training iterator.

        ``iter()`` on Lightning's data fetcher is what Lightning itself calls at the start of every later epoch. With
        persistent workers it waits for the work in flight, discards it and starts the epoch's stream again.

        Raises:
            RuntimeError: If the training dataloader is loaded and the trainer's data fetcher is not found.
        """
        fetcher = getattr(getattr(trainer, "fit_loop", None), "_data_fetcher", None)
        if fetcher is None:
            if getattr(trainer, "train_dataloader", None) is None:
                return  # nothing is loaded yet, so nothing was prepared ahead
            raise RuntimeError(
                "The first epoch of this fit starts with the aug_off_names entries in another state than the one "
                "its batches were prepared in, and the trainer's data fetcher was not found to restart it."
            )
        logger.info(
            "Epoch %d is the first of this fit and changes the augmentation switch: restarting the training "
            "iterator to drop the batches prepared before the change.",
            trainer.current_epoch,
        )
        iter(fetcher)

    def on_train_batch_end(self, trainer: Trainer, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
        """After the first batch of an epoch, require that its producers counted their calls on the shared counters.

        Raises:
            RuntimeError: If a wrapper counted no call since the epoch started.
        """
        if batch_idx != 0:
            return
        silent = [
            wrapper.config_name
            for wrapper, start in zip(self._wrappers, self._epoch_start)
            if wrapper.switch_counts() == start
        ]
        if silent:
            raise RuntimeError(
                f"Epoch {trainer.current_epoch}: the first training batch arrived but {silent} counted no call, so "
                "the DataLoader workers do not share the switch of these entries (they were started before it was "
                "allocated). Stopping instead of training with the entries in an unknown state."
            )

    def on_train_epoch_end(self, trainer: Trainer, pl_module: Any) -> None:
        """Log what the epoch's calls did, one line."""
        summary = self.aug_switch_summary()
        logger.info(
            "Epoch %d augmentation switch (%s): %s",
            trainer.current_epoch,
            "off" if summary["off"] else "on",
            ", ".join(
                f"{name} applied {counts['applied']}, passed through {counts['passed_through']}"
                for name, counts in summary["entries"].items()
            ),
        )

    def aug_switch_summary(self) -> dict[str, Any]:
        """Calls of each switched entry since the current epoch started, over every process sharing the switch.

        The numbers are counted where the transform runs, so they show what the workers did, not what the main
        process asked for. Batches a worker prepared ahead and that were then dropped are counted too.

        Returns:
            ``{"off": bool, "entries": {name: {"applied": int, "passed_through": int}}}``.
        """
        entries: dict[str, dict[str, int]] = {}
        for wrapper, start in zip(self._wrappers, self._epoch_start):
            applied, passed = wrapper.switch_counts()
            entries[str(wrapper.config_name)] = {"applied": applied - start[0], "passed_through": passed - start[1]}
        return {"off": bool(self._off), "entries": entries}
