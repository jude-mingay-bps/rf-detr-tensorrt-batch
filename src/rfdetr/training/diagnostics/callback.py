# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""``DiagnosticsCallback``: per-epoch diagnostics for raw and EMA weights, training, data and performance.

The callback is a passive observer. It reads detached copies, runs under ``torch.no_grad`` and draws no random numbers,
so a run with diagnostics on has the same weights as one with them off. It is fed by three narrow hooks:

* ``COCOEvalCallback`` forwards each validation batch's predictions (``observe_predictions``) and, for the EMA weights,
  the raw network outputs (``observe_ema_outputs``, used for the EMA validation loss).
* ``RFDETRModelModule`` forwards the training loss components and the validation loss of the weights it forwards.
* Lightning's own hooks give batches, optimizer steps and epoch boundaries.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from pytorch_lightning import Callback

from rfdetr.datasets.canvas import eval_target_sizes
from rfdetr.diagnostics_config import DiagnosticsConfig
from rfdetr.training.diagnostics import data_stats as data_stats_mod
from rfdetr.training.diagnostics import dumps, metadata, metrics
from rfdetr.training.diagnostics.jsonl import JSONL_NAME, append_epoch_record
from rfdetr.training.diagnostics.train_stats import (
    TrainStats,
    build_group_table,
    group_lrs,
    lowest_highest_backbone,
)
from rfdetr.utilities.distributed import is_dist_avail_and_initialized
from rfdetr.utilities.logger import get_logger

logger = get_logger()

TRACKS = ("raw", "ema")


class _Store:
    """Predictions and ground truth gathered over one validation epoch."""

    def __init__(self) -> None:
        self.gts: dict[int, metrics.ImageGT] = {}
        self.dets: dict[str, dict[int, metrics.ImageDet]] = {t: {} for t in TRACKS}
        self.loss_sum: dict[str, dict[str, torch.Tensor]] = {t: {} for t in TRACKS}
        self.loss_n: dict[str, int] = {t: 0 for t in TRACKS}


def _aug_switch_summary(trainer: Any) -> dict[str, Any] | None:
    """The epoch's switched-augmentation call counts, from the callback that owns the switch (``None`` without one).

    Examples:
        >>> from types import SimpleNamespace
        >>> _aug_switch_summary(SimpleNamespace(callbacks=[]))
    """
    for callback in getattr(trainer, "callbacks", None) or []:
        summary = getattr(callback, "aug_switch_summary", None)
        if callable(summary):
            result = summary()
            return result if isinstance(result, dict) else None
    return None


class DiagnosticsCallback(Callback):
    """Per-epoch diagnostics (see the module docstring and :class:`~rfdetr.diagnostics_config.DiagnosticsConfig`).

    Args:
        config: Switches and parameters.
        output_dir: Run output directory; ``epoch_diagnostics.jsonl``, ``run_metadata.json`` and ``val_predictions/``
            are written there.
        resumed: Whether this run resumes from a checkpoint (then ``run_metadata.json`` is kept, not replaced).
    """

    def __init__(self, config: DiagnosticsConfig, output_dir: str | Path, resumed: bool = False) -> None:
        super().__init__()
        self.config = config
        self.output_dir = Path(output_dir)
        self.resumed = resumed
        self._store = _Store()
        self._record: dict[str, Any] = {}
        self._data = data_stats_mod.DataStats()
        self._stats: TrainStats | None = None
        self._table: Any = None
        self._coco_cb: Any = None
        self._overhead = 0.0
        self._t_epoch = 0.0
        self._t_last_end: float | None = None
        self._t_batch_start = 0.0
        self._data_wait = 0.0
        self._train_images = 0
        self._train_batch_time = 0.0
        self._t_val_start = 0.0
        self._val_wall = 0.0
        self._clip_val: float | None = None

    # ------------------------------------------------------------------ helpers

    @property
    def _rank_zero(self) -> bool:
        return not is_dist_avail_and_initialized() or torch.distributed.get_rank() == 0

    def _class_names(self) -> dict[int, str]:
        names = dict(getattr(self._coco_cb, "_cat_id_to_name", {}) or {})
        return {int(k): str(v) for k, v in names.items()}

    def _label_to_category_id(self, trainer: Any) -> dict[int, int]:
        dm = getattr(trainer, "datamodule", None)
        for attr in ("_dataset_val", "_dataset_train", "_dataset_test"):
            coco = getattr(getattr(dm, attr, None), "coco", None)
            label2cat = getattr(coco, "label2cat", None)
            if label2cat:
                return {int(k): int(v) for k, v in label2cat.items()}
        return {}

    def _log(self, pl_module: Any, values: Mapping[str, float]) -> None:
        clean = {k: float(v) for k, v in values.items() if v is not None and np.isfinite(v)}
        if clean:
            pl_module.log_dict(clean, on_step=False, on_epoch=True, logger=True, rank_zero_only=True)

    def _is_metric_epoch(self, trainer: Any) -> bool:
        interval = int(getattr(self._coco_cb, "_eval_interval", 1) or 1)
        if interval <= 1:
            return True
        epoch = int(trainer.current_epoch) + 1
        last = isinstance(trainer.max_epochs, int) and trainer.max_epochs > 0 and epoch >= trainer.max_epochs
        return epoch % interval == 0 or last

    # ------------------------------------------------------------------ lightning: setup and metadata

    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        """Attach this callback as the diagnostics sink of the module and the COCO evaluation callback."""
        if stage != "fit" or not self.config.enabled:
            return
        pl_module._diagnostics_hook = self
        for cb in trainer.callbacks:
            if hasattr(cb, "_diagnostics_sink") or type(cb).__name__ == "COCOEvalCallback":
                cb._diagnostics_sink = self
                self._coco_cb = cb
        if self._coco_cb is None:
            logger.warning("Diagnostics: no COCOEvalCallback found; validation diagnostics are unavailable.")

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        """Build the parameter-group table and write ``run_metadata.json``."""
        if not self.config.enabled:
            return
        t0 = time.perf_counter()
        optimizer = trainer.optimizers[0]
        inner = getattr(pl_module.model, "_orig_mod", pl_module.model)
        self._table = build_group_table(inner, optimizer)
        self._stats = TrainStats(self._table, pl_module.device)
        self._clip_val = trainer.gradient_clip_val
        if self.config.run_metadata and self._rank_zero:
            self._write_metadata(trainer, pl_module)
        self._overhead += time.perf_counter() - t0

    def _write_metadata(self, trainer: Any, pl_module: Any) -> None:
        tc, mc = pl_module.train_config, pl_module.model_config
        accumulate = int(getattr(trainer, "accumulate_grad_batches", 1) or 1)
        batches = trainer.num_training_batches
        runtime = {
            "seed": getattr(tc, "seed", None),
            "global_rank": int(getattr(trainer, "global_rank", 0)),
            "world_size": int(getattr(trainer, "world_size", 1)),
            "micro_batch_size": getattr(tc, "batch_size", None),
            "grad_accum_steps_config": getattr(tc, "grad_accum_steps", None),
            "accumulate_grad_batches_resolved": accumulate,
            "effective_batch_size": (getattr(tc, "batch_size", 0) or 0) * accumulate * int(trainer.world_size),
            "train_batches_per_epoch": int(batches)
            if isinstance(batches, (int, float)) and batches != float("inf")
            else None,
            "optimizer_steps_per_epoch": (
                int(np.ceil(batches / accumulate))
                if isinstance(batches, (int, float)) and batches != float("inf")
                else None
            ),
            "precision": str(getattr(trainer, "precision", None)),
            "amp_dtype_config": getattr(tc, "amp_dtype", None),
            "gradient_clip_val": self._clip_val,
            "max_epochs": trainer.max_epochs,
            "evaluates_raw_weights": bool(getattr(tc, "evaluates_base_model", False)),
            "class_names": {str(k): v for k, v in self._class_names().items()},
            "resumed": self.resumed,
        }
        data = metadata.build_run_metadata(
            train_config=tc.model_dump(mode="json"),
            model_config=mc.model_dump(mode="json"),
            group_rows=self._table.rows,
            runtime=runtime,
            package_dir=Path(__file__).resolve().parent,
        )
        metadata.write_run_metadata(self.output_dir, data, resumed=self.resumed)

    # ------------------------------------------------------------------ lightning: training

    def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset the epoch accumulators and the peak-memory counter."""
        if not self.config.enabled:
            return
        self._record = {}
        self._data.reset()
        if self._stats is not None:
            self._stats.reset()
        self._store = _Store()
        self._data_wait = 0.0
        self._train_images = 0
        self._train_batch_time = 0.0
        self._val_wall = 0.0
        self._t_epoch = time.perf_counter()
        self._t_last_end = self._t_epoch
        self._overhead = 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        """Time the wait for the batch (everything since the previous batch ended)."""
        if not self.config.enabled:
            return
        now = time.perf_counter()
        if self._t_last_end is not None:
            self._data_wait += now - self._t_last_end
        self._t_batch_start = now

    def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
        """Record the pre-clipping gradient norm and, every N steps, snapshot weights for the update ratio."""
        if not (self.config.enabled and self.config.training_scalars) or self._stats is None:
            return
        t0 = time.perf_counter()
        step = int(trainer.global_step)
        snap = step if step % self.config.group_stats_every_n_steps == 0 else None
        self._stats.on_before_step(self._clip_val, snap)
        self._overhead += time.perf_counter() - t0

    def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
        """Finish update-ratio samples, count the batch shape and sample box statistics."""
        if not self.config.enabled:
            return
        t0 = time.perf_counter()
        if self.config.training_scalars and self._stats is not None:
            self._stats.on_after_step(int(trainer.global_step))
        samples, targets = batch
        tensors = getattr(samples, "tensors", None)
        if tensors is not None:
            height, width = int(tensors.shape[-2]), int(tensors.shape[-1])
            self._train_images += int(tensors.shape[0])
            if self.config.data_stats:
                self._data.add_batch_shape(height, width)
                if batch_idx % self.config.data_stats_every_n_batches == 0:
                    self._sample_boxes(targets, height, width)
        self._overhead += time.perf_counter() - t0
        now = time.perf_counter()
        self._train_batch_time += now - self._t_batch_start
        self._t_last_end = now

    def _sample_boxes(self, targets: Any, height: int, width: int) -> None:
        counts = [int(t["boxes"].shape[0]) for t in targets]
        n_empty = sum(1 for c in counts if c == 0)
        if sum(counts) == 0:
            rows = np.zeros((0, 5))
        else:
            boxes = torch.cat([t["boxes"].detach().float() for t in targets if t["boxes"].shape[0]])
            labels = torch.cat([t["labels"].detach().float() for t in targets if t["boxes"].shape[0]])
            rows = torch.cat([boxes, labels[:, None]], dim=1).cpu().numpy()
        self._data.add_sampled_boxes(rows, len(counts), n_empty, height, width)

    def record_losses(self, loss: torch.Tensor, loss_dict: Mapping[str, torch.Tensor]) -> None:
        """Hook called by the module's ``training_step`` with the total and every component loss."""
        if self.config.enabled and self.config.training_scalars and self._stats is not None:
            self._stats.on_losses(loss, dict(loss_dict))

    # ------------------------------------------------------------------ lightning: validation

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Start a validation epoch: clear the store and start the clock."""
        if not self.config.enabled:
            return
        self._store = _Store()
        self._t_val_start = time.perf_counter()

    def observe_predictions(
        self,
        track: str,
        preds: list[dict[str, Any]],
        raw_targets: list[dict[str, Any]],
        targets: list[dict[str, Any]],
        batch: Any,
    ) -> None:
        """Store one validation batch for ``track`` (``"raw"`` or ``"ema"``).

        Called by ``COCOEvalCallback``.
                Args:
                    track: Which set of weights produced ``preds``.
                    preds: Per-image dicts with ``boxes`` (original pixels, ``xyxy``), ``scores`` and ``labels``.
                    raw_targets: Targets as the data loader produced them (normalised boxes, ``image_id``, sizes).
                    targets: The same targets converted to original-image pixels by ``COCOEvalCallback``.
                    batch: The ``(samples, targets)`` batch, for the model-input size.
        """
        if not (self.config.enabled and self.config.validation_metrics) or not raw_targets:
            return
        t0 = time.perf_counter()
        with torch.no_grad():
            n_per = [int(p["boxes"].shape[0]) for p in preds]
            if sum(n_per):
                flat = (
                    torch.cat(
                        [
                            torch.cat(
                                [p["boxes"].float(), p["scores"].float()[:, None], p["labels"].float()[:, None]], 1
                            )
                            for p in preds
                        ]
                    )
                    .cpu()
                    .numpy()
                )
            else:
                flat = np.zeros((0, 6))
            image_ids = (
                [int(v) for v in torch.stack([t["image_id"].reshape(()) for t in raw_targets]).cpu().tolist()]
                if "image_id" in raw_targets[0]
                else list(range(len(self._store.gts), len(self._store.gts) + len(raw_targets)))
            )
            eval_sizes = eval_target_sizes(raw_targets).float().cpu().numpy()
            in_sizes = self._input_sizes(raw_targets, batch)
            gt_boxes = [t["boxes"].detach().float().cpu().numpy() for t in targets]
            gt_labels = [t["labels"].detach().cpu().numpy().astype(np.int64) for t in targets]
        offset = 0
        for i, image_id in enumerate(image_ids):
            n = n_per[i]
            rows = flat[offset : offset + n]
            offset += n
            self._store.dets[track][image_id] = metrics.ImageDet(
                boxes=rows[:, :4].astype(np.float64),
                scores=rows[:, 4].astype(np.float64),
                labels=rows[:, 5].astype(np.int64),
            )
            if image_id not in self._store.gts:
                eh, ew = float(eval_sizes[i][0]), float(eval_sizes[i][1])
                ih, iw = in_sizes[i]
                self._store.gts[image_id] = metrics.ImageGT(
                    image_id=image_id,
                    boxes=gt_boxes[i].astype(np.float64).reshape(-1, 4),
                    labels=gt_labels[i],
                    scale=(iw / ew if ew else 1.0, ih / eh if eh else 1.0),
                    orig_size=tuple(int(v) for v in raw_targets[i]["orig_size"].cpu().tolist()),  # type: ignore[arg-type]
                )
        self._overhead += time.perf_counter() - t0

    @staticmethod
    def _input_sizes(raw_targets: list[dict[str, Any]], batch: Any) -> list[tuple[float, float]]:
        """Model-input ``(height, width)`` of each image: the canvas for canvas targets, else the batch tensor."""
        if "fit_scale" in raw_targets[0]:
            return [tuple(float(v) for v in t["size"].cpu().tolist()) for t in raw_targets]  # type: ignore[misc]
        tensors = batch[0].tensors
        return [(float(tensors.shape[-2]), float(tensors.shape[-1]))] * len(raw_targets)

    def record_val_loss(
        self, track: str, loss: torch.Tensor, loss_dict: Mapping[str, torch.Tensor], weight_dict: Mapping[str, float]
    ) -> None:
        """Accumulate one validation batch's loss (total and components) for ``track``."""
        if not (self.config.enabled and self.config.validation_loss):
            return
        with torch.no_grad():
            acc = self._store.loss_sum[track]
            values = {"total": loss.detach().float().reshape(())}
            values.update(
                {
                    k: v.detach().float().reshape(())
                    for k, v in loss_dict.items()
                    if torch.is_tensor(v) and v.numel() == 1
                }
            )
            for key, value in values.items():
                acc[key] = value if key not in acc else acc[key] + value
            self._store.loss_n[track] += 1

    def observe_ema_outputs(self, pl_module: Any, ema_outputs: Any, targets: Any) -> None:
        """Compute the EMA validation loss on the EMA network's outputs for the batch (no gradients)."""
        if not (self.config.enabled and self.config.validation_loss):
            return
        t0 = time.perf_counter()
        with torch.no_grad():
            loss_dict = pl_module.criterion(ema_outputs, targets)
            weights = pl_module.criterion.weight_dict
            loss = sum(loss_dict[k] * weights[k] for k in loss_dict if k in weights)
            self.record_val_loss("ema", loss, loss_dict, weights)
        self._overhead += time.perf_counter() - t0

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Evaluate every stored track, log the scalars, dump predictions and stash the structured values."""
        if not self.config.enabled or getattr(trainer, "sanity_checking", False):
            return
        self._val_wall = time.perf_counter() - self._t_val_start
        if not self._is_metric_epoch(trainer):
            return
        t0 = time.perf_counter()
        cfg = self.config
        store = self._gather(self._store)
        names = self._class_names() or {int(c): str(c) for gt in store.gts.values() for c in gt.labels}
        label_to_cat = self._label_to_category_id(trainer)
        val: dict[str, Any] = {}
        scalars: dict[str, float] = {}
        if self._rank_zero:
            for track in TRACKS:
                if not store.dets[track]:
                    continue
                entry: dict[str, Any] = {"n_images": len(store.dets[track])}
                if cfg.validation_metrics:
                    report = metrics.evaluate_track(
                        store.gts,
                        store.dets[track],
                        names,
                        size_band_edges=cfg.size_band_edges,
                        operating_confidence=cfg.operating_confidence,
                        iou_match=cfg.iou_match,
                        ap_max_dets=cfg.ap_max_dets,
                    )
                    entry["metrics"] = report
                    scalars.update(metrics.flatten_scalars(f"val_diag/{track}", report))
                n = store.loss_n[track]
                if cfg.validation_loss and n:
                    losses = {k: float(v.item()) / n for k, v in store.loss_sum[track].items()}
                    entry["loss"] = losses
                    scalars.update({f"val_diag/{track}/loss/{k}": v for k, v in losses.items()})
                if cfg.dump_predictions and int(trainer.current_epoch) % cfg.dump_every_n_epochs == 0:
                    path = dumps.write_prediction_dump(
                        self.output_dir,
                        int(trainer.current_epoch),
                        track,
                        store.dets[track],
                        label_to_cat,
                        score_floor=cfg.dump_score_floor,
                        max_per_image=cfg.dump_max_dets_per_image,
                    )
                    entry["dump"] = str(path.relative_to(self.output_dir))
                    dumps.write_ground_truth_once(self.output_dir, store.gts, label_to_cat, names)
                val[track] = entry
            val["raw_vs_ema"] = self._raw_vs_ema(val)
            self._log(pl_module, scalars)
        self._record["validation"] = val
        self._store = _Store()
        self._overhead += time.perf_counter() - t0

    @staticmethod
    def _raw_vs_ema(val: Mapping[str, Any]) -> dict[str, Any] | None:
        """Per class AP difference ``ema - raw`` and which is better, when both tracks have metrics."""
        if "raw" not in val or "ema" not in val or "metrics" not in val["raw"] or "metrics" not in val["ema"]:
            return None
        out: dict[str, Any] = {}
        for name, raw_c in val["raw"]["metrics"]["classes"].items():
            ema_c = val["ema"]["metrics"]["classes"].get(name)
            if ema_c and raw_c["ap"] is not None and ema_c["ap"] is not None:
                diff = ema_c["ap"] - raw_c["ap"]
                out[name] = {"ap_ema_minus_raw": diff, "better": "ema" if diff > 0 else "raw" if diff < 0 else "tie"}
        return out

    def _gather(self, store: _Store) -> _Store:
        """Merge the per-rank stores on every rank (a no-op without a process group)."""
        if not is_dist_avail_and_initialized():
            return store
        payload = (store.gts, store.dets)
        gathered: list[Any] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, payload)
        merged = _Store()
        merged.loss_sum, merged.loss_n = store.loss_sum, store.loss_n
        for gts, dets in gathered:
            merged.gts.update(gts)
            for track in TRACKS:
                merged.dets[track].update(dets[track])
        return merged

    # ------------------------------------------------------------------ lightning: epoch end

    def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Log the training, data and performance scalars and append the epoch's JSONL record."""
        if not self.config.enabled:
            return
        t0 = time.perf_counter()
        cfg = self.config
        scalars: dict[str, float] = {}
        rec = self._record
        epoch_wall = time.perf_counter() - self._t_epoch
        if cfg.training_scalars and self._stats is not None and self._table is not None:
            summary = self._stats.summary()
            optimizer = trainer.optimizers[0]
            lrs = group_lrs(self._table, optimizer)
            ema_decay = self._ema_decay(trainer)
            summary["ema_decay"] = ema_decay
            summary["lr"] = lrs
            lo, hi = lowest_highest_backbone(self._table.group_names)
            summary["lowest_backbone_group"], summary["highest_backbone_group"] = lo, hi
            rec["training"] = summary
            scalars.update(self._training_scalars(summary))
        if cfg.data_stats:
            data = self._data.summary(self._class_names())
            switch = _aug_switch_summary(trainer)
            if switch is not None:
                data["aug_switch"] = switch
            rec["data"] = data
            scalars.update(data_stats_mod.flatten_scalars(data))
        if cfg.performance:
            perf = self._performance(epoch_wall)
            rec["performance"] = perf
            scalars.update({f"perf_diag/{k}": v for k, v in perf.items() if v is not None})
        self._log(pl_module, scalars)
        self._overhead += time.perf_counter() - t0
        rec["epoch"] = int(trainer.current_epoch)
        rec["global_step"] = int(trainer.global_step)
        rec["diagnostics_overhead_s"] = self._overhead
        rec["resumed_run"] = self.resumed
        if self._rank_zero:
            append_epoch_record(self.output_dir / JSONL_NAME, rec)
        self._record = {}

    @staticmethod
    def _training_scalars(summary: Mapping[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for key in (
            "grad_norm_mean",
            "grad_norm_max",
            "clip_fraction",
            "nonfinite_grad_steps",
            "nonfinite_loss_batches",
            "ema_decay",
        ):
            if summary.get(key) is not None:
                out[f"train_diag/{key}"] = float(summary[key])
        for name, value in summary.get("lr", {}).items():
            out[f"train_diag/lr/{name}"] = value
        for name, value in summary.get("weight_norm", {}).items():
            out[f"train_diag/weight_norm/{name}"] = value
        for name, value in summary.get("update_ratio", {}).items():
            out[f"train_diag/update_ratio/{name}"] = value
        for name, value in summary.get("loss", {}).items():
            out[f"train_diag/loss/{name}"] = value
        return out

    def _ema_decay(self, trainer: Any) -> float | None:
        for cb in trainer.callbacks:
            avg = getattr(cb, "_average_model", None)
            if avg is not None and hasattr(cb, "_effective_decay"):
                try:
                    return float(cb._effective_decay(int(avg.n_averaged.item())))
                except Exception:
                    return None
        return None

    def _performance(self, epoch_wall: float) -> dict[str, float | None]:
        train_wall = max(self._data_wait + self._train_batch_time, 1e-9)
        out: dict[str, float | None] = {
            "epoch_wall_s": epoch_wall,
            "train_wall_s": train_wall,
            "val_wall_s": self._val_wall,
            "data_wait_s": self._data_wait,
            "data_wait_frac": self._data_wait / train_wall,
            "compute_frac": self._train_batch_time / train_wall,
            "images_per_s": self._train_images / train_wall,
            "diagnostics_overhead_s": self._overhead,
            "diagnostics_overhead_frac": self._overhead / max(epoch_wall, 1e-9),
            "peak_gpu_alloc_gb": None,
            "peak_gpu_reserved_gb": None,
        }
        if torch.cuda.is_available():
            out["peak_gpu_alloc_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            out["peak_gpu_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
        return out
