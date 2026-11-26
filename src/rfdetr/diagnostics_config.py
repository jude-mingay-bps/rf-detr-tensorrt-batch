# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Configuration for the per-epoch training diagnostics (see ``rfdetr.training.diagnostics``)."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DiagnosticsConfig(BaseModel):
    """Switches and parameters for per-epoch diagnostics.

    ``enabled`` is the master switch; every ``*`` sub-switch below is only consulted when it is ``True``. Nothing
    here changes training numerics: diagnostics read detached copies, draw no random numbers and never write to
    model or optimizer state.

    Attributes:
        enabled: Master switch. When ``False`` nothing in this section has any effect and validation evaluates only
            the weights ``TrainConfig.eval_base_model`` selects (the legacy behaviour).
        evaluate_raw_weights: Validate the raw (non-averaged) weights as well as the EMA weights, so ``val/mAP_*``
            reports the raw weights and ``val/ema_mAP_*`` the EMA weights. This costs one extra validation forward
            pass per epoch; it is the same effect as ``TrainConfig.eval_base_model=True``.
        validation_metrics: Per-class AP/AR, size bands, operating point, best F1 and confusion matrix for each
            validated set of weights.
        validation_loss: Compute the validation loss and its components for every validated set of weights.
        size_band_edges: Ascending edges, in model-input pixels, of the box short-side bands. ``[6, 10, 16]`` gives
            bands ``<6``, ``6-10``, ``10-16`` and ``>=16``.
        operating_confidence: Confidence threshold of the operating-point metrics and the confusion matrix. The
            serving threshold is 0.25.
        iou_match: IoU at which a detection matches a ground-truth box in the operating-point metrics.
        ap_max_dets: Maximum detections per image and class used by the AP/AR evaluation (COCO uses 100).
        dump_predictions: Write one gzip COCO-results JSON per epoch and weight set to
            ``<output_dir>/val_predictions``.
        dump_every_n_epochs: Dump every N epochs (epochs counted from 0, so ``1`` is every epoch).
        dump_score_floor: Dumped detections have a score at or above this.
        dump_max_dets_per_image: Dumped detections per image, highest score first.
        training_scalars: Gradient norm, clipping fraction, per-group learning rate, weight norm, update ratio,
            effective EMA decay, non-finite-loss count and every loss component including per-layer auxiliary ones.
        group_stats_every_n_steps: Sample the per-group weight norm and update-to-weight ratio every N optimizer
            steps.
        data_stats: Per-epoch statistics of the batches actually fed to the model.
        data_stats_every_n_batches: Sample the box statistics on every N-th training batch (batch input shapes are
            counted on every batch).
        performance: Wall time, data-wait fraction, images per second and peak GPU memory.
        run_metadata: Write ``run_metadata.json`` once at the start of the run.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    enabled: bool = True
    evaluate_raw_weights: bool = True
    validation_metrics: bool = True
    validation_loss: bool = True
    size_band_edges: list[float] = Field(default_factory=lambda: [6.0, 10.0, 16.0])
    operating_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_match: float = Field(default=0.5, gt=0.0, le=1.0)
    ap_max_dets: int = Field(default=100, ge=1)
    dump_predictions: bool = True
    dump_every_n_epochs: int = Field(default=1, ge=1)
    dump_score_floor: float = Field(default=0.01, ge=0.0, le=1.0)
    dump_max_dets_per_image: int = Field(default=100, ge=1)
    training_scalars: bool = True
    group_stats_every_n_steps: int = Field(default=50, ge=1)
    data_stats: bool = True
    data_stats_every_n_batches: int = Field(default=4, ge=1)
    performance: bool = True
    run_metadata: bool = True

    @field_validator("size_band_edges")
    @classmethod
    def _edges_ascending(cls, edges: list[float]) -> list[float]:
        """Require strictly ascending, positive band edges."""
        if any(edge <= 0 for edge in edges) or any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError("size_band_edges must be positive and strictly ascending.")
        return list(edges)
