# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Training-side scalars: gradient norm, per-group learning rate, weight norm and update-to-weight ratio.

All accumulation happens on the device in detached tensors without synchronisation; one ``tolist()`` per epoch reads the
results back. Nothing here writes to model, optimizer or RNG state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import torch
from torch import Tensor, nn

_LAYER = re.compile(r"\.layer\.(\d+)\.")


def classify_param(name: str) -> str:
    """Name of the diagnostics group a parameter belongs to.

    Groups: ``backbone.embeddings``, ``backbone.layer00``..``backbone.layerNN`` (encoder blocks), ``backbone.other``,
    ``projector``, ``decoder``, ``heads`` (class and box embeddings, including the two-stage ones), ``queries`` and
    ``other`` (everything else, e.g. the two-stage proposal layers).

    Examples:
        >>> classify_param("model.backbone.0.encoder.encoder.encoder.layer.3.attention.q.weight")
        'backbone.layer03'
        >>> classify_param("backbone.0.projector.stages.0.0.conv.weight")
        'projector'
        >>> classify_param("transformer.decoder.layers.0.self_attn.in_proj_weight")
        'decoder'
    """
    for prefix in ("model.", "_orig_mod.", "module."):
        while name.startswith(prefix):
            name = name[len(prefix) :]
    if "bbox_embed" in name or "class_embed" in name:
        return "heads"
    if name.startswith("backbone"):
        if ".projector" in name:
            return "projector"
        if "embeddings" in name:
            return "backbone.embeddings"
        match = _LAYER.search(name)
        if match:
            return f"backbone.layer{int(match.group(1)):02d}"
        return "backbone.other"
    if "transformer.decoder" in name:
        return "decoder"
    if "refpoint_embed" in name or "query_feat" in name:
        return "queries"
    return "other"


@dataclass
class GroupTable:
    """Parameters of the optimizer mapped onto named diagnostics groups.

    Attributes:
        group_names: Sorted names of the groups present.
        params: Tracked parameters, in optimizer order.
        group_index: ``group_index[i]`` is the index in ``group_names`` of ``params[i]``.
        optimizer_group: ``optimizer_group[i]`` is the optimizer ``param_groups`` index holding ``params[i]``.
        rows: Group table for ``run_metadata.json``.
    """

    group_names: list[str]
    params: list[Tensor]
    group_index: Tensor
    optimizer_group: list[int]
    rows: list[dict[str, Any]] = field(default_factory=list)


def build_group_table(model: nn.Module, optimizer: torch.optim.Optimizer) -> GroupTable:
    """Map every parameter in ``optimizer`` to a named group using ``model.named_parameters()``.

    Parameters the optimizer holds that ``model`` does not name fall into ``other``.
    """
    names = {id(p): n for n, p in model.named_parameters()}
    params: list[Tensor] = []
    labels: list[str] = []
    opt_group: list[int] = []
    for gi, group in enumerate(optimizer.param_groups):
        for p in group["params"]:
            params.append(p)
            labels.append(classify_param(names.get(id(p), "other")))
            opt_group.append(gi)
    group_names = sorted(set(labels))
    index = torch.tensor([group_names.index(label) for label in labels], dtype=torch.long)
    rows = []
    for gname in group_names:
        members = [i for i, label in enumerate(labels) if label == gname]
        lrs = sorted({float(optimizer.param_groups[opt_group[i]]["lr"]) for i in members})
        wds = sorted({float(optimizer.param_groups[opt_group[i]].get("weight_decay", 0.0)) for i in members})
        rows.append(
            {
                "group": gname,
                "n_tensors": len(members),
                "n_params": int(sum(params[i].numel() for i in members)),
                "lr": lrs[0] if len(lrs) == 1 else lrs,
                "weight_decay": wds[0] if len(wds) == 1 else wds,
                "n_optimizer_groups": len({opt_group[i] for i in members}),
            }
        )
    return GroupTable(group_names, params, index, opt_group, rows)


def group_lrs(table: GroupTable, optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """Current learning rate per named group (the mean over its optimizer groups; they agree by construction)."""
    sums = [0.0] * len(table.group_names)
    counts = [0] * len(table.group_names)
    seen: set[tuple[int, int]] = set()
    for i, gi in enumerate(table.optimizer_group):
        key = (int(table.group_index[i]), gi)
        if key in seen:
            continue
        seen.add(key)
        sums[key[0]] += float(optimizer.param_groups[gi]["lr"])
        counts[key[0]] += 1
    return {n: s / c for n, s, c in zip(table.group_names, sums, counts) if c}


class TrainStats:
    """Per-epoch accumulators for gradient, weight and loss statistics (device-side, sync-free)."""

    def __init__(self, table: GroupTable, device: torch.device) -> None:
        self._table = table
        self._device = device
        self._index = table.group_index.to(device)
        self._n_groups = len(table.group_names)
        self.reset()

    def reset(self) -> None:
        """Start a new epoch."""
        d = self._device
        self._grad_sum = torch.zeros((), device=d)
        self._grad_max = torch.zeros((), device=d)
        self._grad_n = torch.zeros((), device=d)
        self._clipped = torch.zeros((), device=d)
        self._nonfinite_grad = torch.zeros((), device=d)
        self._nonfinite_loss = torch.zeros((), device=d)
        self._wnorm_sum = torch.zeros(self._n_groups, device=d)
        self._ratio_sum = torch.zeros(self._n_groups, device=d)
        self._group_samples = 0
        self._loss_keys: tuple[str, ...] | None = None
        self._loss_sum: Tensor | None = None
        self._loss_n = 0
        self._before: list[Tensor] | None = None
        self._before_step = -1

    @torch.no_grad()
    def on_before_step(self, clip_val: float | None, snapshot_step: int | None) -> None:
        """Record the pre-clipping gradient norm; optionally snapshot weights for the update-ratio sample.

        Args:
            clip_val: The gradient-clipping threshold, if any.
            snapshot_step: Optimizer step index when the weights should be snapshotted, else ``None``.
        """
        grads = [p.grad for p in self._table.params if p.grad is not None]
        if grads:
            norms = torch.stack([n.float() for n in torch._foreach_norm(grads)])
            total = torch.linalg.vector_norm(norms)
            finite = torch.isfinite(total)
            safe = torch.where(finite, total, torch.zeros_like(total))
            self._grad_sum += safe
            self._grad_max = torch.maximum(self._grad_max, safe)
            self._grad_n += finite.float()
            self._nonfinite_grad += (~finite).float()
            if clip_val:
                self._clipped += (finite & (total > clip_val)).float()
        if snapshot_step is not None:
            self._before = [p.detach().clone() for p in self._table.params]
            self._before_step = snapshot_step

    @torch.no_grad()
    def on_after_step(self, global_step: int) -> None:
        """Complete a pending update-ratio sample once the optimizer has stepped."""
        if self._before is None or global_step <= self._before_step:
            return
        after = [p.detach() for p in self._table.params]
        w = torch.stack([n.float() for n in torch._foreach_norm(self._before)])
        delta = torch._foreach_sub(after, self._before)
        dn = torch.stack([n.float() for n in torch._foreach_norm(delta)])
        w_sq = torch.zeros(self._n_groups, device=self._device).index_add_(0, self._index, w * w)
        d_sq = torch.zeros(self._n_groups, device=self._device).index_add_(0, self._index, dn * dn)
        self._wnorm_sum += w_sq.sqrt()
        self._ratio_sum += d_sq.sqrt() / w_sq.sqrt().clamp_min(1e-12)
        self._group_samples += 1
        self._before = None

    @torch.no_grad()
    def on_losses(self, loss: Tensor, loss_dict: dict[str, Tensor]) -> None:
        """Accumulate every loss component (per-layer auxiliary ones included) and count non-finite totals."""
        self._nonfinite_loss += (~torch.isfinite(loss.detach())).float().sum()
        keys = tuple(k for k, v in loss_dict.items() if torch.is_tensor(v) and v.numel() == 1)
        if self._loss_keys is None:
            self._loss_keys = keys
        if keys != self._loss_keys:
            return
        vec = torch.stack([loss_dict[k].detach().float().reshape(()) for k in keys])
        self._loss_sum = vec if self._loss_sum is None else self._loss_sum + vec
        self._loss_n += 1

    def summary(self) -> dict[str, Any]:
        """Read the accumulators back (one device synchronisation) and return the epoch's training scalars."""
        n_steps = float(self._grad_n.item() + self._nonfinite_grad.item())
        grad_n = float(self._grad_n.item())
        out: dict[str, Any] = {
            "grad_steps": int(n_steps),
            "grad_norm_mean": float(self._grad_sum.item() / grad_n) if grad_n else None,
            "grad_norm_max": float(self._grad_max.item()) if grad_n else None,
            "clip_fraction": float(self._clipped.item() / grad_n) if grad_n else None,
            "nonfinite_grad_steps": int(self._nonfinite_grad.item()),
            "nonfinite_loss_batches": int(self._nonfinite_loss.item()),
            "group_samples": self._group_samples,
            "weight_norm": {},
            "update_ratio": {},
            "loss": {},
        }
        if self._group_samples:
            wn = (self._wnorm_sum / self._group_samples).tolist()
            ur = (self._ratio_sum / self._group_samples).tolist()
            out["weight_norm"] = dict(zip(self._table.group_names, wn))
            out["update_ratio"] = dict(zip(self._table.group_names, ur))
        if self._loss_sum is not None and self._loss_keys is not None and self._loss_n:
            out["loss"] = dict(zip(self._loss_keys, (self._loss_sum / self._loss_n).tolist()))
        return out


def lowest_highest_backbone(group_names: Iterable[str]) -> tuple[str | None, str | None]:
    """Lowest and highest backbone block group present (``backbone.embeddings`` counts as the lowest)."""
    layers = sorted(n for n in group_names if n.startswith("backbone.layer"))
    emb = [n for n in group_names if n == "backbone.embeddings"]
    ordered = emb + layers
    return (ordered[0], ordered[-1]) if ordered else (None, None)
