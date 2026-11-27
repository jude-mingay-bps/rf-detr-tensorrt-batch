# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Peak-bounded auto-batch search, evaluation batch probe and the record of what was chosen (fake memory reporter)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from rfdetr.training import auto_batch
from rfdetr.training.auto_batch import ProbeReport

GIB = 2**30
TOTAL = 96 * GIB


class _FakeReporter:
    """Peak memory = base + per_item * (last batch size set by the fake step)."""

    def __init__(self, base: float = 6 * GIB, per_item: float = 1.5 * GIB, other: float = 0) -> None:
        self.base, self.per_item, self.batch, self.other = base, per_item, 0, other

    def total_bytes(self) -> int:
        return TOTAL

    def other_bytes(self) -> int:
        return int(self.other)

    def reset_peak(self) -> None:
        pass

    def peak_bytes(self) -> int:
        return int(self.base + self.per_item * self.batch)


class _Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))


def _search(reporter: _FakeReporter, fraction: float | None, oom_above: int | None = None, report=None) -> int:
    def fake_step(*args, **kwargs) -> bool:
        reporter.batch = args[2]
        return oom_above is None or args[2] <= oom_above

    with (
        patch("rfdetr.training.auto_batch._probe_step", side_effect=fake_step),
        patch("rfdetr.training.auto_batch.torch.cuda.empty_cache"),
    ):
        return auto_batch.probe_max_micro_batch(
            model=_Tiny(),
            criterion=_Tiny(),
            resolution=64,
            device=torch.device("cuda"),
            num_classes=5,
            amp=False,
            max_micro_batch=128,
            memory_reporter=reporter if fraction is not None else None,
            memory_fraction=fraction,
            report=report,
        )


class TestPeakBoundedSearch:
    def test_largest_batch_whose_peak_is_within_the_fraction(self) -> None:
        # budget 0.88 * 96 = 84.48 GiB; peak(b) = 6 + 1.5 b  ->  b <= 52.3
        assert _search(_FakeReporter(), 0.88) == 52

    def test_a_lower_fraction_gives_a_smaller_batch(self) -> None:
        assert _search(_FakeReporter(), 0.5) == 28  # (48 - 6) / 1.5

    def test_no_safety_margin_is_applied_on_top_of_the_fraction(self) -> None:
        bounded = _search(_FakeReporter(), 0.88)
        legacy = _search(_FakeReporter(), None)  # unbounded and no OOM: runs to max_micro_batch, then margin 0.9
        assert bounded == 52 and legacy == 115

    def test_real_out_of_memory_still_stops_the_search_below_the_fraction(self) -> None:
        assert _search(_FakeReporter(per_item=0.1 * GIB), 0.88, oom_above=20) == 20

    def test_report_records_peak_at_the_chosen_batch_and_every_attempt(self) -> None:
        report = ProbeReport()
        chosen = _search(_FakeReporter(), 0.88, report=report)
        assert report.chosen_peak_bytes == int(6 * GIB + 1.5 * GIB * chosen)
        assert report.chosen_peak_bytes <= 0.88 * TOTAL
        assert report.total_bytes == TOTAL and report.fraction == 0.88
        assert any(a["batch"] == chosen + 1 and not a["fits"] for a in report.attempts)

    def test_invalid_fraction_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="memory_fraction"):
            _search(_FakeReporter(), 1.5)

    def test_batch_one_over_the_fraction_is_still_returned(self) -> None:
        assert _search(_FakeReporter(base=90 * GIB), 0.88) == 1

    def test_memory_in_use_elsewhere_lowers_the_batch(self) -> None:
        # budget 84.48 GiB less 12 GiB held by another process; peak(b) = 6 + 1.5 b  ->  b <= 44.3
        assert _search(_FakeReporter(other=12 * GIB), 0.88) == 44

    def test_report_records_the_memory_in_use_elsewhere(self) -> None:
        report = ProbeReport()
        chosen = _search(_FakeReporter(other=12 * GIB), 0.88, report=report)
        assert report.chosen_other_bytes == 12 * GIB
        assert report.chosen_peak_bytes + report.chosen_other_bytes <= 0.88 * TOTAL
        assert all(a["other_bytes"] == 12 * GIB for a in report.attempts if a["ok"])
        assert any(a["batch"] == chosen + 1 and not a["fits"] for a in report.attempts)


class TestEvalBatchProbe:
    @staticmethod
    def _run(reporter: _FakeReporter, training_state: int, max_batch: int = 256) -> int:
        class _Model(torch.nn.Module):
            def forward(self, samples):
                reporter.batch = samples

        def synthetic(**kwargs):
            return kwargs["micro_batch_size"], []

        with (
            patch("rfdetr.training.auto_batch._make_synthetic_batch", side_effect=synthetic),
            patch("rfdetr.training.auto_batch.torch.cuda.empty_cache"),
        ):
            return auto_batch.probe_eval_batch(
                _Model(),
                device=torch.device("cpu"),
                resolution=64,
                amp=False,
                autocast_dtype=None,
                num_channels=3,
                memory_reporter=reporter,
                memory_fraction=0.88,
                training_state_bytes=training_state,
                max_batch=max_batch,
            )

    def test_batch_scales_with_free_memory(self) -> None:
        small = self._run(_FakeReporter(per_item=0.5 * GIB), 4 * GIB)
        large = self._run(_FakeReporter(per_item=0.25 * GIB), 4 * GIB)
        assert (small, large) == (148, 256)  # floor((84.48 - 4 - 6) / 0.5); the second hits the cap

    def test_training_state_reduces_the_batch(self) -> None:
        free = self._run(_FakeReporter(per_item=1 * GIB), 0)
        loaded = self._run(_FakeReporter(per_item=1 * GIB), 20 * GIB)
        assert loaded == free - 20

    def test_cap_is_respected(self) -> None:
        assert self._run(_FakeReporter(per_item=0.01 * GIB), 0, max_batch=64) == 64

    def test_memory_in_use_elsewhere_reduces_the_batch(self) -> None:
        free = self._run(_FakeReporter(per_item=1 * GIB), 0)
        shared = self._run(_FakeReporter(per_item=1 * GIB, other=10 * GIB), 0)
        assert shared == free - 10


class TestResolveRecordsTheChoice:
    @staticmethod
    def _resolve(**train_overrides):
        model_context = SimpleNamespace(device=torch.device("cuda"), model=_Tiny())
        model_config = SimpleNamespace(resolution=64, num_classes=5, amp=False, segmentation_head=False)
        train_config = SimpleNamespace(
            batch_size="auto",
            auto_batch_target_effective=16,
            use_ema=True,
            auto_batch_ema_headroom=0.5,
            auto_batch_memory_fraction=0.88,
            auto_eval_batch_size=False,
            **train_overrides,
        )
        criterion = MagicMock()
        criterion.to.return_value = criterion

        def fake_probe(*args, report=None, **kwargs):
            report.total_bytes, report.fraction, report.chosen_peak_bytes = TOTAL, 0.88, 80 * GIB
            report.attempts.append({"batch": 40, "ok": True, "peak_bytes": 80 * GIB, "fits": True})
            return 40

        with (
            patch("rfdetr.training.auto_batch.torch.cuda.is_available", return_value=True),
            patch("rfdetr.training.auto_batch.torch.cuda.get_device_name", return_value="Fake GPU"),
            patch("rfdetr.training.auto_batch.build_criterion_from_config", return_value=(criterion, None)),
            patch("rfdetr.training.auto_batch.CudaMemoryReporter"),
            patch("rfdetr.training.auto_batch.probe_max_micro_batch", side_effect=fake_probe),
        ):
            return auto_batch.resolve_auto_batch_config(model_context, model_config, train_config)

    def test_no_ema_headroom_is_applied_in_fraction_mode(self) -> None:
        assert self._resolve().safe_micro_batch == 40

    def test_result_carries_the_peak_and_serialises(self) -> None:
        record = self._resolve().as_dict()
        assert record["peak_memory_bytes"] == 80 * GIB and record["total_memory_bytes"] == TOTAL
        assert record["peak_fraction"] == pytest.approx(80 / 96)
        assert record["probe_shape"] == 64 and record["attempts"][0]["batch"] == 40

    def test_legacy_mode_still_applies_the_ema_headroom(self) -> None:
        model_context = SimpleNamespace(device=torch.device("cuda"), model=_Tiny())
        model_config = SimpleNamespace(resolution=64, num_classes=5, amp=False, segmentation_head=False)
        train_config = SimpleNamespace(
            batch_size="auto",
            auto_batch_target_effective=16,
            use_ema=True,
            auto_batch_ema_headroom=0.5,
        )
        criterion = MagicMock()
        criterion.to.return_value = criterion
        with (
            patch("rfdetr.training.auto_batch.torch.cuda.is_available", return_value=True),
            patch("rfdetr.training.auto_batch.torch.cuda.get_device_name", return_value="Fake GPU"),
            patch("rfdetr.training.auto_batch.build_criterion_from_config", return_value=(criterion, None)),
            patch("rfdetr.training.auto_batch.probe_max_micro_batch", return_value=40),
        ):
            result = auto_batch.resolve_auto_batch_config(model_context, model_config, train_config)
        assert result.safe_micro_batch == 20 and result.memory_fraction is None
