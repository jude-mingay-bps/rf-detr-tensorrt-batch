# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CPU tests of the training benchmark with a tiny model, two measured steps and a tiny real dataset."""

from __future__ import annotations

import json
import os
from dataclasses import asdict

import pytest
import torch

from rfdetr.config import RFDETRNanoConfig
from rfdetr.training import benchmark
from rfdetr.training.benchmark import BenchSetting, build_settings, format_table, main, parse_shape, run_setting

from .test_canvas_smoke import IMAGE_SIZES, _write_split

SHAPE = (64, 96)


TINY = {"group_detr": 1, "num_queries": 10, "num_select": 10, "dec_layers": 1}
TINY_ARGS = [item for key, value in TINY.items() for item in ("--model-arg", f"{key}={value}")]


@pytest.fixture(autouse=True)
def _few_threads():
    """A loaded CPU with many threads makes the tiny steps crawl; four threads keep them fast."""
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def model_config():
    return RFDETRNanoConfig(pretrain_weights=None, device="cpu", num_classes=1, **TINY)


def _run(model_config, setting: BenchSetting, **kwargs):
    return run_setting(
        setting, model_config=model_config, device=torch.device("cpu"), steps=2, warmup=1, max_targets=3, **kwargs
    )


class TestSettings:
    def test_each_switch_is_tried_alone_next_to_the_baseline(self) -> None:
        settings = build_settings([4], [(SHAPE,)], ["channels_last", "float32_loss"])
        assert [s.switches for s in settings] == [(), ("channels_last",), ("float32_loss",)]

    def test_grid_combines_switches_but_never_both_compile_modes(self) -> None:
        settings = build_settings([4], [(SHAPE,)], ["compile_dynamic", "compile_static", "channels_last"], grid=True)
        assert all(not {"compile_dynamic", "compile_static"} <= set(s.switches) for s in settings)
        assert len(settings) == 6

    def test_unknown_switch_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown switch"):
            build_settings([4], [(SHAPE,)], ["turbo"])

    def test_shape_parsing(self) -> None:
        assert parse_shape("896x1568") == (896, 1568) and parse_shape("640") == (640, 640)


class TestRunSetting:
    def test_synthetic_run_reports_speed_and_leaves_flags_alone(self, model_config) -> None:
        before = torch.backends.cudnn.benchmark
        result = _run(model_config, BenchSetting(2, (SHAPE,), ("cudnn_benchmark",)))
        assert result.status == "ok" and result.steps == 2
        assert result.steps_per_second > 0 and result.images_per_second == pytest.approx(2 * result.steps_per_second)
        assert result.data_wait_fraction is None
        assert torch.backends.cudnn.benchmark == before

    def test_float32_loss_and_channels_last_run(self, model_config) -> None:
        result = _run(model_config, BenchSetting(2, (SHAPE,), ("channels_last", "float32_loss")))
        assert result.status == "ok"

    def test_shapes_are_cycled(self, model_config) -> None:
        assert _run(model_config, BenchSetting(2, (SHAPE, (96, 64)))).status == "ok"

    def test_out_of_memory_is_reported_not_raised(self, model_config, monkeypatch) -> None:
        def explode(self, samples, targets):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

        monkeypatch.setattr(benchmark._Trainer, "step", explode)
        result = _run(model_config, BenchSetting(2, (SHAPE,)))
        assert result.status == "oom" and result.oom and "out of memory" in result.error

    def test_other_errors_are_reported_not_raised(self, model_config) -> None:
        result = _run(model_config, BenchSetting(2, (SHAPE,), ("compile_static",)))
        assert result.status == "error" and not result.oom and "CUDA" in result.error

    def test_real_data_reports_the_data_wait_fraction(self, model_config, tmp_path) -> None:
        for split in ("train", "valid", "test"):
            _write_split(tmp_path / "ds" / split, IMAGE_SIZES)
        result = _run(
            model_config,
            BenchSetting(2, (SHAPE,), (), 0),
            dataset_dir=str(tmp_path / "ds"),
            base_train_config={"dataset_file": "roboflow"},
        )
        assert result.status == "ok", result.error
        assert 0.0 <= result.data_wait_fraction <= 1.0


class TestMain:
    def test_failing_setting_does_not_stop_the_rest_and_outputs_table_and_json(
        self, tmp_path, capsys, monkeypatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        out = tmp_path / "bench.json"
        code = main(
            [
                "--model", "nano", "--num-classes", "1", "--batch-sizes", "2", "--shapes", "64x96",
                "--switches", "compile_static,channels_last", "--steps", "2", "--warmup", "1",
                "--max-targets", "3", "--device", "cpu", "--json", str(out), *TINY_ARGS,
            ]
        )  # fmt: skip
        captured = capsys.readouterr().out
        assert code == 0
        assert "steps/s" in captured and "baseline" in captured and "compile_static" in captured
        payload = json.loads(out.read_text())
        statuses = {r["setting"]["label"]: r["status"] for r in payload["results"]}
        assert statuses["b2 64x96 baseline"] == "ok" and statuses["b2 64x96 channels_last"] == "ok"
        assert statuses["b2 64x96 compile_static"] == "error"
        assert payload["environment"]["device"] == "cpu"
        assert sorted(os.listdir(tmp_path)) == ["bench.json"], "the benchmark must leave nothing else behind"

    def test_table_formats_missing_numbers(self) -> None:
        from rfdetr.training.benchmark import BenchResult

        text = format_table(
            [BenchResult(label="x", setting=asdict(BenchSetting(1, (SHAPE,))), status="oom", error="E")]
        )
        assert "oom" in text and "-" in text and "E" in text


class TestIsolation:
    """With --isolate every setting runs in its own process; a crashed child is one failed row."""

    def test_isolated_run_returns_the_childs_result(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("OMP_NUM_THREADS", "4")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        out = tmp_path / "isolated.json"
        main(
            [
                "--model", "nano", "--num-classes", "1", "--batch-sizes", "2", "--shapes", "64x96",
                "--steps", "2", "--warmup", "1", "--max-targets", "3", "--device", "cpu", "--isolate",
                "--json", str(out), *TINY_ARGS,
            ]
        )  # fmt: skip
        (result,) = json.loads(out.read_text())["results"]
        assert result["status"] == "ok" and result["steps_per_second"] > 0

    def test_crashing_child_is_reported_and_the_run_continues(self, monkeypatch) -> None:
        monkeypatch.setattr(benchmark.sys, "executable", "false")
        result = benchmark._run_isolated(BenchSetting(2, (SHAPE,)), [], timeout=30)
        assert result.status == "error" and "exit code" in result.error

    def test_out_of_memory_in_the_child_is_classified(self, monkeypatch) -> None:
        class _Done:
            returncode, stdout, stderr = 1, "", "RuntimeError: CUDA out of memory."

        monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: _Done())
        assert benchmark._run_isolated(BenchSetting(2, (SHAPE,)), [], timeout=30).status == "oom"
