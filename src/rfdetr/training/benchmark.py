# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Training-throughput benchmark: ``python -m rfdetr.training.benchmark``.

Runs a fixed number of warm-up and measured training steps (forward, loss, backward, gradient clipping, fused AdamW
step and EMA update) for every combination of batch size, input shape and switch, on synthetic batches and, optionally,
on a real dataset directory, and reports per setting:

* steps per second and images per second over the measured steps;
* the fraction of the measured time spent waiting for data (real data only; the GPU is synchronised before each fetch,
  so the wait is time the GPU sat idle);
* peak allocated and peak reserved GPU memory over the whole setting (warm-up and compile included);
* whether the setting failed with out-of-memory, or any other error (the remaining settings still run).

Output is a table on stdout and, with ``--json PATH``, a JSON file. The benchmark writes no checkpoints, restores the
global torch flags it changes, and creates files only under a temporary directory that is removed on exit.

Example::

    python -m rfdetr.training.benchmark --model medium --num-classes 3 \\
        --batch-sizes 24,32,40,48 --shapes 896x896,1056x1056,896x1568 \\
        --switches cudnn_benchmark,channels_last,float32_loss,compile_dynamic \\
        --steps 30 --warmup 8 --json bench.json
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812

from rfdetr.config import (
    ModelConfig,
    RFDETRLargeConfig,
    RFDETRMediumConfig,
    RFDETRNanoConfig,
    RFDETRSmallConfig,
    TrainConfig,
)
from rfdetr.training.throughput import (
    effective_cpu_count,
    is_cuda_oom,
    read_available_host_bytes,
    read_shm_bytes,
    training_shapes,
)
from rfdetr.utilities.logger import get_logger

logger = get_logger()

MODEL_CONFIGS: dict[str, type[ModelConfig]] = {
    "nano": RFDETRNanoConfig,
    "small": RFDETRSmallConfig,
    "medium": RFDETRMediumConfig,
    "large": RFDETRLargeConfig,
}

#: Switches the benchmark can turn on, one at a time unless ``--grid`` asks for every combination.
SWITCHES = ("cudnn_benchmark", "channels_last", "float32_loss", "compile_dynamic", "compile_static")

Shape = tuple[int, int]


@dataclass(frozen=True)
class BenchSetting:
    """One benchmark configuration.

    Attributes:
        batch_size: Per-device batch size.
        shapes: Input ``(height, width)`` shapes. One entry runs that shape every step; several entries are cycled
            step by step (``--shapes multiscale`` uses this, which also exposes allocator fragmentation).
        switches: Names from :data:`SWITCHES` that are on.
        num_workers: DataLoader workers for real-data runs, ``None`` for synthetic batches.
    """

    batch_size: int
    shapes: tuple[Shape, ...]
    switches: tuple[str, ...] = ()
    num_workers: int | None = None

    @property
    def label(self) -> str:
        """Short unique label used in the table."""
        shape = f"{self.shapes[0][0]}x{self.shapes[0][1]}" if len(self.shapes) == 1 else f"mix{len(self.shapes)}"
        switches = "+".join(self.switches) if self.switches else "baseline"
        workers = "" if self.num_workers is None else f" w{self.num_workers}"
        return f"b{self.batch_size} {shape} {switches}{workers}"


@dataclass
class BenchResult:
    """Outcome of one :class:`BenchSetting`."""

    label: str
    setting: dict[str, Any]
    status: str = "ok"
    steps: int = 0
    seconds: float = 0.0
    steps_per_second: float | None = None
    images_per_second: float | None = None
    data_wait_fraction: float | None = None
    peak_allocated_bytes: int | None = None
    peak_reserved_bytes: int | None = None
    warmup_seconds: float | None = None
    oom: bool = False
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def parse_shape(text: str) -> Shape:
    """Parse ``"896x1568"`` into ``(896, 1568)``; a single number means a square.

    Examples:
        >>> parse_shape("896x1568"), parse_shape("640")
        ((896, 1568), (640, 640))
    """
    parts = text.lower().split("x")
    if len(parts) == 1:
        return int(parts[0]), int(parts[0])
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    raise ValueError(f"Invalid shape {text!r}; use HEIGHTxWIDTH, for example 896x1568.")


def build_settings(
    batch_sizes: Sequence[int],
    shape_groups: Sequence[tuple[Shape, ...]],
    switches: Sequence[str],
    workers: Sequence[int | None] = (None,),
    grid: bool = False,
) -> list[BenchSetting]:
    """Expand the requested axes into a list of settings.

    Every batch size, shape group and worker count is combined with the baseline (no switch) and, by default, with each
    switch alone; ``grid=True`` combines the switches in every subset instead. ``compile_dynamic`` and
    ``compile_static`` are mutually exclusive.

    Args:
        batch_sizes: Per-device batch sizes.
        shape_groups: Each group is one setting's shapes (several shapes are cycled).
        switches: Names from :data:`SWITCHES`.
        workers: DataLoader worker counts (``None`` for synthetic data).
        grid: Whether to try every combination of switches.

    Returns:
        Settings in a stable order: batch size, shape group, worker count, switch combination.

    Raises:
        ValueError: If a switch name is unknown.

    Examples:
        >>> len(build_settings([8, 16], [((64, 64),)], ["channels_last"]))
        4
        >>> len(build_settings([8], [((64, 64),)], ["channels_last", "float32_loss"], grid=True))
        4
    """
    unknown = [name for name in switches if name not in SWITCHES]
    if unknown:
        raise ValueError(f"Unknown switch(es) {unknown}; choose from {list(SWITCHES)}.")
    if grid:
        combinations: list[tuple[str, ...]] = [
            subset for size in range(len(switches) + 1) for subset in itertools.combinations(switches, size)
        ]
        combinations = [c for c in combinations if not {"compile_dynamic", "compile_static"} <= set(c)]
    else:
        combinations = [(), *((name,) for name in switches)]
    return [
        BenchSetting(batch_size, shapes, combination, worker_count)
        for batch_size, shapes, worker_count, combination in itertools.product(
            batch_sizes, shape_groups, workers, combinations
        )
    ]


def _environment(device: torch.device) -> dict[str, Any]:
    """Describe the machine and library versions the numbers came from."""
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "device": str(device),
        "cpu_count": effective_cpu_count(),
        "dev_shm_bytes": read_shm_bytes(),
        "host_available_bytes": read_available_host_bytes(),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update(
            gpu=properties.name,
            gpu_total_bytes=int(properties.total_memory),
            compute_capability=f"{properties.major}.{properties.minor}",
            cuda=torch.version.cuda,
        )
    return info


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _synthetic_batches(
    setting: BenchSetting, model_config: ModelConfig, device: torch.device, max_targets: int
) -> list[tuple[Any, list[dict[str, torch.Tensor]]]]:
    """Build one fixed synthetic batch per shape of the setting (reused every step, so no host cost is measured)."""
    from rfdetr.training.auto_batch import _make_synthetic_batch

    return [
        _make_synthetic_batch(
            micro_batch_size=setting.batch_size,
            resolution=shape,
            device=device,
            num_classes=model_config.num_classes,
            segmentation_head=model_config.segmentation_head,
            max_targets_per_image=max_targets,
            num_channels=model_config.num_channels,
        )
        for shape in setting.shapes
    ]


class _Trainer:
    """The per-step work of training (forward, loss, backward, clip, fused AdamW, EMA) without Lightning's logging.

    It mirrors ``RFDETRModelModule.training_step`` and the callbacks closely enough that relative differences between
    settings carry over; absolute numbers will be a little better than a real run because logging and checkpointing are
    absent.
    """

    def __init__(
        self, setting: BenchSetting, model_config: ModelConfig, train_config: TrainConfig, device: Any
    ) -> None:
        from rfdetr._namespace import _namespace_from_configs
        from rfdetr.models import build_criterion_from_config, build_model_from_config
        from rfdetr.training.param_groups import get_param_dict

        self.device = device
        self.switches = set(setting.switches)
        self.use_cuda = device.type == "cuda"
        self.model = build_model_from_config(model_config, train_config).to(device)
        self.criterion, _ = build_criterion_from_config(model_config, train_config)
        self.criterion = self.criterion.to(device)
        self.model.train()
        if "channels_last" in self.switches:
            self.model.to(memory_format=torch.channels_last)
        groups = get_param_dict(_namespace_from_configs(model_config, train_config), self.model)
        groups = [group for group in groups if group["params"].requires_grad]
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            groups, lr=train_config.lr, weight_decay=train_config.weight_decay, fused=self.use_cuda
        )
        import copy

        self.ema = copy.deepcopy(self.model).eval()
        self.ema_params = [p for p in self.ema.state_dict().values() if p.is_floating_point()]
        self.live_params = [p for p in self.model.state_dict().values() if p.is_floating_point()]
        self.amp_dtype = torch.bfloat16
        self.compiled = self.model
        if self.switches & {"compile_dynamic", "compile_static"}:
            if not self.use_cuda:
                raise RuntimeError("skipped: torch.compile is only benchmarked on CUDA")
            import torch._dynamo as dynamo

            dynamic = "compile_dynamic" in self.switches
            if not dynamic:
                dynamo.config.recompile_limit = max(
                    getattr(dynamo.config, "recompile_limit", 8), 2 * len(setting.shapes) + 4
                )
            dynamo.config.suppress_errors = True
            dynamo.config.capture_scalar_outputs = True
            self.compiled = torch.compile(self.model, dynamic=dynamic)

    def step(self, samples: Any, targets: list[dict[str, torch.Tensor]]) -> None:
        """Run one training step on an already-on-device batch."""
        from rfdetr.training.throughput import autocast_disabled, cast_floating_to_float32

        if "channels_last" in self.switches and samples.tensors.ndim == 4:
            samples.tensors = samples.tensors.contiguous(memory_format=torch.channels_last)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_cuda):
            outputs = self.compiled(samples, targets)
            if "float32_loss" in self.switches:
                with autocast_disabled(self.device.type):
                    loss_dict = self.criterion(cast_floating_to_float32(outputs), targets)
            else:
                loss_dict = self.criterion(outputs, targets)
            weights = self.criterion.weight_dict
            loss = torch.stack([loss_dict[k] * weights[k] for k in loss_dict if k in weights]).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 0.1)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_mul_(self.ema_params, 0.9997)
            torch._foreach_add_(self.ema_params, self.live_params, alpha=1 - 0.9997)


def _real_batches(setting: BenchSetting, model_config: ModelConfig, train_config: TrainConfig) -> tuple[Any, Any]:
    """Return ``(datamodule, iterator)`` over the real training data for the setting's worker count."""
    from rfdetr.training.module_data import RFDETRDataModule

    datamodule = RFDETRDataModule(model_config, train_config)
    datamodule.setup("fit")
    loader = datamodule.train_dataloader()
    return datamodule, loader


def run_setting(
    setting: BenchSetting,
    *,
    model_config: ModelConfig,
    device: torch.device,
    steps: int,
    warmup: int,
    max_targets: int = 20,
    dataset_dir: str | None = None,
    base_train_config: dict[str, Any] | None = None,
) -> BenchResult:
    """Run one setting and return its result; never raises for a failing setting.

    Out-of-memory is reported as ``oom=True`` and any other exception as ``error``. Global flags that the setting
    changes (``cudnn.benchmark``) are restored, and the GPU memory is released, whatever happens.

    Args:
        setting: The configuration to run.
        model_config: Architecture configuration (a copy is made, so the caller's object is untouched).
        device: Device to run on.
        steps: Measured steps (after warm-up).
        warmup: Warm-up steps (not measured; compile and autotune happen here).
        max_targets: Synthetic targets per image.
        dataset_dir: Real dataset directory; when given, batches come from the real data pipeline.
        base_train_config: Extra ``TrainConfig`` fields.

    Returns:
        The result, with ``status`` ``"ok"``, ``"oom"`` or ``"error"``.
    """
    result = BenchResult(label=setting.label, setting={**asdict(setting), "label": setting.label})
    previous_cudnn = torch.backends.cudnn.benchmark
    trainer: _Trainer | None = None
    iterator: Any = None
    datamodule: Any = None
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cudnn.benchmark = "cudnn_benchmark" in setting.switches
        with tempfile.TemporaryDirectory(prefix="rfdetr-bench-") as scratch:
            largest = max(setting.shapes, key=lambda shape: shape[0] * shape[1])
            train_kwargs: dict[str, Any] = {
                "dataset_dir": dataset_dir or scratch,
                "output_dir": scratch,
                "batch_size": setting.batch_size,
                "multi_scale": False,
                "num_workers": setting.num_workers or 0,
                **(base_train_config or {}),
            }
            train_config = TrainConfig(**train_kwargs)
            trainer = _Trainer(setting, model_config.model_copy(deep=True), train_config, device)
            if dataset_dir is not None:
                datamodule, loader = _real_batches(setting, model_config.model_copy(deep=True), train_config)
                iterator = iter(loader)
                synthetic = None
            else:
                synthetic = _synthetic_batches(setting, model_config, device, max_targets)
            wait = 0.0

            def next_batch(index: int) -> tuple[Any, Any, float]:
                nonlocal iterator
                if synthetic is not None:
                    samples, targets = synthetic[index % len(synthetic)]
                    return samples, targets, 0.0
                _sync(device)
                started = time.perf_counter()
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                waited = time.perf_counter() - started
                samples, targets = datamodule.transfer_batch_to_device(batch, device, 0)
                shape = setting.shapes[index % len(setting.shapes)]
                if tuple(samples.tensors.shape[-2:]) != shape:
                    samples.tensors = F.interpolate(samples.tensors, size=shape, mode="bilinear", align_corners=False)
                    samples.mask = F.interpolate(samples.mask[:, None].float(), size=shape, mode="nearest")[:, 0].bool()
                return samples, targets, waited

            started = time.perf_counter()
            for index in range(warmup):
                samples, targets, _ = next_batch(index)
                trainer.step(samples, targets)
            _sync(device)
            result.warmup_seconds = time.perf_counter() - started
            _ = largest
            started = time.perf_counter()
            for index in range(warmup, warmup + steps):
                samples, targets, waited = next_batch(index)
                wait += waited
                trainer.step(samples, targets)
            _sync(device)
            elapsed = time.perf_counter() - started
            result.steps, result.seconds = steps, elapsed
            result.steps_per_second = steps / elapsed if elapsed > 0 else None
            result.images_per_second = steps * setting.batch_size / elapsed if elapsed > 0 else None
            if synthetic is None and elapsed > 0:
                result.data_wait_fraction = min(1.0, wait / elapsed)
    except Exception as exc:
        if is_cuda_oom(exc):
            result.status, result.oom = "oom", True
        else:
            result.status = "error"
        result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        torch.backends.cudnn.benchmark = previous_cudnn
        if device.type == "cuda":
            result.peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
            result.peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device))
        iterator = datamodule = trainer = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result


def _run_isolated(setting: BenchSetting, common: list[str], timeout: float | None) -> BenchResult:
    """Run one setting in a fresh subprocess so a crash or a poisoned CUDA context cannot affect the others."""
    command = [sys.executable, "-m", "rfdetr.training.benchmark", *common, "--single", json.dumps(asdict(setting))]
    result = BenchResult(label=setting.label, setting={**asdict(setting), "label": setting.label})
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        result.status, result.error = "error", f"timeout after {timeout}s"
        return result
    lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    if completed.returncode == 0 and lines:
        return BenchResult(**json.loads(lines[-1]))
    result.status = "error"
    result.error = f"exit code {completed.returncode}: {completed.stderr.strip()[-300:]}"
    result.oom = "out of memory" in completed.stderr.lower()
    if result.oom:
        result.status = "oom"
    return result


def format_table(results: Iterable[BenchResult]) -> str:
    """Render results as a fixed-width table (peak memory in GiB).

    Args:
        results: Benchmark results.

    Returns:
        A multi-line string.
    """
    header = (
        f"{'setting':<46} {'status':<7} {'steps/s':>8} {'img/s':>8} {'wait%':>6} {'alloc GiB':>10} {'resvd GiB':>10}"
    )
    rows = [header, "-" * len(header)]

    def number(value: float | None, spec: str) -> str:
        return "-" if value is None else format(value, spec)

    for item in results:
        gib = 2**30
        wait = None if item.data_wait_fraction is None else 100 * item.data_wait_fraction
        rows.append(
            f"{item.label:<46} {item.status:<7} {number(item.steps_per_second, '8.2f'):>8} "
            f"{number(item.images_per_second, '8.1f'):>8} {number(wait, '6.1f'):>6} "
            f"{number(None if item.peak_allocated_bytes is None else item.peak_allocated_bytes / gib, '10.2f'):>10} "
            f"{number(None if item.peak_reserved_bytes is None else item.peak_reserved_bytes / gib, '10.2f'):>10}"
        )
        if item.error:
            rows.append(f"    {item.error}")
    return "\n".join(rows)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m rfdetr.training.benchmark", description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="medium")
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--resolution", type=int, default=None, help="Model resolution override (multiple of block).")
    parser.add_argument(
        "--model-arg",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help="Extra model-config field, repeatable, for example --model-arg group_detr=13 --model-arg num_queries=300.",
    )
    parser.add_argument("--batch-sizes", default="16", help="Comma-separated per-device batch sizes.")
    parser.add_argument(
        "--shapes",
        default="multiscale",
        help="Comma-separated HxW shapes, each run on its own, or 'multiscale' (all training shapes cycled in one "
        "setting). Example: 896x896,1056x1056,896x1568,multiscale",
    )
    parser.add_argument("--switches", default="", help=f"Comma-separated, from {list(SWITCHES)}.")
    parser.add_argument("--grid", action="store_true", help="Try every combination of the switches.")
    parser.add_argument("--workers", default="", help="Comma-separated DataLoader worker counts (needs --dataset-dir).")
    parser.add_argument("--dataset-dir", default=None, help="Real dataset directory (Roboflow COCO layout).")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--max-targets", type=int, default=20, help="Synthetic targets per image.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allocator", choices=["default", "expandable"], default="default")
    parser.add_argument("--isolate", action="store_true", help="Run each setting in its own subprocess.")
    parser.add_argument("--timeout", type=float, default=1800.0, help="Per-setting timeout with --isolate (seconds).")
    parser.add_argument("--json", dest="json_path", default=None, help="Write the results as JSON to this path.")
    parser.add_argument("--single", default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _common_arguments(args: argparse.Namespace) -> list[str]:
    """Arguments a child process needs to rebuild the same model and run configuration."""
    common = [
        "--model", args.model, "--num-classes", str(args.num_classes), "--steps", str(args.steps),
        "--warmup", str(args.warmup), "--max-targets", str(args.max_targets), "--device", args.device,
        "--allocator", args.allocator,
    ]  # fmt: skip
    if args.resolution:
        common += ["--resolution", str(args.resolution)]
    for item in args.model_arg:
        common += ["--model-arg", item]
    if args.dataset_dir:
        common += ["--dataset-dir", args.dataset_dir]
    return common


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns 0; failures of individual settings are reported in the output, not the exit code.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    args = _parse_args(argv)
    if args.allocator == "expandable" and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        # Read at the first CUDA allocation, which has not happened yet in this process.
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    device = torch.device(args.device)
    config_kwargs: dict[str, Any] = {"pretrain_weights": None, "device": args.device, "num_classes": args.num_classes}
    if args.resolution:
        config_kwargs["resolution"] = args.resolution
    for item in args.model_arg:
        key, _, value = item.partition("=")
        config_kwargs[key] = json.loads(value)
    model_config = MODEL_CONFIGS[args.model](**config_kwargs)

    if args.single is not None:
        raw = json.loads(args.single)
        setting = BenchSetting(
            raw["batch_size"], tuple(tuple(s) for s in raw["shapes"]), tuple(raw["switches"]), raw["num_workers"]
        )
        outcome = run_setting(
            setting, model_config=model_config, device=device, steps=args.steps, warmup=args.warmup,
            max_targets=args.max_targets, dataset_dir=args.dataset_dir,
        )  # fmt: skip
        print(json.dumps(asdict(outcome)))
        return 0

    shape_groups: list[tuple[Shape, ...]] = []
    for item in [part.strip() for part in args.shapes.split(",") if part.strip()]:
        if item == "multiscale":
            shape_groups.append(tuple(training_shapes(model_config, TrainConfig(dataset_dir=".", output_dir="."))))
        else:
            shape_groups.append((parse_shape(item),))
    workers: list[int | None] = [int(w) for w in args.workers.split(",") if w.strip()] or [None]
    if args.dataset_dir is None:
        workers = [None]
    settings = build_settings(
        [int(b) for b in args.batch_sizes.split(",") if b.strip()],
        shape_groups,
        [s.strip() for s in args.switches.split(",") if s.strip()],
        workers,
        grid=args.grid,
    )
    environment = _environment(device)
    print(json.dumps({"environment": environment}), file=sys.stderr)
    results: list[BenchResult] = []
    for index, setting in enumerate(settings, start=1):
        print(f"[{index}/{len(settings)}] {setting.label}", file=sys.stderr, flush=True)
        if args.isolate:
            results.append(_run_isolated(setting, _common_arguments(args), args.timeout))
        else:
            results.append(
                run_setting(
                    setting,
                    model_config=model_config,
                    device=device,
                    steps=args.steps,
                    warmup=args.warmup,
                    max_targets=args.max_targets,
                    dataset_dir=args.dataset_dir,
                )  # fmt: skip
            )
    print(format_table(results))
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as handle:
            json.dump(
                {"environment": environment, "arguments": vars(args), "results": [asdict(r) for r in results]},
                handle,
                indent=2,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
