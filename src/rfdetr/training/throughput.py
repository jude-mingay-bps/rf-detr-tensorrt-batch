# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Throughput helpers shared by training, the auto-batch probe and the benchmark.

Everything here is plain Python or small torch utilities that run on CPU, so it can be tested without a GPU:

* :class:`TrainingOutOfMemoryError` and :func:`oom_guard` turn a CUDA out-of-memory error during training into one
  distinct exception and exit code that a job wrapper can recognise (and then retry with a smaller batch from the
  last checkpoint).
* :func:`recommend_dataloader_settings` picks DataLoader workers and prefetch depth from the CPU count, the batch size
  in bytes and the size of ``/dev/shm`` and host memory, and :func:`warn_if_small_shm` warns about a small ``/dev/shm``.
* :class:`MemoryReporter` abstracts the GPU memory counters so the probe arithmetic can be tested with a fake.
* :data:`RECOMMENDED_ALLOCATOR_CONF` and :func:`allocator_advice` describe the allocator setting for many input shapes.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

from rfdetr.config import ModelConfig, TrainConfig
from rfdetr.datasets.canvas import compute_multi_scale_shapes
from rfdetr.datasets.coco import compute_multi_scale_scales
from rfdetr.utilities.logger import get_logger

logger = get_logger()

#: Process exit code a wrapper can match to retry with a smaller batch. 75 is ``EX_TEMPFAIL`` from ``sysexits.h``.
OOM_EXIT_CODE = 75

#: Allocator setting recommended when training sees many different input shapes (multi-scale, canvases).
RECOMMENDED_ALLOCATOR_CONF = "expandable_segments:True"

#: File written next to the checkpoints when training dies of GPU out-of-memory.
OOM_RECORD_NAME = "oom.json"


class TrainingOutOfMemoryError(RuntimeError):
    """Raised when a training step runs out of GPU memory.

    A job wrapper can recognise this exception (or the process exit code :data:`OOM_EXIT_CODE`) and relaunch with a
    smaller ``batch_size`` and the same ``output_dir`` so that training resumes from the last checkpoint.

    Attributes:
        batch_size: The per-device batch size that was in use, when known.
        output_dir: The run directory holding the checkpoints, when known.
    """

    def __init__(self, message: str, *, batch_size: int | None = None, output_dir: str | None = None) -> None:
        super().__init__(message)
        self.batch_size = batch_size
        self.output_dir = output_dir


def is_cuda_oom(exc: BaseException) -> bool:
    """Return whether ``exc`` is a CUDA out-of-memory error.

    Args:
        exc: Any exception.

    Returns:
        ``True`` for ``torch.OutOfMemoryError`` and for ``RuntimeError`` messages that report CUDA running out of
        memory (older torch versions and errors re-raised by libraries).

    Examples:
        >>> is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        True
        >>> is_cuda_oom(RuntimeError("shape mismatch"))
        False
    """
    out_of_memory = getattr(torch, "OutOfMemoryError", None)
    if out_of_memory is not None and isinstance(exc, out_of_memory):
        return True
    message = str(exc).lower()
    return isinstance(exc, RuntimeError) and "out of memory" in message


@contextlib.contextmanager
def oom_guard(*, batch_size: int | None, output_dir: str | os.PathLike[str] | None) -> Iterator[None]:
    """Convert a CUDA out-of-memory error inside the block into :class:`TrainingOutOfMemoryError`.

    Also writes ``oom.json`` into ``output_dir`` (when it exists or can be created) with the batch size, so a wrapper
    can read it without parsing logs. Other exceptions pass through untouched.

    Args:
        batch_size: Per-device batch size of the run, recorded in the error and the file.
        output_dir: Run directory; checkpoints from earlier epochs live here.

    Raises:
        TrainingOutOfMemoryError: If the block raised a CUDA out-of-memory error.
    """
    try:
        yield
    except BaseException as exc:
        if not is_cuda_oom(exc):
            raise
        directory = os.fspath(output_dir) if output_dir is not None else None
        message = (
            f"Training ran out of GPU memory at batch_size={batch_size}. Relaunch with a smaller batch_size and the "
            f"same output_dir ({directory}) to resume from the last checkpoint; exit code {OOM_EXIT_CODE} marks this "
            f"condition. Original error: {exc}"
        )
        if directory is not None:
            try:
                Path(directory).mkdir(parents=True, exist_ok=True)
                record = {"error": "cuda_out_of_memory", "batch_size": batch_size, "exit_code": OOM_EXIT_CODE}
                (Path(directory) / OOM_RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
            except OSError:
                logger.warning("Could not write %s into %s", OOM_RECORD_NAME, directory)
        raise TrainingOutOfMemoryError(message, batch_size=batch_size, output_dir=directory) from exc


def exit_on_oom(main: Any) -> Any:
    """Run ``main()`` and exit the process with :data:`OOM_EXIT_CODE` when it dies of GPU out-of-memory.

    Catches :class:`TrainingOutOfMemoryError` (raised by ``RFDETR.train``) and a raw CUDA out-of-memory error (as the
    ``rfdetr`` Lightning CLI raises it).

    Args:
        main: Zero-argument callable, typically a CLI entry point.

    Returns:
        Whatever ``main`` returns when it does not run out of memory.
    """
    try:
        return main()
    except Exception as exc:
        if not (isinstance(exc, TrainingOutOfMemoryError) or is_cuda_oom(exc)):
            raise
        print(f"[rfdetr] GPU out of memory, exiting with code {OOM_EXIT_CODE}: {exc}", file=sys.stderr)
        sys.exit(OOM_EXIT_CODE)


# ---------------------------------------------------------------------------
# GPU memory accounting
# ---------------------------------------------------------------------------


class MemoryReporter(Protocol):
    """Source of GPU memory numbers; a fake implementation makes the probe arithmetic testable on CPU."""

    def total_bytes(self) -> int:
        """Return the total device memory in bytes."""

    def other_bytes(self) -> int:
        """Return the device memory in use that this process's allocator does not hold.

        That is other processes on the device plus this process's own CUDA context. It counts against the budget: a
        batch that fits an empty device does not fit one a desktop or a second job already uses.
        """

    def reset_peak(self) -> None:
        """Release cached blocks and restart peak tracking."""

    def peak_bytes(self) -> int:
        """Return the peak memory in bytes since the last :meth:`reset_peak`."""


class CudaMemoryReporter:
    """:class:`MemoryReporter` backed by the CUDA caching allocator.

    The peak is the peak *reserved* memory, not the peak allocated: reserved memory includes the allocator's own
    fragmentation, which is what actually decides whether the next allocation fails.

    Args:
        device: CUDA device to report on.
    """

    def __init__(self, device: torch.device) -> None:
        self._device = device

    def total_bytes(self) -> int:
        """Return the total memory of the device."""
        return int(torch.cuda.get_device_properties(self._device).total_memory)

    def other_bytes(self) -> int:
        """Return what the driver reports as used on the device, less what this process's allocator has reserved."""
        free, total = torch.cuda.mem_get_info(self._device)
        return max(0, int(total) - int(free) - int(torch.cuda.memory_reserved(self._device)))

    def reset_peak(self) -> None:
        """Empty the cache so the next peak counts only what the next step needs, then reset the counters."""
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self._device)

    def peak_bytes(self) -> int:
        """Return the peak reserved memory since the last reset."""
        return int(torch.cuda.max_memory_reserved(self._device))


def module_state_bytes(module: torch.nn.Module) -> int:
    """Return the bytes held by a module's parameters and buffers.

    Args:
        module: Any module.

    Returns:
        Parameter plus buffer size in bytes.

    Examples:
        >>> module_state_bytes(torch.nn.Linear(2, 3))
        36
    """
    tensors = [*module.parameters(), *module.buffers()]
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


# ---------------------------------------------------------------------------
# Allocator
# ---------------------------------------------------------------------------


def allocator_advice(environ: dict[str, str] | None = None) -> str | None:
    """Return a one-line warning when the allocator is not configured for many input shapes.

    ``PYTORCH_CUDA_ALLOC_CONF`` is read when the CUDA caching allocator initialises, i.e. at the first CUDA allocation
    of the process, so it must be set in the process environment before Python starts (for a Cloud Run job, as an
    environment variable of the container). Setting it later from Python has no effect.

    Args:
        environ: Environment mapping to inspect; defaults to ``os.environ``.

    Returns:
        A warning string, or ``None`` when ``expandable_segments`` is already enabled.

    Examples:
        >>> allocator_advice({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}) is None
        True
        >>> "PYTORCH_CUDA_ALLOC_CONF" in allocator_advice({})
        True
    """
    env = os.environ if environ is None else environ
    current = env.get("PYTORCH_CUDA_ALLOC_CONF", "") or env.get("PYTORCH_ALLOC_CONF", "")
    if "expandable_segments:true" in current.replace(" ", "").lower():
        return None
    return (
        "Training with many input shapes (multi-scale or canvases) can fragment the CUDA allocator. Set "
        f"PYTORCH_CUDA_ALLOC_CONF={RECOMMENDED_ALLOCATOR_CONF} in the process environment before the job starts "
        "(it is read at the first CUDA allocation and cannot be changed afterwards)."
    )


# ---------------------------------------------------------------------------
# DataLoader settings
# ---------------------------------------------------------------------------


def effective_cpu_count() -> int:
    """Return the CPUs this process may use, honouring the affinity mask and a cgroup v2 CPU quota.

    Returns:
        At least 1.
    """
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()[:2]
        if quota != "max":
            count = min(count, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, count)


def read_shm_bytes(path: str = "/dev/shm") -> int | None:
    """Return the size of the shared-memory filesystem in bytes, or ``None`` when it cannot be read."""
    try:
        stat = os.statvfs(path)
    except OSError:
        return None
    return int(stat.f_frsize * stat.f_blocks)


def read_available_host_bytes() -> int | None:
    """Return the host memory available to this process (cgroup limit or ``MemAvailable``), or ``None``."""
    candidates: list[int] = []
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError):
        pass
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if limit != "max":
            candidates.append(int(limit))
    except (OSError, ValueError):
        pass
    return min(candidates) if candidates else None


@dataclass(frozen=True)
class DataLoaderRecommendation:
    """Result of :func:`recommend_dataloader_settings`.

    Attributes:
        num_workers: Training DataLoader workers.
        prefetch_factor: Batches each worker prepares ahead.
        eval_num_workers: Workers for the evaluation loaders (fewer, they are idle during training).
        batch_bytes: Estimated size of one collated training batch in bytes.
        in_flight_bytes: ``num_workers * prefetch_factor * batch_bytes``: shared memory held by queued batches.
        notes: Human-readable reasons for any reduction.
    """

    num_workers: int
    prefetch_factor: int
    eval_num_workers: int
    batch_bytes: int
    in_flight_bytes: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view."""
        return asdict(self)


#: Fraction of the smaller of ``/dev/shm`` and available host memory that queued batches may occupy.
_SHM_BUDGET_FRACTION = 0.4
_MAX_PREFETCH = 4
_RESERVED_CPUS = 4
_MAX_WORKERS = 16


def recommend_dataloader_settings(
    *,
    cpu_count: int,
    batch_size: int,
    height: int,
    width: int,
    channels: int = 3,
    shm_bytes: int | None,
    host_bytes: int | None,
) -> DataLoaderRecommendation:
    """Choose DataLoader workers and prefetch depth for a batch size and the available memory.

    Workers return collated float32 batches through shared memory, so the number of queued batches
    (``workers * prefetch_factor``) times the batch size is the memory they can hold at once. On a host whose local
    disk and ``/dev/shm`` are memory-backed that memory also counts against the container limit.

    The rule is: leave :data:`_RESERVED_CPUS` CPUs for the main process, the pin-memory thread, the CUDA launch thread
    and the Hungarian matcher (which runs on the CPU); cap the workers at :data:`_MAX_WORKERS` (more workers rarely
    help and each one costs resident memory); start from a prefetch of :data:`_MAX_PREFETCH` batches and lower it, then
    the worker count, until the queued batches fit in :data:`_SHM_BUDGET_FRACTION` of the smaller of ``/dev/shm`` and
    available host memory.

    Args:
        cpu_count: CPUs available to the process.
        batch_size: Per-device batch size.
        height: Image height in pixels of a collated batch (the largest the dataset yields).
        width: Image width in pixels.
        channels: Image channels.
        shm_bytes: Size of ``/dev/shm``, or ``None`` if unknown.
        host_bytes: Available host memory, or ``None`` if unknown.

    Returns:
        The recommendation, with notes explaining any reduction.

    Examples:
        >>> r = recommend_dataloader_settings(cpu_count=20, batch_size=33, height=896, width=896,
        ...                                   shm_bytes=64 * 2**30, host_bytes=80 * 2**30)
        >>> r.num_workers, r.prefetch_factor
        (16, 4)
    """
    notes: list[str] = []
    workers = max(1, min(_MAX_WORKERS, cpu_count - _RESERVED_CPUS))
    prefetch = _MAX_PREFETCH
    batch_bytes = batch_size * channels * height * width * 4
    limits = [value for value in (shm_bytes, host_bytes) if value is not None]
    if limits:
        budget = int(min(limits) * _SHM_BUDGET_FRACTION)
        while prefetch > 1 and workers * prefetch * batch_bytes > budget:
            prefetch -= 1
        while workers > 1 and workers * prefetch * batch_bytes > budget:
            workers -= 1
        if workers * prefetch * batch_bytes > budget:
            notes.append(
                f"even 1 worker with prefetch 1 queues {batch_bytes / 2**30:.2f} GiB; budget is "
                f"{budget / 2**30:.2f} GiB. Lower the batch size or enlarge /dev/shm."
            )
        if (workers, prefetch) != (max(1, min(_MAX_WORKERS, cpu_count - _RESERVED_CPUS)), _MAX_PREFETCH):
            notes.append(f"reduced to workers={workers}, prefetch={prefetch} to fit the shared-memory budget")
    else:
        notes.append("shared memory and host memory sizes unknown; using the CPU-based default")
    return DataLoaderRecommendation(
        num_workers=workers,
        prefetch_factor=prefetch,
        eval_num_workers=max(1, min(workers, 8)),
        batch_bytes=batch_bytes,
        in_flight_bytes=workers * prefetch * batch_bytes,
        notes=tuple(notes),
    )


def warn_if_small_shm(
    *, num_workers: int, prefetch_factor: int | None, batch_bytes: int, shm_bytes: int | None
) -> str | None:
    """Log and return a warning when queued batches cannot fit in ``/dev/shm``.

    A container with the Docker default of 64 MiB for ``/dev/shm`` makes DataLoader workers die with a bus error as
    soon as the first batches are queued; this turns that into a message before training starts.

    Args:
        num_workers: DataLoader workers in use (0 disables the check).
        prefetch_factor: Prefetch depth in use.
        batch_bytes: Estimated size of one collated batch.
        shm_bytes: Size of ``/dev/shm``, or ``None`` if unknown.

    Returns:
        The warning text, or ``None`` when there is nothing to warn about.

    Examples:
        >>> warn_if_small_shm(num_workers=4, prefetch_factor=2, batch_bytes=10 * 2**20, shm_bytes=64 * 2**20) is None
        False
        >>> warn_if_small_shm(num_workers=0, prefetch_factor=None, batch_bytes=10**9, shm_bytes=1) is None
        True
    """
    if num_workers <= 0 or shm_bytes is None:
        return None
    needed = num_workers * (prefetch_factor or 2) * batch_bytes
    if needed <= shm_bytes:
        return None
    message = (
        f"/dev/shm is {shm_bytes / 2**20:.0f} MiB but {num_workers} workers with prefetch {prefetch_factor or 2} can "
        f"queue about {needed / 2**20:.0f} MiB of batches; workers may die with a bus error. Enlarge /dev/shm, or "
        "lower num_workers, prefetch_factor or the batch size."
    )
    logger.warning(message)
    return message


# ---------------------------------------------------------------------------
# float32 loss and channels-last helpers
# ---------------------------------------------------------------------------


def cast_floating_to_float32(value: Any) -> Any:
    """Return ``value`` with every floating-point tensor cast to float32, recursing into dicts, lists and tuples.

    Integer and boolean tensors, scalars and other objects pass through unchanged, and a float32 tensor is returned as
    is (no copy). The cast is differentiable, so gradients flow back to the original low-precision outputs.

    Args:
        value: A tensor or a nested container of tensors (for example the model output dictionary).

    Returns:
        A structure of the same shape.

    Examples:
        >>> tree = {"a": torch.ones(2, dtype=torch.bfloat16), "b": [torch.zeros(1, dtype=torch.long)]}
        >>> out = cast_floating_to_float32(tree)
        >>> out["a"].dtype, out["b"][0].dtype
        (torch.float32, torch.int64)
    """
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() and value.dtype != torch.float32 else value
    if isinstance(value, dict):
        return {key: cast_floating_to_float32(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cast_floating_to_float32(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cast_floating_to_float32(item) for item in value)
    return value


@contextlib.contextmanager
def autocast_disabled(device_type: str) -> Iterator[None]:
    """Disable autocast for the block on ``device_type`` (a no-op for devices without autocast support).

    Args:
        device_type: ``"cuda"``, ``"cpu"`` or another torch device type string.
    """
    try:
        context = torch.autocast(device_type=device_type, enabled=False)
    except RuntimeError:
        yield
        return
    with context:
        yield


# ---------------------------------------------------------------------------
# Input shapes
# ---------------------------------------------------------------------------


def training_shapes(model_config: ModelConfig, train_config: TrainConfig) -> list[tuple[int, int]]:
    """Return every distinct ``(height, width)`` a training batch can have after multi-scale resizing.

    Args:
        model_config: Architecture configuration (resolution, patch size, windows).
        train_config: Training configuration (``multi_scale``, ``expanded_scales``, ``canvas_shapes``).

    Returns:
        Distinct shapes sorted by area, smallest first. Square training without multi-scale gives one shape.
    """
    patch_size = model_config.patch_size
    num_windows = model_config.num_windows
    multi_scale = train_config.multi_scale and not train_config.do_random_resize_via_padding
    shapes: set[tuple[int, int]] = set()
    if train_config.canvas_shapes:
        for canvas in train_config.canvas_shapes:
            shapes.add((int(canvas[0]), int(canvas[1])))
            if multi_scale:
                shapes.update(
                    (int(h), int(w))
                    for h, w in compute_multi_scale_shapes(
                        tuple(canvas), train_config.expanded_scales, patch_size, num_windows
                    )
                )
    elif multi_scale:
        scales = compute_multi_scale_scales(
            model_config.resolution, train_config.expanded_scales, patch_size, num_windows
        )
        shapes.update((int(scale), int(scale)) for scale in scales)
    else:
        shapes.add((model_config.resolution, model_config.resolution))
    return sorted(shapes, key=lambda shape: (shape[0] * shape[1], shape))


def collated_batch_shape(model_config: ModelConfig, train_config: TrainConfig) -> tuple[int, int]:
    """Return the largest ``(height, width)`` of a collated training batch as a DataLoader worker hands it over.

    Canvas training always collates at the canvas: multi-scale resizes the batch later, on the device. Square training
    hands over batches of up to the largest shape of :func:`training_shapes`.

    Args:
        model_config: Architecture configuration (resolution, patch size, windows).
        train_config: Training configuration (``multi_scale``, ``expanded_scales``, ``canvas_shapes``).

    Returns:
        The largest-area shape a worker returns.
    """
    if train_config.canvas_shapes:
        canvases = [(int(canvas[0]), int(canvas[1])) for canvas in train_config.canvas_shapes]
        return max(canvases, key=lambda shape: shape[0] * shape[1])
    return training_shapes(model_config, train_config)[-1]


def compile_shape_count(model_config: ModelConfig, train_config: TrainConfig) -> int:
    """Return how many distinct input shapes ``torch.compile`` with ``dynamic=False`` would have to specialise for."""
    return len(training_shapes(model_config, train_config))
