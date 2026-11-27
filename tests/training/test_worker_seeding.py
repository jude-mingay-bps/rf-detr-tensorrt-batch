# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Albumentations pipelines are reseeded per DataLoader worker from the run seed."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from rfdetr.training.module_data import GradAccumAlignedDataset, _reseed_albumentations, _worker_init_fn

alb = pytest.importorskip("albumentations")


class _AugmentedDataset(Dataset):
    """Returns the mean of a constant image after a random brightness shift, so the value exposes the RNG stream."""

    def __init__(self) -> None:
        self._transforms = alb.Compose([alb.RandomBrightnessContrast(brightness_limit=0.5, contrast_limit=0.0, p=1.0)])

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> torch.Tensor:
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        return torch.tensor(float(self._transforms(image=image)["image"].mean()))


def _stream(seed: int, workers: int = 2) -> list[float]:
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        _AugmentedDataset(), batch_size=1, num_workers=workers, worker_init_fn=_worker_init_fn, generator=generator
    )
    return [float(batch) for batch in loader]


class TestReseedAlbumentations:
    def test_finds_compose_inside_wrapped_dataset(self) -> None:
        wrapped = GradAccumAlignedDataset(_AugmentedDataset(), effective_batch_size=2)
        assert _reseed_albumentations(wrapped, 123) == 1

    def test_same_seed_gives_same_stream(self) -> None:
        dataset = _AugmentedDataset()
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        _reseed_albumentations(dataset, 7)
        first = [dataset._transforms(image=image)["image"].mean() for _ in range(4)]
        _reseed_albumentations(dataset, 7)
        second = [dataset._transforms(image=image)["image"].mean() for _ in range(4)]
        assert first == second

    def test_different_seeds_give_different_streams(self) -> None:
        dataset = _AugmentedDataset()
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        _reseed_albumentations(dataset, 1)
        first = [dataset._transforms(image=image)["image"].mean() for _ in range(4)]
        _reseed_albumentations(dataset, 2)
        assert first != [dataset._transforms(image=image)["image"].mean() for _ in range(4)]

    def test_object_without_transforms_is_left_alone(self) -> None:
        assert _reseed_albumentations(object(), 1) == 0

    def test_consecutive_worker_seeds_share_no_pipeline_seed(self) -> None:
        """PyTorch gives workers consecutive seeds; no pipeline of one worker may get a seed of the next worker."""
        seeds_per_worker = []
        for worker_seed in (1000, 1001, 1002):
            pipelines = [_RecordingCompose() for _ in range(4)]
            assert _reseed_albumentations(pipelines, worker_seed) == 4
            seeds_per_worker.append([pipeline.seed for pipeline in pipelines])
        flat = [seed for seeds in seeds_per_worker for seed in seeds]
        assert len(set(flat)) == len(flat)


class _RecordingCompose:
    """Stands in for an Albumentations ``Compose``: records the seed it is given."""

    transforms: tuple = ()

    def __init__(self) -> None:
        self.seed: int | None = None

    def set_random_seed(self, seed: int) -> None:
        self.seed = seed


class TestWorkerStreams:
    """With real DataLoader workers the stream follows the run seed, and workers do not repeat each other."""

    def test_same_run_seed_reproduces_the_stream(self) -> None:
        assert _stream(5) == _stream(5)

    def test_different_run_seed_changes_the_stream(self) -> None:
        assert _stream(5) != _stream(6)

    def test_workers_do_not_replay_the_same_stream(self) -> None:
        values = _stream(5, workers=2)
        # Batches alternate between the two workers: indices 0,2,4,6 from worker 0 and 1,3,5,7 from worker 1.
        assert values[0::2] != values[1::2]
