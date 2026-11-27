# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CPU smoke tests for canvas training on a tiny hand-made COCO dataset (no weights, no downloads)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pytorch_lightning import Trainer

from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule

pytest.importorskip("albumentations")

CANVASES = [(128, 192), (192, 128)]
# (height, width) of the images; landscape ones route to the first canvas, portrait ones to the second.
IMAGE_SIZES = [(100, 190), (96, 160), (120, 200), (190, 100), (200, 130), (180, 110)]


def _write_split(split_dir: Path, sizes: list[tuple[int, int]]) -> None:
    """Write a tiny COCO split with one box per image into ``split_dir``.

    Examples:
        >>> import tempfile
        >>> directory = Path(tempfile.mkdtemp())
        >>> _write_split(directory, [(20, 30)])
        >>> (directory / "_annotations.coco.json").exists()
        True
    """
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    images, annotations = [], []
    for index, (height, width) in enumerate(sizes):
        name = f"img{index}.jpg"
        Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8)).save(split_dir / name)
        images.append({"id": index, "file_name": name, "height": height, "width": width})
        annotations.append(
            {
                "id": index,
                "image_id": index,
                "category_id": 1,
                "bbox": [width * 0.25, height * 0.25, width * 0.5, height * 0.5],
                "area": width * height * 0.25,
                "iscrowd": 0,
            }
        )
    categories = [{"id": 0, "name": "parent"}, {"id": 1, "name": "thing", "supercategory": "parent"}]
    (split_dir / "_annotations.coco.json").write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories})
    )


@pytest.fixture
def tiny_dataset(tmp_path):
    """Return the root of a tiny Roboflow-layout COCO dataset (train, valid, test)."""
    for split in ("train", "valid", "test"):
        _write_split(tmp_path / "dataset" / split, IMAGE_SIZES)
    return tmp_path / "dataset"


def _configs(tmp_path, dataset_dir, **overrides):
    model_config = RFDETRNanoConfig(pretrain_weights=None, device="cpu", num_classes=1)
    defaults = dict(
        dataset_dir=str(dataset_dir),
        output_dir=str(tmp_path / "output"),
        dataset_file="roboflow",
        epochs=1,
        batch_size=2,
        multi_scale=False,
        expanded_scales=False,
        grad_accum_steps=1,
        num_workers=0,
        tensorboard=False,
        use_ema=False,
        canvas_shapes=CANVASES,
        aug_config={},
        scale_jitter=True,
    )
    defaults.update(overrides)
    return model_config, TrainConfig(**defaults)


class TestCanvasDataModule:
    """Real dataset builders plus the batch sampler give one canvas per batch."""

    def test_train_and_val_batches_have_canvas_shapes(self, tmp_path, tiny_dataset):
        model_config, train_config = _configs(tmp_path, tiny_dataset)
        data_module = RFDETRDataModule(model_config, train_config)
        data_module.setup("fit")
        for loader in (data_module.train_dataloader(), data_module.val_dataloader()):
            seen = set()
            for samples, targets in loader:
                shape = tuple(samples.tensors.shape[-2:])
                assert shape in CANVASES
                assert not samples.mask.any()
                assert {int(t["canvas_index"]) for t in targets} == {CANVASES.index(shape)}
                seen.add(shape)
            assert seen == set(CANVASES)

    def test_val_covers_every_image_once(self, tmp_path, tiny_dataset):
        model_config, train_config = _configs(tmp_path, tiny_dataset)
        data_module = RFDETRDataModule(model_config, train_config)
        data_module.setup("fit")
        image_ids = sorted(int(t["image_id"]) for _, targets in data_module.val_dataloader() for t in targets)
        assert image_ids == list(range(len(IMAGE_SIZES)))

    def test_multi_scale_dataset_yields_the_canvas(self, tmp_path, tiny_dataset):
        """With multi-scale on the dataset still fits to the canvas; the per-step resize is the model module's."""
        model_config, train_config = _configs(tmp_path, tiny_dataset, multi_scale=True, expanded_scales=True)
        data_module = RFDETRDataModule(model_config, train_config)
        data_module.setup("fit")
        samples, targets = next(iter(data_module.train_dataloader()))
        canvas = tuple(train_config.canvas_shapes[int(targets[0]["canvas_index"].item())])
        assert tuple(samples.tensors.shape[-2:]) == canvas

    def test_unsupported_torchvision_backend_is_rejected_at_setup(self, tmp_path, tiny_dataset):
        model_config, train_config = _configs(tmp_path, tiny_dataset)
        data_module = RFDETRDataModule(model_config, train_config)
        with pytest.MonkeyPatch.context() as patch:
            from rfdetr.config import AugmentationBackend

            patch.setattr(AugmentationBackend, "_is_available", lambda self: self is AugmentationBackend.TV)
            with pytest.raises(ValueError, match="Albumentations"):
                data_module.setup("fit")


class TestCanvasFitSmoke:
    """A few real optimiser steps and a validation pass on CPU with a from-scratch model."""

    @pytest.mark.timeout(600)
    def test_fit_runs_and_logs_finite_loss(self, tmp_path, tiny_dataset):
        model_config, train_config = _configs(tmp_path, tiny_dataset)
        module = RFDETRModelModule(model_config, train_config)
        data_module = RFDETRDataModule(model_config, train_config)
        trainer = Trainer(
            fast_dev_run=2,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
        )
        trainer.fit(module, data_module)
        assert torch.isfinite(torch.as_tensor(float(trainer.callback_metrics["train/loss"])))
