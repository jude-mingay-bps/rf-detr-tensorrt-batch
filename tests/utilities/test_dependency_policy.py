# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Dependency policy: the differently licensed ``albumentationsx`` successor must never enter the dependency set."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN = re.compile(r"albumentations[-_.]?x\b", re.IGNORECASE)
_DEPENDENCY_FILES = ("pyproject.toml", "uv.lock", "poetry.lock", "requirements.txt", "requirements-lock.txt")


class TestForbiddenAlbumentationsX:
    """albumentationsx is a successor of albumentations under a different licence."""

    @pytest.mark.parametrize("name", _DEPENDENCY_FILES)
    def test_dependency_file_does_not_mention_albumentationsx(self, name: str) -> None:
        path = _REPO_ROOT / name
        if not path.exists():
            pytest.skip(f"{name} is not present in this checkout")
        assert not _FORBIDDEN.search(path.read_text(encoding="utf-8")), f"{name} must not contain albumentationsx"

    def test_pattern_detects_the_forbidden_names(self) -> None:
        for spelling in ("albumentationsx", "albumentations-x", "AlbumentationsX==2.0.16", 'name = "albumentationsx"'):
            assert _FORBIDDEN.search(spelling), spelling
        assert not _FORBIDDEN.search('"albumentations>=1.4.24,<3.0.0"')
