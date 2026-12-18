"""Tests for configuration constants, dataset scanning, and leak-free splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fer.config import EMOTION_LABELS, Settings
from fer.data.datasets import (
    build_tf_dataset,
    compute_balanced_class_weights,
    create_stratified_splits,
    resolve_dataset_splits,
    scan_labeled_directory,
)


def test_emotion_labels_are_canonical_alphabetical() -> None:
    assert list(EMOTION_LABELS) == sorted(EMOTION_LABELS)
    assert len(EMOTION_LABELS) == 7
    assert EMOTION_LABELS == ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_model = tmp_path / "custom.keras"
    monkeypatch.setenv("FER_MODEL_PATH", str(custom_model))
    monkeypatch.setenv("FER_PORT", "9001")
    cfg = Settings(project_root=tmp_path)
    assert cfg.resolved_model_path() == custom_model
    assert cfg.port == 9001


def test_scan_and_stratified_split_zero_leakage(synthetic_dataset_dir: Path) -> None:
    train_split, val_split, test_split = resolve_dataset_splits(
        synthetic_dataset_dir, val_ratio=0.25, seed=123
    )

    train_paths = set(train_split.paths)
    val_paths = set(val_split.paths)
    test_paths = set(test_split.paths)

    assert len(train_split.paths) == 21
    assert len(val_split.paths) == 7
    assert len(test_split.paths) == 14
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    assert all(count == 1 for count in val_split.class_counts().values())


def test_resolve_dataset_splits_uses_explicit_val_dir(synthetic_dataset_dir: Path) -> None:
    val_dir = synthetic_dataset_dir / "val"
    for label in EMOTION_LABELS:
        cls_dir = val_dir / label
        cls_dir.mkdir(parents=True, exist_ok=True)
        src_img = next((synthetic_dataset_dir / "test" / label).iterdir())
        (cls_dir / f"val_{src_img.name}").write_bytes(src_img.read_bytes())

    train_split, val_split, _ = resolve_dataset_splits(synthetic_dataset_dir)
    assert len(train_split.paths) == 28
    assert len(val_split.paths) == 7


def test_scan_labeled_directory_rejects_missing_classes(tmp_path: Path) -> None:
    (tmp_path / "angry").mkdir()
    with pytest.raises(ValueError, match="Missing class subdirectories"):
        scan_labeled_directory(tmp_path)


def test_compute_balanced_class_weights() -> None:
    labels = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6]
    weights = compute_balanced_class_weights(labels)
    assert set(weights.keys()) == set(range(7))
    assert weights[1] > weights[0]


def test_build_tf_dataset_shapes_and_scaling(synthetic_dataset_dir: Path) -> None:
    split = scan_labeled_directory(synthetic_dataset_dir / "test")
    ds_unit = build_tf_dataset(
        split, image_size=(48, 48), color_mode="grayscale", batch_size=4, normalize_unit=True
    )
    images, labels = next(iter(ds_unit))
    assert tuple(images.shape) == (4, 48, 48, 1)
    assert tuple(labels.shape) == (4, 7)
    assert float(np.max(images.numpy())) <= 1.0

    ds_rgb = build_tf_dataset(
        split, image_size=(96, 96), color_mode="rgb", batch_size=4, normalize_unit=False
    )
    rgb_images, _ = next(iter(ds_rgb))
    assert tuple(rgb_images.shape) == (4, 96, 96, 3)


def test_create_stratified_splits_invalid_ratio(synthetic_dataset_dir: Path) -> None:
    split = scan_labeled_directory(synthetic_dataset_dir / "train")
    with pytest.raises(ValueError, match="val_ratio"):
        create_stratified_splits(split, val_ratio=1.0)
