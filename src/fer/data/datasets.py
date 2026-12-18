"""Dataset loading, deterministic label mapping, and leak-free stratified splits."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from fer.config import EMOTION_LABELS, ensure_writable_keras_home

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class DatasetSplit:
    """In-memory file paths and integer labels for one dataset partition."""

    paths: list[str]
    labels: list[int]
    class_names: tuple[str, ...]

    def class_counts(self) -> dict[str, int]:
        """Return per-class sample counts ordered by ``class_names``."""
        counts = Counter(self.labels)
        return {name: counts.get(idx, 0) for idx, name in enumerate(self.class_names)}


def scan_labeled_directory(
    directory: str | Path,
    class_names: tuple[str, ...] = EMOTION_LABELS,
) -> DatasetSplit:
    """Scan a class-organized directory deterministically using explicit ``class_names``."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Dataset split directory does not exist: {root}")

    missing = [cls for cls in class_names if not (root / cls).is_dir()]
    if missing:
        raise ValueError(f"Missing class subdirectories in {root}: {missing}")

    paths: list[str] = []
    labels: list[int] = []
    for class_idx, class_name in enumerate(class_names):
        class_dir = root / class_name
        files = sorted(
            p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for file_path in files:
            paths.append(str(file_path))
            labels.append(class_idx)

    if not paths:
        raise ValueError(f"No supported image files found under {root}")

    return DatasetSplit(paths=paths, labels=labels, class_names=class_names)


def create_stratified_splits(
    split: DatasetSplit,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[DatasetSplit, DatasetSplit]:
    """Split ``split`` into disjoint stratified train and validation partitions (zero leakage)."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1); got {val_ratio}")

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        split.paths,
        split.labels,
        test_size=val_ratio,
        stratify=split.labels,
        random_state=seed,
    )
    return (
        DatasetSplit(paths=train_paths, labels=train_labels, class_names=split.class_names),
        DatasetSplit(paths=val_paths, labels=val_labels, class_names=split.class_names),
    )


def resolve_dataset_splits(
    dataset_dir: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
    class_names: tuple[str, ...] = EMOTION_LABELS,
) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
    """Load ``train``, ``val``, and ``test`` splits from FER2013 or Balanced RAF-DB layouts."""
    root = Path(dataset_dir)
    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    full_train = scan_labeled_directory(train_dir, class_names=class_names)
    test_split = scan_labeled_directory(test_dir, class_names=class_names)

    if val_dir.is_dir():
        train_split = full_train
        val_split = scan_labeled_directory(val_dir, class_names=class_names)
    else:
        train_split, val_split = create_stratified_splits(
            full_train, val_ratio=val_ratio, seed=seed
        )

    return train_split, val_split, test_split


def compute_balanced_class_weights(
    labels: list[int],
    num_classes: int = len(EMOTION_LABELS),
) -> dict[int, float]:
    """Compute balanced per-class loss weights for imbalanced emotion datasets."""
    arr = np.asarray(labels, dtype=np.int64)
    present_classes = np.unique(arr)
    weights = compute_class_weight(class_weight="balanced", classes=present_classes, y=arr)
    weight_map = {int(cls): float(w) for cls, w in zip(present_classes, weights, strict=True)}
    for idx in range(num_classes):
        weight_map.setdefault(idx, 1.0)
    return weight_map


def build_tf_dataset(
    split: DatasetSplit,
    image_size: tuple[int, int] = (48, 48),
    color_mode: Literal["grayscale", "rgb"] = "grayscale",
    batch_size: int = 64,
    normalize_unit: bool = True,
    shuffle: bool = False,
    seed: int = 42,
    augment: bool = False,
):
    """Create a ``tf.data.Dataset`` yielding ``(image_tensor, one_hot_label)`` batches."""
    ensure_writable_keras_home()
    import tensorflow as tf

    channels = 1 if color_mode == "grayscale" else 3
    num_classes = len(split.class_names)

    path_ds = tf.data.Dataset.from_tensor_slices((split.paths, split.labels))
    if shuffle:
        path_ds = path_ds.shuffle(
            buffer_size=len(split.paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def _load_image(path_tensor, label_tensor):
        raw = tf.io.read_file(path_tensor)
        img = tf.io.decode_image(raw, channels=channels, expand_animations=False)
        img.set_shape([None, None, channels])
        img = tf.image.resize(img, image_size, method=tf.image.ResizeMethod.BILINEAR)
        img = tf.cast(img, tf.float32)
        if normalize_unit:
            img = img / 255.0
        one_hot = tf.one_hot(label_tensor, depth=num_classes)
        return img, one_hot

    ds = path_ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        aug_layer = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.RandomZoom(0.1),
            ]
        )

        def _apply_aug(img, label):
            return aug_layer(img, training=True), label

        ds = ds.batch(batch_size).map(_apply_aug, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.batch(batch_size)

    return ds.prefetch(tf.data.AUTOTUNE)
