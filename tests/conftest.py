"""Shared pytest fixtures for Facial Emotion Recognition tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fer.config import EMOTION_LABELS, Settings, ensure_writable_keras_home
from fer.inference.pipeline import EmotionPredictor

ensure_writable_keras_home()

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_png_bytes(
    width: int = 96,
    height: int = 96,
    color: tuple[int, int, int] = (128, 128, 128),
) -> bytes:
    """Create valid RGB PNG bytes in memory."""
    arr = np.full((height, width, 3), color, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def real_cnn_predictor() -> EmotionPredictor:
    """Load the production CNN model bundle once per test session."""
    settings = Settings(
        project_root=PROJECT_ROOT,
        model_path=PROJECT_ROOT / "models" / "fer2013_cnn.keras",
        cascade_path=PROJECT_ROOT / "models" / "haarcascade_frontalface_default.xml",
    )
    return EmotionPredictor.from_settings(settings)


@pytest.fixture()
def synthetic_dataset_dir(tmp_path: Path) -> Path:
    """Create a tiny valid 7-class image dataset on disk with train/ and test/."""
    rng = np.random.default_rng(7)
    for split, count in (("train", 4), ("test", 2)):
        for label in EMOTION_LABELS:
            cls_dir = tmp_path / split / label
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                pixels = rng.integers(0, 255, size=(48, 48), dtype=np.uint8)
                Image.fromarray(pixels, mode="L").save(cls_dir / f"{label}_{idx}.png")
    return tmp_path
