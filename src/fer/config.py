"""Central configuration and constants for Facial Emotion Recognition."""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Canonical alphabetical order matching directory-based Keras dataset loading
# (FER2013 and Balanced RAF-DB directory names).
EMOTION_LABELS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

# Historical FER2013 CSV index order kept only for documentation and diagnostics.
LEGACY_FER_CSV_LABELS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)

EMOTION_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "angry": (48, 59, 255),
    "disgust": (84, 196, 67),
    "fear": (214, 92, 168),
    "happy": (45, 212, 255),
    "neutral": (220, 224, 230),
    "sad": (245, 130, 56),
    "surprise": (0, 165, 255),
}

EMOTION_COLORS_HEX: dict[str, str] = {
    "angry": "#ff3b30",
    "disgust": "#43c454",
    "fear": "#a85cd6",
    "happy": "#ffd42d",
    "neutral": "#e6e0dc",
    "sad": "#3882f5",
    "surprise": "#ffa500",
}


def ensure_writable_keras_home() -> Path:
    """Ensure ``KERAS_HOME`` points to a writable directory before importing TensorFlow/Keras."""
    existing = os.environ.get("KERAS_HOME")
    if existing:
        path = Path(existing)
        path.mkdir(parents=True, exist_ok=True)
        return path

    default_home = Path.home() / ".keras"
    try:
        default_home.mkdir(parents=True, exist_ok=True)
        probe = default_home / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return default_home
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "fer_keras_home"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(fallback)
        return fallback


def _default_project_root() -> Path:
    """Resolve repository root whether running from source checkout or installed wheel."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "models").exists() or (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd()


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables (``FER_*``) and ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="FER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=_default_project_root)
    model_path: Path | None = None
    cascade_path: Path | None = None
    dataset_dir: Path | None = None

    face_scale_factor: float = Field(default=1.2, gt=1.0)
    face_min_neighbors: int = Field(default=5, ge=1)
    face_min_size: int = Field(default=48, ge=16)
    face_padding_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    smooth_window: int = Field(default=8, ge=1, le=60)

    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    api_title: str = "Facial Emotion Recognition API"
    api_version: str = "1.0.0"

    def resolved_model_path(self) -> Path:
        """Return the configured model path or default ``models/fer2013_cnn.keras``."""
        if self.model_path is not None:
            return self.model_path
        preferred = self.project_root / "models" / "fer2013_cnn.keras"
        if preferred.exists():
            return preferred
        return self.project_root / "fer2013_live_ready.h5"

    def resolved_cascade_path(self) -> Path:
        """Return the configured Haar cascade XML path with OpenCV bundled fallback."""
        if self.cascade_path is not None:
            return self.cascade_path
        local_models = self.project_root / "models" / "haarcascade_frontalface_default.xml"
        if local_models.exists():
            return local_models
        root_legacy = self.project_root / "haarcascade_frontalface_default.xml"
        if root_legacy.exists():
            return root_legacy
        import cv2

        return Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"

    def resolved_dataset_dir(self) -> Path:
        """Return the configured dataset directory or default ``FER2013``."""
        if self.dataset_dir is not None:
            return self.dataset_dir
        return self.project_root / "FER2013"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
