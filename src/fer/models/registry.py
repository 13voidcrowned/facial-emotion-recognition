"""Model serialization, metadata sidecar tracking, and validated loading."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from fer.config import EMOTION_LABELS, ensure_writable_keras_home


class ModelMetadata(BaseModel):
    """Structured metadata sidecar describing a trained FER model artifact."""

    model_name: str
    architecture: Literal["cnn", "mobilenetv2", "custom"] = "cnn"
    version: str = "1.0.0"
    input_shape: tuple[int, int, int] = (48, 48, 1)
    color_mode: Literal["grayscale", "rgb"] = "grayscale"
    normalization: Literal["unit_scale", "embedded"] = "unit_scale"
    class_names: list[str] = Field(default_factory=lambda: list(EMOTION_LABELS))
    dataset: str = "FER2013"
    metrics: dict[str, float] = Field(default_factory=dict)
    source_artifact: str | None = None
    sha256: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class LoadedModelBundle:
    """Loaded Keras model paired with validated preprocessing and label metadata."""

    model: Any
    metadata: ModelMetadata
    model_path: Path


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_path_for(model_path: Path) -> Path:
    """Return canonical sidecar JSON metadata path for a model file."""
    return model_path.with_suffix(".metadata.json")


def save_model_bundle(
    model: Any,
    output_path: str | Path,
    metadata: ModelMetadata,
) -> tuple[Path, Path]:
    """Save an inference-only Keras model and its JSON metadata sidecar."""
    ensure_writable_keras_home()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".h5":
        model.save(target, include_optimizer=False)
    else:
        model.save(target)

    enriched = metadata.model_copy(
        update={
            "sha256": compute_sha256(target),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    meta_file = metadata_path_for(target)
    meta_file.write_text(enriched.model_dump_json(indent=2), encoding="utf-8")
    return target, meta_file


def _infer_metadata(model: Any, model_path: Path) -> ModelMetadata:
    input_shape = tuple(int(dim) for dim in model.input_shape[1:])
    channels = input_shape[-1] if len(input_shape) == 3 else 1
    has_embedded_rescaling = any(
        "rescal" in layer.name.lower() or "mobilenet" in layer.name.lower()
        for layer in model.layers
    )
    architecture: Literal["cnn", "mobilenetv2", "custom"] = (
        "mobilenetv2"
        if any("mobilenet" in layer.name.lower() for layer in model.layers)
        else "cnn"
    )
    return ModelMetadata(
        model_name=model_path.stem,
        architecture=architecture,
        input_shape=input_shape,  # type: ignore[arg-type]
        color_mode="rgb" if channels == 3 else "grayscale",
        normalization="embedded" if has_embedded_rescaling else "unit_scale",
        class_names=list(EMOTION_LABELS),
    )


def load_model_bundle(model_path: str | Path) -> LoadedModelBundle:
    """Load a Keras ``.keras`` or ``.h5`` model and validate its sidecar metadata."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    ensure_writable_keras_home()
    import tensorflow as tf

    model = tf.keras.models.load_model(path, compile=False)

    meta_file = metadata_path_for(path)
    if meta_file.exists():
        raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        metadata = ModelMetadata.model_validate(raw_meta)
    else:
        metadata = _infer_metadata(model, path)

    output_dim = int(model.output_shape[-1])
    if len(metadata.class_names) != output_dim:
        raise ValueError(
            f"Metadata class count ({len(metadata.class_names)}) does not match "
            f"model output dimension ({output_dim}) for {path}"
        )

    return LoadedModelBundle(model=model, metadata=metadata, model_path=path)
