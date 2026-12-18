"""End-to-end emotion inference pipeline."""

from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from fer.config import Settings, get_settings
from fer.inference.detector import BoundingBox, HaarFaceDetector, PredictionSmoother
from fer.models.registry import LoadedModelBundle, load_model_bundle


@dataclass(frozen=True)
class FacePrediction:
    """Emotion prediction for a single detected face region."""

    bbox: BoundingBox
    emotion: str
    confidence: float
    probabilities: dict[str, float]


@dataclass(frozen=True)
class AnalysisResult:
    """Complete frame or image analysis output."""

    image_width: int
    image_height: int
    faces: list[FacePrediction]
    dominant_emotion: str | None
    latency_ms: float
    model_name: str
    used_full_frame_fallback: bool = False


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes (JPEG/PNG/WEBP/BMP) into a BGR ``np.ndarray``."""
    if not raw_bytes:
        raise ValueError("Empty image payload")

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is not None and decoded.size > 0:
        return decoded

    # Pillow fallback handles additional modes (e.g. palette PNG, grayscale, RGBA).
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            rgb = pil_img.convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Unable to decode image bytes") from exc


def preprocess_face(
    face_image: np.ndarray,
    input_shape: tuple[int, int, int],
    color_mode: Literal["grayscale", "rgb"],
    normalization: Literal["unit_scale", "embedded"],
) -> np.ndarray:
    """Convert a BGR or grayscale face crop into a single model input tensor ``(H, W, C)``."""
    if face_image is None or face_image.size == 0:
        raise ValueError("Cannot preprocess an empty image")

    target_h, target_w, expected_channels = input_shape

    if color_mode == "grayscale":
        converted = (
            cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            if face_image.ndim == 3
            else face_image
        )
    else:
        if face_image.ndim == 2:
            converted = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)
        else:
            converted = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

    src_h, src_w = converted.shape[:2]
    interpolation = (
        cv2.INTER_AREA if (src_h > target_h or src_w > target_w) else cv2.INTER_LINEAR
    )
    resized = cv2.resize(converted, (target_w, target_h), interpolation=interpolation)

    tensor = resized.astype(np.float32)
    if normalization == "unit_scale":
        tensor /= 255.0

    if expected_channels == 1 and tensor.ndim == 2:
        tensor = np.expand_dims(tensor, axis=-1)

    return tensor


class EmotionPredictor:
    """Thread-safe facial emotion inference engine."""

    def __init__(
        self,
        bundle: LoadedModelBundle,
        detector: HaarFaceDetector,
        face_padding_ratio: float = 0.05,
    ) -> None:
        self.bundle = bundle
        self.detector = detector
        self.face_padding_ratio = face_padding_ratio
        self._lock = threading.Lock()

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        model_path: str | Path | None = None,
        cascade_path: str | Path | None = None,
    ) -> EmotionPredictor:
        """Instantiate predictor from ``Settings`` and optional CLI/API overrides."""
        cfg = settings or get_settings()
        resolved_model = Path(model_path) if model_path is not None else cfg.resolved_model_path()
        resolved_cascade = (
            Path(cascade_path) if cascade_path is not None else cfg.resolved_cascade_path()
        )
        bundle = load_model_bundle(resolved_model)
        detector = HaarFaceDetector(
            cascade_path=resolved_cascade,
            scale_factor=cfg.face_scale_factor,
            min_neighbors=cfg.face_min_neighbors,
            min_size=cfg.face_min_size,
        )
        return cls(
            bundle=bundle,
            detector=detector,
            face_padding_ratio=cfg.face_padding_ratio,
        )

    def predict_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        """Run batched inference over raw BGR or grayscale face crops."""
        if not crops:
            return np.empty((0, len(self.bundle.metadata.class_names)), dtype=np.float32)

        meta = self.bundle.metadata
        batch = np.stack(
            [
                preprocess_face(
                    crop,
                    input_shape=meta.input_shape,
                    color_mode=meta.color_mode,
                    normalization=meta.normalization,
                )
                for crop in crops
            ],
            axis=0,
        )
        with self._lock:
            outputs = self.bundle.model(batch, training=False)
            probs = outputs.numpy() if hasattr(outputs, "numpy") else np.asarray(outputs)
        return np.asarray(probs, dtype=np.float32)

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        multi_face: bool = True,
        fallback_full_image: bool = False,
        smoother: PredictionSmoother | None = None,
    ) -> AnalysisResult:
        """Detect faces in ``image_bgr`` and classify facial emotions."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty")

        started = time.perf_counter()
        img_h, img_w = image_bgr.shape[:2]
        boxes = self.detector.detect(image_bgr)
        used_fallback = False

        if not boxes:
            if fallback_full_image:
                boxes = [BoundingBox(x=0, y=0, width=img_w, height=img_h)]
                used_fallback = True
            else:
                if smoother is not None:
                    smoother.reset()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return AnalysisResult(
                    image_width=img_w,
                    image_height=img_h,
                    faces=[],
                    dominant_emotion=None,
                    latency_ms=round(elapsed_ms, 2),
                    model_name=self.bundle.metadata.model_name,
                    used_full_frame_fallback=False,
                )

        if not multi_face:
            boxes = [boxes[0]]

        pad = 0.0 if used_fallback else self.face_padding_ratio
        crops = [box.crop(image_bgr, padding_ratio=pad) for box in boxes]
        raw_probs = self.predict_crops(crops)

        class_names = self.bundle.metadata.class_names
        predictions: list[FacePrediction] = []
        for idx, (box, probs) in enumerate(zip(boxes, raw_probs, strict=True)):
            effective_probs = (
                smoother.update(probs) if (smoother is not None and idx == 0) else probs
            )
            best_idx = int(np.argmax(effective_probs))
            prob_map = {
                label: round(float(effective_probs[i]), 6)
                for i, label in enumerate(class_names)
            }
            predictions.append(
                FacePrediction(
                    bbox=box,
                    emotion=class_names[best_idx],
                    confidence=round(float(effective_probs[best_idx]), 6),
                    probabilities=prob_map,
                )
            )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return AnalysisResult(
            image_width=img_w,
            image_height=img_h,
            faces=predictions,
            dominant_emotion=predictions[0].emotion if predictions else None,
            latency_ms=round(elapsed_ms, 2),
            model_name=self.bundle.metadata.model_name,
            used_full_frame_fallback=used_fallback,
        )
