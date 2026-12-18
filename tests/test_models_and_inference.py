"""Tests for architectures, model bundles, face detector, and inference pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fer.config import EMOTION_LABELS
from fer.inference.detector import BoundingBox, HaarFaceDetector, PredictionSmoother
from fer.inference.pipeline import EmotionPredictor, decode_image_bytes, preprocess_face
from fer.inference.visualizer import annotate_frame
from fer.models.architectures import build_emotion_cnn, build_mobilenetv2_classifier
from fer.models.registry import ModelMetadata, load_model_bundle, save_model_bundle
from tests.conftest import make_png_bytes


def test_model_builders_shapes() -> None:
    cnn = build_emotion_cnn()
    assert tuple(cnn.input_shape) == (None, 48, 48, 1)
    assert tuple(cnn.output_shape) == (None, 7)
    assert cnn.count_params() == 2_732_807

    mnv2 = build_mobilenetv2_classifier(weights=None, trainable_backbone_layers=10)
    assert tuple(mnv2.input_shape) == (None, 96, 96, 3)
    assert tuple(mnv2.output_shape) == (None, 7)


def test_save_and_load_model_bundle_roundtrip(tmp_path: Path) -> None:
    cnn = build_emotion_cnn()
    meta = ModelMetadata(model_name="unit-test-cnn")
    model_path, meta_path = save_model_bundle(cnn, tmp_path / "cnn.keras", meta)

    assert model_path.exists()
    assert meta_path.exists()

    loaded = load_model_bundle(model_path)
    assert loaded.metadata.model_name == "unit-test-cnn"
    assert loaded.metadata.sha256 is not None
    assert loaded.metadata.class_names == list(EMOTION_LABELS)


def test_load_model_bundle_class_count_mismatch(tmp_path: Path) -> None:
    cnn = build_emotion_cnn()
    bad_meta = ModelMetadata(model_name="bad", class_names=["only_one"])
    model_path, _ = save_model_bundle(cnn, tmp_path / "bad.keras", bad_meta)

    with pytest.raises(ValueError, match="does not match model output dimension"):
        load_model_bundle(model_path)


def test_bounding_box_crop_clamping() -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    box = BoundingBox(x=0, y=0, width=40, height=40)
    cropped = box.crop(img, padding_ratio=0.25)
    assert cropped.shape == (50, 50, 3)

    invalid = BoundingBox(x=200, y=200, width=10, height=10)
    with pytest.raises(ValueError, match="Invalid empty crop"):
        invalid.crop(img)


def test_haar_detector_validation(project_root: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        HaarFaceDetector(tmp_path / "missing.xml")

    bad_xml = tmp_path / "corrupt.xml"
    bad_xml.write_text("<not-valid-cascade/>", encoding="utf-8")
    with pytest.raises(RuntimeError):
        HaarFaceDetector(bad_xml)

    detector = HaarFaceDetector(project_root / "models" / "haarcascade_frontalface_default.xml")
    assert detector.detect(np.zeros((120, 120, 3), dtype=np.uint8)) == []


def test_prediction_smoother_and_reset() -> None:
    smoother = PredictionSmoother(window_size=3)
    p1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    p2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    assert np.allclose(smoother.update(p1), p1)
    assert np.allclose(smoother.update(p2), np.array([0.5, 0.5, 0, 0, 0, 0, 0], dtype=np.float32))
    assert len(smoother) == 2

    smoother.reset()
    assert len(smoother) == 0


def test_preprocess_and_decode_image_bytes() -> None:
    raw = make_png_bytes(64, 64, (255, 0, 0))
    bgr = decode_image_bytes(raw)
    assert bgr.shape == (64, 64, 3)

    gray_tensor = preprocess_face(bgr, (48, 48, 1), "grayscale", "unit_scale")
    assert gray_tensor.shape == (48, 48, 1)
    assert 0.0 <= float(gray_tensor.min()) <= float(gray_tensor.max()) <= 1.0

    rgb_tensor = preprocess_face(bgr, (96, 96, 3), "rgb", "embedded")
    assert rgb_tensor.shape == (96, 96, 3)
    assert float(rgb_tensor[:, :, 0].mean()) == pytest.approx(255.0, abs=1.0)

    with pytest.raises(ValueError):
        decode_image_bytes(b"not-an-image")


def test_real_cnn_and_mobilenet_bundles_inference(
    project_root: Path, real_cnn_predictor: EmotionPredictor
) -> None:
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    result = real_cnn_predictor.analyze_image(frame, fallback_full_image=True)
    assert result.used_full_frame_fallback is True
    assert len(result.faces) == 1
    assert result.dominant_emotion in EMOTION_LABELS
    assert sum(result.faces[0].probabilities.values()) == pytest.approx(1.0, abs=1e-3)

    annotated = annotate_frame(frame, result, show_bars=True, fps=30.0)
    assert annotated.shape == frame.shape

    mnv2_path = project_root / "models" / "fer2013_mobilenetv2.keras"
    mnv2_bundle = load_model_bundle(mnv2_path)
    mnv2_predictor = EmotionPredictor(
        bundle=mnv2_bundle,
        detector=real_cnn_predictor.detector,
    )
    mnv2_result = mnv2_predictor.analyze_image(frame, fallback_full_image=True)
    assert mnv2_result.dominant_emotion in EMOTION_LABELS
    assert sum(mnv2_result.faces[0].probabilities.values()) == pytest.approx(1.0, abs=1e-3)
