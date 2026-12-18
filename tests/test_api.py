"""FastAPI REST API integration tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from fer.api.app import create_app
from fer.config import EMOTION_LABELS, Settings
from fer.inference.pipeline import EmotionPredictor
from tests.conftest import make_png_bytes


def test_health_ready_info_and_index(real_cnn_predictor: EmotionPredictor) -> None:
    app = create_app(settings=Settings(max_upload_bytes=1024 * 1024), predictor=real_cnn_predictor)
    with TestClient(app) as client:
        html_res = client.get("/")
        assert html_res.status_code == 200
        assert "Facial Emotion Recognition Studio" in html_res.text

        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["model_loaded"] is True

        ready_res = client.get("/ready")
        assert ready_res.status_code == 200
        assert ready_res.json()["status"] == "ready"
        assert "X-Request-ID" in ready_res.headers
        assert "X-Process-Time-Ms" in ready_res.headers

        info_res = client.get("/api/v1/info")
        assert info_res.status_code == 200
        info = info_res.json()
        assert info["class_names"] == list(EMOTION_LABELS)
        assert info["input_shape"] == [48, 48, 1]


def test_predict_and_annotated_endpoints(real_cnn_predictor: EmotionPredictor) -> None:
    app = create_app(settings=Settings(max_upload_bytes=1024 * 1024), predictor=real_cnn_predictor)
    png_bytes = make_png_bytes(96, 96, (100, 140, 180))

    with TestClient(app) as client:
        # Blank synthetic square has no Haar face -> empty faces unless fallback is enabled
        res_no_face = client.post(
            "/api/v1/predict",
            files={"file": ("blank.png", png_bytes, "image/png")},
        )
        assert res_no_face.status_code == 200
        assert res_no_face.json()["faces_detected"] == 0

        res_fallback = client.post(
            "/api/v1/predict?fallback_full_image=true",
            files={"file": ("crop.png", png_bytes, "image/png")},
        )
        assert res_fallback.status_code == 200
        payload = res_fallback.json()
        assert payload["faces_detected"] == 1
        assert payload["used_full_frame_fallback"] is True
        assert payload["dominant_emotion"] in EMOTION_LABELS

        res_annotated = client.post(
            "/api/v1/predict/annotated?fallback_full_image=true",
            files={"file": ("crop.png", png_bytes, "image/png")},
        )
        assert res_annotated.status_code == 200
        assert res_annotated.headers["content-type"] == "image/jpeg"
        assert res_annotated.headers["X-Faces-Detected"] == "1"
        assert len(res_annotated.content) > 100


def test_predict_error_handling(real_cnn_predictor: EmotionPredictor) -> None:
    app = create_app(settings=Settings(max_upload_bytes=1024), predictor=real_cnn_predictor)
    with TestClient(app) as client:
        bad_mime = client.post(
            "/api/v1/predict",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_mime.status_code == 400

        corrupt = client.post(
            "/api/v1/predict",
            files={"file": ("bad.png", b"not-a-valid-png", "image/png")},
        )
        assert corrupt.status_code == 400

        oversized = client.post(
            "/api/v1/predict",
            files={"file": ("big.png", b"x" * 2048, "image/png")},
        )
        assert oversized.status_code == 413


def test_ready_returns_503_when_model_unloaded() -> None:
    app = create_app(settings=Settings(), predictor=None)
    # Bypass lifespan by calling route directly via manual TestClient without context
    client = TestClient(app)
    res = client.get("/ready")
    assert res.status_code == 503
