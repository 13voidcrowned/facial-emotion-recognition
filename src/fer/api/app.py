"""FastAPI application for Facial Emotion Recognition inference and dashboard UI."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from fer.api.schemas import (
    BoundingBoxResponse,
    FacePredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    ReadyResponse,
)
from fer.config import Settings, get_settings
from fer.inference.pipeline import EmotionPredictor, decode_image_bytes
from fer.inference.visualizer import annotate_frame

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    settings: Settings | None = None,
    predictor: EmotionPredictor | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if predictor is not None:
            application.state.predictor = predictor
        else:
            logger.info("Loading FER model from %s", cfg.resolved_model_path())
            application.state.predictor = EmotionPredictor.from_settings(cfg)
            logger.info(
                "FER model '%s' ready.",
                application.state.predictor.bundle.metadata.model_name,
            )
        yield

    application = FastAPI(
        title=cfg.api_title,
        version=cfg.api_version,
        description=(
            "Production-grade facial emotion recognition REST API powered by TensorFlow/Keras "
            "and OpenCV."
        ),
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.predictor = predictor

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_observability_headers(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    def _get_predictor(request: Request) -> EmotionPredictor:
        loaded: EmotionPredictor | None = getattr(request.app.state, "predictor", None)
        if loaded is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Emotion recognition model is not loaded yet.",
            )
        return loaded

    async def _read_and_decode_image(file: UploadFile):
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported content type '{file.content_type}'. Upload an image file.",
            )
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty.",
            )
        if len(raw_bytes) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Image size {len(raw_bytes)} bytes exceeds maximum limit of "
                    f"{cfg.max_upload_bytes} bytes."
                ),
            )
        try:
            return decode_image_bytes(raw_bytes)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to decode uploaded image payload.",
            ) from exc

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        loaded = getattr(request.app.state, "predictor", None) is not None
        return HealthResponse(status="ok", version=cfg.api_version, model_loaded=loaded)

    @application.get("/ready", response_model=ReadyResponse, tags=["system"])
    async def ready(request: Request) -> ReadyResponse:
        loaded = _get_predictor(request)
        meta = loaded.bundle.metadata
        return ReadyResponse(
            status="ready",
            model_name=meta.model_name,
            architecture=meta.architecture,
        )

    @application.get("/api/v1/info", response_model=ModelInfoResponse, tags=["model"])
    async def model_info(request: Request) -> ModelInfoResponse:
        meta = _get_predictor(request).bundle.metadata
        return ModelInfoResponse(
            model_name=meta.model_name,
            architecture=meta.architecture,
            version=meta.version,
            input_shape=meta.input_shape,
            color_mode=meta.color_mode,
            normalization=meta.normalization,
            class_names=meta.class_names,
            dataset=meta.dataset,
            metrics=meta.metrics,
            sha256=meta.sha256,
        )

    @application.post("/api/v1/predict", response_model=PredictResponse, tags=["inference"])
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Image file (JPEG, PNG, WEBP, or BMP)."),
        multi_face: bool = Query(default=True, description="Detect all faces or largest face."),
        fallback_full_image: bool = Query(
            default=False,
            description="Classify full frame when Haar cascade detects no face (e.g. 48x48 crops).",
        ),
    ) -> PredictResponse:
        loaded = _get_predictor(request)
        image_bgr = await _read_and_decode_image(file)
        analysis = loaded.analyze_image(
            image_bgr,
            multi_face=multi_face,
            fallback_full_image=fallback_full_image,
        )
        return PredictResponse(
            model_name=analysis.model_name,
            image_width=analysis.image_width,
            image_height=analysis.image_height,
            faces_detected=len(analysis.faces),
            dominant_emotion=analysis.dominant_emotion,
            used_full_frame_fallback=analysis.used_full_frame_fallback,
            latency_ms=analysis.latency_ms,
            faces=[
                FacePredictionResponse(
                    bbox=BoundingBoxResponse(**asdict(face.bbox)),
                    emotion=face.emotion,
                    confidence=face.confidence,
                    probabilities=face.probabilities,
                )
                for face in analysis.faces
            ],
        )

    @application.post("/api/v1/predict/annotated", tags=["inference"])
    async def predict_annotated(
        request: Request,
        file: UploadFile = File(..., description="Image file to annotate."),
        multi_face: bool = Query(default=True),
        fallback_full_image: bool = Query(default=False),
        show_bars: bool = Query(default=True),
    ) -> Response:
        loaded = _get_predictor(request)
        image_bgr = await _read_and_decode_image(file)
        analysis = loaded.analyze_image(
            image_bgr,
            multi_face=multi_face,
            fallback_full_image=fallback_full_image,
        )
        annotated = annotate_frame(image_bgr, analysis, show_bars=show_bars)
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to encode annotated image.",
            )
        return Response(
            content=encoded.tobytes(),
            media_type="image/jpeg",
            headers={
                "X-Faces-Detected": str(len(analysis.faces)),
                "X-Dominant-Emotion": analysis.dominant_emotion or "none",
                "X-Inference-Ms": str(analysis.latency_ms),
            },
        )

    return application


app = create_app()


def run() -> None:
    """Entrypoint for ``fer-api`` CLI script."""
    cfg = get_settings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    uvicorn.run("fer.api.app:app", host=cfg.host, port=cfg.port, reload=False)


if __name__ == "__main__":
    run()
