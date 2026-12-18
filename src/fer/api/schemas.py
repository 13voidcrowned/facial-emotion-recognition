"""Pydantic v2 response schemas for the Facial Emotion Recognition API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBoxResponse(BaseModel):
    """Face bounding box coordinates in pixels."""

    x: int
    y: int
    width: int
    height: int


class FacePredictionResponse(BaseModel):
    """Emotion prediction for a single detected face."""

    bbox: BoundingBoxResponse
    emotion: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    """JSON payload returned by ``POST /api/v1/predict``."""

    model_name: str
    image_width: int
    image_height: int
    faces_detected: int
    dominant_emotion: str | None
    used_full_frame_fallback: bool
    latency_ms: float
    faces: list[FacePredictionResponse]


class HealthResponse(BaseModel):
    """Service liveness response."""

    status: str
    version: str
    model_loaded: bool


class ReadyResponse(BaseModel):
    """Service readiness response."""

    status: str
    model_name: str | None
    architecture: str | None


class ModelInfoResponse(BaseModel):
    """Model metadata and benchmark summary."""

    model_name: str
    architecture: str
    version: str
    input_shape: tuple[int, int, int]
    color_mode: str
    normalization: str
    class_names: list[str]
    dataset: str
    metrics: dict[str, float]
    sha256: str | None
