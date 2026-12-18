"""Face detection, preprocessing, prediction smoothing, and frame annotation."""

from fer.inference.detector import BoundingBox, HaarFaceDetector, PredictionSmoother
from fer.inference.pipeline import (
    AnalysisResult,
    EmotionPredictor,
    FacePrediction,
    decode_image_bytes,
    preprocess_face,
)
from fer.inference.visualizer import annotate_frame

__all__ = [
    "AnalysisResult",
    "BoundingBox",
    "EmotionPredictor",
    "FacePrediction",
    "HaarFaceDetector",
    "PredictionSmoother",
    "annotate_frame",
    "decode_image_bytes",
    "preprocess_face",
]
