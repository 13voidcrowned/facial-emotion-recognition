"""Face detection and temporal prediction smoothing utilities."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned pixel bounding box in image coordinates."""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def crop(self, image: np.ndarray, padding_ratio: float = 0.0) -> np.ndarray:
        """Crop this bounding box from ``image`` with optional margin clamped to image bounds."""
        img_h, img_w = image.shape[:2]
        pad_x = int(round(self.width * padding_ratio))
        pad_y = int(round(self.height * padding_ratio))

        x1 = max(0, self.x - pad_x)
        y1 = max(0, self.y - pad_y)
        x2 = min(img_w, self.x + self.width + pad_x)
        y2 = min(img_h, self.y + self.height + pad_y)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid empty crop region ({x1}:{x2}, {y1}:{y2}) for box {self}")
        return image[y1:y2, x1:x2]


class HaarFaceDetector:
    """OpenCV Haar cascade frontal face detector."""

    def __init__(
        self,
        cascade_path: str | Path,
        scale_factor: float = 1.2,
        min_neighbors: int = 5,
        min_size: int = 48,
    ) -> None:
        self.cascade_path = Path(cascade_path)
        if not self.cascade_path.exists():
            raise FileNotFoundError(f"Haar cascade XML not found: {self.cascade_path}")

        try:
            self._classifier = cv2.CascadeClassifier(str(self.cascade_path))
        except (cv2.error, SystemError) as exc:
            raise RuntimeError(f"Failed to load Haar cascade from: {self.cascade_path}") from exc
        if self._classifier.empty():
            raise RuntimeError(f"Failed to load Haar cascade from: {self.cascade_path}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        """Detect faces in a BGR or grayscale frame, sorted largest area first."""
        if image is None or image.size == 0:
            return []

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        effective_min = min(self.min_size, gray.shape[0], gray.shape[1])
        if effective_min < 12:
            return []

        raw_faces = self._classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(effective_min, effective_min),
        )
        if len(raw_faces) == 0:
            return []

        boxes = [
            BoundingBox(x=int(x), y=int(y), width=int(w), height=int(h))
            for x, y, w, h in raw_faces
        ]
        boxes.sort(key=lambda box: box.area, reverse=True)
        return boxes


class PredictionSmoother:
    """Sliding-window probability smoother that resets when faces leave the frame."""

    def __init__(self, window_size: int = 8) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self._history: deque[np.ndarray] = deque(maxlen=window_size)

    def update(self, probabilities: np.ndarray) -> np.ndarray:
        """Append a probability vector and return the smoothed mean distribution."""
        arr = np.asarray(probabilities, dtype=np.float32)
        self._history.append(arr)
        return np.mean(self._history, axis=0)

    def reset(self) -> None:
        """Clear accumulated history (e.g., when no face is present)."""
        self._history.clear()

    def __len__(self) -> int:
        return len(self._history)
