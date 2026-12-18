"""OpenCV annotation utilities for bounding boxes, emotion labels, and confidence bars."""

from __future__ import annotations

import cv2
import numpy as np

from fer.config import EMOTION_COLORS_BGR
from fer.inference.pipeline import AnalysisResult


def annotate_frame(
    frame_bgr: np.ndarray,
    analysis: AnalysisResult,
    show_bars: bool = True,
    fps: float | None = None,
) -> np.ndarray:
    """Return a copy of ``frame_bgr`` annotated with bounding boxes and emotion probabilities."""
    canvas = frame_bgr.copy()

    if not analysis.faces:
        cv2.putText(
            canvas,
            "No face detected",
            (18, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (48, 59, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        for face in analysis.faces:
            color = EMOTION_COLORS_BGR.get(face.emotion, (255, 255, 255))
            x1, y1 = face.bbox.x, face.bbox.y
            x2, y2 = x1 + face.bbox.width, y1 + face.bbox.height

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{face.emotion} ({face.confidence * 100:.1f}%)"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
            )
            tag_top = max(0, y1 - text_h - baseline - 8)
            cv2.rectangle(
                canvas,
                (x1, tag_top),
                (min(canvas.shape[1], x1 + text_w + 10), max(tag_top + text_h + baseline + 8, y1)),
                color,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 5, max(text_h + 4, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

        if show_bars:
            primary = analysis.faces[0]
            sorted_probs = sorted(
                primary.probabilities.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            panel_h = 20 + len(sorted_probs) * 24
            overlay = canvas.copy()
            cv2.rectangle(overlay, (10, 10), (285, 10 + panel_h), (20, 24, 32), -1)
            cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)

            for idx, (emo, prob) in enumerate(sorted_probs):
                bar_y = 24 + idx * 24
                bar_w = int(prob * 145)
                bar_color = EMOTION_COLORS_BGR.get(emo, (220, 220, 220))
                cv2.rectangle(canvas, (20, bar_y), (20 + bar_w, bar_y + 14), bar_color, -1)
                cv2.putText(
                    canvas,
                    f"{emo[:8]:<8} {prob * 100:4.1f}%",
                    (172, bar_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (235, 240, 245),
                    1,
                    cv2.LINE_AA,
                )

    if fps is not None:
        fps_text = f"FPS: {fps:.1f} | {analysis.latency_ms:.0f} ms"
        cv2.putText(
            canvas,
            fps_text,
            (max(12, canvas.shape[1] - 210), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 180),
            2,
            cv2.LINE_AA,
        )

    return canvas
