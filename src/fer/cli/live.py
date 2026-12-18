"""Live webcam, video, and image facial emotion recognition CLI."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from fer.config import get_settings
from fer.inference.detector import PredictionSmoother
from fer.inference.pipeline import EmotionPredictor
from fer.inference.visualizer import annotate_frame

logger = logging.getLogger(__name__)


def run_image_inference(
    predictor: EmotionPredictor,
    image_path: Path,
    output_path: Path | None,
    multi_face: bool,
    fallback_full_image: bool,
    headless: bool,
) -> int:
    """Run emotion detection on a single image file."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        logger.error("Failed to read image: %s", image_path)
        return 1

    result = predictor.analyze_image(
        frame,
        multi_face=multi_face,
        fallback_full_image=fallback_full_image,
    )
    annotated = annotate_frame(frame, result, show_bars=True)

    print(
        json.dumps(
            {
                "image": str(image_path),
                "model": result.model_name,
                "latency_ms": result.latency_ms,
                "faces": [
                    {
                        "bbox": asdict(face.bbox),
                        "emotion": face.emotion,
                        "confidence": face.confidence,
                        "probabilities": face.probabilities,
                    }
                    for face in result.faces
                ],
            },
            indent=2,
        )
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)
        logger.info("Saved annotated image to %s", output_path)

    if not headless:
        cv2.imshow("Facial Emotion Recognition", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


def run_stream_inference(
    predictor: EmotionPredictor,
    source: int | str,
    output_path: Path | None,
    multi_face: bool,
    smooth_window: int,
    headless: bool,
) -> int:
    """Run real-time emotion detection on a webcam or video stream."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Unable to open video source: %s", source)
        return 1

    writer: cv2.VideoWriter | None = None
    smoother = None if multi_face or smooth_window <= 1 else PredictionSmoother(smooth_window)
    prev_tick = time.perf_counter()

    try:
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps_val = cap.get(cv2.CAP_PROP_FPS) or 25.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps_val, (width, height))

        logger.info("Started stream inference (press 'q' to quit).")
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = predictor.analyze_image(
                frame,
                multi_face=multi_face,
                smoother=smoother,
            )
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_tick, 1e-6)
            prev_tick = now

            annotated = annotate_frame(frame, result, show_bars=True, fps=fps)
            if writer is not None:
                writer.write(annotated)

            if not headless:
                cv2.imshow("Live Facial Emotion Recognition", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time facial emotion recognition CLI for webcam, video, or image input."
    )
    parser.add_argument("--model", type=Path, default=None, help="Path to .keras or .h5 model.")
    parser.add_argument("--cascade", type=Path, default=None, help="Path to Haar cascade XML.")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    source_group.add_argument("--video", type=Path, default=None, help="Input video file path.")
    source_group.add_argument("--image", type=Path, default=None, help="Input image file path.")
    parser.add_argument("--output", type=Path, default=None, help="Optional annotated output path.")
    parser.add_argument(
        "--multi-face",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Detect and classify all faces instead of only the primary largest face.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=8,
        help="Temporal smoothing window size for single-face video streams.",
    )
    parser.add_argument(
        "--fallback-full-image",
        action="store_true",
        help="Classify the full frame if no face is detected (useful for 48x48 crops).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable OpenCV GUI windows (for servers or batch export).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    settings = get_settings()
    predictor = EmotionPredictor.from_settings(
        settings=settings,
        model_path=args.model,
        cascade_path=args.cascade,
    )

    if args.image is not None:
        return run_image_inference(
            predictor=predictor,
            image_path=args.image,
            output_path=args.output,
            multi_face=args.multi_face,
            fallback_full_image=args.fallback_full_image,
            headless=args.headless,
        )

    stream_source: int | str = str(args.video) if args.video is not None else args.camera
    return run_stream_inference(
        predictor=predictor,
        source=stream_source,
        output_path=args.output,
        multi_face=args.multi_face,
        smooth_window=args.smooth_window,
        headless=args.headless,
    )


if __name__ == "__main__":
    raise SystemExit(main())
