"""CLI utility to export or migrate legacy H5 models into clean Keras 3 bundles."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fer.config import EMOTION_LABELS
from fer.models.architectures import build_emotion_cnn, recover_mobilenetv2_from_legacy_h5
from fer.models.registry import ModelMetadata, load_model_bundle, save_model_bundle

logger = logging.getLogger(__name__)


def export_cnn_from_h5(
    source_path: str | Path,
    output_path: str | Path,
    dataset_name: str = "FER2013",
    metrics: dict[str, float] | None = None,
) -> tuple[Path, Path]:
    """Rebuild the CNN architecture, load legacy H5 weights, and save an inference bundle."""
    source = Path(source_path)
    if not source.exists():
        raise FileNotFoundError(f"Source CNN weights not found: {source}")

    model = build_emotion_cnn(input_shape=(48, 48, 1), num_classes=len(EMOTION_LABELS))
    model.load_weights(source)

    metadata = ModelMetadata(
        model_name="fer2013-cnn",
        architecture="cnn",
        input_shape=(48, 48, 1),
        color_mode="grayscale",
        normalization="unit_scale",
        class_names=list(EMOTION_LABELS),
        dataset=dataset_name,
        metrics=metrics or {},
        source_artifact=source.name,
    )
    return save_model_bundle(model, output_path, metadata)


def export_mobilenetv2_from_h5(
    source_path: str | Path,
    output_path: str | Path,
    dataset_name: str = "FER2013",
    metrics: dict[str, float] | None = None,
) -> tuple[Path, Path]:
    """Recover a Keras 2 MobileNetV2 H5 file and save a clean Keras 3 inference bundle."""
    source = Path(source_path)
    model = recover_mobilenetv2_from_legacy_h5(source, num_classes=len(EMOTION_LABELS))
    metadata = ModelMetadata(
        model_name="fer2013-mobilenetv2",
        architecture="mobilenetv2",
        input_shape=(96, 96, 3),
        color_mode="rgb",
        normalization="embedded",
        class_names=list(EMOTION_LABELS),
        dataset=dataset_name,
        metrics=metrics or {},
        source_artifact=source.name,
    )
    return save_model_bundle(model, output_path, metadata)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export legacy HDF5 emotion recognition checkpoints to Keras 3 model bundles."
    )
    parser.add_argument("--arch", choices=["cnn", "mobilenetv2"], required=True)
    parser.add_argument(
        "--source", type=Path, required=True, help="Input .h5 model or weights file."
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination .keras path.")
    parser.add_argument("--dataset", default="FER2013", help="Dataset label for metadata.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.arch == "cnn":
        target, meta = export_cnn_from_h5(args.source, args.output, dataset_name=args.dataset)
    else:
        target, meta = export_mobilenetv2_from_h5(
            args.source, args.output, dataset_name=args.dataset
        )
    logger.info("Exported model bundle to %s (metadata: %s)", target, meta)
    load_model_bundle(target)
    logger.info("Verified reloaded model bundle successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
