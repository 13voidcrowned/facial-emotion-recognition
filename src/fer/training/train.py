"""Reproducible training CLI for custom CNN and MobileNetV2 emotion classifiers."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Literal

from fer.config import EMOTION_LABELS, ensure_writable_keras_home, get_settings
from fer.data.datasets import (
    build_tf_dataset,
    compute_balanced_class_weights,
    resolve_dataset_splits,
)
from fer.models.architectures import (
    build_emotion_cnn,
    build_mobilenetv2_classifier,
    set_mobilenetv2_trainable_layers,
)
from fer.models.registry import ModelMetadata, save_model_bundle
from fer.training.evaluate import evaluate_model_on_split

logger = logging.getLogger(__name__)


def train_emotion_model(
    dataset_dir: str | Path,
    output_dir: str | Path,
    architecture: Literal["cnn", "mobilenetv2"] = "cnn",
    epochs: int = 30,
    fine_tune_epochs: int = 10,
    batch_size: int = 64,
    val_ratio: float = 0.2,
    use_class_weights: bool = True,
    augment: bool = True,
    image_size: int | None = None,
    seed: int = 42,
) -> dict:
    """Train and evaluate a facial emotion model with leak-free stratified validation."""
    ensure_writable_keras_home()
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    train_split, val_split, test_split = resolve_dataset_splits(
        dataset_dir=dataset_dir,
        val_ratio=val_ratio,
        seed=seed,
        class_names=EMOTION_LABELS,
    )
    logger.info("Train class counts: %s", train_split.class_counts())
    logger.info("Val class counts:   %s", val_split.class_counts())
    logger.info("Test class counts:  %s", test_split.class_counts())

    if architecture == "cnn":
        size = image_size or 48
        color_mode: Literal["grayscale", "rgb"] = "grayscale"
        normalization: Literal["unit_scale", "embedded"] = "unit_scale"
        normalize_unit = True
        input_shape = (size, size, 1)
        model = build_emotion_cnn(input_shape=input_shape, num_classes=len(EMOTION_LABELS))
        learning_rate = 1e-3
    else:
        size = image_size or 96
        color_mode = "rgb"
        normalization = "embedded"
        normalize_unit = False
        input_shape = (size, size, 3)
        model = build_mobilenetv2_classifier(
            input_shape=input_shape,
            num_classes=len(EMOTION_LABELS),
            weights="imagenet",
            trainable_backbone_layers=0,
        )
        learning_rate = 1e-4

    train_ds = build_tf_dataset(
        train_split,
        image_size=(size, size),
        color_mode=color_mode,
        batch_size=batch_size,
        normalize_unit=normalize_unit,
        shuffle=True,
        seed=seed,
        augment=augment,
    )
    val_ds = build_tf_dataset(
        val_split,
        image_size=(size, size),
        color_mode=color_mode,
        batch_size=batch_size,
        normalize_unit=normalize_unit,
        shuffle=False,
        seed=seed,
        augment=False,
    )

    class_weights = (
        compute_balanced_class_weights(train_split.labels, num_classes=len(EMOTION_LABELS))
        if use_class_weights
        else None
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / f"best_{architecture}.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=3, min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    combined_history = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    if architecture == "mobilenetv2" and fine_tune_epochs > 0:
        base_model = next(layer for layer in model.layers if layer.name.startswith("mobilenetv2_"))
        set_mobilenetv2_trainable_layers(base_model, trainable_backbone_layers=40)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=callbacks,
        )
        for key, vals in ft_history.history.items():
            combined_history.setdefault(key, []).extend(float(v) for v in vals)

    eval_report = evaluate_model_on_split(
        model=model,
        split=test_split,
        image_size=(size, size),
        color_mode=color_mode,
        normalize_unit=normalize_unit,
        batch_size=batch_size,
    )

    dataset_label = Path(dataset_dir).name
    model_filename = f"{dataset_label.lower().replace(' ', '_')}_{architecture}.keras"
    metadata = ModelMetadata(
        model_name=f"{dataset_label.lower()}-{architecture}",
        architecture=architecture,
        input_shape=input_shape,
        color_mode=color_mode,
        normalization=normalization,
        class_names=list(EMOTION_LABELS),
        dataset=dataset_label,
        metrics={
            "test_accuracy": eval_report["accuracy"],
            "test_macro_f1": eval_report["macro_f1"],
            "test_weighted_f1": eval_report["weighted_f1"],
        },
    )
    model_path, meta_path = save_model_bundle(model, out_dir / model_filename, metadata)
    (out_dir / f"{model_path.stem}.history.json").write_text(
        json.dumps(combined_history, indent=2), encoding="utf-8"
    )
    (out_dir / f"{model_path.stem}.eval.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )

    logger.info(
        "Training complete: saved %s (metadata: %s) | test_acc=%.4f | macro_f1=%.4f",
        model_path,
        meta_path,
        eval_report["accuracy"],
        eval_report["macro_f1"],
    )
    return {
        "model_path": str(model_path),
        "metadata_path": str(meta_path),
        "evaluation": eval_report,
    }


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train a FER emotion classifier.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=settings.resolved_dataset_dir(),
        help="Path to FER2013 or Balanced RAF-DB directory containing train/ and test/.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/trained"))
    parser.add_argument("--arch", choices=["cnn", "mobilenetv2"], default="cnn")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    train_emotion_model(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        architecture=args.arch,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        use_class_weights=not args.no_class_weights,
        augment=not args.no_augment,
        image_size=args.image_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
