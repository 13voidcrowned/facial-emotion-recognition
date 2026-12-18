"""Evaluation CLI and metrics reporting for emotion classification models."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from fer.config import EMOTION_LABELS, get_settings
from fer.data.datasets import DatasetSplit, build_tf_dataset, scan_labeled_directory
from fer.models.registry import load_model_bundle

logger = logging.getLogger(__name__)


def evaluate_model_on_split(
    model: Any,
    split: DatasetSplit,
    image_size: tuple[int, int],
    color_mode: Literal["grayscale", "rgb"],
    normalize_unit: bool,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate a Keras model on ``split`` and return full metrics and confusion matrix."""
    ds = build_tf_dataset(
        split,
        image_size=image_size,
        color_mode=color_mode,
        batch_size=batch_size,
        normalize_unit=normalize_unit,
        shuffle=False,
        augment=False,
    )
    probs = model.predict(ds, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    y_true = np.asarray(split.labels, dtype=np.int64)

    class_names = list(split.class_names)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    return {
        "samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class": {name: report_dict[name] for name in class_names},
    }


def save_confusion_matrix_plot(
    matrix: list[list[int]],
    class_names: list[str],
    output_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    """Save a normalized confusion matrix heatmap PNG using matplotlib if installed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(matrix, dtype=np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    norm_cm = cm / row_sums

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = norm_cm[i, j]
            count = int(cm[i, j])
            ax.text(
                j,
                i,
                f"{val:.2f}\n({count})",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if val > 0.5 else "black",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate a trained FER model on a test folder.")
    parser.add_argument("--model", type=Path, default=settings.resolved_model_path())
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=settings.resolved_dataset_dir() / "test",
        help="Path to labeled evaluation split directory (e.g. FER2013/test).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-plot", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    bundle = load_model_bundle(args.model)
    meta = bundle.metadata

    labels = tuple(meta.class_names or EMOTION_LABELS)
    split = scan_labeled_directory(args.split_dir, class_names=labels)
    report = evaluate_model_on_split(
        model=bundle.model,
        split=split,
        image_size=(meta.input_shape[0], meta.input_shape[1]),
        color_mode=meta.color_mode,
        normalize_unit=(meta.normalization == "unit_scale"),
        batch_size=args.batch_size,
    )
    report["model_name"] = meta.model_name
    report["split_dir"] = str(args.split_dir)

    print(json.dumps(report, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved evaluation JSON to %s", args.output_json)

    if args.output_plot is not None:
        plot_title = (
            f"{meta.model_name} ({Path(args.split_dir).parent.name}/{Path(args.split_dir).name})"
        )
        save_confusion_matrix_plot(
            report["confusion_matrix"],
            report["class_names"],
            args.output_plot,
            title=plot_title,
        )
        logger.info("Saved confusion matrix plot to %s", args.output_plot)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
