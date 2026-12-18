"""End-to-end CLI smoke tests for live inference, training, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from fer.cli.live import main as live_main
from fer.training.evaluate import main as eval_main
from fer.training.train import train_emotion_model
from tests.conftest import make_png_bytes


def test_live_cli_image_headless(tmp_path: Path, project_root: Path) -> None:
    img_path = tmp_path / "sample.png"
    out_path = tmp_path / "annotated.png"
    img_path.write_bytes(make_png_bytes(64, 64, (90, 110, 130)))

    exit_code = live_main(
        [
            "--model",
            str(project_root / "models" / "fer2013_cnn.keras"),
            "--cascade",
            str(project_root / "models" / "haarcascade_frontalface_default.xml"),
            "--image",
            str(img_path),
            "--output",
            str(out_path),
            "--fallback-full-image",
            "--headless",
        ]
    )
    assert exit_code == 0
    assert out_path.exists()
    with Image.open(out_path) as out_img:
        assert out_img.size == (64, 64)


def test_training_and_evaluation_smoke(synthetic_dataset_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "trained"
    summary = train_emotion_model(
        dataset_dir=synthetic_dataset_dir,
        output_dir=out_dir,
        architecture="cnn",
        epochs=1,
        batch_size=4,
        val_ratio=0.25,
        use_class_weights=True,
        augment=False,
        seed=42,
    )

    model_path = Path(summary["model_path"])
    meta_path = Path(summary["metadata_path"])
    assert model_path.exists()
    assert meta_path.exists()
    assert summary["evaluation"]["samples"] == 14

    eval_json = tmp_path / "eval_out.json"
    eval_plot = tmp_path / "cm.png"
    rc = eval_main(
        [
            "--model",
            str(model_path),
            "--split-dir",
            str(synthetic_dataset_dir / "test"),
            "--batch-size",
            "4",
            "--output-json",
            str(eval_json),
            "--output-plot",
            str(eval_plot),
        ]
    )
    assert rc == 0
    assert eval_json.exists()
    assert eval_plot.exists()
    parsed = json.loads(eval_json.read_text(encoding="utf-8"))
    assert parsed["samples"] == 14
    assert len(parsed["confusion_matrix"]) == 7
