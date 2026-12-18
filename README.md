# Facial Emotion Recognition (FER)

Production-grade **7-class facial emotion recognition** system featuring a modular Python package (`fer`), serialized Keras 3 model bundles with SHA-256 & label metadata sidecars, a **FastAPI** inference service with an interactive **Web Studio UI**, a real-time **OpenCV webcam/video/image CLI**, reproducible stratified training/evaluation pipelines for **FER2013** and **Balanced RAF-DB**, **Docker** deployment, and **GitHub Actions CI**.

---

## Architecture Overview

```mermaid
flowchart LR
    Input["Image / Video / Webcam Frame"] --> Detector["HaarFaceDetector\n(OpenCV Cascade)"]
    Detector -->|Face Crops| Prep["preprocess_face\n48x48 Gray or 96x96 RGB"]
    Prep --> Model["EmotionClassifier\n(.keras + .metadata.json)"]
    Model --> Smooth["PredictionSmoother\n(Video Stream Window)"]
    Smooth --> Outputs["Outputs"]
    Outputs --> API["FastAPI REST API\nPOST /api/v1/predict"]
    Outputs --> WebUI["Interactive Web UI\nUpload & Live Webcam"]
    Outputs --> CLI["fer-live CLI\nAnnotated Display / MP4"]
```

---

## Critical Engineering Fixes Over Prototype

During the production audit of the initial prototype scripts and notebooks, several silent defects were identified and resolved:

1. **Class-Index Alignment Bug (`neutral` / `sad` / `surprise` swap)**:
   - Keras's directory loader sorted emotion folders alphabetically (`angry=0, disgust=1, fear=2, happy=3, neutral=4, sad=5, surprise=6`), while the prototype notebooks and `live_test.py` used FER2013 CSV index order (`4=sad, 5=surprise, 6=neutral`).
   - That label mismatch was the root cause behind `live_test.py`'s heuristic `"sad -> neutral"` override.
   - **Fix**: Enforced canonical `EMOTION_LABELS` explicitly in `fer.data.datasets`, persisted `class_names` in each model's `.metadata.json` sidecar, and validated output dimensions at model load time.
2. **Validation Split Data Leakage**:
   - The original `model.ipynb` used `shuffle=True` for `train_ds` and `shuffle=False` for `val_ds` with `validation_split=0.2`, causing train/validation overlap and unrepresentative validation metrics (`val_accuracy: 0.89` vs `test_accuracy: 0.57`).
   - **Fix**: Replaced with disjoint stratified splitting (`sklearn.model_selection.train_test_split(..., stratify=labels)`) in `fer.data.datasets.create_stratified_splits`.
3. **Keras 3 Serialization Compatibility (`TFOpLambda`)**:
   - The legacy `emotion_mobilenetv2_live_ready.h5` model contained `TFOpLambda` ops from `mobilenet_v2.preprocess_input`, failing to load in Keras 3 / TensorFlow 2.18+.
   - **Fix**: Implemented `recover_mobilenetv2_from_legacy_h5` and `fer-export` to rebuild the graph with native `layers.Rescaling(scale=1/127.5, offset=-1.0)`, strip optimizer state (shrinking `25.64 MB -> 10.45 MB`), and export clean `.keras` bundles.
4. **Inference & Resource Hygiene**:
   - Fixed global mutable `PRED_HISTORY` leakage across empty frames via resettable `PredictionSmoother`.
   - Added batched multi-face inference, clamped bounding-box padding, thread-safe model invocation, writable `KERAS_HOME` fallback for restricted containers, and `try/finally` camera/window cleanup.

---

## Verified Benchmark Results (`FER2013/test`, N = 7,178)

All metrics below were measured after canonical alphabetical label alignment:

| Model Artifact | Params | Size | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| `fer2013_baseline.h5` (unweighted CNN, legacy) | 2,732,807 | 31.34 MB | 52.93% | 0.4487 | 0.5330 |
| **`models/fer2013_cnn.keras` (default, class-weighted CNN)** | **2,732,807** | **10.47 MB** | **57.06%** | **0.5439** | **0.5639** |
| `models/fer2013_mobilenetv2.keras` (recovered MobileNetV2) | 2,588,743 | 10.45 MB | 56.17% | 0.4997 | 0.5535 |

> Notice class weighting lifted `disgust` F1 from `0.000` (baseline) to `0.511` (`models/fer2013_cnn.keras`).

| `fer2013_cnn.keras` Confusion Matrix | `fer2013_mobilenetv2.keras` Confusion Matrix |
|---|---|
| ![CNN Confusion Matrix](docs/images/cnn_confusion_matrix.png) | ![MobileNetV2 Confusion Matrix](docs/images/mobilenetv2_confusion_matrix.png) |

See [MODEL_CARD.md](docs/MODEL_CARD.md) for per-class precision, recall, F1, and cross-dataset generalization notes.

---

## Repository Structure

```text
├── .github/workflows/ci.yml        # Ruff lint & pytest CI matrix (Python 3.11, 3.12)
├── docs/
│   ├── MODEL_CARD.md               # Architecture details, benchmarks & limitations
│   └── images/                     # Confusion matrix heatmaps
├── models/
│   ├── fer2013_cnn.keras           # Default production CNN bundle (48x48x1)
│   ├── fer2013_cnn.metadata.json   # Verified labels, input spec, metrics, SHA-256
│   ├── fer2013_cnn.eval.json       # Full FER2013/test evaluation report
│   ├── fer2013_mobilenetv2.keras   # Recovered Keras 3 MobileNetV2 bundle (96x96x3)
│   ├── fer2013_mobilenetv2.metadata.json
│   ├── fer2013_mobilenetv2.eval.json
│   └── haarcascade_frontalface_default.xml
├── notebooks/
│   ├── 01_cnn_fer2013_training.ipynb
│   └── 02_mobilenetv2_fer2013_transfer_learning.ipynb
├── src/fer/
│   ├── api/                        # FastAPI app, Pydantic schemas & Web Studio UI
│   ├── cli/                        # Real-time webcam, video & image CLI (fer-live)
│   ├── data/                       # Dataset scanning, stratified splits & tf.data
│   ├── inference/                  # Haar detector, smoother, predictor & visualizer
│   ├── models/                     # Architectures, registry & legacy H5 export
│   ├── training/                   # Reproducible training & evaluation CLIs
│   └── config.py                   # Pydantic settings (FER_* env vars)
├── tests/                          # Unit, API & end-to-end model tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── requirements-docker.txt
```

---

## Quickstart

### 1. Local Installation

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Launch the FastAPI Service & Web Studio UI

```bash
fer-api
```

Then open:
- **Interactive Web Studio**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/) (image upload + live browser webcam)
- **OpenAPI / Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check**: `GET http://127.0.0.1:8000/health`

#### Example `curl` Request

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict?multi_face=true" \
  -F "file=@portrait.jpg"
```

For pre-cropped `48x48` thumbnails (such as raw FER2013 samples), pass `fallback_full_image=true`:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict?fallback_full_image=true" \
  -F "file=@fer_crop.jpg"
```

### 3. Run Real-Time Webcam / Video / Image CLI

```bash
# Live webcam (default camera 0, press 'q' to quit)
fer-live

# Multi-face webcam using MobileNetV2
fer-live --model models/fer2013_mobilenetv2.keras --multi-face

# Headless image inference with annotated output
fer-live --image sample.jpg --output annotated.jpg --headless
```

### 4. Docker Deployment

```bash
docker compose up --build
```

The API will be available on `http://localhost:8000` with built-in `/health` container healthchecks.

---

## Training, Evaluation & Export CLIs

Datasets (`FER2013` or `Balanced RAF-DB Dataset (75x75) grayscale`) are excluded from Git via `.gitignore`. Place a dataset directory containing `train/` and `test/` (and optional `val/`) subfolders for all 7 emotions, then run:

```bash
# Train custom CNN on FER2013
fer-train --dataset-dir FER2013 --arch cnn --epochs 30 --output-dir artifacts/cnn_run

# Train MobileNetV2 on Balanced RAF-DB (96x96 RGB)
fer-train --dataset-dir "Balanced RAF-DB Dataset (75x75) grayscale" --arch mobilenetv2 --epochs 25 --fine-tune-epochs 10

# Evaluate a saved model bundle and save a confusion matrix heatmap
fer-eval --model models/fer2013_cnn.keras --split-dir FER2013/test --output-json eval.json --output-plot cm.png

# Migrate a legacy Keras 2 .h5 file to a clean Keras 3 bundle
fer-export --arch mobilenetv2 --source legacy_mobilenetv2.h5 --output models/fer2013_mobilenetv2.keras
```

---

## Configuration

Settings can be customized via `.env` (see [`.env.example`](.env.example)) or `FER_*` environment variables:

| Variable | Default | Description |
|---|---|---|
| `FER_MODEL_PATH` | `models/fer2013_cnn.keras` | Path to `.keras` or `.h5` emotion model |
| `FER_CASCADE_PATH` | `models/haarcascade_frontalface_default.xml` | Haar cascade face detector XML path |
| `FER_FACE_SCALE_FACTOR` | `1.2` | OpenCV `detectMultiScale` scale factor |
| `FER_FACE_MIN_NEIGHBORS` | `5` | OpenCV `detectMultiScale` neighbor threshold |
| `FER_FACE_MIN_SIZE` | `48` | Minimum face size in pixels |
| `FER_SMOOTH_WINDOW` | `8` | Temporal smoothing window for video streams |
| `FER_MAX_UPLOAD_BYTES` | `10485760` | Max API upload payload size (10 MB) |
| `FER_PORT` | `8000` | Uvicorn HTTP port |

---

## Testing & Code Quality

```bash
ruff check src tests
pytest -v
```

---

## License

Licensed under the [MIT License](LICENSE).
