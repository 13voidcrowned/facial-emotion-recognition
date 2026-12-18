# Model Card — Facial Emotion Recognition

## Model Details

- **Primary Production Model**: `models/fer2013_cnn.keras` (`fer2013-cnn`)
- **Secondary Transfer-Learning Model**: `models/fer2013_mobilenetv2.keras` (`fer2013-mobilenetv2`)
- **Task**: 7-class facial expression classification (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`)
- **Face Detector**: OpenCV Haar Cascade (`models/haarcascade_frontalface_default.xml`)
- **Framework**: TensorFlow / Keras 3 (`.keras` archive with `.metadata.json` sidecar)

## Architecture Comparison

| Property | `fer2013_cnn.keras` (Default) | `fer2013_mobilenetv2.keras` |
|---|---|---|
| Input Shape | `(48, 48, 1)` Grayscale | `(96, 96, 3)` RGB |
| Normalization | Unit scale `[0.0, 1.0]` | Embedded `Rescaling(1/127.5, -1.0)` to `[-1.0, 1.0]` |
| Parameters | `2,732,807` | `2,588,743` |
| Artifact Size | `10.47 MB` | `10.45 MB` |
| FER2013 Test Accuracy (`N=7,178`) | **57.06%** (`0.570632`) | 56.17% (`0.561716`) |
| FER2013 Test Macro F1 | **0.5439** | 0.4997 |
| FER2013 Test Weighted F1 | **0.5639** | 0.5535 |

## Per-Class FER2013 Test Metrics (`N = 7,178`)

### `fer2013_cnn.keras` (Class-Weighted 3-Block CNN)

| Emotion | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| angry | 0.467 | 0.438 | 0.452 | 958 |
| disgust | 0.667 | 0.414 | 0.511 | 111 |
| fear | 0.426 | 0.358 | 0.389 | 1024 |
| happy | 0.723 | 0.824 | 0.770 | 1774 |
| neutral | 0.518 | 0.564 | 0.540 | 1233 |
| sad | 0.440 | 0.409 | 0.424 | 1247 |
| surprise | 0.725 | 0.716 | 0.720 | 831 |

### `fer2013_mobilenetv2.keras` (Recovered Keras 3 MobileNetV2)

| Emotion | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| angry | 0.439 | 0.526 | 0.479 | 958 |
| disgust | 0.739 | 0.153 | 0.254 | 111 |
| fear | 0.399 | 0.335 | 0.364 | 1024 |
| happy | 0.752 | 0.798 | 0.774 | 1774 |
| neutral | 0.516 | 0.530 | 0.523 | 1233 |
| sad | 0.478 | 0.385 | 0.426 | 1247 |
| surprise | 0.621 | 0.746 | 0.678 | 831 |

## Intended Use & Limitations

- **Intended Use**: Real-time emotion demonstration, educational computer vision research, interactive web UI, and REST inference prototyping.
- **Limitations**:
  - FER2013 consists of low-resolution `48x48` grayscale web-scraped images with known label noise and class imbalance (`disgust` has 436 training examples vs 7,215 for `happy`).
  - Zero-shot evaluation of the FER2013 CNN on `Balanced RAF-DB (75x75 grayscale)/test` (`N=4,165`) yielded `33.52%` accuracy (`0.284` macro F1), demonstrating expected cross-dataset domain shift. Retraining on RAF-DB is directly supported via `fer-train --dataset-dir "Balanced RAF-DB Dataset (75x75) grayscale"`.
  - Haar cascade detection works best on frontal, evenly lit faces; occluded or extreme profile faces may require passing `--fallback-full-image` (or `fallback_full_image=true` on the API) when evaluating pre-cropped thumbnails.
  - Facial expression recognition should **not** be used for high-stakes decisions (hiring, surveillance, medical diagnosis, or law enforcement).
