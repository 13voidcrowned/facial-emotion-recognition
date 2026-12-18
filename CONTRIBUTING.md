# Contributing

Thank you for your interest in improving **Facial Emotion Recognition**!

## Development Setup

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

## Quality Checks

Run linting and automated tests before opening a pull request:

```bash
ruff check src tests
pytest -v
```

## Notes on Class Ordering

All datasets and models in this repository use the canonical alphabetical class order matching Keras directory scanning:

```python
("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
```

Do not reorder `EMOTION_LABELS` without retraining all model artifacts and updating their `.metadata.json` sidecars.
