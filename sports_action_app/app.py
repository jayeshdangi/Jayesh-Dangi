"""Flask backend for Sports Action Image Classification (CNN)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import UnidentifiedImageError

from model_cnn import (
    CLASSES,
    DEVICE,
    HAS_TORCHVISION,
    classify_image_bytes,
    dataset_counts,
    ensure_dataset,
    load_saved_model,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CKPT_PATH = ARTIFACTS_DIR / "sports_cnn.pt"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

_model_lock = threading.Lock()
_cached_model: Any = None
_cached_model_type: str | None = None
_cached_classes: list[str] = CLASSES


def _get_or_load_model() -> tuple[Any, str, list[str]]:
    global _cached_model, _cached_model_type, _cached_classes
    with _model_lock:
        if _cached_model is not None and _cached_model_type is not None:
            return _cached_model, _cached_model_type, _cached_classes
        if not CKPT_PATH.exists():
            raise FileNotFoundError("No trained model checkpoint found. Train the model first.")
        model, model_type, classes = load_saved_model(CKPT_PATH)
        _cached_model = model
        _cached_model_type = model_type
        _cached_classes = classes
        return model, model_type, classes


def _invalidate_model_cache() -> None:
    global _cached_model, _cached_model_type
    with _model_lock:
        _cached_model = None
        _cached_model_type = None


@app.route("/")
def home() -> str:
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status() -> Any:
    counts = dataset_counts(DATA_DIR)
    data_ready = all(counts["TrainSet"][c] > 0 for c in CLASSES) and all(
        counts["TestSet"][c] > 0 for c in CLASSES
    )
    return jsonify(
        {
            "device": DEVICE,
            "has_torchvision": HAS_TORCHVISION,
            "classes": CLASSES,
            "data_ready": data_ready,
            "dataset_counts": counts,
            "model_trained": CKPT_PATH.exists(),
            "metrics_available": METRICS_PATH.exists(),
        }
    )


@app.route("/api/download-data", methods=["POST"])
def api_download_data() -> Any:
    try:
        counts = ensure_dataset(DATA_DIR)
        return jsonify({"dataset_counts": counts, "data_ready": True})
    except Exception as exc:
        return jsonify({"error": f"Failed to download dataset: {exc}"}), 500


@app.route("/api/metrics", methods=["GET"])
def api_metrics() -> Any:
    if not METRICS_PATH.exists():
        return jsonify({"error": "No saved metrics found yet."}), 404
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return jsonify(data)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/train", methods=["POST"])
def api_train() -> Any:
    payload = request.get_json(silent=True) or {}
    model_type = str(payload.get("model_type", "cnn")).strip().lower()
    if model_type not in {"cnn", "resnet18"}:
        return jsonify({"error": "model_type must be 'cnn' or 'resnet18'."}), 400

    try:
        epochs = int(payload.get("epochs", 25))
        lr = float(payload.get("lr", 3e-3 if model_type == "cnn" else 1e-3))
        raw_seeds = payload.get("seeds", [0, 1, 2])
        if isinstance(raw_seeds, str):
            seeds = [int(s.strip()) for s in raw_seeds.split(",") if s.strip()]
        else:
            seeds = [int(s) for s in raw_seeds]
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid training hyperparameters."}), 400

    if not (1 <= epochs <= 100):
        return jsonify({"error": "epochs must be between 1 and 100."}), 400
    if not (1e-5 <= lr <= 0.1):
        return jsonify({"error": "lr must be between 1e-5 and 0.1."}), 400
    if not (1 <= len(seeds) <= 10):
        return jsonify({"error": "Provide between 1 and 10 seeds."}), 400

    try:
        summary = train_and_evaluate(
            data_dir=DATA_DIR,
            artifacts_dir=ARTIFACTS_DIR,
            model_type=model_type,
            epochs=epochs,
            seeds=seeds,
            lr=lr,
        )
        _invalidate_model_cache()
        return jsonify(summary)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/sample-image", methods=["GET"])
def api_sample_image() -> Any:
    rel_path = request.args.get("path", "")
    test_root = (DATA_DIR / "TestSet").resolve()
    target = (test_root / rel_path).resolve()
    if not rel_path or test_root not in target.parents or not target.is_file():
        return jsonify({"error": "Invalid sample image path."}), 404
    return send_from_directory(test_root, rel_path)


@app.route("/api/predict", methods=["POST"])
def api_predict() -> Any:
    if "image" not in request.files:
        return jsonify({"error": "Missing 'image' file field."}), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "No image selected."}), 400

    try:
        model, model_type, classes = _get_or_load_model()
        result = classify_image_bytes(model, classes, file.stream)
        result["model_type"] = model_type
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 400
    except UnidentifiedImageError:
        return jsonify({"error": "Uploaded file is not a valid image."}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True)
