"""Disease Prediction System (Mini Project) — Flask Web Application."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
ML_DIR = BASE_DIR / "ml"
MODEL_PATH = ML_DIR / "model.joblib"
METRICS_PATH = ML_DIR / "metrics.json"
PLOT_DIR = ML_DIR / "plots"

app = Flask(__name__)


def load_artifacts():
    if not MODEL_PATH.exists():
        from ml.train import main as train_main
        train_main()
    artifact = joblib.load(MODEL_PATH)
    metrics = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return artifact, metrics


ARTIFACT, METRICS = load_artifacts()


def format_symptom(name: str) -> str:
    return name.replace("_", " ").title()


@app.route("/")
def index():
    symptoms = [
        {"key": s, "label": format_symptom(s)} for s in ARTIFACT["symptoms"]
    ]
    return render_template("index.html", symptoms=symptoms, metrics=METRICS)


@app.route("/api/metadata")
def metadata():
    return jsonify({
        "symptoms": [
            {"key": s, "label": format_symptom(s)} for s in ARTIFACT["symptoms"]
        ],
        "diseases": ARTIFACT["diseases"],
        "metrics": METRICS,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    selected = payload.get("symptoms", [])
    if not isinstance(selected, list) or len(selected) == 0:
        return jsonify({"error": "Please select at least one symptom."}), 400

    valid_symptoms = ARTIFACT["symptoms"]
    selected_set = {s for s in selected if s in valid_symptoms}
    if not selected_set:
        return jsonify({"error": "No valid symptoms were provided."}), 400

    vec = np.array([[1.0 if s in selected_set else 0.0 for s in valid_symptoms]])
    model = ARTIFACT["model"]
    probs = model.predict_proba(vec)[0]
    classes = list(model.classes_)

    ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    top3 = []
    for disease, prob in ranked[:3]:
        profile = ARTIFACT["profiles"].get(disease, {})
        top3.append({
            "disease": disease,
            "confidence": round(float(prob) * 100, 1),
            "specialist": profile.get("specialist", "General Physician"),
            "precautions": profile.get("precautions", []),
        })

    return jsonify({
        "selected_count": len(selected_set),
        "primary": top3[0],
        "alternatives": top3[1:],
        "disclaimer": (
            "Educational demo only. This prediction is not a medical diagnosis. "
            "Always consult a licensed healthcare professional."
        ),
    })


@app.route("/plots/<path:filename>")
def plots(filename: str):
    return send_from_directory(PLOT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5001)
