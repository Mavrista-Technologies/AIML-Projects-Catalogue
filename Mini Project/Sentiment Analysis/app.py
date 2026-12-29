"""Sentiment Analysis (Mini Project) — Flask App."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).resolve().parent
ML_DIR = BASE / "ml"
if not (ML_DIR / "model.joblib").exists():
    from ml.train import main as train_main
    train_main()
ART = joblib.load(ML_DIR / "model.joblib")
METRICS = json.loads((ML_DIR / "metrics.json").read_text(encoding="utf-8"))
app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)

@app.route("/api/predict", methods=["POST"])
def predict():
    text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
    if len(text) < 3:
        return jsonify({"error": "Enter at least 3 characters."}), 400
    probs = ART["model"].predict_proba([text])[0]
    classes = list(ART["model"].classes_)
    dist = sorted([{"label": c, "probability": round(float(p) * 100, 1)} for c, p in zip(classes, probs)], key=lambda x: x["probability"], reverse=True)
    return jsonify({"sentiment": dist[0]["label"], "confidence": dist[0]["probability"], "distribution": dist})

@app.route("/plots/<path:filename>")
def plots(filename):
    return send_from_directory(ML_DIR / "plots", filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5007)
