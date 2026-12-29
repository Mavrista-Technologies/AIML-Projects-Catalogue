"""Fake News Detection (Mini Project) — Flask App."""
from __future__ import annotations
import json, re
from pathlib import Path
import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).resolve().parent
ML_DIR = BASE / "ml"
if not (ML_DIR / "model.joblib").exists():
    from ml.train import main as train_main
    train_main()
MODEL = joblib.load(ML_DIR / "model.joblib")
METRICS = json.loads((ML_DIR / "metrics.json").read_text(encoding="utf-8"))
app = Flask(__name__)

SENSATIONAL = {"shocking", "breaking", "secretly", "miracle", "conspiracy", "hoax", "exposed", "leaked", "guaranteed", "delete this", "wake up", "overnight"}

@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)

@app.route("/api/predict", methods=["POST"])
def predict():
    text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
    if len(text) < 10:
        return jsonify({"error": "Please enter at least 10 characters."}), 400
    prob_fake = float(MODEL.predict_proba([text])[0][1])
    is_fake = prob_fake >= 0.5
    cues = [w for w in sorted(SENSATIONAL) if w in text.lower()]
    if text.count("!") >= 2: cues.append("excessive-exclamation")
    if re.search(r"\b[A-Z]{5,}\b", text): cues.append("all-caps-emphasis")
    return jsonify({
        "label": "Likely Fake" if is_fake else "Likely Real",
        "is_fake": is_fake,
        "fake_probability": round(prob_fake * 100, 1),
        "real_probability": round((1 - prob_fake) * 100, 1),
        "cues": cues,
    })

@app.route("/plots/<path:filename>")
def plots(filename):
    return send_from_directory(ML_DIR / "plots", filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5004)
