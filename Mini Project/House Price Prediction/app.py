"""House Price Prediction (Mini Project) — Flask App."""
from __future__ import annotations
import json
from pathlib import Path
import joblib, numpy as np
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
    d = request.get_json(silent=True) or {}
    try:
        vals = [float(d[k]) for k in ART["features"]]
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid input field: {exc}"}), 400
    pred = float(ART["model"].predict(np.array([vals]))[0])
    mae = float(METRICS["mae_usd"])
    return jsonify({
        "predicted_price": round(pred, 0),
        "range_low": round(max(40000, pred - mae), 0),
        "range_high": round(pred + mae, 0),
        "price_per_sqft": round(pred / max(vals[0], 1), 2),
    })

@app.route("/plots/<path:filename>")
def plots(filename):
    return send_from_directory(ML_DIR / "plots", filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5005)
