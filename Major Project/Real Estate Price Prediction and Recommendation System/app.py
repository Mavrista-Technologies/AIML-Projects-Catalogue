"""Real Estate Price Prediction & Recommendation System (Major Project) — Flask App."""
from __future__ import annotations
import json
from pathlib import Path
import joblib, numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).resolve().parent
ML_DIR, DATA_DIR = BASE / "ml", BASE / "data"
if not (ML_DIR / "model.joblib").exists():
    from ml.train import main as train_main
    train_main()
ART = joblib.load(ML_DIR / "model.joblib")
METRICS = json.loads((ML_DIR / "metrics.json").read_text(encoding="utf-8"))
CATALOG = json.loads((DATA_DIR / "catalog.json").read_text(encoding="utf-8"))
CAT_VEC = ART["scaler"].transform(np.array([c["features"] for c in CATALOG]))
app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)

@app.route("/api/predict-and-recommend", methods=["POST"])
def predict_and_recommend():
    d = request.get_json(silent=True) or {}
    try:
        vals = [float(d[k]) for k in ART["features"]]
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid field: {exc}"}), 400
    pred = float(ART["model"].predict(np.array([vals]))[0])
    q_vec = ART["scaler"].transform(np.array([vals]))
    sims = cosine_similarity(q_vec, CAT_VEC)[0]
    top_idx = np.argsort(sims)[::-1][:6]
    recs = []
    for i in top_idx:
        item = dict(CATALOG[int(i)])
        item.pop("features", None)
        fair = float(ART["model"].predict(np.array([CATALOG[int(i)]["features"]]))[0])
        item["similarity"] = round(float(sims[int(i)]) * 100, 1)
        item["fair_value"] = round(fair, 0)
        item["deal_tag"] = "Great Deal" if item["listed_price"] < fair * 0.97 else ("Fair Price" if item["listed_price"] <= fair * 1.03 else "Above Fair Value")
        recs.append(item)
    return jsonify({"predicted_price": round(pred, 0), "model_used": ART["model_name"], "recommendations": recs})

@app.route("/plots/<path:filename>")
def plots(filename):
    return send_from_directory(ML_DIR / "plots", filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5015)
