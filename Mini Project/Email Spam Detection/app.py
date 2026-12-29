"""Email Spam Detection (Mini Project) — Flask Web App."""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
ML_DIR = BASE_DIR / "ml"
MODEL_PATH = ML_DIR / "model.joblib"
METRICS_PATH = ML_DIR / "metrics.json"
PLOT_DIR = ML_DIR / "plots"

SPAM_KEYWORDS = {
    "free", "win", "won", "winner", "urgent", "click", "claim", "reward",
    "prize", "offer", "limited", "suspended", "verify", "password", "lottery",
    "bonus", "cash", "guaranteed", "bitcoin", "crypto", "voucher", "instant",
    "approved", "act fast", "unclaimed", "loan", "discount",
}

app = Flask(__name__)


def load_artifacts():
    if not MODEL_PATH.exists():
        from ml.train import main as train_main
        train_main()
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    return model, metrics


MODEL, METRICS = load_artifacts()


def detect_triggers(text: str) -> list[str]:
    low = text.lower()
    found = [kw for kw in sorted(SPAM_KEYWORDS) if kw in low]
    if re.search(r"https?://", low):
        found.append("contains-link")
    if re.search(r"\$\d+", text):
        found.append("currency-amount")
    return found


@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if len(text) < 5:
        return jsonify({"error": "Please enter at least 5 characters of email text."}), 400

    prob_spam = float(MODEL.predict_proba([text])[0][1])
    is_spam = prob_spam >= 0.5
    triggers = detect_triggers(text)

    return jsonify({
        "label": "Spam" if is_spam else "Safe (Ham)",
        "is_spam": is_spam,
        "spam_probability": round(prob_spam * 100, 1),
        "safe_probability": round((1 - prob_spam) * 100, 1),
        "triggers": triggers,
        "advice": (
            "Do not click links or share credentials. Move this message to your Junk/Spam folder."
            if is_spam
            else "This message appears safe and consistent with normal communication."
        ),
    })


@app.route("/plots/<path:filename>")
def plots(filename: str):
    return send_from_directory(PLOT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5002)
