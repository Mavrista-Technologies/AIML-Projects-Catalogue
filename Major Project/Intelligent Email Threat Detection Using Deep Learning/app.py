"""Intelligent Email Threat Detection Using Deep Learning — Major Project Flask App."""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
ML_DIR = BASE_DIR / "ml"
PLOT_DIR = ML_DIR / "plots"
DB_PATH = BASE_DIR / "threat_intel.db"

app = Flask(__name__)


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sender TEXT,
            subject TEXT,
            threat_class TEXT,
            confidence REAL,
            risk_score INTEGER,
            indicators_json TEXT,
            created_at TEXT
        )"""
    )
    conn.commit()
    conn.close()


def ensure_model():
    if not (ML_DIR / "model.joblib").exists():
        from ml.train import main as train_main
        train_main()
    art = joblib.load(ML_DIR / "model.joblib")
    metrics = json.loads((ML_DIR / "metrics.json").read_text(encoding="utf-8"))
    return art, metrics


init_db()
ART, METRICS = ensure_model()

RISK_PATTERNS = [
    (r"https?://\S+", "External URL detected", 20),
    (r"\.(exe|zip|scr|js|bat|macro)\b", "Dangerous attachment extension", 35),
    (r"\b(wire|transfer|confidential|ceo|cfo|bank)\b", "BEC / Financial urgency cue", 28),
    (r"\b(verify|password|otp|suspended|locked|re-authenticate|credentials)\b", "Credential harvesting cue", 28),
    (r"\b(free|winner|won|lottery|bitcoin|crypto|discount|claim)\b", "Promotional / spam lure", 15),
]


def inspect_indicators(text: str) -> tuple[list[dict], int]:
    hits = []
    bonus = 0
    for pattern, label, weight in RISK_PATTERNS:
        found = re.findall(pattern, text, flags=re.IGNORECASE)
        if found:
            hits.append({"label": label, "matches": len(found), "weight": weight})
            bonus += weight
    return hits, min(bonus, 40)


@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    sender = (data.get("sender") or "unknown@sender.example").strip()
    subject = (data.get("subject") or "(No Subject)").strip()
    body = (data.get("body") or "").strip()
    full_text = f"{subject} {body}".strip()
    if len(full_text) < 5:
        return jsonify({"error": "Provide email subject or body text (min 5 chars)."}), 400

    model = ART["model"]
    probs = model.predict_proba([full_text])[0]
    classes = list(model.classes_)
    dist = sorted(
        [{"class": c, "probability": round(float(p) * 100, 1)} for c, p in zip(classes, probs)],
        key=lambda x: x["probability"],
        reverse=True,
    )
    top = dist[0]
    indicators, bonus = inspect_indicators(full_text)
    base_risk = {"Safe": 5, "Spam": 48, "Phishing": 72, "Malware/BEC": 85}.get(top["class"], 50)
    risk_score = min(100, int(base_risk + bonus * 0.5)) if top["class"] != "Safe" else max(0, int(bonus * 0.4))

    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        """INSERT INTO scans (sender, subject, threat_class, confidence, risk_score, indicators_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (sender, subject, top["class"], top["probability"], risk_score, json.dumps(indicators), datetime.now().strftime("%Y-%m-%d %H:%M")),
    )
    conn.commit()
    scan_id = cur.lastrowid
    conn.close()

    return jsonify({
        "id": scan_id,
        "threat_class": top["class"],
        "confidence": top["probability"],
        "risk_score": risk_score,
        "distribution": dist,
        "indicators": indicators,
        "model_used": ART["model_name"],
        "action": (
            "Allow to Inbox" if top["class"] == "Safe"
            else "Quarantine & Alert Security Team" if top["class"] in ("Phishing", "Malware/BEC")
            else "Move to Spam Folder"
        ),
    })


@app.route("/api/history")
def history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT id, sender, subject, threat_class, confidence, risk_score, created_at FROM scans ORDER BY id DESC LIMIT 60").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/plots/<path:filename>")
def plots(filename: str):
    return send_from_directory(PLOT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5012)
