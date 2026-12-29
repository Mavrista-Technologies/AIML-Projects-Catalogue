"""AI-Powered Fake News Detection and Verification (Major Project) — Flask App."""
from __future__ import annotations
import json, re, sqlite3
from datetime import datetime
from pathlib import Path
import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).resolve().parent
ML_DIR = BASE / "ml"
DB_PATH = BASE / "verifications.db"
app = Flask(__name__)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS logs (id INTEGER PRIMARY KEY AUTOINCREMENT, headline TEXT, source TEXT, verdict TEXT, credibility_score INTEGER, created_at TEXT)""")
    conn.commit(); conn.close()

init_db()
if not (ML_DIR / "model.joblib").exists():
    from ml.train import main as train_main
    train_main()
ART = joblib.load(ML_DIR / "model.joblib")
METRICS = json.loads((ML_DIR / "metrics.json").read_text(encoding="utf-8"))

CREDIBLE_DOMAINS = {"reuters.com", "apnews.com", "bbc.com", "nature.com", "who.int", "nasa.gov", "ieee.org", "gov", "edu"}

def audit_signals(text: str, source: str) -> tuple[list[dict], int]:
    checks = []
    score = 50
    src_l = (source or "").lower()
    if any(d in src_l for d in CREDIBLE_DOMAINS):
        checks.append({"check": "Recognized Source Domain", "status": "pass", "note": f"Matched reference domain: {source}"})
        score += 20
    else:
        checks.append({"check": "Source Verification", "status": "warn", "note": "Unverified or omitted source domain"})
        score -= 5
    if re.search(r"\b(according to|peer-reviewed|study|report|official|published|data)\b", text, re.I):
        checks.append({"check": "Evidence / Attribution Cues", "status": "pass", "note": "Contains attribution or methodological phrasing"})
        score += 18
    else:
        checks.append({"check": "Evidence / Attribution Cues", "status": "warn", "note": "No clear primary source attribution detected"})
    if re.search(r"\b(hoax|conspiracy|secret plot|miracle cure|censored|100% instantly|wake up)\b", text, re.I):
        checks.append({"check": "Misinformation Rhetoric", "status": "fail", "note": "Strong conspiratorial or sensational claims found"})
        score -= 28
    if text.count("!") >= 2 or re.search(r"\b[A-Z]{6,}\b", text):
        checks.append({"check": "Sensational Formatting", "status": "warn", "note": "Excessive exclamation marks or ALL-CAPS detected"})
        score -= 12
    return checks, max(0, min(100, score))

@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)

@app.route("/api/verify", methods=["POST"])
def verify():
    d = request.get_json(silent=True) or {}
    headline = (d.get("headline") or "").strip()
    source = (d.get("source") or "").strip()
    body = (d.get("body") or "").strip()
    full = f"{headline} {body}".strip()
    if len(full) < 10:
        return jsonify({"error": "Enter at least 10 characters to verify."}), 400
    probs = ART["model"].predict_proba([full])[0]
    classes = list(ART["model"].classes_)
    dist = sorted([{"class": c, "probability": round(float(p) * 100, 1)} for c, p in zip(classes, probs)], key=lambda x: x["probability"], reverse=True)
    verdict = dist[0]["class"]
    checks, heur = audit_signals(full, source)
    ml_base = {"Credible": 88, "Clickbait/Biased": 48, "Misinformation": 14}.get(verdict, 50)
    cred_score = int(round(0.6 * ml_base + 0.4 * heur))
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO logs (headline, source, verdict, credibility_score, created_at) VALUES (?, ?, ?, ?, ?)",
                 (headline or full[:60], source or "Unknown", verdict, cred_score, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit(); conn.close()
    return jsonify({"verdict": verdict, "credibility_score": cred_score, "distribution": dist, "checks": checks, "model_used": ART["model_name"]})

@app.route("/api/history")
def history():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM logs ORDER BY id DESC LIMIT 50").fetchall()]
    conn.close(); return jsonify(rows)

@app.route("/plots/<path:filename>")
def plots(filename):
    return send_from_directory(ML_DIR / "plots", filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5014)
