"""AI-Based Student Performance Analytics System (Major Project) — Flask App."""
from __future__ import annotations
import csv, io, json, sqlite3
from datetime import datetime
from pathlib import Path
import joblib, numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).resolve().parent
ML_DIR, DB_PATH = BASE / "ml", BASE / "edu_analytics.db"
app = Flask(__name__)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS evaluations (id INTEGER PRIMARY KEY AUTOINCREMENT, student_name TEXT, roll_no TEXT, predicted_score REAL, risk_tier TEXT, plan TEXT, created_at TEXT)""")
    conn.commit(); conn.close()

init_db()
if not (ML_DIR / "model.joblib").exists():
    from ml.train import main as train_main
    train_main()
ART = joblib.load(ML_DIR / "model.joblib")
METRICS = json.loads((ML_DIR / "metrics.json").read_text(encoding="utf-8"))

def build_intervention_plan(d: dict, risk: str) -> list[str]:
    tips = []
    if float(d["attendance_pct"]) < 75: tips.append("Raise class attendance above 85% to close conceptual gaps.")
    if float(d["study_hours"]) < 3.5: tips.append("Increase focused self-study to at least 4 hours/day using Pomodoro blocks.")
    if float(d["assignments_pct"]) < 75: tips.append("Prioritize completing all graded assignments on time.")
    if float(d["internet_distraction_hrs"]) > 3.0: tips.append("Cap non-academic screen time below 2 hours/day during exam prep.")
    if float(d["practice_papers"]) < 4: tips.append("Solve at least 5 timed mock/past papers before finals.")
    if float(d["sleep_hours"]) < 6.5: tips.append("Target 7–8 hours of sleep to strengthen memory consolidation.")
    if not tips: tips.append("Strong study habits! Maintain consistency and mentor peers if possible.")
    if risk == "High": tips.insert(0, "Schedule an immediate 1-on-1 faculty mentoring session.")
    return tips

@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)

@app.route("/api/evaluate", methods=["POST"])
def evaluate():
    d = request.get_json(silent=True) or {}
    name = (d.get("student_name") or "Demo Student").strip()
    roll = (d.get("roll_no") or "ST-001").strip().upper()
    try:
        vals = [float(d[k]) for k in ART["features"]]
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid field: {exc}"}), 400
    X = np.array([vals])
    score = round(float(np.clip(ART["reg_model"].predict(X)[0], 0, 100)), 1)
    risk = str(ART["risk_clf"].predict(X)[0])
    plan = build_intervention_plan(d, risk)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO evaluations (student_name, roll_no, predicted_score, risk_tier, plan, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                 (name, roll, score, risk, " | ".join(plan), datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit(); conn.close()
    return jsonify({"student_name": name, "roll_no": roll, "predicted_score": score, "risk_tier": risk, "plan": plan, "regressor": ART["reg_name"]})

@app.route("/api/history")
def history():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM evaluations ORDER BY id DESC LIMIT 100").fetchall()]
    conn.close(); return jsonify(rows)

@app.route("/api/export")
def export_csv():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT roll_no, student_name, predicted_score, risk_tier, created_at FROM evaluations ORDER BY id DESC").fetchall()
    conn.close()
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["Roll No", "Student", "Predicted Score", "Risk Tier", "Date"])
    for r in rows: w.writerow([r["roll_no"], r["student_name"], r["predicted_score"], r["risk_tier"], r["created_at"]])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=student_analytics.csv"})

@app.route("/plots/<path:filename>")
def plots(filename):
    return send_from_directory(ML_DIR / "plots", filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5018)
