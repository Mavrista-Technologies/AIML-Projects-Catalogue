"""Multi-Disease Prediction Using Machine Learning — Full-Stack Flask Platform."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path

import joblib
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
ML_DIR = BASE_DIR / "ml"
MODELS_DIR = ML_DIR / "models"
PLOT_DIR = ML_DIR / "plots"
DB_PATH = BASE_DIR / "medisense_pro.db"

app = Flask(__name__)
app.secret_key = "medisense-pro-academic-secret-key-change-in-prod"


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'Clinician',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT NOT NULL,
            patient_name TEXT NOT NULL,
            disease TEXT NOT NULL,
            risk_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            factors_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    existing = conn.execute("SELECT id FROM users WHERE email = ?", ("admin@medisense.edu",)).fetchone()
    if not existing:
        conn.execute(
            "INSERT INTO users (full_name, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                "Dr. Demo Admin",
                "admin@medisense.edu",
                generate_password_hash("admin123"),
                "Admin",
                datetime.now().strftime("%Y-%m-%d %H:%M"),
            ),
        )
    conn.commit()
    conn.close()


def ensure_models() -> tuple[dict, dict]:
    if not (MODELS_DIR / "diabetes.joblib").exists() or not (ML_DIR / "metrics.json").exists():
        from ml.train import main as train_main
        train_main()
    artifacts = {}
    for key in ("diabetes", "heart", "kidney"):
        artifacts[key] = joblib.load(MODELS_DIR / f"{key}.joblib")
    with open(ML_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return artifacts, metrics


init_db()
ARTIFACTS, METRICS = ensure_models()

RECOMMENDATIONS = {
    "diabetes": {
        "High": ["Schedule an HbA1c and fasting glucose lab panel promptly", "Consult an endocrinologist for glycemic management", "Adopt a low-glycemic, fiber-rich meal plan and monitor weight"],
        "Moderate": ["Repeat fasting blood sugar within 3 months", "Aim for 150 minutes/week of moderate aerobic exercise", "Reduce refined sugars and sugary beverages"],
        "Low": ["Maintain healthy BMI and balanced diet", "Continue annual preventive metabolic screening"],
    },
    "heart": {
        "High": ["Arrange a cardiology consultation and resting ECG", "Monitor blood pressure and lipid profile closely", "Seek emergency attention for acute chest pain or shortness of breath"],
        "Moderate": ["Increase physical activity and reduce saturated fats/sodium", "Track blood pressure weekly and manage stress", "Schedule a routine lipid panel with your physician"],
        "Low": ["Continue heart-healthy nutrition and regular cardio exercise", "Keep smoking/alcohol avoidance habits intact"],
    },
    "kidney": {
        "High": ["Consult a nephrologist for eGFR and urine albumin-to-creatinine test", "Strictly control blood pressure and blood glucose", "Avoid unprescribed NSAIDs and stay properly hydrated"],
        "Moderate": ["Repeat serum creatinine and urine dipstick test soon", "Limit excess dietary sodium and processed foods", "Monitor blood pressure regularly"],
        "Low": ["Maintain adequate hydration and balanced diet", "Perform routine renal checkups during annual physicals"],
    },
}


def login_required_api(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_email" not in session:
            return jsonify({"error": "Authentication required."}), 401
        return fn(*args, **kwargs)
    return wrapper


def score_record(disease: str, payload: dict) -> dict:
    art = ARTIFACTS[disease]
    schema = art["schema"]
    values = []
    contributions = []
    for f_meta, stat in zip(schema["features"], art["feature_stats"]):
        key = f_meta["key"]
        raw = payload.get(key, f_meta["default"])
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid numeric value for '{f_meta['label']}'.")
        values.append(val)
        z_abs = abs((val - stat["mean"]) / max(stat["std"], 1e-6))
        contributions.append({
            "feature": f_meta["label"],
            "value": round(val, 2),
            "weight": round(float(stat["importance"] * min(z_abs + 0.5, 3.0)), 4),
            "importance_pct": round(float(stat["importance"] * 100), 1),
        })

    prob = float(art["model"].predict_proba(np.array([values]))[0][1])
    pct = round(prob * 100, 1)
    level = "High" if prob >= 0.65 else ("Moderate" if prob >= 0.35 else "Low")
    top_factors = sorted(contributions, key=lambda c: c["weight"], reverse=True)[:4]
    return {
        "disease": disease,
        "title": schema["title"],
        "probability": pct,
        "risk_level": level,
        "model_used": art["best_model_name"],
        "top_factors": top_factors,
        "recommendations": RECOMMENDATIONS[disease][level],
        "inputs": {f["key"]: values[i] for i, f in enumerate(schema["features"])},
    }


@app.route("/login")
def login_page():
    if "user_email" in session:
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    conn.close()
    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid email or password."}), 401
    session["user_email"] = user["email"]
    session["user_name"] = user["full_name"]
    session["user_role"] = user["role"]
    return jsonify({"ok": True, "name": user["full_name"], "role": user["role"]})


@app.route("/api/auth/register", methods=["POST"])
def api_register():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    if len(name) < 2 or "@" not in email or len(password) < 6:
        return jsonify({"error": "Provide a valid name, email, and password (min 6 chars)."}), 400
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO users (full_name, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, email, generate_password_hash(password), "Clinician", datetime.now().strftime("%Y-%m-%d %H:%M")),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"error": "An account with this email already exists."}), 409
    conn.close()
    session["user_email"] = email
    session["user_name"] = name
    session["user_role"] = "Clinician"
    return jsonify({"ok": True, "name": name})


@app.route("/api/auth/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"ok": True})


@app.route("/")
def dashboard():
    if "user_email" not in session:
        return redirect(url_for("login_page"))
    schemas = {k: v["schema"] for k, v in ARTIFACTS.items()}
    return render_template(
        "dashboard.html",
        user_name=session["user_name"],
        user_role=session["user_role"],
        schemas=schemas,
        metrics=METRICS,
    )


@app.route("/api/predict/<disease>", methods=["POST"])
@login_required_api
def api_predict(disease: str):
    if disease not in ARTIFACTS:
        return jsonify({"error": "Unsupported disease module."}), 404
    data = request.get_json(silent=True) or {}
    patient_name = (data.get("patient_name") or "Anonymous Patient").strip()
    try:
        res = score_record(disease, data.get("features", data))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    conn = get_db()
    cur = conn.execute(
        """INSERT INTO assessments
           (user_email, patient_name, disease, risk_probability, risk_level, inputs_json, factors_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            session["user_email"],
            patient_name,
            disease,
            res["probability"],
            res["risk_level"],
            json.dumps(res["inputs"]),
            json.dumps(res["top_factors"]),
            datetime.now().strftime("%Y-%m-%d %H:%M"),
        ),
    )
    conn.commit()
    res["id"] = cur.lastrowid
    res["patient_name"] = patient_name
    conn.close()
    return jsonify(res)


@app.route("/api/batch/<disease>", methods=["POST"])
@login_required_api
def api_batch(disease: str):
    if disease not in ARTIFACTS:
        return jsonify({"error": "Unsupported disease module."}), 404
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "Please upload a CSV file."}), 400
    text = f.stream.read().decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    results = []
    for i, row in enumerate(reader):
        if i >= 100:
            break
        try:
            scored = score_record(disease, row)
            results.append({
                "row": i + 1,
                "patient_name": row.get("patient_name") or f"Record #{i+1}",
                "probability": scored["probability"],
                "risk_level": scored["risk_level"],
            })
        except ValueError as exc:
            return jsonify({"error": f"Row {i+1}: {exc}"}), 400
    return jsonify({"disease": disease, "count": len(results), "results": results})


@app.route("/api/history")
@login_required_api
def api_history():
    conn = get_db()
    rows = conn.execute(
        "SELECT id, patient_name, disease, risk_probability, risk_level, created_at FROM assessments ORDER BY id DESC LIMIT 100"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/stats")
@login_required_api
def api_stats():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) c FROM assessments").fetchone()["c"]
    high = conn.execute("SELECT COUNT(*) c FROM assessments WHERE risk_level='High'").fetchone()["c"]
    by_disease = {
        r["disease"]: r["c"]
        for r in conn.execute("SELECT disease, COUNT(*) c FROM assessments GROUP BY disease").fetchall()
    }
    conn.close()
    return jsonify({"total": total, "high_risk": high, "by_disease": by_disease, "metrics": METRICS})


@app.route("/api/history/export")
@login_required_api
def export_history():
    conn = get_db()
    rows = conn.execute(
        "SELECT id, patient_name, disease, risk_probability, risk_level, created_at FROM assessments ORDER BY id DESC"
    ).fetchall()
    conn.close()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["ID", "Patient", "Disease", "Risk %", "Risk Level", "Date"])
    for r in rows:
        w.writerow([r["id"], r["patient_name"], r["disease"], r["risk_probability"], r["risk_level"], r["created_at"]])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=medisense_history.csv"},
    )


@app.route("/plots/<path:filename>")
def plots(filename: str):
    return send_from_directory(PLOT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5011)
