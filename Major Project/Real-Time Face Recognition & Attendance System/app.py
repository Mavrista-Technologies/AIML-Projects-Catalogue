"""Real-Time Face Recognition & Attendance System (Major Project).
Uses OpenCV Haar Cascade + LBPH Face Recognizer (opencv-contrib-python) with SQLite
student registry, daily deduplicated attendance logging, live webcam capture, and CSV export.
"""
from __future__ import annotations

import base64
import csv
import io
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "faces"
MODEL_PATH = BASE_DIR / "data" / "lbph_model.yml"
DB_PATH = BASE_DIR / "attendance.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
app = Flask(__name__)

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            samples INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            roll_no TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            confidence REAL NOT NULL,
            UNIQUE(student_id, date)
        );
        """
    )
    conn.commit()
    conn.close()


init_db()


def decode_b64_image(b64: str) -> np.ndarray | None:
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    if not b64:
        return None
    raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def extract_largest_face(img_bgr: np.ndarray) -> tuple[np.ndarray | None, tuple | None]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None, None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
    return roi, (int(x), int(y), int(w), int(h))


def train_lbph() -> bool:
    faces, labels = [], []
    for stu_dir in DATA_DIR.iterdir():
        if not stu_dir.is_dir():
            continue
        try:
            sid = int(stu_dir.name)
        except ValueError:
            continue
        for img_path in stu_dir.glob("*.png"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(cv2.resize(img, (200, 200)))
                labels.append(sid)
    if not faces:
        return False
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(str(MODEL_PATH))
    return True


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/students")
def list_students():
    conn = get_db()
    rows = [dict(r) for r in conn.execute("SELECT * FROM students ORDER BY id DESC").fetchall()]
    conn.close()
    return jsonify(rows)


@app.route("/api/students/register", methods=["POST"])
def register_student():
    data = request.get_json(silent=True) or {}
    roll_no = (data.get("roll_no") or "").strip().upper()
    name = (data.get("name") or "").strip()
    dept = (data.get("department") or "AIML").strip()
    images = data.get("images", [])
    if not roll_no or not name or not images:
        return jsonify({"error": "Roll number, name, and at least 1 captured image are required."}), 400

    conn = get_db()
    stu = conn.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,)).fetchone()
    if stu:
        sid = stu["id"]
    else:
        cur = conn.execute(
            "INSERT INTO students (roll_no, name, department, samples, created_at) VALUES (?, ?, ?, 0, ?)",
            (roll_no, name, dept, datetime.now().strftime("%Y-%m-%d %H:%M")),
        )
        sid = cur.lastrowid
        conn.commit()

    stu_dir = DATA_DIR / str(sid)
    stu_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for b64 in images:
        img = decode_b64_image(b64)
        if img is None:
            continue
        roi, _ = extract_largest_face(img)
        if roi is None:
            continue
        idx = len(list(stu_dir.glob("*.png"))) + 1
        cv2.imwrite(str(stu_dir / f"{idx}.png"), roi)
        saved += 1

    if saved == 0:
        conn.close()
        return jsonify({"error": "No clear face detected in captured frames. Face the camera directly with good lighting."}), 400

    total_samples = len(list(stu_dir.glob("*.png")))
    conn.execute("UPDATE students SET samples = ?, name = ?, department = ? WHERE id = ?", (total_samples, name, dept, sid))
    conn.commit()
    conn.close()
    train_lbph()
    return jsonify({"ok": True, "student_id": sid, "roll_no": roll_no, "saved_samples": saved, "total_samples": total_samples})


@app.route("/api/attendance/recognize", methods=["POST"])
def recognize_and_mark():
    data = request.get_json(silent=True) or {}
    img = decode_b64_image(data.get("image_base64", ""))
    if img is None:
        return jsonify({"error": "Invalid image payload."}), 400
    if not MODEL_PATH.exists():
        return jsonify({"error": "No students registered yet. Register at least one student first."}), 400

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return jsonify({"recognized": [], "message": "No face detected in frame."})

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))

    conn = get_db()
    today = datetime.now().strftime("%Y-%m-%d")
    now_t = datetime.now().strftime("%H:%M:%S")
    recognized = []

    for (x, y, w, h) in faces:
        roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
        sid, dist = recognizer.predict(roi)
        conf_pct = round(max(0.0, min(100.0, 100.0 - dist * 0.75)), 1)
        if dist < 85:
            stu = conn.execute("SELECT * FROM students WHERE id = ?", (sid,)).fetchone()
            if stu:
                try:
                    conn.execute(
                        "INSERT INTO attendance (student_id, roll_no, name, date, time, confidence) VALUES (?, ?, ?, ?, ?, ?)",
                        (stu["id"], stu["roll_no"], stu["name"], today, now_t, conf_pct),
                    )
                    conn.commit()
                    status = "Marked Present"
                except sqlite3.IntegrityError:
                    status = "Already Marked Today"
                cv2.rectangle(img, (x, y), (x + w, y + h), (16, 185, 129), 3)
                cv2.putText(img, f"{stu['name']} ({conf_pct}%)", (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (16, 185, 129), 2)
                recognized.append({"roll_no": stu["roll_no"], "name": stu["name"], "confidence": conf_pct, "status": status})
                continue
        cv2.rectangle(img, (x, y), (x + w, y + h), (68, 68, 239), 3)
        cv2.putText(img, "Unknown", (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (68, 68, 239), 2)
        recognized.append({"roll_no": "-", "name": "Unknown", "confidence": conf_pct, "status": "Not Recognized"})

    conn.close()
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return jsonify({
        "recognized": recognized,
        "annotated_image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else "",
    })


@app.route("/api/attendance/today")
def attendance_today():
    conn = get_db()
    today = datetime.now().strftime("%Y-%m-%d")
    rows = [dict(r) for r in conn.execute("SELECT * FROM attendance ORDER BY id DESC LIMIT 100").fetchall()]
    total_stu = conn.execute("SELECT COUNT(*) c FROM students").fetchone()["c"]
    today_cnt = conn.execute("SELECT COUNT(*) c FROM attendance WHERE date = ?", (today,)).fetchone()["c"]
    conn.close()
    return jsonify({"date": today, "total_students": total_stu, "present_today": today_cnt, "records": rows})


@app.route("/api/attendance/export")
def export_csv():
    conn = get_db()
    rows = conn.execute("SELECT date, time, roll_no, name, confidence FROM attendance ORDER BY id DESC").fetchall()
    conn.close()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Date", "Time", "Roll No", "Name", "Confidence %"])
    for r in rows:
        w.writerow([r["date"], r["time"], r["roll_no"], r["name"], r["confidence"]])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=attendance_report.csv"})


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "lbph_available": hasattr(cv2, "face"), "cascade_loaded": not FACE_CASCADE.empty()})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5013)
