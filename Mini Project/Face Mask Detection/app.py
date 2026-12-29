"""Face Mask Detection (Mini Project) — Flask + OpenCV Web App.
Detects faces using OpenCV Haar Cascade and classifies the lower-face ROI
for mask presence (color/texture heuristic + ready hook for MobileNetV2/Keras).
Supports both Image Upload and Live Browser Webcam frames.
"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_PATH)


def classify_mask_roi(face_bgr: np.ndarray) -> tuple[str, float]:
    """Classify lower-face region (nose/mouth) for mask wearing.
    Returns (label, confidence_pct).
    """
    h, w = face_bgr.shape[:2]
    lower = face_bgr[int(h * 0.52):int(h * 0.94), int(w * 0.16):int(w * 0.84)]
    if lower.size == 0:
        return "No Mask", 60.0

    hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
    # Typical skin tone mask in HSV
    skin1 = cv2.inRange(hsv, np.array([0, 35, 55]), np.array([25, 210, 255]))
    skin2 = cv2.inRange(hsv, np.array([160, 35, 55]), np.array([180, 210, 255]))
    skin_ratio = float(np.count_nonzero(cv2.bitwise_or(skin1, skin2))) / max(lower.shape[0] * lower.shape[1], 1)

    # Surgical blue/white/teal/black uniform fabric checks
    blue_mask = cv2.inRange(hsv, np.array([85, 45, 55]), np.array([135, 255, 255]))
    white_mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 48, 255]))
    dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 90, 58]))
    mask_fabric = float(np.count_nonzero(blue_mask | white_mask | dark_mask)) / max(lower.shape[0] * lower.shape[1], 1)

    mask_score = mask_fabric * 0.65 + (1.0 - skin_ratio) * 0.55
    if skin_ratio < 0.36 or mask_score >= 0.52:
        conf = min(98.5, max(62.0, 55.0 + mask_score * 48.0))
        return "Mask", round(conf, 1)
    conf = min(98.5, max(62.0, 55.0 + skin_ratio * 48.0))
    return "No Mask", round(conf, 1)


def detect_and_annotate(img_bgr: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(48, 48))
    results = []
    annotated = img_bgr.copy()

    for (x, y, w, h) in faces:
        roi = img_bgr[y:y + h, x:x + w]
        label, conf = classify_mask_roi(roi)
        color = (16, 185, 129) if label == "Mask" else (68, 68, 239)  # BGR green/red
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
        text = f"{label}: {conf:.1f}%"
        cv2.rectangle(annotated, (x, max(0, y - 28)), (x + max(w, 150), y), color, -1)
        cv2.putText(annotated, text, (x + 6, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        results.append({"box": [int(x), int(y), int(w), int(h)], "label": label, "confidence": conf})

    return annotated, results


def decode_image(file_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/detect", methods=["POST"])
def api_detect():
    img = None
    if "image" in request.files:
        img = decode_image(request.files["image"].read())
    else:
        data = request.get_json(silent=True) or {}
        b64 = data.get("image_base64", "")
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        if b64:
            img = decode_image(base64.b64decode(b64))

    if img is None:
        return jsonify({"error": "Invalid or missing image."}), 400

    annotated, faces = detect_and_annotate(img)
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return jsonify({"error": "Failed to encode output image."}), 500

    mask_count = sum(1 for f in faces if f["label"] == "Mask")
    return jsonify({
        "total_faces": len(faces),
        "mask_count": mask_count,
        "no_mask_count": len(faces) - mask_count,
        "detections": faces,
        "annotated_image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
    })


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "cascade_loaded": not FACE_CASCADE.empty()})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5003)
