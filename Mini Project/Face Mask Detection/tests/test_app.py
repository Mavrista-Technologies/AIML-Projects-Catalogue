import io
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app

client = app.test_client()
assert client.get("/").status_code == 200
h = client.get("/api/health").get_json()
assert h["cascade_loaded"] is True, h

# Encode a blank synthetic test image and verify pipeline handles it cleanly
img = np.full((240, 240, 3), 220, dtype=np.uint8)
ok, buf = cv2.imencode(".jpg", img)
assert ok
r = client.post("/api/detect", data={"image": (io.BytesIO(buf.tobytes()), "test.jpg")}, content_type="multipart/form-data")
assert r.status_code == 200 and "annotated_image" in r.get_json()
print("Face Mask Detection smoke tests passed!", r.get_json()["total_faces"])
