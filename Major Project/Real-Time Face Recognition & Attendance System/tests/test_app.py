import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app

client = app.test_client()
assert client.get("/").status_code == 200
h = client.get("/api/health").get_json()
assert h["lbph_available"] is True and h["cascade_loaded"] is True, h
assert client.get("/api/students").status_code == 200
assert client.get("/api/attendance/today").status_code == 200
assert client.get("/api/attendance/export").status_code == 200
print("Major Face Recognition & Attendance smoke tests passed!", h)
