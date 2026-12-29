import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
r = c.post("/api/predict", json={"study_hours": 6, "attendance_pct": 92, "previous_score": 85, "sleep_hours": 7.5, "assignments_pct": 95, "practice_papers": 7, "internet_distraction_hrs": 1.0}).get_json()
assert 60 <= r["predicted_score"] <= 100, r
print("Student Performance Mini smoke tests passed!", r)
