import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
r = c.post("/api/evaluate", json={"student_name": "LowRisk", "roll_no": "T1", "study_hours": 7, "attendance_pct": 95, "previous_score": 88, "sleep_hours": 8, "assignments_pct": 96, "practice_papers": 8, "internet_distraction_hrs": 1, "lms_logins_week": 16}).get_json()
assert r["risk_tier"] == "Low" and r["predicted_score"] >= 72, r
assert c.get("/api/export").status_code == 200
print("Major Student Analytics smoke tests passed!", r["predicted_score"], r["risk_tier"])
