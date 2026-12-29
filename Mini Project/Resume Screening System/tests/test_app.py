import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
r = c.post("/api/screen", json={"job_description": "Hiring Python, SQL, Machine Learning, Flask engineer", "resume": "Experienced in Python, SQL, Machine Learning, Flask, and Docker"}).get_json()
assert r["overall_score"] >= 70 and "python" in r["matched_skills"], r
print("Resume Screening Mini smoke tests passed!", r["overall_score"])
