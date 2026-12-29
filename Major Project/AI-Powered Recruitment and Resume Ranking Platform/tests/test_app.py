import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
r = c.post("/api/rank", json={
    "job_title": "ML Eng", "job_description": "Python, SQL, Machine Learning, Flask, Docker",
    "candidates": [
        {"name": "Strong", "resume": "4 years Python, SQL, Machine Learning, Flask, Docker"},
        {"name": "Weak", "resume": "1 year HTML and CSS"},
    ]
}).get_json()
assert r["ranked"][0]["name"] == "Strong" and r["ranked"][0]["score"] > r["ranked"][1]["score"], r
assert c.get("/api/export").status_code == 200
print("Major Recruitment Ranking smoke tests passed!", r["ranked"][0]["score"])
