import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
r = c.post("/api/analyze-batch", json={"posts": "Love @NovaPay! #great\nApp keeps crashing #bug"}).get_json()
assert r["total"] == 2 and len(r["top_hashtags"]) >= 1, r
assert c.get("/api/export").status_code == 200
print("Major Social Sentiment NLP smoke tests passed!", r["counts"])
