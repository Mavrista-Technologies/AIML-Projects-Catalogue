import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
r = c.post("/api/verify", json={"headline": "BREAKING HOAX!!", "source": "bad.xyz", "body": "Miracle leaked cure censored by media!! Wake up!"}).get_json()
assert r["verdict"] == "Misinformation" and r["credibility_score"] < 45, r
assert c.get("/api/history").status_code == 200
print("Fake News Major smoke tests passed!", r["verdict"], r["credibility_score"])
