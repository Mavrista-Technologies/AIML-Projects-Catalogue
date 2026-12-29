import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app

client = app.test_client()
assert client.get("/").status_code == 200
assert client.post("/api/predict", json={"text": "hi"}).status_code == 400
r1 = client.post("/api/predict", json={"text": "URGENT! Claim your FREE $5,000 prize now at http://claim-now.xyz"}).get_json()
assert r1["is_spam"] is True, r1
r2 = client.post("/api/predict", json={"text": "Hi Alex, please review the attached quarterly report before Monday's meeting."}).get_json()
assert r2["is_spam"] is False, r2
print("Email Spam Detection smoke tests passed!", r1["spam_probability"], r2["safe_probability"])
