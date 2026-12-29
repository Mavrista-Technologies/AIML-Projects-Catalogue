import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
assert c.post("/api/predict", json={"text": "SHOCKING leaked memo proves miracle hoax!!"}).get_json()["is_fake"] is True
assert c.post("/api/predict", json={"text": "According to a peer-reviewed study published in Nature, researchers observed trends."}).get_json()["is_fake"] is False
print("Fake News Mini smoke tests passed!")
