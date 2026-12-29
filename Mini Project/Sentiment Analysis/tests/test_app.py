import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
assert c.post("/api/predict", json={"text": "Fantastic product, absolutely love it!"}).get_json()["sentiment"] == "Positive"
assert c.post("/api/predict", json={"text": "Terrible broken quality, waste of money."}).get_json()["sentiment"] == "Negative"
print("Sentiment Analysis Mini smoke tests passed!")
