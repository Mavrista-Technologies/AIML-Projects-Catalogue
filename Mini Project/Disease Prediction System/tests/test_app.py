import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app


def run_tests():
    client = app.test_client()

    r = client.get("/")
    assert r.status_code == 200, f"GET / failed: {r.status_code}"
    assert b"MediSense Lite" in r.data

    r = client.get("/api/metadata")
    assert r.status_code == 200
    meta = r.get_json()
    assert len(meta["symptoms"]) == 24
    assert len(meta["diseases"]) == 12

    r = client.post("/api/predict", json={"symptoms": []})
    assert r.status_code == 400

    r = client.post("/api/predict", json={"symptoms": ["fever", "chills", "sweating", "headache"]})
    assert r.status_code == 200
    data = r.get_json()
    assert data["primary"]["disease"] == "Malaria", f"Unexpected prediction: {data['primary']}"
    assert len(data["alternatives"]) == 2

    print("All smoke tests passed!", json.dumps(data["primary"]))


if __name__ == "__main__":
    run_tests()
