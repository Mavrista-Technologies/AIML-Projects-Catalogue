import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app


def run_tests():
    client = app.test_client()

    # Redirect unauthenticated user to login
    r = client.get("/")
    assert r.status_code == 302

    # Unauthenticated API rejected
    assert client.get("/api/history").status_code == 401

    # Sign in with demo admin
    r = client.post("/api/auth/login", json={"email": "admin@medisense.edu", "password": "admin123"})
    assert r.status_code == 200, f"Login failed: {r.data}"

    # Dashboard loads
    r = client.get("/")
    assert r.status_code == 200 and b"MediSense Pro" in r.data

    # Predict all 3 diseases
    r = client.post("/api/predict/diabetes", json={"patient_name": "SmokeTest-D", "features": {"glucose": 175, "bmi": 35, "age": 50}})
    assert r.status_code == 200 and "risk_level" in r.get_json()

    r = client.post("/api/predict/heart", json={"patient_name": "SmokeTest-H", "features": {"age": 62, "chest_pain": 3, "ex_angina": 1, "st_depression": 2.4}})
    assert r.status_code == 200 and "risk_level" in r.get_json()

    r = client.post("/api/predict/kidney", json={"patient_name": "SmokeTest-K", "features": {"serum_creatinine": 4.2, "hemoglobin": 8.5, "albumin": 3, "hypertension": 1}})
    assert r.status_code == 200 and "risk_level" in r.get_json()

    # History & export
    assert client.get("/api/history").status_code == 200
    assert client.get("/api/history/export").status_code == 200
    assert client.get("/api/stats").status_code == 200

    # Batch CSV upload
    csv_bytes = b"patient_name,glucose,bmi,age\nAlice,165,33,48\nBob,92,22,25\n"
    r = client.post("/api/batch/diabetes", data={"file": (io.BytesIO(csv_bytes), "sample.csv")}, content_type="multipart/form-data")
    assert r.status_code == 200 and r.get_json()["count"] == 2

    print("All MediSense Pro major smoke tests passed!")


if __name__ == "__main__":
    run_tests()
