import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
r = c.post("/api/predict", json={"area_sqft": 2000, "bedrooms": 3, "bathrooms": 2, "floors": 2, "age_years": 4, "location_tier": 3, "parking": 2, "metro_km": 1.0}).get_json()
assert r["predicted_price"] > 100000, r
print("House Price Mini smoke tests passed!", r["predicted_price"])
