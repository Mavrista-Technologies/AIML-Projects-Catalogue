import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app
c = app.test_client()
assert c.get("/").status_code == 200
r = c.post("/api/predict-and-recommend", json={"area_sqft": 2100, "bedrooms": 3, "bathrooms": 2, "age_years": 4, "location_tier": 2, "parking": 1, "metro_km": 1.2, "amenity_score": 8}).get_json()
assert r["predicted_price"] > 100000 and len(r["recommendations"]) == 6, r
print("Real Estate Major smoke tests passed!", r["predicted_price"], len(r["recommendations"]))
