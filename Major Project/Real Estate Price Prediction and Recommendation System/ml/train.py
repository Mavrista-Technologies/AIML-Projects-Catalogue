"""Train & Benchmark script for Real Estate Price Prediction & Recommendation System (Major Project)."""
from __future__ import annotations
import csv, json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, ML_DIR, PLOT_DIR = ROOT / "data", ROOT / "ml", ROOT / "ml" / "plots"
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "location_tier", "parking", "metro_km", "amenity_score"]
LOCALITIES = {
    1: ["Greenfield Suburb", "Oakridge Park", "Meadow View", "Lakeside East"],
    2: ["Central Midtown", "Tech Corridor", "Riverfront Plaza", "University Heights"],
    3: ["Skyline District", "Emerald Bay", "Heritage Enclave", "Harbor Crest"],
}

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True); ML_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(88)
    n = 1400
    area = rng.uniform(600, 4000, n)
    beds = rng.integers(1, 6, n)
    baths = np.clip(beds - rng.integers(0, 2, n), 1, 5)
    age = rng.uniform(0, 30, n)
    tier = rng.integers(1, 4, n)
    parking = rng.integers(0, 3, n)
    metro = np.clip(rng.gamma(2.0, 1.5, n), 0.2, 14.0)
    amenity = np.clip(rng.normal(6.5, 2.0, n), 1, 10)
    price = (area * (72 + 42 * tier) + beds * 15000 + baths * 9000 + parking * 8000 + amenity * 6500 - age * 1400 - metro * 3100 + rng.normal(0, 15000, n))
    price = np.maximum(price, 50000)
    X = np.column_stack([area, beds, baths, age, tier, parking, metro, amenity])

    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(FEATURES + ["price_usd"])
        for r, p in zip(X, price): w.writerow([round(float(v), 2) for v in r] + [round(float(p), 2)])

    # Build 120-property recommendation catalog
    catalog = []
    for i in range(120):
        t = int(tier[i])
        catalog.append({
            "id": i + 1,
            "title": f"{int(beds[i])} BHK Residence — {rng.choice(LOCALITIES[t])}",
            "locality": str(rng.choice(LOCALITIES[t])),
            "area_sqft": round(float(area[i]), 0),
            "bedrooms": int(beds[i]),
            "bathrooms": int(baths[i]),
            "age_years": round(float(age[i]), 1),
            "location_tier": t,
            "parking": int(parking[i]),
            "metro_km": round(float(metro[i]), 1),
            "amenity_score": round(float(amenity[i]), 1),
            "listed_price": round(float(price[i] * rng.uniform(0.92, 1.09)), 0),
            "features": [round(float(v), 3) for v in X[i]],
        })
    (DATA_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    X_tr, X_te, y_tr, y_te = train_test_split(X, price, test_size=0.22, random_state=42)
    models = {
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("clf", Ridge(alpha=1.0))]),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=180, learning_rate=0.07, max_depth=4, random_state=42),
    }
    bench, best_name, best_r2, best_model = {}, None, -99.0, None
    for name, m in models.items():
        m.fit(X_tr, y_tr); preds = m.predict(X_te)
        r2, mae = float(r2_score(y_te, preds)), float(mean_absolute_error(y_te, preds))
        bench[name] = {"r2": round(r2, 4), "mae": round(mae, 2)}
        if r2 > best_r2: best_r2, best_name, best_model = r2, name, m

    scaler = StandardScaler().fit(X_tr)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    names = list(bench.keys()); vals = [bench[k]["r2"] for k in names]
    ax.bar(names, vals, color=["#6366f1", "#10b981", "#0ea5e9"])
    ax.set_ylim(0.85, 1.01); ax.set_ylabel("R² Score"); ax.set_title("Real Estate Regression Benchmark")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "benchmark.png", dpi=140); plt.close(fig)

    joblib.dump({"model": best_model, "scaler": scaler, "features": FEATURES, "model_name": best_name}, ML_DIR / "model.joblib")
    (ML_DIR / "metrics.json").write_text(json.dumps({"best_model": best_name, "best_r2": bench[best_name]["r2"], "best_mae": bench[best_name]["mae"], "benchmark": bench, "catalog_size": len(catalog)}, indent=2))
    print("Real Estate Major trained!", best_name, bench)

if __name__ == "__main__":
    main()
