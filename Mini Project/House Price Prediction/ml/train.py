"""Train script for House Price Prediction (Mini Project)."""
from __future__ import annotations
import csv, json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, ML_DIR, PLOT_DIR = ROOT / "data", ROOT / "ml", ROOT / "ml" / "plots"
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "floors", "age_years", "location_tier", "parking", "metro_km"]

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True); ML_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n = 1200
    area = rng.uniform(550, 4200, n)
    beds = rng.integers(1, 6, n)
    baths = np.clip(beds - rng.integers(0, 2, n), 1, 5)
    floors = rng.integers(1, 4, n)
    age = rng.uniform(0, 35, n)
    tier = rng.integers(1, 4, n)  # 1=Suburb, 2=Midtown, 3=Prime
    parking = rng.integers(0, 3, n)
    metro = np.clip(rng.gamma(2.0, 1.8, n), 0.2, 15.0)
    price = (
        area * (68 + 38 * tier)
        + beds * 14000 + baths * 9500 + floors * 11000
        + parking * 8500 - age * 1450 - metro * 3200
        + rng.normal(0, 16000, n)
    )
    price = np.maximum(price, 45000)
    X = np.column_stack([area, beds, baths, floors, age, tier, parking, metro])

    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(FEATURES + ["price_usd"])
        for r, p in zip(X, price): w.writerow([round(float(v), 2) for v in r] + [round(float(p), 2)])

    X_tr, X_te, y_tr, y_te = train_test_split(X, price, test_size=0.22, random_state=42)
    model = RandomForestRegressor(n_estimators=220, max_depth=15, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    r2, mae = float(r2_score(y_te, preds)), float(mean_absolute_error(y_te, preds))

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.scatter(y_te / 1000, preds / 1000, alpha=0.45, color="#2563eb", s=18)
    lims = [min(y_te.min(), preds.min()) / 1000, max(y_te.max(), preds.max()) / 1000]
    ax.plot(lims, lims, "--", color="#ef4444")
    ax.set_xlabel("Actual Price ($k)"); ax.set_ylabel("Predicted Price ($k)")
    ax.set_title(f"Actual vs Predicted (R² = {r2:.3f})"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "actual_vs_pred.png", dpi=140); plt.close(fig)

    idx = np.argsort(model.feature_importances_)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.barh([FEATURES[i].replace("_", " ").title() for i in idx], model.feature_importances_[idx], color="#0ea5e9")
    ax.set_title("Feature Importance — House Price")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "feature_importance.png", dpi=140); plt.close(fig)

    joblib.dump({"model": model, "features": FEATURES}, ML_DIR / "model.joblib")
    (ML_DIR / "metrics.json").write_text(json.dumps({"model_name": "Random Forest Regressor", "r2_score": round(r2, 4), "mae_usd": round(mae, 2), "samples": n}, indent=2))
    print(f"House Price Mini trained! R2={r2:.4f} MAE=${mae:,.0f}")

if __name__ == "__main__":
    main()
