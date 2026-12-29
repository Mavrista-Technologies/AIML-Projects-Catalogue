"""Train script for Student Performance Prediction (Mini Project)."""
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
FEATURES = ["study_hours", "attendance_pct", "previous_score", "sleep_hours", "assignments_pct", "practice_papers", "internet_distraction_hrs"]

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True); ML_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    n = 1000
    study = np.clip(rng.normal(4.2, 1.8, n), 0.5, 10.0)
    att = np.clip(rng.normal(82, 12, n), 40, 100)
    prev = np.clip(rng.normal(71, 14, n), 30, 99)
    sleep = np.clip(rng.normal(7.0, 1.2, n), 4.0, 10.0)
    assign = np.clip(rng.normal(80, 15, n), 25, 100)
    papers = rng.integers(0, 10, n)
    dist = np.clip(rng.normal(2.5, 1.3, n), 0.2, 7.0)
    score = np.clip(12 + 3.4 * study + 0.22 * att + 0.44 * prev + 1.1 * sleep + 0.14 * assign + 1.3 * papers - 2.1 * dist + rng.normal(0, 3.8, n), 18, 100)
    X = np.column_stack([study, att, prev, sleep, assign, papers, dist])
    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(FEATURES + ["final_score"])
        for r, s in zip(X, score): w.writerow([round(float(v), 2) for v in r] + [round(float(s), 2)])

    X_tr, X_te, y_tr, y_te = train_test_split(X, score, test_size=0.22, random_state=42)
    model = RandomForestRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr); preds = model.predict(X_te)
    r2, mae = float(r2_score(y_te, preds)), float(mean_absolute_error(y_te, preds))

    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    ax.scatter(y_te, preds, alpha=0.45, color="#0284c7", s=18)
    ax.plot([20, 100], [20, 100], "--", color="#ef4444")
    ax.set_xlabel("Actual Score"); ax.set_ylabel("Predicted Score"); ax.set_title(f"Actual vs Predicted (R²={r2:.3f})")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "actual_vs_pred.png", dpi=140); plt.close(fig)

    idx = np.argsort(model.feature_importances_)
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    ax.barh([FEATURES[i].replace("_", " ").title() for i in idx], model.feature_importances_[idx], color="#10b981")
    ax.set_title("Factor Importance — Student Score")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "feature_importance.png", dpi=140); plt.close(fig)

    joblib.dump({"model": model, "features": FEATURES}, ML_DIR / "model.joblib")
    (ML_DIR / "metrics.json").write_text(json.dumps({"model_name": "Random Forest Regressor", "r2_score": round(r2, 4), "mae": round(mae, 2), "samples": n}, indent=2))
    print(f"Student Performance Mini trained! R2={r2:.4f} MAE={mae:.2f}")

if __name__ == "__main__":
    main()
