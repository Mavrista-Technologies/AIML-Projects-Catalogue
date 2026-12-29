"""Train & Benchmark script for AI-Based Student Performance Analytics System (Major Project).
Dual-task pipeline:
  1. Final Exam Score Regression (Ridge, Random Forest, Gradient Boosting)
  2. At-Risk Classification (Low / Moderate / High Risk)
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, ML_DIR, PLOT_DIR = ROOT / "data", ROOT / "ml", ROOT / "ml" / "plots"
FEATURES = ["study_hours", "attendance_pct", "previous_score", "sleep_hours", "assignments_pct", "practice_papers", "internet_distraction_hrs", "lms_logins_week"]

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True); ML_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(99)
    n = 1200
    study = np.clip(rng.normal(4.3, 1.9, n), 0.5, 10.0)
    att = np.clip(rng.normal(81, 13, n), 38, 100)
    prev = np.clip(rng.normal(70, 15, n), 28, 99)
    sleep = np.clip(rng.normal(6.9, 1.2, n), 4.0, 10.0)
    assign = np.clip(rng.normal(78, 16, n), 20, 100)
    papers = rng.integers(0, 10, n)
    dist = np.clip(rng.normal(2.6, 1.4, n), 0.2, 7.5)
    lms = rng.integers(1, 22, n)
    score = np.clip(10 + 3.2 * study + 0.22 * att + 0.42 * prev + 1.0 * sleep + 0.14 * assign + 1.2 * papers - 2.0 * dist + 0.35 * lms + rng.normal(0, 3.6, n), 15, 100)
    risk = np.where(score < 55, "High", np.where(score < 72, "Moderate", "Low"))
    X = np.column_stack([study, att, prev, sleep, assign, papers, dist, lms])

    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(FEATURES + ["final_score", "risk_tier"])
        for r, s, rk in zip(X, score, risk): w.writerow([round(float(v), 2) for v in r] + [round(float(s), 2), str(rk)])

    X_tr, X_te, ys_tr, ys_te, yr_tr, yr_te = train_test_split(X, score, risk, test_size=0.22, random_state=42, stratify=risk)
    reg_models = {
        "Ridge Regression": Pipeline([("s", StandardScaler()), ("m", Ridge())]),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=180, learning_rate=0.06, max_depth=3, random_state=42),
    }
    bench, best_name, best_r2, best_reg = {}, None, -99.0, None
    for name, m in reg_models.items():
        m.fit(X_tr, ys_tr); preds = m.predict(X_te)
        r2, mae = float(r2_score(ys_te, preds)), float(mean_absolute_error(ys_te, preds))
        bench[name] = {"r2": round(r2, 4), "mae": round(mae, 2)}
        if r2 > best_r2: best_r2, best_name, best_reg = r2, name, m

    clf = RandomForestClassifier(n_estimators=220, max_depth=12, random_state=42, n_jobs=-1)
    clf.fit(X_tr, yr_tr); r_preds = clf.predict(X_te)
    r_acc, r_f1 = float(accuracy_score(yr_te, r_preds)), float(f1_score(yr_te, r_preds, average="macro"))

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    names = list(bench.keys()); ax.bar(names, [bench[k]["r2"] for k in names], color=["#6366f1", "#10b981", "#0ea5e9"])
    ax.set_ylim(0.85, 1.0); ax.set_ylabel("R² Score"); ax.set_title("Score Regression Model Benchmark")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "benchmark.png", dpi=140); plt.close(fig)

    joblib.dump({"reg_model": best_reg, "reg_name": best_name, "risk_clf": clf, "features": FEATURES}, ML_DIR / "model.joblib")
    (ML_DIR / "metrics.json").write_text(json.dumps({"best_regressor": best_name, "best_r2": bench[best_name]["r2"], "best_mae": bench[best_name]["mae"], "risk_accuracy": round(r_acc, 4), "risk_macro_f1": round(r_f1, 4), "benchmark": bench, "samples": n}, indent=2))
    print(f"Student Analytics Major trained! Reg={best_name} R2={best_r2:.4f} | Risk Acc={r_acc:.4f}")

if __name__ == "__main__":
    main()
