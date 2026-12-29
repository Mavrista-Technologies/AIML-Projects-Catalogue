"""Train & Benchmark script for Multi-Disease Prediction Platform (Major Project).
Trains Logistic Regression, Random Forest, and Gradient Boosting across 3 clinical modules:
  1. Diabetes Risk
  2. Heart Disease Risk
  3. Chronic Kidney Disease (CKD) Risk
Saves best models, comparison metrics JSON, datasets, and evaluation plots.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ML_DIR = ROOT / "ml"
MODELS_DIR = ML_DIR / "models"
PLOT_DIR = ML_DIR / "plots"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25, 25)))


SCHEMAS = {
    "diabetes": {
        "title": "Type 2 Diabetes Risk",
        "description": "Metabolic risk screening using glucose, BMI, insulin, blood pressure, and age.",
        "features": [
            {"key": "pregnancies", "label": "Pregnancies", "min": 0, "max": 15, "step": 1, "default": 2},
            {"key": "glucose", "label": "Glucose (mg/dL)", "min": 55, "max": 240, "step": 1, "default": 124},
            {"key": "blood_pressure", "label": "Blood Pressure (mmHg)", "min": 40, "max": 140, "step": 1, "default": 74},
            {"key": "skin_thickness", "label": "Skin Thickness (mm)", "min": 5, "max": 60, "step": 1, "default": 23},
            {"key": "insulin", "label": "Insulin (mu U/mL)", "min": 15, "max": 400, "step": 1, "default": 95},
            {"key": "bmi", "label": "BMI (kg/m²)", "min": 15, "max": 55, "step": 0.1, "default": 28.5},
            {"key": "pedigree", "label": "Diabetes Pedigree Score", "min": 0.05, "max": 2.5, "step": 0.01, "default": 0.45},
            {"key": "age", "label": "Age (years)", "min": 18, "max": 90, "step": 1, "default": 36},
        ],
    },
    "heart": {
        "title": "Heart Disease Risk",
        "description": "Cardiovascular risk estimation using blood pressure, cholesterol, heart rate, and angina indicators.",
        "features": [
            {"key": "age", "label": "Age (years)", "min": 25, "max": 85, "step": 1, "default": 52},
            {"key": "sex", "label": "Sex (1=Male, 0=Female)", "min": 0, "max": 1, "step": 1, "default": 1},
            {"key": "chest_pain", "label": "Chest Pain Type (0-3)", "min": 0, "max": 3, "step": 1, "default": 1},
            {"key": "resting_bp", "label": "Resting BP (mmHg)", "min": 90, "max": 200, "step": 1, "default": 130},
            {"key": "cholesterol", "label": "Cholesterol (mg/dL)", "min": 120, "max": 420, "step": 1, "default": 235},
            {"key": "fasting_bs", "label": "Fasting Sugar >120 (0/1)", "min": 0, "max": 1, "step": 1, "default": 0},
            {"key": "max_hr", "label": "Max Heart Rate (bpm)", "min": 70, "max": 210, "step": 1, "default": 150},
            {"key": "ex_angina", "label": "Exercise Angina (0/1)", "min": 0, "max": 1, "step": 1, "default": 0},
            {"key": "st_depression", "label": "ST Depression (Oldpeak)", "min": 0, "max": 6, "step": 0.1, "default": 1.1},
            {"key": "major_vessels", "label": "Major Vessels (0-3)", "min": 0, "max": 3, "step": 1, "default": 0},
        ],
    },
    "kidney": {
        "title": "Chronic Kidney Disease (CKD)",
        "description": "Renal function risk screening from creatinine, blood urea, hemoglobin, and albumin levels.",
        "features": [
            {"key": "age", "label": "Age (years)", "min": 18, "max": 90, "step": 1, "default": 48},
            {"key": "blood_pressure", "label": "Blood Pressure (mmHg)", "min": 50, "max": 180, "step": 1, "default": 82},
            {"key": "blood_glucose", "label": "Blood Glucose (mg/dL)", "min": 65, "max": 360, "step": 1, "default": 120},
            {"key": "blood_urea", "label": "Blood Urea (mg/dL)", "min": 10, "max": 180, "step": 1, "default": 36},
            {"key": "serum_creatinine", "label": "Serum Creatinine (mg/dL)", "min": 0.4, "max": 10.0, "step": 0.1, "default": 1.1},
            {"key": "hemoglobin", "label": "Hemoglobin (g/dL)", "min": 5.0, "max": 18.0, "step": 0.1, "default": 13.8},
            {"key": "albumin", "label": "Urine Albumin (0-5)", "min": 0, "max": 5, "step": 1, "default": 0},
            {"key": "hypertension", "label": "Hypertension (0/1)", "min": 0, "max": 1, "step": 1, "default": 0},
        ],
    },
}


def generate_diabetes(n: int = 900, seed: int = 42):
    rng = np.random.default_rng(seed)
    preg = rng.integers(0, 11, n)
    gluc = np.clip(rng.normal(126, 32, n), 60, 230)
    bp = np.clip(rng.normal(74, 13, n), 45, 125)
    skin = np.clip(rng.normal(25, 9, n), 7, 55)
    ins = np.clip(rng.normal(115, 65, n), 18, 360)
    bmi = np.clip(rng.normal(30.5, 6.8, n), 16, 52)
    ped = np.clip(rng.gamma(2.0, 0.25, n), 0.08, 2.3)
    age = np.clip(rng.normal(38, 13, n), 18, 82)
    logit = -8.4 + 0.042 * gluc + 0.085 * bmi + 0.032 * age + 0.9 * ped + 0.09 * preg + rng.normal(0, 0.75, n)
    y = (sigmoid(logit) > 0.5).astype(int)
    X = np.column_stack([preg, gluc, bp, skin, ins, bmi, ped, age])
    return X, y


def generate_heart(n: int = 900, seed: int = 101):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(54, 11, n), 28, 82)
    sex = rng.integers(0, 2, n)
    cp = rng.integers(0, 4, n)
    rbp = np.clip(rng.normal(132, 18, n), 92, 195)
    chol = np.clip(rng.normal(242, 48, n), 130, 400)
    fbs = (rng.random(n) < 0.18).astype(int)
    mhr = np.clip(rng.normal(148, 24, n), 80, 205)
    ang = (rng.random(n) < 0.34).astype(int)
    oldpeak = np.clip(rng.gamma(1.6, 0.9, n), 0.0, 5.5)
    vessels = rng.integers(0, 4, n)
    logit = (
        -4.8 + 0.038 * age + 0.75 * sex + 0.55 * cp + 0.015 * rbp + 0.008 * chol
        + 0.35 * fbs - 0.028 * mhr + 1.15 * ang + 0.75 * oldpeak + 0.65 * vessels
        + rng.normal(0, 0.7, n)
    )
    y = (sigmoid(logit) > 0.55).astype(int)
    X = np.column_stack([age, sex, cp, rbp, chol, fbs, mhr, ang, oldpeak, vessels])
    return X, y


def generate_kidney(n: int = 900, seed: int = 202):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(51, 16, n), 18, 88)
    bp = np.clip(rng.normal(82, 17, n), 55, 160)
    gluc = np.clip(rng.normal(138, 52, n), 70, 340)
    urea = np.clip(rng.gamma(2.2, 22, n), 12, 170)
    creat = np.clip(rng.gamma(1.8, 1.1, n), 0.5, 9.5)
    hgb = np.clip(rng.normal(12.6, 2.7, n), 5.5, 17.5)
    alb = rng.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.44, 0.16, 0.14, 0.12, 0.09, 0.05])
    htn = (rng.random(n) < 0.38).astype(int)
    logit = (
        -0.6 + 0.018 * age + 0.014 * bp + 0.009 * gluc + 0.025 * urea + 1.15 * creat
        - 0.45 * hgb + 0.75 * alb + 1.05 * htn + rng.normal(0, 0.75, n)
    )
    y = (sigmoid(logit) > 0.52).astype(int)
    X = np.column_stack([age, bp, gluc, urea, creat, hgb, alb, htn])
    return X, y


GENERATORS = {
    "diabetes": generate_diabetes,
    "heart": generate_heart,
    "kidney": generate_kidney,
}


def save_csv(key: str, X: np.ndarray, y: np.ndarray) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cols = [f["key"] for f in SCHEMAS[key]["features"]] + ["target"]
    with open(DATA_DIR / f"{key}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row, label in zip(X, y):
            w.writerow([round(float(v), 3) for v in row] + [int(label)])


def plot_roc_comparison(disease_key: str, roc_items: list[tuple[str, np.ndarray, np.ndarray, float]]) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    colors = ["#0ea5e9", "#10b981", "#f59e0b"]
    for (name, fpr, tpr, auc), c in zip(roc_items, colors):
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=c, lw=2.2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", lw=1.2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve Benchmark — {SCHEMAS[disease_key]['title']}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{disease_key}_roc.png", dpi=145)
    plt.close(fig)


def plot_overall_summary(all_metrics: dict) -> None:
    diseases = list(all_metrics.keys())
    labels = [SCHEMAS[d]["title"].replace(" Risk", "") for d in diseases]
    x = np.arange(len(diseases))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    models = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    colors = ["#6366f1", "#10b981", "#0ea5e9"]
    for i, (m, c) in enumerate(zip(models, colors)):
        vals = [all_metrics[d]["benchmark"][m]["roc_auc"] for d in diseases]
        ax.bar(x + (i - 1) * w, vals, width=w, label=m, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.7, 1.02)
    ax.set_ylabel("ROC-AUC Score")
    ax.set_title("Multi-Disease Model Benchmark (ROC-AUC)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "benchmark_summary.png", dpi=145)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics = {}

    for key, gen_fn in GENERATORS.items():
        X, y = gen_fn()
        save_csv(key, X, y)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.22, random_state=42, stratify=y
        )
        candidates = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
            "Random Forest": RandomForestClassifier(
                n_estimators=220, max_depth=12, random_state=42, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=160, learning_rate=0.06, max_depth=3, random_state=42
            ),
        }

        benchmark = {}
        roc_items = []
        best_name = None
        best_auc = -1.0
        best_model = None

        for m_name, clf in candidates.items():
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)[:, 1]
            preds = (probs >= 0.5).astype(int)
            acc = float(accuracy_score(y_test, preds))
            f1 = float(f1_score(y_test, preds))
            auc = float(roc_auc_score(y_test, probs))
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_items.append((m_name, fpr, tpr, auc))
            benchmark[m_name] = {
                "accuracy": round(acc, 4),
                "f1": round(f1, 4),
                "roc_auc": round(auc, 4),
            }
            if auc > best_auc:
                best_auc = auc
                best_name = m_name
                best_model = clf

        plot_roc_comparison(key, roc_items)

        # Compute global feature importances for explainability
        if hasattr(best_model, "feature_importances_"):
            raw_imp = best_model.feature_importances_
        else:
            raw_imp = np.abs(best_model.named_steps["clf"].coef_[0])
        raw_imp = raw_imp / (raw_imp.sum() + 1e-12)

        feat_stats = []
        for idx, f in enumerate(SCHEMAS[key]["features"]):
            feat_stats.append({
                "key": f["key"],
                "label": f["label"],
                "importance": round(float(raw_imp[idx]), 4),
                "mean": round(float(X_train[:, idx].mean()), 3),
                "std": round(float(X_train[:, idx].std() + 1e-6), 3),
            })

        artifact = {
            "disease": key,
            "best_model_name": best_name,
            "model": best_model,
            "schema": SCHEMAS[key],
            "feature_stats": feat_stats,
        }
        joblib.dump(artifact, MODELS_DIR / f"{key}.joblib")

        all_metrics[key] = {
            "title": SCHEMAS[key]["title"],
            "best_model": best_name,
            "best_roc_auc": round(best_auc, 4),
            "best_accuracy": benchmark[best_name]["accuracy"],
            "best_f1": benchmark[best_name]["f1"],
            "samples": int(len(y)),
            "positive_rate": round(float(y.mean()), 3),
            "benchmark": benchmark,
        }

    plot_overall_summary(all_metrics)
    with open(ML_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print("Multi-Disease training complete!")
    for k, v in all_metrics.items():
        print(f"  {k}: best={v['best_model']} AUC={v['best_roc_auc']} ACC={v['best_accuracy']}")


if __name__ == "__main__":
    main()
