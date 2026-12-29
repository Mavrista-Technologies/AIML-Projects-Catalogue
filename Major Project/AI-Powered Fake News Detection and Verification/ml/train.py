"""Train & Benchmark script for AI-Powered Fake News Detection and Verification (Major Project).
Benchmarks Logistic Regression, LinearSVC (Calibrated), and Passive-Aggressive Classifier
on 3 credibility tiers: Verified-Style, Suspicious/Clickbait, High-Risk Misinformation.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, ML_DIR, PLOT_DIR = ROOT / "data", ROOT / "ml", ROOT / "ml" / "plots"
CLASSES = ["Credible", "Clickbait/Biased", "Misinformation"]

TEMPLATES = {
    "Credible": [
        "According to a peer-reviewed report in {journal}, researchers documented measurable findings in {topic}.",
        "Official ministry data released on Tuesday indicates steady progress in {topic} across {region}.",
        "Analysts cited audited quarterly filings when forecasting modest {topic} changes over the next year.",
        "University investigators published open methodology and replication code for their {topic} study.",
    ],
    "Clickbait/Biased": [
        "You won't believe the surprising reason experts are talking about {topic} right now!",
        "Here are 7 shocking truths about {topic} that nobody in {region} wants to discuss!",
        "Viral thread claims {topic} is changing everything overnight—read before it gets buried!",
        "Everyone is freaking out over this dramatic {topic} twist spotted in {region}!",
    ],
    "Misinformation": [
        "BREAKING HOAX EXPOSED: Secret elite plot bans {topic} in {region} starting tonight!! Share immediately!",
        "Miracle leaked cure proven to destroy {topic} risk 100% instantly without doctors—censored by media!",
        "CONFIRMED CONSPIRACY: Official agencies faked all {topic} statistics! Wake up and spread the truth!",
        "Unbelievable secret memo proves {topic} was engineered to manipulate citizens of {region}!",
    ],
}

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True); ML_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(33)
    journals = ["Nature", "The Lancet", "IEEE Spectrum", "Brookings Review"]
    topics = ["renewable power", "public health", "inflation", "semiconductor trade", "climate adaptation", "urban transit"]
    regions = ["Europe", "South Asia", "North America", "global markets"]
    texts, labels = [], []
    for cls, tlist in TEMPLATES.items():
        for _ in range(360):
            texts.append(rng.choice(tlist).format(journal=rng.choice(journals), topic=rng.choice(topics), region=rng.choice(regions)))
            labels.append(cls)
    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text", "label"])
        for t, l in zip(texts, labels): w.writerow([t, l])

    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.22, random_state=42, stratify=labels)
    models = {
        "Logistic Regression": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000))]),
        "Calibrated Linear SVM": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", CalibratedClassifierCV(LinearSVC(random_state=42)))]),
        "Passive Aggressive": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", CalibratedClassifierCV(PassiveAggressiveClassifier(random_state=42)))]),
    }
    bench, best_name, best_f1, best_pipe, best_preds = {}, None, -1.0, None, None
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr); preds = pipe.predict(X_te)
        acc, f1 = float(accuracy_score(y_te, preds)), float(f1_score(y_te, preds, average="macro"))
        bench[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
        if f1 > best_f1: best_f1, best_name, best_pipe, best_preds = f1, name, pipe, preds

    cm = confusion_matrix(y_te, best_preds, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES, rotation=15); ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
    ax.set_title(f"Confusion Matrix — {best_name}")
    for i in range(3):
        for j in range(3): ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontweight="bold")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "confusion_matrix.png", dpi=140); plt.close(fig)

    joblib.dump({"model": best_pipe, "model_name": best_name, "classes": CLASSES}, ML_DIR / "model.joblib")
    (ML_DIR / "metrics.json").write_text(json.dumps({"best_model": best_name, "best_accuracy": bench[best_name]["accuracy"], "best_macro_f1": bench[best_name]["macro_f1"], "benchmark": bench, "classes": CLASSES, "samples": len(labels)}, indent=2))
    print("Fake News Major trained!", best_name, bench)

if __name__ == "__main__":
    main()
