"""Train script for Fake News Detection (Mini Project)."""
from __future__ import annotations

import csv, json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, ML_DIR, PLOT_DIR = ROOT / "data", ROOT / "ml", ROOT / "ml" / "plots"

FAKE = [
    "SHOCKING! Scientists hide secret cure that eliminates {topic} overnight without medicine!",
    "BREAKING: Government secretly bans {topic} starting tomorrow! Share before they delete this!",
    "Miracle discovery! Doctors furious after {person} reveals {topic} conspiracy!",
    "Unbelievable leaked memo proves {topic} was completely staged by elites!! Wake up!",
    "You won't believe what happens when you drink this {topic} tonic every morning—100% guaranteed!",
    "EXPOSED: Mainstream media refuses to report the truth about {topic} hoax!",
]
REAL = [
    "According to a peer-reviewed study published in Nature, researchers observed measurable trends in {topic}.",
    "The Ministry of Finance announced updated policy guidelines regarding {topic} following a quarterly review.",
    "Officials confirmed during Tuesday's press briefing that {topic} initiatives will roll out across three phases.",
    "A multicenter clinical report led by Dr. {person} noted moderate improvements in {topic} outcomes.",
    "Economic analysts report steady growth in the {topic} sector, citing verified annual filing data.",
    "University researchers released an open dataset to help benchmark transparency in {topic} reporting.",
]

def generate_dataset(n=450, seed=12):
    rng = np.random.default_rng(seed)
    topics = ["solar energy", "public health", "inflation", "AI regulation", "vaccine trials", "clean water", "election polling", "education budgets"]
    people = ["Mehta", "Carter", "Patel", "Lin", "Nair", "Gomez"]
    X, y = [], []
    for _ in range(n):
        X.append(rng.choice(FAKE).format(topic=rng.choice(topics), person=rng.choice(people))); y.append(1)
        X.append(rng.choice(REAL).format(topic=rng.choice(topics), person=rng.choice(people))); y.append(0)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text", "label"])
        for t, l in zip(X, y): w.writerow([t, "fake" if l == 1 else "real"])
    return X, np.array(y)

def main():
    ML_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = generate_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.22, random_state=42, stratify=y)
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")), ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    acc, f1, auc = float(accuracy_score(y_te, preds)), float(f1_score(y_te, preds)), float(roc_auc_score(y_te, probs))

    cm = confusion_matrix(y_te, preds)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.imshow(cm, cmap="Oranges")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Real", "Fake"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Real", "Fake"])
    ax.set_title("Confusion Matrix — Fake News Detector")
    for i in range(2):
        for j in range(2): ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontweight="bold")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "confusion_matrix.png", dpi=140); plt.close(fig)

    fpr, tpr, _ = roc_curve(y_te, probs)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(fpr, tpr, color="#ea580c", lw=2.2, label=f"LR AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8"); ax.legend(); ax.grid(alpha=0.25)
    ax.set_title("ROC Curve — Fake News Detector")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "roc_curve.png", dpi=140); plt.close(fig)

    joblib.dump(pipe, ML_DIR / "model.joblib")
    (ML_DIR / "metrics.json").write_text(json.dumps({"model_name": "TF-IDF + Logistic Regression", "accuracy": round(acc, 4), "f1_score": round(f1, 4), "roc_auc": round(auc, 4), "samples": len(y)}, indent=2))
    print(f"Fake News Mini trained! Acc={acc:.4f} AUC={auc:.4f}")

if __name__ == "__main__":
    main()
