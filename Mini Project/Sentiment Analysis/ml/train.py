"""Train script for Sentiment Analysis (Mini Project)."""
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, ML_DIR, PLOT_DIR = ROOT / "data", ROOT / "ml", ROOT / "ml" / "plots"
CLASSES = ["Negative", "Neutral", "Positive"]

DATA = {
    "Positive": [
        "Absolutely love this {item}! Best purchase I have made this year.",
        "Fantastic experience, fast delivery, and amazing {aspect}!",
        "Highly recommend! The {item} works smoothly and exceeded expectations.",
        "Brilliant update! So happy with the improved {aspect} and reliability.",
        "Outstanding quality and super friendly support team. Five stars!",
    ],
    "Neutral": [
        "The {item} arrived on time and works as described in the manual.",
        "Average experience overall. Nothing extraordinary, nothing terrible about {aspect}.",
        "It is an okay {item} for the price, meets basic expectations.",
        "Received the package today. Will test the {aspect} more over the weekend.",
        "Standard performance with acceptable {aspect}. Fairly typical product.",
    ],
    "Negative": [
        "Terrible {item}! Stopped working after two days. Complete waste of money.",
        "Very disappointed with the poor {aspect} and rude customer service.",
        "Worst experience ever. Delayed shipping and broken {item} on arrival.",
        "Do not buy this! Constant crashes and frustrating {aspect}.",
        "Awful quality, misleading description, requesting an immediate refund.",
    ],
}

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True); ML_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(51)
    items = ["product", "laptop", "app", "service", "course", "headphone"]
    aspects = ["battery life", "interface", "sound quality", "performance", "support", "build quality"]
    X, y = [], []
    for cls, tlist in DATA.items():
        for _ in range(360):
            X.append(rng.choice(tlist).format(item=rng.choice(items), aspect=rng.choice(aspects)))
            y.append(cls)
    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text", "sentiment"])
        for t, l in zip(X, y): w.writerow([t, l])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.22, random_state=42, stratify=y)
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    acc, f1 = float(accuracy_score(y_te, preds)), float(f1_score(y_te, preds, average="macro"))

    cm = confusion_matrix(y_te, preds, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
    ax.set_title("Confusion Matrix — Sentiment Analysis")
    for i in range(3):
        for j in range(3): ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontweight="bold")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "confusion_matrix.png", dpi=140); plt.close(fig)

    joblib.dump({"model": pipe, "classes": CLASSES}, ML_DIR / "model.joblib")
    (ML_DIR / "metrics.json").write_text(json.dumps({"model_name": "TF-IDF + Logistic Regression", "accuracy": round(acc, 4), "macro_f1": round(f1, 4), "samples": len(y)}, indent=2))
    print(f"Sentiment Mini trained! Acc={acc:.4f} F1={f1:.4f}")

if __name__ == "__main__":
    main()
