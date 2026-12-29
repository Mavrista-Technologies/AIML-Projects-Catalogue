"""Train & Benchmark script for Social Media Sentiment Analysis Using NLP (Major Project)."""
from __future__ import annotations
import csv, json, re
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, ML_DIR, PLOT_DIR = ROOT / "data", ROOT / "ml", ROOT / "ml" / "plots"

def clean_social(text: str) -> str:
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-zA-Z0-9\s!?.']", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()

SAMPLES = {
    "Positive": [
        "Just tried the new {brand} launch and wow it is incredible! #love #tech",
        "Shoutout to @{brand} support for solving my issue in 5 minutes! Best service ever!",
        "Loving the battery upgrade on {brand} this week. Totally worth it! #recommended",
        "Huge win for {brand}! Smooth performance and super clean UI.",
    ],
    "Neutral": [
        "Watching the @{brand} keynote livestream right now. Curious to see the specs.",
        "{brand} announced a software update scheduled for next Monday. #news",
        "Comparing {brand} pricing with two other options before deciding.",
        "Picked up the {brand} starter kit today. Will post feedback later.",
    ],
    "Negative": [
        "App keeps crashing after the latest @{brand} update! So frustrating #bug #fail",
        "Terrible delivery delay from {brand} again. Worst customer experience.",
        "Disappointed with {brand} price hike and zero meaningful features. #notworthit",
        "Canceling my {brand} subscription today—constant outages all week!",
    ],
}

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True); ML_DIR.mkdir(parents=True, exist_ok=True); PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(64)
    brands = ["NovaPay", "CloudBox", "EcoDrive", "StreamX", "PulseFit"]
    texts, labels = [], []
    for cls, tlist in SAMPLES.items():
        for _ in range(360):
            texts.append(clean_social(rng.choice(tlist).format(brand=rng.choice(brands))))
            labels.append(cls)
    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["cleaned_text", "sentiment"])
        for t, l in zip(texts, labels): w.writerow([t, l])

    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.22, random_state=42, stratify=labels)
    models = {
        "Multinomial Naive Bayes": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", MultinomialNB(alpha=0.4))]),
        "Logistic Regression": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000))]),
    }
    bench, best_name, best_f1, best_pipe = {}, None, -1.0, None
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr); preds = pipe.predict(X_te)
        acc, f1 = float(accuracy_score(y_te, preds)), float(f1_score(y_te, preds, average="macro"))
        bench[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
        if f1 >= best_f1: best_f1, best_name, best_pipe = f1, name, pipe

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    names = list(bench.keys())
    ax.bar(names, [bench[n]["macro_f1"] for n in names], color=["#06b6d4", "#10b981"])
    ax.set_ylim(0.85, 1.02); ax.set_ylabel("Macro F1"); ax.set_title("Social Media NLP Model Benchmark")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "benchmark.png", dpi=140); plt.close(fig)

    joblib.dump({"model": best_pipe, "model_name": best_name}, ML_DIR / "model.joblib")
    (ML_DIR / "metrics.json").write_text(json.dumps({"best_model": best_name, "best_accuracy": bench[best_name]["accuracy"], "best_macro_f1": bench[best_name]["macro_f1"], "benchmark": bench, "samples": len(labels)}, indent=2))
    print("Social Sentiment Major trained!", best_name, bench)

if __name__ == "__main__":
    main()
