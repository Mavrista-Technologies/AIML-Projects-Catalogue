"""Train script for Email Spam Detection (Mini Project).
Generates a balanced realistic spam/ham email dataset, trains TF-IDF + MultinomialNB,
saves model.joblib, metrics.json, and evaluation plots.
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ML_DIR = ROOT / "ml"
PLOT_DIR = ML_DIR / "plots"

SPAM_TEMPLATES = [
    "Congratulations! You have WON a {prize}! Click {url} now to claim your FREE reward today.",
    "URGENT: Your {acct} account will be suspended within 24 hours. Verify password immediately at {url}.",
    "Limited time offer! Get {pct}% OFF on {item}. Buy now, no credit check required! {url}",
    "Dear winner, your email was selected in our international lottery for {prize}. Reply with bank details.",
    "Earn {prize} per week working from home! Guaranteed cash bonus. Register free at {url}.",
    "Final Notice: Unclaimed parcel waiting. Pay small shipping fee at {url} to release delivery.",
    "Hot crypto alert! Double your Bitcoin in 48 hours with zero risk. Join VIP channel {url}.",
    "Pre-approved personal loan up to {prize} at 0% interest! Instant approval, apply now: {url}.",
    "FREE trial expired? No problem! Claim exclusive voucher worth {prize} before midnight: {url}.",
    "Security alert: unusual login attempt on {acct}. Reset PIN immediately using {url}.",
]

HAM_TEMPLATES = [
    "Hi {name}, please find attached the {doc} for tomorrow's {meeting}. Let me know if anything needs edits.",
    "Reminder: Our {meeting} is scheduled for {day} at {time} in Room 204. Agenda is shared on the portal.",
    "Thanks for sending over the {doc}. I reviewed section 2 and everything looks great for the sprint.",
    "Hey {name}, are we still meeting for coffee on {day} after the lecture? Text me when you are free.",
    "Your library book '{item}' is due on {day}. You can renew it online through the campus portal.",
    "Weekly update: API tests passed and the staging build is ready for QA review before {day}.",
    "Dear {name}, thank you for submitting your assignment. Grades will be posted by {day} afternoon.",
    "Could you please share the updated slide deck for the {meeting}? The client asked for Q3 metrics.",
    "Invoice #{num} for office supplies has been approved and processed by the finance team.",
    "Happy birthday {name}! Hope you have a wonderful weekend celebrating with friends and family.",
]


def generate_dataset(n_per_class: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    prizes = ["$5,000", "$10,000", "$1,000,000", "iPhone 16 Pro", "$2,500 Gift Card", "$500 Cash"]
    urls = ["http://claim-now.xyz", "http://verify-secure.top", "http://fast-bonus.ru", "http://free-win.click", "http://bit.ly/3x9Claim"]
    accts = ["PayPal", "Bank", "Prime", "CloudMail", "Wallet"]
    pcts = ["70", "80", "90", "95"]
    items = ["smartwatches", "luxury meds", "designer bags", "Machine Learning Handbook", "software license"]
    names = ["Priya", "Alex", "Rohan", "Sarah", "Daniel", "Maya", "Vikram", "Emma"]
    docs = ["quarterly report", "project proposal", "lab notes", "budget sheet", "design spec", "meeting minutes"]
    meetings = ["team standup", "capstone review", "faculty seminar", "client demo", "study group"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    times = ["10:00 AM", "2:30 PM", "4:00 PM", "11:15 AM"]

    texts, labels = [], []
    for _ in range(n_per_class):
        t = rng.choice(SPAM_TEMPLATES).format(
            prize=rng.choice(prizes), url=rng.choice(urls), acct=rng.choice(accts),
            pct=rng.choice(pcts), item=rng.choice(items),
        )
        if rng.random() < 0.35:
            t += " Act fast! Offer ends tonight."
        texts.append(t)
        labels.append(1)

    for _ in range(n_per_class):
        t = rng.choice(HAM_TEMPLATES).format(
            name=rng.choice(names), doc=rng.choice(docs), meeting=rng.choice(meetings),
            day=rng.choice(days), time=rng.choice(times), item=rng.choice(items),
            num=int(rng.integers(1000, 9999)),
        )
        if rng.random() < 0.3:
            t += " Best regards."
        texts.append(t)
        labels.append(0)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        for txt, lbl in zip(texts, labels):
            w.writerow([txt, "spam" if lbl == 1 else "ham"])
    return texts, np.array(labels)


def main() -> None:
    ML_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    texts, y = generate_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.22, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=3000)),
        ("clf", MultinomialNB(alpha=0.35)),
    ])
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))
    auc = float(roc_auc_score(y_test, probs))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Ham (Safe)", "Spam"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Ham (Safe)", "Spam"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Email Spam Detector")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#0f172a", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "confusion_matrix.png", dpi=145)
    plt.close(fig)

    # ROC plot
    fpr, tpr, _ = roc_curve(y_test, probs)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, color="#ef4444", lw=2.2, label=f"Multinomial NB (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Email Spam Detector")
    ax.legend(loc="lower right"); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "roc_curve.png", dpi=145)
    plt.close(fig)

    joblib.dump(pipe, ML_DIR / "model.joblib")
    metrics = {
        "model_name": "TF-IDF + Multinomial Naive Bayes",
        "accuracy": round(acc, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "total_samples": len(y),
        "train_samples": len(y_train),
        "test_samples": len(y_test),
    }
    with open(ML_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Spam model trained! Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")


if __name__ == "__main__":
    main()
