"""Train & Benchmark script for Intelligent Email Threat Detection Using Deep Learning (Major Project).
Classifies emails into 4 threat classes: Safe, Spam, Phishing, Malware/BEC.
Benchmarks Naive Bayes, Logistic Regression, and Deep Neural Network (MLP 128-64-32 with ReLU/Adam).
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ML_DIR = ROOT / "ml"
PLOT_DIR = ML_DIR / "plots"

CLASSES = ["Safe", "Spam", "Phishing", "Malware/BEC"]

TEMPLATES = {
    "Safe": [
        "Hi {name}, please review the attached {doc} before our {meeting} on {day}.",
        "Team update: the staging deployment passed all integration checks. Release scheduled for {day}.",
        "Reminder: Faculty seminar on Machine Learning starts at {time} in Auditorium B.",
        "Thank you for your payment for invoice #{num}. Receipt is stored in your customer portal.",
        "Can we reschedule our {meeting} to {day} at {time}? Let me know what works.",
        "Welcome to the onboarding workshop! Here is the syllabus and reading list for Week 1.",
    ],
    "Spam": [
        "CONGRATULATIONS! You won a {prize}! Click {url} now to claim your FREE gift today!",
        "Mega Clearance Sale: {pct}% OFF luxury watches, gadgets & supplements! Buy now {url}.",
        "Earn {prize} weekly from home with zero experience! Guaranteed payout. Join {url}.",
        "Double your Bitcoin in 24 hours! Exclusive VIP crypto signal group: {url}.",
        "Pre-approved instant loan of {prize}! Zero paperwork, no credit check. Apply {url}.",
    ],
    "Phishing": [
        "URGENT Security Alert: Your {acct} password expires in 2 hours. Re-authenticate at {url}.",
        "Your {acct} account has been temporarily locked due to suspicious sign-in. Verify OTP at {url}.",
        "HR Notice: Mandatory payroll banking update required today. Submit login details at {url}.",
        "IT Helpdesk: Mailbox storage 99% full. Confirm credentials immediately to prevent loss: {url}.",
        "Bank Alert: Unauthorized transaction of {prize} detected. Cancel immediately via {url}.",
    ],
    "Malware/BEC": [
        "CEO Request: Are you at your desk? Wire {prize} urgently to new vendor account. Keep confidential.",
        "Attached overdue invoice #{num}.zip — enable macros inside document to view payment breakdown.",
        "Updated purchase order PO-{num}.exe attached. Open immediately and confirm wire transfer receipt.",
        "From CFO: Process urgent confidential transfer of {prize} before market close today. Do not call.",
        "Courier failure notice: Open attached shipping_label_{num}.scr to reschedule parcel release.",
    ],
}


def generate_dataset(n_per_class: int = 350, seed: int = 77):
    rng = np.random.default_rng(seed)
    names = ["Priya", "Rohan", "Sarah", "David", "Ananya", "Lucas"]
    docs = ["quarterly spec", "design review", "lab report", "budget sheet", "API notes"]
    meetings = ["standup", "sprint review", "capstone sync", "client call"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    times = ["9:30 AM", "11:00 AM", "2:00 PM", "4:30 PM"]
    prizes = ["$5,000", "$12,500", "$50,000", "$85,000", "iPhone 16"]
    urls = ["http://verify-login.top", "http://secure-reset.xyz", "http://claim-bonus.click", "http://auth-check.ru"]
    accts = ["Microsoft 365", "PayPal", "Corporate VPN", "Bank", "Google Workspace"]
    pcts = ["75", "80", "90"]

    texts, labels = [], []
    for cls, tlist in TEMPLATES.items():
        for _ in range(n_per_class):
            t = rng.choice(tlist).format(
                name=rng.choice(names), doc=rng.choice(docs), meeting=rng.choice(meetings),
                day=rng.choice(days), time=rng.choice(times), prize=rng.choice(prizes),
                url=rng.choice(urls), acct=rng.choice(accts), pct=rng.choice(pcts),
                num=int(rng.integers(1000, 9999)),
            )
            texts.append(t)
            labels.append(cls)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "dataset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "threat_class"])
        for t, l in zip(texts, labels):
            w.writerow([t, l])
    return texts, np.array(labels)


def main() -> None:
    ML_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    texts, y = generate_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.22, random_state=42, stratify=y
    )

    models = {
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2500)),
            ("clf", MultinomialNB(alpha=0.3)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2500)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Deep MLP Neural Net": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2500)),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation="relu", max_iter=25, random_state=42)),
        ]),
    }

    benchmark = {}
    best_name, best_f1, best_pipe = None, -1.0, None
    best_preds = None

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="macro"))
        benchmark[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4)}
        if f1 >= best_f1:
            best_f1, best_name, best_pipe, best_preds = f1, name, pipe, preds

    # Confusion matrix for best model
    cm = confusion_matrix(y_test, best_preds, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cm, cmap="Purples")
    ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=20)
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {best_name}")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#0f172a", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "confusion_matrix.png", dpi=145)
    plt.close(fig)

    # Benchmark bar chart
    names = list(benchmark.keys())
    accs = [benchmark[n]["accuracy"] for n in names]
    f1s = [benchmark[n]["macro_f1"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(x - 0.18, accs, width=0.35, label="Accuracy", color="#6366f1")
    ax.bar(x + 0.18, f1s, width=0.35, label="Macro F1", color="#06b6d4")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=10)
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Email Threat Detection — Model Comparison")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "model_comparison.png", dpi=145)
    plt.close(fig)

    joblib.dump({"model": best_pipe, "model_name": best_name, "classes": CLASSES}, ML_DIR / "model.joblib")
    metrics = {
        "best_model": best_name,
        "best_accuracy": benchmark[best_name]["accuracy"],
        "best_macro_f1": benchmark[best_name]["macro_f1"],
        "total_samples": len(y),
        "classes": CLASSES,
        "benchmark": benchmark,
    }
    with open(ML_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Email Threat DL trained!", best_name, benchmark)


if __name__ == "__main__":
    main()
