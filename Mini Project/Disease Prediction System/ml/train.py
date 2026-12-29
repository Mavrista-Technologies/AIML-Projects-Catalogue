"""Train script for Disease Prediction System (Mini Project).
Generates a realistic symptom-disease dataset, trains a RandomForestClassifier,
saves evaluation plots, metrics.json, and model.joblib.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ML_DIR = ROOT / "ml"
PLOT_DIR = ML_DIR / "plots"

SYMPTOMS = [
    "fever", "cough", "fatigue", "headache", "sore_throat",
    "shortness_of_breath", "chest_pain", "nausea", "vomiting", "diarrhea",
    "abdominal_pain", "joint_pain", "skin_rash", "itching", "chills",
    "sweating", "loss_of_appetite", "weight_loss", "frequent_urination",
    "excessive_thirst", "blurred_vision", "dizziness", "body_ache", "runny_nose",
]

DISEASE_PROFILES = {
    "Common Cold": {
        "core": ["cough", "sore_throat", "runny_nose", "headache"],
        "optional": ["fever", "fatigue", "body_ache"],
        "specialist": "General Physician",
        "precautions": ["Stay hydrated and rest well", "Warm saline gargles for sore throat", "Use steam inhalation", "Consult a doctor if fever persists >3 days"],
    },
    "Influenza (Flu)": {
        "core": ["fever", "cough", "body_ache", "fatigue", "chills"],
        "optional": ["headache", "sore_throat", "sweating", "runny_nose"],
        "specialist": "General Physician",
        "precautions": ["Complete bed rest and fluids", "Isolate to prevent spread", "Take antipyretics as prescribed", "Seek urgent care for breathing trouble"],
    },
    "COVID-19": {
        "core": ["fever", "cough", "fatigue", "shortness_of_breath"],
        "optional": ["sore_throat", "headache", "body_ache", "loss_of_appetite", "chest_pain"],
        "specialist": "Pulmonologist / Internal Medicine",
        "precautions": ["Self-isolate and get an RT-PCR/RAT test", "Monitor oxygen saturation (SpO2)", "Wear a mask around others", "Stay hydrated and seek care if SpO2 < 94%"],
    },
    "Malaria": {
        "core": ["fever", "chills", "sweating", "headache"],
        "optional": ["nausea", "vomiting", "fatigue", "body_ache"],
        "specialist": "Infectious Disease Specialist",
        "precautions": ["Get a blood smear/RDT test immediately", "Avoid self-medicating with antibiotics", "Use mosquito nets and repellents", "Maintain electrolyte hydration"],
    },
    "Dengue Fever": {
        "core": ["fever", "joint_pain", "body_ache", "headache", "skin_rash"],
        "optional": ["nausea", "vomiting", "fatigue", "loss_of_appetite"],
        "specialist": "Internal Medicine",
        "precautions": ["Monitor platelet count regularly", "Avoid NSAIDs (like ibuprofen/aspirin)", "Drink plenty of ORS and fluids", "Watch for bleeding or severe abdominal pain"],
    },
    "Typhoid": {
        "core": ["fever", "abdominal_pain", "loss_of_appetite", "headache", "fatigue"],
        "optional": ["diarrhea", "nausea", "chills", "weight_loss"],
        "specialist": "Internal Medicine",
        "precautions": ["Drink boiled/filtered water only", "Eat soft, easily digestible meals", "Complete the prescribed antibiotic course", "Maintain strict hand hygiene"],
    },
    "Gastroenteritis": {
        "core": ["nausea", "vomiting", "diarrhea", "abdominal_pain"],
        "optional": ["fever", "fatigue", "loss_of_appetite", "dizziness"],
        "specialist": "Gastroenterologist",
        "precautions": ["Rehydrate frequently with ORS", "Avoid spicy, oily, and dairy foods", "Rest and monitor urine output", "Seek care if unable to keep fluids down"],
    },
    "Allergic Dermatitis": {
        "core": ["skin_rash", "itching"],
        "optional": ["runny_nose", "headache", "fatigue"],
        "specialist": "Dermatologist",
        "precautions": ["Avoid known allergens and harsh soaps", "Apply soothing calamine/moisturizer", "Do not scratch affected areas", "Consult a dermatologist for antihistamines"],
    },
    "Type 2 Diabetes": {
        "core": ["frequent_urination", "excessive_thirst", "fatigue", "weight_loss"],
        "optional": ["blurred_vision", "dizziness", "itching", "loss_of_appetite"],
        "specialist": "Endocrinologist",
        "precautions": ["Check fasting & HbA1c blood glucose", "Adopt a low-glycemic balanced diet", "Exercise regularly (30 min/day)", "Follow up with an endocrinologist"],
    },
    "Hypertension": {
        "core": ["headache", "dizziness", "chest_pain", "shortness_of_breath"],
        "optional": ["blurred_vision", "fatigue", "sweating", "nausea"],
        "specialist": "Cardiologist",
        "precautions": ["Check blood pressure promptly", "Reduce sodium intake", "Avoid smoking, alcohol, and stress", "Seek emergency care for severe chest pain"],
    },
    "Asthma Exacerbation": {
        "core": ["shortness_of_breath", "cough", "chest_pain"],
        "optional": ["fatigue", "dizziness", "sweating", "runny_nose"],
        "specialist": "Pulmonologist",
        "precautions": ["Use prescribed rescue inhaler", "Avoid dust, smoke, and cold triggers", "Sit upright and breathe slowly", "Seek ER care if symptoms do not ease"],
    },
    "Migraine": {
        "core": ["headache", "nausea", "blurred_vision", "dizziness"],
        "optional": ["vomiting", "fatigue", "loss_of_appetite"],
        "specialist": "Neurologist",
        "precautions": ["Rest in a quiet, dark room", "Stay hydrated and avoid screen glare", "Track trigger foods and sleep schedule", "Consult a neurologist if frequent"],
    },
}


def generate_dataset(samples_per_disease: int = 120, seed: int = 42) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    diseases = list(DISEASE_PROFILES.keys())
    X_rows = []
    y_rows = []

    for label, profile in DISEASE_PROFILES.items():
        for _ in range(samples_per_disease):
            vec = np.zeros(len(SYMPTOMS), dtype=int)
            for s in profile["core"]:
                if rng.random() < 0.88:
                    vec[SYMPTOMS.index(s)] = 1
            for s in profile["optional"]:
                if rng.random() < 0.42:
                    vec[SYMPTOMS.index(s)] = 1
            # Mild random noise to reflect real-world ambiguity
            for i in range(len(SYMPTOMS)):
                if vec[i] == 0 and rng.random() < 0.03:
                    vec[i] = 1
            if vec.sum() == 0:
                vec[SYMPTOMS.index(profile["core"][0])] = 1
            X_rows.append(vec)
            y_rows.append(label)

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_rows)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "dataset.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(SYMPTOMS + ["disease"])
        for row, label in zip(X_rows, y_rows):
            writer.writerow(list(map(int, row)) + [label])

    return X, y, diseases


def plot_confusion_matrix(y_true, y_pred, labels, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Disease")
    ax.set_ylabel("Actual Disease")
    ax.set_title("Confusion Matrix — Disease Prediction (Random Forest)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#1e293b", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(importances, feature_names, out_path: Path) -> None:
    idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh([feature_names[i].replace("_", " ").title() for i in idx], importances[idx], color="#0ea5e9")
    ax.set_xlabel("Gini Importance")
    ax.set_title("Top 15 Most Influential Symptoms")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ML_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, diseases = generate_dataset(samples_per_disease=120, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.22, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=220,
        max_depth=16,
        min_samples_split=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True)

    plot_confusion_matrix(y_test, y_pred, diseases, PLOT_DIR / "confusion_matrix.png")
    plot_feature_importance(model.feature_importances_, SYMPTOMS, PLOT_DIR / "feature_importance.png")

    artifact = {
        "model": model,
        "symptoms": SYMPTOMS,
        "diseases": list(model.classes_),
        "profiles": DISEASE_PROFILES,
    }
    joblib.dump(artifact, ML_DIR / "model.joblib")

    metrics = {
        "model_name": "Random Forest Classifier",
        "accuracy": round(acc, 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "num_samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "num_symptoms": len(SYMPTOMS),
        "num_diseases": len(diseases),
        "classes": list(model.classes_),
    }
    with open(ML_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Training complete! Accuracy: {acc:.4f}, Macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
