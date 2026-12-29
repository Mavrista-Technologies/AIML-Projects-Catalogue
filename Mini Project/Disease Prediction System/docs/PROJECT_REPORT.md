# Project Report: MediSense Lite — Disease Prediction System

## 1. Abstract
Early triage and awareness of likely medical conditions help patients consult the right specialist promptly. **MediSense Lite** is a lightweight, machine-learning-based web application that accepts observed binary symptoms (24 clinical indicators) and predicts the most probable condition across 12 common diseases using a **Random Forest Classifier**. It provides confidence scores, top-3 differential possibilities, specialist suggestions, and preventive precautions inside an intuitive offline web interface.

## 2. Problem Statement
General users often struggle to interpret clusters of overlapping symptoms (such as fever, cough, headache, or fatigue). Manual rule-based checklists are brittle, while cloud APIs raise privacy and cost concerns. There is a need for an interpretable, offline, fast educational triage tool.

## 3. Objectives
1. Generate and structure a clean binary symptom-disease dataset (`1,440` records, `24` features, `12` classes).
2. Train and evaluate an ensemble **Random Forest Classifier** with reproducible train/test splits.
3. Visualize model performance using a **Confusion Matrix** and **Feature Importance** ranking.
4. Deploy the model through a responsive **Flask REST API** and custom web interface.

## 4. Methodology
- **Feature Engineering**: Each patient record is represented as a 24-dimensional binary vector (`0` = absent, `1` = present).
- **Dataset Generation**: `ml/train.py` synthesizes 120 records per disease using core symptom probabilities (`88%`), optional symptom probabilities (`42%`), and background noise (`3%`) to simulate realistic clinical overlap.
- **Model Training**: `RandomForestClassifier(n_estimators=220, max_depth=16, min_samples_split=3, random_state=42)` trained on a stratified 78/22 split.
- **Inference & Explainability**: Returns `predict_proba` rankings so users see uncertainty and differential possibilities instead of a single blind label.

## 5. Results
Exact metrics generated from the training run are saved in `ml/metrics.json` and displayed directly on the dashboard alongside `ml/plots/confusion_matrix.png` and `ml/plots/feature_importance.png`.

## 6. Conclusion & Future Scope
MediSense Lite demonstrates an end-to-end supervised learning pipeline from dataset creation to interactive deployment. Future enhancements include continuous clinical vitals, real anonymized hospital EHR datasets, multi-language support, and integration with persistent patient records (covered in the companion Major Project: *Multi-Disease Prediction Using Machine Learning*).
