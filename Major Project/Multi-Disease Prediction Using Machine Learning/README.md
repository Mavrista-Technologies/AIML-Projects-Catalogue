# MediSense Pro — Multi-Disease Prediction Using Machine Learning (Major Project)

A full-stack capstone **clinical risk screening & analytics platform** supporting **Type 2 Diabetes**, **Heart Disease**, and **Chronic Kidney Disease (CKD)** with multi-model benchmarking, SQLite authentication & history, batch CSV scoring, explainable risk factors, and print-ready reporting.

## Demo Credentials
- **Email:** `admin@medisense.edu`
- **Password:** `admin123`

## Key Features
- **3 Clinical Screening Modules**: Diabetes (8 features), Heart Disease (10 features), Chronic Kidney Disease (8 features).
- **Multi-Model Auto-Benchmark**: Compares **Logistic Regression**, **Random Forest**, and **Gradient Boosting** on every disease and auto-selects the highest **ROC-AUC** model.
- **SQLite Auth & Audit Trail**: Secure password hashing (`werkzeug.security`), clinician registration, persistent assessment history, and one-click CSV export.
- **Batch CSV Screening**: Upload CSV files to score up to 100 patient records per run.
- **Explainable Output**: Highlights top contributing clinical factors and actionable guidance, plus printable report layout.
- **Evaluation Visuals**: Per-disease ROC curves and overall benchmark summary PNGs.

## Quick Start
```bash
pip install -r requirements.txt
python app.py
```
Or double-click **`run.bat`** and open **http://127.0.0.1:5011**.

Run verification tests:
```bash
python tests/test_app.py
```
