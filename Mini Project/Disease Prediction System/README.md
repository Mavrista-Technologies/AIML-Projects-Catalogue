# MediSense Lite — Disease Prediction System (Mini Project)

A clean, self-contained **symptom-based disease prediction web application** built with **Python, Flask, scikit-learn (Random Forest), Matplotlib, and a responsive offline HTML/CSS/JS interface**.

## Key Features
- Interactive checklist of **24 common clinical symptoms** with instant search and selection counter.
- Predicts among **12 medical conditions** using a trained **Random Forest Classifier**.
- Displays the **primary prediction**, **confidence score**, **recommended specialist**, **next-step precautions**, and **top 2 differential possibilities**.
- Built-in **Model Performance Insights** section showing exact accuracy, Macro F1, **Confusion Matrix**, and **Top 15 Feature Importances**.
- Zero external CDN dependency — works completely offline after `pip install`.

## Folder Structure
```text
Disease Prediction System/
├── app.py                   # Flask server & REST API
├── ml/
│   ├── train.py             # Dataset generator, Random Forest trainer & plots
│   ├── model.joblib         # Pre-trained model artifact
│   ├── metrics.json         # Evaluation metrics
│   └── plots/               # confusion_matrix.png, feature_importance.png
├── data/dataset.csv         # 1,440-row synthetic clinical symptom dataset
├── templates/index.html     # Responsive frontend UI
├── static/style.css         # Modern clinical styling
├── static/app.js            # Interactive API client
├── docs/                    # Report, Architecture, PPT outline & Viva Q&A
├── tests/test_app.py        # Automated smoke tests
├── requirements.txt
└── run.bat                  # One-click Windows launcher
```

## Quick Start (Windows)
1. Install Python 3.10+ and run:
   ```bash
   pip install -r requirements.txt
   ```
2. Double-click **`run.bat`** (or run `python app.py`).
3. Open **http://127.0.0.1:5001** in your browser.

To retrain the model from scratch:
```bash
python ml/train.py
```

To run automated verification tests:
```bash
python tests/test_app.py
```

## Educational Disclaimer
This project is strictly for **academic and educational demonstration** using a synthetic symptom-disease dataset. It is **not** a medical diagnostic device.
