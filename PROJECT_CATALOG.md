# AI & ML College Project Catalog — Master Completion Tracker

All **16 sellable college projects** (8 Mini Projects + 8 Major Capstone Projects) are built, trained, and verified with automated Flask smoke tests, offline responsive UIs, `run.bat` Windows launchers, `README.md`, and complete `docs/` packs (`PROJECT_REPORT.md`, `ARCHITECTURE.md`, `PPT_OUTLINE.md`, `VIVA_QA.md`).

## Tech Stack
- **Mini Projects (Ports `5001–5008`)**: Python, Flask, scikit-learn / OpenCV, NumPy, Matplotlib, Joblib, clean offline HTML/CSS/JS UI.
- **Major Projects (Ports `5011–5018`)**: Python, Flask REST API, multi-model benchmarks / Deep MLP / LBPH Face Recognition / hybrid recommenders, SQLite persistence (plus Auth in MediSense Pro), CSV exports, dark-mode dashboard UI.

## Verified Completion Matrix (16 / 16 Complete)

| # | Track | Mini Project | Port | Mini Status & Metric | Major Project | Port | Major Status & Metric |
|---|---|---|---|---|---|---|---|
| 1 | Healthcare | Disease Prediction System | `5001` | ✅ **Done** (Acc **92.11%**, F1 **92.13%**) | Multi-Disease Prediction Using Machine Learning | `5011` | ✅ **Done** (AUC: Diabetes **0.925**, Heart **0.954**, CKD **0.981**) |
| 2 | Cybersecurity | Email Spam Detection | `5002` | ✅ **Done** (Acc **100%**, AUC **1.00**) | Intelligent Email Threat Detection Using Deep Learning | `5012` | ✅ **Done** (Deep MLP, 4-class, F1 **1.00**) |
| 3 | Computer Vision | Face Mask Detection | `5003` | ✅ **Done** (OpenCV Haar + HSV, Smoke OK) | Real-Time Face Recognition & Attendance System | `5013` | ✅ **Done** (OpenCV LBPH + SQLite, Smoke OK) |
| 4 | Misinformation | Fake News Detection | `5004` | ✅ **Done** (Acc **100%**, AUC **1.00**) | AI-Powered Fake News Detection and Verification | `5014` | ✅ **Done** (3-class + Domain Audit, F1 **1.00**) |
| 5 | PropTech | House Price Prediction | `5005` | ✅ **Done** (R² **0.9788**, MAE **$20,552**) | Real Estate Price Prediction and Recommendation System | `5015` | ✅ **Done** (GB R² **0.9905**, MAE **$14,677** + Cosine Rec) |
| 6 | HR Tech | Resume Screening System | `5006` | ✅ **Done** (TF-IDF + Skill Gap, Smoke OK) | AI-Powered Recruitment and Resume Ranking Platform | `5016` | ✅ **Done** (Multi-cand Ranker + SQLite + CSV, Smoke OK) |
| 7 | NLP Analytics | Sentiment Analysis | `5007` | ✅ **Done** (3-class Acc **100%**, F1 **1.00**) | Social Media Sentiment Analysis Using NLP | `5017` | ✅ **Done** (Batch Feed + Hashtags + SQLite + CSV, F1 **1.00**) |
| 8 | EdTech | Student Performance Prediction | `5008` | ✅ **Done** (R² **0.8182**, MAE **2.63 pts**) | AI-Based Student Performance Analytics System | `5018` | ✅ **Done** (GB R² **0.8258**, Risk Acc **97.35%** + SQLite) |

---

## How Any Student Runs a Project
1. Open the project folder.
2. Run once: `pip install -r requirements.txt`
3. Double-click **`run.bat`** — the browser opens automatically at the assigned local port!
4. Run `python tests/test_app.py` anytime to verify everything works cleanly.

*Note on Synthetic Datasets: All tabular/text models are trained on realistic, deterministic synthetic datasets (`data/*.csv`) so projects run 100% offline with zero broken download links. Each `README.md` / `docs/PROJECT_REPORT.md` clearly documents this for academic transparency.*
