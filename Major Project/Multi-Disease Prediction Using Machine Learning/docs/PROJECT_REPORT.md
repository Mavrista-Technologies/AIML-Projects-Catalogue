# Project Report: MediSense Pro — Multi-Disease Prediction Using Machine Learning

## 1. Abstract
Chronic non-communicable diseases—diabetes, cardiovascular disease, and chronic kidney disease (CKD)—account for a major share of preventable morbidity worldwide. **MediSense Pro** is a full-stack multi-disease clinical risk prediction platform that benchmarks three supervised learning algorithms (**Logistic Regression**, **Random Forest**, and **Gradient Boosting**) across three distinct clinical datasets, automatically deploys the best ROC-AUC model per disease, and provides authentication, persistent SQLite audit logs, batch CSV screening, and explainable factor breakdowns.

## 2. System Modules
1. **Authentication & Role Management**: Secure hashed login and registration using `werkzeug.security` and Flask sessions.
2. **Multi-Disease Inference Engine**: Dynamic schema-driven scoring engine for Diabetes, Heart Disease, and CKD.
3. **Model Benchmarking Pipeline**: Automated stratified split, ROC-AUC/Accuracy/F1 comparison, and curve visualization.
4. **Batch Screening & Reporting**: CSV upload scoring (up to 100 rows), SQLite history table, CSV export, and print-ready report CSS.

## 3. Methodology
Each module synthesizes `900` realistic clinical records saved in `data/*.csv`, splits them 78/22 with stratification, and evaluates:
- `StandardScaler + LogisticRegression`
- `RandomForestClassifier (n_estimators=220)`
- `GradientBoostingClassifier (n_estimators=160, learning_rate=0.06)`

Exact test metrics are recorded in `ml/metrics.json` and plotted as `ml/plots/*_roc.png` and `ml/plots/benchmark_summary.png`.

## 4. Conclusion
MediSense Pro fulfills all capstone requirements for an end-to-end applied ML system with production-style persistence, explainability, and multi-model justification. Educational prototype only—not for real clinical diagnosis.
