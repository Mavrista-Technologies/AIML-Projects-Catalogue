# Viva Q&A — Multi-Disease Prediction Using Machine Learning

**Q1. Why select models by ROC-AUC instead of plain Accuracy?**
Medical datasets can be imbalanced. ROC-AUC measures ranking/discrimination quality across all probability thresholds, ensuring the model reliably separates high-risk from low-risk patients.

**Q2. Why does Logistic Regression need `StandardScaler` while Random Forest does not?**
Logistic Regression uses gradient/regularization optimization sensitive to feature scale (e.g., cholesterol ~240 vs. ST depression ~1.1). Tree-based models split on thresholds per feature, so they are scale-invariant.

**Q3. How are passwords stored securely in SQLite?**
Never in plaintext. They are salted and hashed using `werkzeug.security.generate_password_hash` and verified with `check_password_hash`.

**Q4. How do you explain individual risk predictions?**
By combining global normalized feature importance (or standardized absolute coefficients) with each patient's z-score deviation from the training mean to highlight the top 4 contributing measurements.

**Q5. How does this Major Project improve on the Mini Project?**
It shifts from binary symptom lookup to 3 continuous lab/vital-based clinical modules, adds multi-model benchmarking, ROC curves, authentication, SQLite history, CSV batch scoring, and exportable/printable reports.
