# Viva Q&A — Disease Prediction System

**Q1. Why did you choose Random Forest over a single Decision Tree?**
A single decision tree easily overfits noisy symptom combinations. Random Forest averages 220 decorrelated trees (bagging + random feature splits), significantly improving generalization and producing smoother probability estimates via `predict_proba`.

**Q2. What is stratified train-test splitting and why is it important?**
Stratified splitting ensures every disease class keeps the exact same proportion in both the training set and the test set, preventing biased accuracy estimates.

**Q3. How do you handle overlapping symptoms between Flu, Cold, and COVID-19?**
Instead of returning only one hard label, the app ranks the top 3 differential conditions with percentage confidence scores and recommends clinical confirmation.

**Q4. What are the limitations of this project?**
It uses a synthetic binary dataset without patient vitals, age, duration, or lab reports. It is strictly an educational prototype and must not be used for real diagnosis.

**Q5. How can you evaluate a multi-class classifier beyond accuracy?**
Using Macro F1-score (treats all diseases equally regardless of support), per-class precision/recall, and the confusion matrix to inspect which diseases get confused with one another.

**Q6. Why use Flask + vanilla JS instead of Streamlit?**
Flask provides a clean REST API (`/api/predict`) decoupled from the frontend, allowing custom responsive UI design, easy integration with mobile apps, and zero Streamlit rerun overhead.
