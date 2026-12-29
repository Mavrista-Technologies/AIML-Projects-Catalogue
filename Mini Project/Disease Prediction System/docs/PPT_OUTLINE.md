# PPT Outline — Disease Prediction System (10 Slides)

1. **Title Slide**: MediSense Lite — Symptom-Based Disease Prediction System (Student Name, Roll No, Guide, Dept)
2. **Introduction**: Role of AI/ML in preliminary healthcare triage and symptom analysis
3. **Problem Statement**: Overlapping symptoms, delayed specialist selection, privacy of cloud checkers
4. **Objectives & Scope**: 24 symptoms, 12 conditions, offline web app, interpretable top-3 output
5. **System Architecture**: Mermaid/flow diagram (Browser -> Flask API -> Random Forest -> Guidance)
6. **Dataset & Preprocessing**: 1,440 binary symptom records, stratified train/test split, noise modeling
7. **Algorithm Selection**: Why Random Forest works well on binary tabular data & avoids overfitting
8. **Evaluation Metrics**: Accuracy, Macro F1, Confusion Matrix, Feature Importance plots
9. **Live Demo Screenshots**: Symptom selection screen, prediction card, differential possibilities
10. **Conclusion, Limitations & Future Scope**: Educational disclaimer, real EHR upgrade path
