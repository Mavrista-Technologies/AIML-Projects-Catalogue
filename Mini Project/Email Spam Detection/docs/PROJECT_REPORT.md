# Project Report: MailGuard Lite — Email Spam Detection
## 1. Abstract
MailGuard Lite classifies raw email content into **Spam** or **Safe (Ham)** using a **TF-IDF vectorizer** (1–2 n-grams, English stop-word removal) paired with a **Multinomial Naive Bayes** classifier. It highlights suspicious trigger keywords, currency patterns, and links while visualizing Confusion Matrix and ROC metrics.
## 2. Methodology
- Dataset: 1,000 balanced emails (`data/dataset.csv`).
- Split: Stratified 78/22 train/test.
- Pipeline: `TfidfVectorizer(ngram_range=(1,2))` -> `MultinomialNB(alpha=0.35)`.
## 3. Conclusion
Demonstrates classical NLP text classification end-to-end with low latency and zero external API dependence. For multi-class phishing/malware/BEC threat detection with Deep Learning (MLP), see the companion Major Project.
