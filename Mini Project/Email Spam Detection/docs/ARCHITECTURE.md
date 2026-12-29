# Architecture — Email Spam Detection
```mermaid
flowchart LR
    U[User Browser] -->|Email Text| API[Flask /api/predict]
    API --> TF[TF-IDF Vectorizer]
    TF --> NB[Multinomial Naive Bayes]
    NB -->|Spam Prob| API
    API -->|Label + Triggers| U
```
