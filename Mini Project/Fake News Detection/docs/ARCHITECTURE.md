# Architecture — Fake News Detection
```mermaid
flowchart LR
    U[Article Input] --> TF[TF-IDF 1-2 ngrams] --> LR[Logistic Regression] --> R[Fake/Real + Cues]
```
