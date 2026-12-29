# Architecture — MediSense Pro

```mermaid
flowchart TB
    U[Clinician Browser] --> AUTH[Login / Register API]
    AUTH --> DB[(SQLite medisense_pro.db)]
    U --> UI[Multi-Page Dashboard SPA]
    UI -->|/api/predict/disease| ENG[Inference & Explainability Engine]
    UI -->|/api/batch/disease| ENG
    ENG --> M1[Diabetes Model]
    ENG --> M2[Heart Model]
    ENG --> M3[CKD Model]
    ENG --> DB
    DB -->|/api/history & /export| UI
    T[ml/train.py] --> M1 & M2 & M3
    T --> P[ROC & Benchmark Plots]
```
