# Architecture — Student Performance Prediction
```mermaid
flowchart LR
    P[Study Profile] --> API[Flask /api/predict] --> RF[Random Forest Regressor] --> G[Score + Grade]
```
