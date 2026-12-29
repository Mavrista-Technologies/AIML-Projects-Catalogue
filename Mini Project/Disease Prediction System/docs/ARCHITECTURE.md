# Architecture — MediSense Lite (Disease Prediction System)

```mermaid
flowchart LR
    U[User Browser] -->|Select Symptoms| UI[HTML/CSS/JS Frontend]
    UI -->|POST /api/predict JSON| API[Flask Backend app.py]
    API -->|24-dim Binary Vector| RF[Random Forest model.joblib]
    RF -->|Class Probabilities| API
    API -->|Top-3 + Specialist + Precautions| UI
    T[ml/train.py] -->|Generates| D[data/dataset.csv]
    T -->|Trains & Saves| RF
    T -->|Exports| P[ml/plots/*.png & metrics.json]
```

## API Endpoints
| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Renders interactive symptom checker & metrics dashboard |
| `GET` | `/api/metadata` | Returns valid symptom keys, disease classes, and model metrics |
| `POST` | `/api/predict` | Accepts `{"symptoms": [...]}` and returns top-3 predictions + precautions |
| `GET` | `/plots/<file>` | Serves confusion matrix and feature importance charts |
