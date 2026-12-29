# Architecture — House Price Prediction
```mermaid
flowchart LR
    F[Property Form] --> API[Flask /api/predict] --> RF[Random Forest Regressor] --> V[Price + Range + $/sqft]
```
