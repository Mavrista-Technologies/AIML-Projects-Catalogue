# Architecture — SentinelMail DL
```mermaid
flowchart LR
    E[Email Input] --> N[TF-IDF + Deep MLP Classifier]
    E --> H[URL / Attachment / BEC Heuristic Scanner]
    N & H --> F[Risk Fusion Engine 0-100]
    F --> DB[(SQLite threat_intel.db)]
    F --> UI[Threat Dashboard]
```
