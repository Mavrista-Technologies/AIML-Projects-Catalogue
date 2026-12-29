# Architecture — EstateIQ Pro
```mermaid
flowchart LR
    Q[User Preferences] --> REG[Best Regressor Model]
    Q --> CS[Cosine Similarity Engine]
    CS --> CAT[120-Property Catalog]
    REG & CAT --> DEAL[Deal Valuation Tagging]
```
