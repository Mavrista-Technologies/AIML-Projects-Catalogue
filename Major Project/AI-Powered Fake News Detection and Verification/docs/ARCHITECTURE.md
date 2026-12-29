# Architecture — VeriNews Pro
```mermaid
flowchart LR
    U[Headline + Source + Body] --> NLP[Best Benchmarked NLP Model]
    U --> AUD[Domain & Attribution Auditor]
    NLP & AUD --> F[Credibility Score 0-100] --> DB[(SQLite verifications.db)]
```
