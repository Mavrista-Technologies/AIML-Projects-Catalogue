# Architecture — Resume Screening System
```mermaid
flowchart LR
    JD[Job Description] & R[Resume] --> TF[TF-IDF Cosine Sim]
    JD & R --> SK[Skill Extractor]
    TF & SK --> SC[Weighted Match Score]
```
