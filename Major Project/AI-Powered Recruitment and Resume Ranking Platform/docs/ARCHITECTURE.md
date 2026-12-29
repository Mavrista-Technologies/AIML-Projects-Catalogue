# Architecture — TalentRank Pro
```mermaid
flowchart LR
    JD[Job Description] & C[Multiple Resumes] --> R[Weighted Ranker]
    R --> DB[(SQLite recruitment.db)] --> CSV[Export Shortlist CSV]
```
