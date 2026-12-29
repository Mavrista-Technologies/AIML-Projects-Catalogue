# Architecture — EduAnalytics Pro
```mermaid
flowchart LR
    S[Student Profile] --> REG[Best Score Regressor]
    S --> CLF[At-Risk Classifier]
    REG & CLF --> PLAN[Intervention Planner] --> DB[(SQLite edu_analytics.db)] --> CSV[Export CSV]
```
