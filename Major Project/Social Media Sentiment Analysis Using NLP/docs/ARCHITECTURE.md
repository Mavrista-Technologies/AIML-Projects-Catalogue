# Architecture — PulseSocial NLP
```mermaid
flowchart LR
    F[Batch Posts] --> CL[Social Cleaner] --> NLP[Best NLP Model] --> AGG[Net Index + Hashtags] --> DB[(SQLite social_nlp.db)]
```
