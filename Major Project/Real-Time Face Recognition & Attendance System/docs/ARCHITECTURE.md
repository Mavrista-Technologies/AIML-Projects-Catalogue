# Architecture — AttendAI Pro
```mermaid
flowchart LR
    CAM[Webcam Stream] --> REG[Register Student 5 Frames]
    REG --> DB[(SQLite + face PNGs)]
    DB --> TR[LBPH Trainer lbph_model.yml]
    CAM --> REC[Recognize API]
    TR --> REC
    REC --> ATT[(Deduplicated Daily Attendance)]
    ATT --> CSV[Export CSV]
```
