# Architecture — Face Mask Detection
```mermaid
flowchart LR
    I[Image / Webcam] --> API[Flask /api/detect]
    API --> HC[OpenCV Haar Cascade]
    HC --> ROI[Lower-Face ROI]
    ROI --> HSV[Mask Classifier]
    HSV --> OUT[Annotated JPEG + Counts]
```
