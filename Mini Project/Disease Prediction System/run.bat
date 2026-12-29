@echo off
title MediSense Lite - Disease Prediction System
echo ================================================
echo   MediSense Lite - Disease Prediction System
echo ================================================
if not exist "ml\model.joblib" (
    echo [1/2] Training model and generating evaluation plots...
    python ml\train.py
)
echo [2/2] Starting Flask server at http://127.0.0.1:5001
start "" http://127.0.0.1:5001
python app.py
pause
