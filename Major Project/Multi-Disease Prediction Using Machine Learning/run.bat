@echo off
title MediSense Pro - Multi-Disease Prediction Platform
echo =========================================================
echo   MediSense Pro - Multi-Disease Prediction (Major Project)
echo =========================================================
if not exist "ml\models\diabetes.joblib" (
    echo [1/2] Training and benchmarking all 3 disease modules...
    python ml\train.py
)
echo [2/2] Starting server at http://127.0.0.1:5011
echo       Demo login: admin@medisense.edu / admin123
start "" http://127.0.0.1:5011
python app.py
pause
