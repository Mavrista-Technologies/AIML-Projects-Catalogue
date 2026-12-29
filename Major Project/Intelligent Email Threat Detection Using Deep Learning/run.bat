@echo off
title SentinelMail DL - Email Threat Detection
if not exist "ml\model.joblib" python ml\train.py
start "" http://127.0.0.1:5012
python app.py
pause
