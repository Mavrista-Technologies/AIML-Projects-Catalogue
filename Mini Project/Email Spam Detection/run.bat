@echo off
title MailGuard Lite - Email Spam Detection
if not exist "ml\model.joblib" python ml\train.py
start "" http://127.0.0.1:5002
python app.py
pause
