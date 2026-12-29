@echo off
if not exist "ml\model.joblib" python ml\train.py
start "" http://127.0.0.1:5015
python app.py
pause
