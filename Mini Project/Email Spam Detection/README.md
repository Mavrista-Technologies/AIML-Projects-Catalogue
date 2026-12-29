# MailGuard Lite — Email Spam Detection (Mini Project)

A fast, offline **email spam classifier** powered by **TF-IDF (unigrams + bigrams) + Multinomial Naive Bayes**, wrapped in a modern **Flask** web interface with trigger-word analysis and evaluation plots.

## Quick Start
```bash
pip install -r requirements.txt
python app.py
```
Or double-click **`run.bat`** and open **http://127.0.0.1:5002**.

Verify with:
```bash
python tests/test_app.py
```
