"""Social Media Sentiment Analysis Using NLP (Major Project) — Flask App."""
from __future__ import annotations
import collections, csv, io, json, re, sqlite3
from datetime import datetime
from pathlib import Path
import joblib
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).resolve().parent
ML_DIR, DB_PATH = BASE / "ml", BASE / "social_nlp.db"
app = Flask(__name__)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS posts (id INTEGER PRIMARY KEY AUTOINCREMENT, raw_text TEXT, sentiment TEXT, confidence REAL, hashtags TEXT, created_at TEXT)""")
    conn.commit(); conn.close()

init_db()
if not (ML_DIR / "model.joblib").exists():
    from ml.train import main as train_main
    train_main()
ART = joblib.load(ML_DIR / "model.joblib")
METRICS = json.loads((ML_DIR / "metrics.json").read_text(encoding="utf-8"))

STOP = {"the", "and", "for", "with", "this", "that", "from", "just", "have", "will", "after", "your", "been", "into", "about", "today", "week", "right", "more", "than"}

def clean_social(text: str) -> str:
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-zA-Z0-9\s!?.']", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()

@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)

@app.route("/api/analyze-batch", methods=["POST"])
def analyze_batch():
    raw = ((request.get_json(silent=True) or {}).get("posts") or "").strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return jsonify({"error": "Enter at least one social media post (one per line)."}), 400
    cleaned = [clean_social(ln) for ln in lines]
    probs_all = ART["model"].predict_proba(cleaned)
    classes = list(ART["model"].classes_)

    counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    tag_counter = collections.Counter()
    word_counter = collections.Counter()
    results = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    conn = sqlite3.connect(DB_PATH)
    for orig, cln, probs in zip(lines, cleaned, probs_all):
        idx = int(probs.argmax())
        sent, conf = classes[idx], round(float(probs[idx]) * 100, 1)
        counts[sent] = counts.get(sent, 0) + 1
        tags = re.findall(r"#\w+", orig.lower())
        tag_counter.update(tags)
        for w in re.findall(r"[a-z]{4,}", cln):
            if w not in STOP: word_counter[w] += 1
        conn.execute("INSERT INTO posts (raw_text, sentiment, confidence, hashtags, created_at) VALUES (?, ?, ?, ?, ?)",
                     (orig, sent, conf, " ".join(tags), now))
        results.append({"text": orig, "sentiment": sent, "confidence": conf, "hashtags": tags})
    conn.commit(); conn.close()
    total = len(results)
    net_score = round(((counts["Positive"] - counts["Negative"]) / total) * 100, 1)
    return jsonify({
        "total": total, "counts": counts, "net_sentiment_index": net_score,
        "top_hashtags": tag_counter.most_common(6),
        "top_keywords": word_counter.most_common(8),
        "results": results,
    })

@app.route("/api/export")
def export_csv():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT id, raw_text, sentiment, confidence, hashtags, created_at FROM posts ORDER BY id DESC").fetchall()
    conn.close()
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["ID", "Post", "Sentiment", "Confidence", "Hashtags", "Date"])
    for r in rows: w.writerow([r["id"], r["raw_text"], r["sentiment"], r["confidence"], r["hashtags"], r["created_at"]])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=social_sentiment.csv"})

@app.route("/plots/<path:filename>")
def plots(filename):
    return send_from_directory(ML_DIR / "plots", filename)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5017)
