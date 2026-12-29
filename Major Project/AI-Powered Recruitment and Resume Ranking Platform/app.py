"""AI-Powered Recruitment and Resume Ranking Platform (Major Project).
Ranks multiple candidate resumes against a job description using weighted TF-IDF similarity,
skill coverage, experience parsing, SQLite shortlist persistence, and CSV export.
"""
from __future__ import annotations
import csv, io, json, re, sqlite3
from datetime import datetime
from pathlib import Path
from flask import Flask, Response, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "recruitment.db"
app = Flask(__name__)

SKILLS_DB = [
    "python", "java", "javascript", "typescript", "sql", "postgresql", "mysql", "mongodb",
    "machine learning", "deep learning", "nlp", "tensorflow", "pytorch", "scikit-learn",
    "flask", "django", "fastapi", "react", "node.js", "docker", "kubernetes", "git",
    "aws", "azure", "power bi", "tableau", "numpy", "pandas", "opencv", "rest api",
    "ci/cd", "agile", "statistics", "data engineering", "linux",
]

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS rankings (
        id INTEGER PRIMARY KEY AUTOINCREMENT, job_title TEXT, candidate_name TEXT,
        score REAL, status TEXT, matched_skills TEXT, missing_skills TEXT, years_exp REAL, created_at TEXT
    )""")
    conn.commit(); conn.close()

init_db()

def extract_skills(text: str) -> set[str]:
    low = text.lower()
    return {sk for sk in SKILLS_DB if re.search(r"(?<![a-z0-9])" + re.escape(sk) + r"(?![a-z0-9])", low)}

def extract_years(text: str) -> float:
    m = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", text.lower())
    return max([float(x) for x in m], default=0.0)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/rank", methods=["POST"])
def rank_candidates():
    d = request.get_json(silent=True) or {}
    job_title = (d.get("job_title") or "Untitled Role").strip()
    jd = (d.get("job_description") or "").strip()
    candidates = d.get("candidates") or []
    if len(jd) < 15 or not candidates:
        return jsonify({"error": "Provide a job description and at least one candidate."}), 400

    jd_skills = extract_skills(jd)
    docs = [jd] + [c.get("resume", "") for c in candidates]
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(docs)
    sims = cosine_similarity(tfidf[0:1], tfidf[1:])[0]

    ranked = []
    for c, sim in zip(candidates, sims):
        name = (c.get("name") or "Candidate").strip()
        text = c.get("resume", "")
        r_skills = extract_skills(text)
        matched = sorted(jd_skills & r_skills)
        missing = sorted(jd_skills - r_skills)
        skill_pct = (len(matched) / len(jd_skills) * 100) if jd_skills else float(sim * 100)
        yrs = extract_years(text)
        exp_bonus = min(15.0, yrs * 2.5)
        score = round(min(100.0, 0.35 * (float(sim) * 100) + 0.50 * skill_pct + exp_bonus), 1)
        status = "Shortlisted" if score >= 68 else ("Review" if score >= 45 else "Reject")
        ranked.append({
            "name": name, "score": score, "tfidf_pct": round(float(sim) * 100, 1),
            "skill_pct": round(skill_pct, 1), "years_exp": yrs, "status": status,
            "matched_skills": matched, "missing_skills": missing,
        })

    ranked.sort(key=lambda x: x["score"], reverse=True)
    conn = sqlite3.connect(DB_PATH)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    for r in ranked:
        conn.execute("INSERT INTO rankings (job_title, candidate_name, score, status, matched_skills, missing_skills, years_exp, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (job_title, r["name"], r["score"], r["status"], ", ".join(r["matched_skills"]), ", ".join(r["missing_skills"]), r["years_exp"], now))
    conn.commit(); conn.close()
    return jsonify({"job_title": job_title, "required_skills": sorted(jd_skills), "ranked": ranked})

@app.route("/api/history")
def history():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM rankings ORDER BY id DESC LIMIT 100").fetchall()]
    conn.close(); return jsonify(rows)

@app.route("/api/export")
def export_csv():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT job_title, candidate_name, score, status, years_exp, matched_skills, created_at FROM rankings ORDER BY id DESC").fetchall()
    conn.close()
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["Job Title", "Candidate", "Score", "Status", "Years Exp", "Matched Skills", "Date"])
    for r in rows: w.writerow([r["job_title"], r["candidate_name"], r["score"], r["status"], r["years_exp"], r["matched_skills"], r["created_at"]])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=recruitment_rankings.csv"})

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5016)
