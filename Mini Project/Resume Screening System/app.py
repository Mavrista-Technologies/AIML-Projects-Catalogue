"""Resume Screening System (Mini Project) — TF-IDF Cosine Similarity + Skill Gap Matcher."""
from __future__ import annotations
import re
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

SKILLS_DB = [
    "python", "java", "javascript", "typescript", "sql", "postgresql", "mysql", "mongodb",
    "machine learning", "deep learning", "nlp", "tensorflow", "pytorch", "scikit-learn",
    "flask", "django", "fastapi", "react", "node.js", "html", "css", "docker", "kubernetes",
    "git", "aws", "azure", "power bi", "tableau", "excel", "pandas", "numpy", "opencv",
    "rest api", "agile", "data analysis", "statistics", "c++", "linux",
]

def extract_skills(text: str) -> set[str]:
    low = text.lower()
    found = set()
    for sk in SKILLS_DB:
        if re.search(r"(?<![a-z0-9])" + re.escape(sk) + r"(?![a-z0-9])", low):
            found.add(sk)
    return found

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/screen", methods=["POST"])
def screen():
    d = request.get_json(silent=True) or {}
    resume = (d.get("resume") or "").strip()
    jd = (d.get("job_description") or "").strip()
    if len(resume) < 15 or len(jd) < 15:
        return jsonify({"error": "Both Resume and Job Description need at least 15 characters."}), 400
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform([jd, resume])
    tfidf_sim = float(cosine_similarity(vec[0:1], vec[1:2])[0][0]) * 100
    jd_skills = extract_skills(jd)
    res_skills = extract_skills(resume)
    matched = sorted(jd_skills & res_skills)
    missing = sorted(jd_skills - res_skills)
    skill_pct = (len(matched) / len(jd_skills) * 100) if jd_skills else tfidf_sim
    overall = round(min(100.0, 0.45 * tfidf_sim + 0.55 * skill_pct), 1)
    verdict = "Strong Match" if overall >= 70 else ("Moderate Match" if overall >= 45 else "Low Match")
    return jsonify({
        "overall_score": overall,
        "text_similarity": round(tfidf_sim, 1),
        "skill_coverage": round(skill_pct, 1),
        "verdict": verdict,
        "matched_skills": matched,
        "missing_skills": missing,
    })

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5006)
