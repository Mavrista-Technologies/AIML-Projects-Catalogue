function addCand(name = "", resume = "") {
  const div = document.createElement("div");
  div.className = "cand-item";
  div.innerHTML = `<input class="c-name" placeholder="Candidate Name" value="${name}"/><textarea class="c-res" rows="3" placeholder="Paste resume text...">${resume}</textarea>`;
  candList.appendChild(div);
}
addCand();
addCandBtn = document.getElementById("addCand");
addCandBtn.onclick = () => addCand();
demoBtn.onclick = () => {
  jTitle.value = "Machine Learning Engineer";
  jd.value = "Looking for a Machine Learning Engineer with 3+ years experience in Python, SQL, scikit-learn, NLP, Flask, Docker, AWS, and Git.";
  candList.innerHTML = "";
  addCand("Aarav Mehta", "4 years experience building NLP and Machine Learning pipelines with Python, scikit-learn, Flask, SQL, Docker, AWS, and Git.");
  addCand("Sophia Patel", "2.5 years as Data Analyst using Python, SQL, Power BI, Tableau, and basic Machine Learning.");
  addCand("Rohan Verma", "5 years Backend Developer with Java, Spring, SQL, Docker, Kubernetes, and AWS. Learning Python.");
  addCand("Nina Roy", "1 year Frontend intern with HTML, CSS, JavaScript, and React.");
};
async function loadH() {
  const rows = await fetch("/api/history").then(r => r.json());
  hBody.innerHTML = rows.length ? rows.map(r => `<tr><td>${r.job_title}</td><td>${r.candidate_name}</td><td>${r.score}%</td><td><span class="badge ${r.status}">${r.status}</span></td><td>${r.years_exp}y</td><td>${r.created_at}</td></tr>`).join("") : `<tr><td colspan="6" class="muted">No rankings saved yet.</td></tr>`;
}
rankBtn.onclick = async () => {
  err.hidden = true;
  const candidates = Array.from(document.querySelectorAll(".cand-item")).map(el => ({
    name: el.querySelector(".c-name").value.trim(), resume: el.querySelector(".c-res").value.trim()
  })).filter(c => c.name || c.resume);
  const r = await fetch("/api/rank", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job_title: jTitle.value, job_description: jd.value, candidates }) });
  const d = await r.json();
  if (!r.ok) { err.textContent = d.error; err.hidden = false; return; }
  reqSkills.innerHTML = `<span class="muted">Required:</span> ` + d.required_skills.map(s => `<span class="tag">${s}</span>`).join("");
  rankOut.innerHTML = d.ranked.map((c, i) => `
    <div class="rcard">
      <div class="rtop"><strong>#${i+1} ${c.name} (${c.score}%)</strong><span class="badge ${c.status}">${c.status}</span></div>
      <p class="muted">Text Sim: ${c.tfidf_pct}% • Skills: ${c.skill_pct}% • Exp: ${c.years_exp} yrs</p>
      <p class="muted">Matched: ${c.matched_skills.join(", ") || "—"}</p>
      <p class="muted">Missing: ${c.missing_skills.join(", ") || "None"}</p>
    </div>`).join("");
  loadH();
};
loadH();
