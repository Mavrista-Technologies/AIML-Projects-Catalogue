let activeDisease = "diabetes";
const TITLES = {
  overview: "Clinical Overview",
  screen: "Disease Risk Screening",
  batch: "Batch CSV Screening",
  benchmarks: "Model Benchmarks & ROC Analysis",
  history: "Patient Assessment History",
};

function switchView(name) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  document.getElementById("pageTitle").textContent = TITLES[name] || "Dashboard";
  if (name === "history") loadHistory();
  if (name === "overview") loadStats();
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

function renderFields(disease) {
  activeDisease = disease;
  document.querySelectorAll(".m-tab").forEach((t) => t.classList.toggle("active", t.dataset.disease === disease));
  const container = document.getElementById("dynamicFields");
  container.innerHTML = "";
  window.SCHEMAS[disease].features.forEach((f) => {
    const label = document.createElement("label");
    label.className = "field-label";
    label.innerHTML = `${f.label} <input type="number" name="${f.key}" step="${f.step}" min="${f.min}" max="${f.max}" value="${f.default}" required />`;
    container.appendChild(label);
  });
  document.getElementById("screenResult").innerHTML = `<div class="empty-msg">Fill clinical values for <strong>${window.SCHEMAS[disease].title}</strong> and run prediction.</div>`;
}

document.querySelectorAll(".m-tab").forEach((tab) => {
  tab.addEventListener("click", () => renderFields(tab.dataset.disease));
});

window.openScreening = function (disease) {
  renderFields(disease);
  switchView("screen");
};

document.getElementById("screenForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const errBox = document.getElementById("screenError");
  errBox.hidden = true;
  const features = {};
  new FormData(e.target).forEach((val, key) => (features[key] = parseFloat(val)));
  const res = await fetch(`/api/predict/${activeDisease}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ patient_name: document.getElementById("patientName").value, features }),
  });
  const data = await res.json();
  if (!res.ok) { errBox.textContent = data.error || "Prediction failed."; errBox.hidden = false; return; }

  const factorsHtml = data.top_factors.map((f) => `<div class="factor-row"><span>${f.feature} (${f.value})</span><strong>${f.importance_pct}% wt</strong></div>`).join("");
  const recsHtml = data.recommendations.map((r) => `<li>${r}</li>`).join("");
  document.getElementById("screenResult").innerHTML = `
    <span class="risk-badge risk-${data.risk_level}">${data.risk_level} Risk</span>
    <h2 style="margin:10px 0 4px;">${data.probability}% Probability</h2>
    <p class="muted">${data.title} • Model: ${data.model_used} • Record #${data.id}</p>
    <h4 style="margin:16px 0 6px;font-size:0.9rem;">Key Contributing Factors</h4>
    ${factorsHtml}
    <h4 style="margin:16px 0 6px;font-size:0.9rem;">Clinical Guidance</h4>
    <ul class="rec-list">${recsHtml}</ul>
  `;
  loadStats();
});

document.getElementById("runBatchBtn").addEventListener("click", async () => {
  const err = document.getElementById("batchError");
  const out = document.getElementById("batchOutput");
  err.hidden = true;
  const file = document.getElementById("batchFile").files[0];
  if (!file) { err.textContent = "Please choose a CSV file first."; err.hidden = false; return; }
  const fd = new FormData();
  fd.append("file", file);
  const disease = document.getElementById("batchDisease").value;
  const res = await fetch(`/api/batch/${disease}`, { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) { err.textContent = data.error || "Batch scoring failed."; err.hidden = false; return; }
  const rows = data.results.map((r) => `<tr><td>${r.row}</td><td>${r.patient_name}</td><td>${r.probability}%</td><td><span class="risk-badge risk-${r.risk_level}">${r.risk_level}</span></td></tr>`).join("");
  out.innerHTML = `<p class="muted">Scored <strong>${data.count}</strong> records successfully.</p><table><thead><tr><th>#</th><th>Patient</th><th>Risk %</th><th>Level</th></tr></thead><tbody>${rows}</tbody></table>`;
});

async function loadStats() {
  const res = await fetch("/api/stats");
  if (!res.ok) return;
  const s = await res.json();
  document.getElementById("kpiTotal").textContent = s.total;
  document.getElementById("kpiHigh").textContent = s.high_risk;
}

async function loadHistory() {
  const res = await fetch("/api/history");
  if (!res.ok) return;
  const rows = await res.json();
  const tbody = document.getElementById("historyBody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:#94a3b8;">No assessments recorded yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((r) => `
    <tr>
      <td>#${r.id}</td><td>${r.patient_name}</td><td style="text-transform:capitalize;">${r.disease}</td>
      <td>${r.risk_probability}%</td><td><span class="risk-badge risk-${r.risk_level}">${r.risk_level}</span></td><td>${r.created_at}</td>
    </tr>
  `).join("");
}

document.getElementById("logoutBtn").addEventListener("click", async () => {
  await fetch("/api/auth/logout", { method: "POST" });
  window.location.href = "/login";
});

renderFields("diabetes");
loadStats();
