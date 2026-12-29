const PRESETS = {
  safe: { sender: "prof.sharma@college.edu", subject: "Capstone Review Schedule", body: "Hi team, please review the attached design spec before our sprint review on Tuesday at 11:00 AM." },
  spam: { sender: "promo@mega-deals.xyz", subject: "CONGRATULATIONS! Won $5,000", body: "Mega Clearance Sale: 90% OFF luxury watches! Claim your FREE gift today at http://claim-bonus.click" },
  phishing: { sender: "support@micros0ft-verify.top", subject: "URGENT Security Alert", body: "Your Microsoft 365 password expires in 2 hours. Re-authenticate and verify OTP immediately at http://verify-login.top" },
  malware: { sender: "cfo-office@external.example", subject: "Urgent Invoice #4421.zip", body: "CEO Request: Wire $50,000 urgently to new vendor account. Open invoice_4421.zip and enable macros to view." },
};
document.querySelectorAll(".chip").forEach((b) => {
  b.addEventListener("click", () => {
    const p = PRESETS[b.dataset.s];
    sender.value = p.sender; subject.value = p.subject; body.value = p.body;
  });
});

async function loadHistory() {
  const res = await fetch("/api/history");
  const rows = await res.json();
  histBody.innerHTML = rows.length
    ? rows.map((r) => `<tr><td>#${r.id}</td><td>${r.sender}</td><td>${r.subject}</td><td><span class="badge ${r.threat_class.replace("/","-")}">${r.threat_class}</span></td><td>${r.risk_score}/100</td><td>${r.created_at}</td></tr>`).join("")
    : `<tr><td colspan="6" class="muted" style="text-align:center;">No scans logged yet.</td></tr>`;
}

scanBtn.addEventListener("click", async () => {
  errBox.hidden = true;
  const res = await fetch("/api/analyze", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sender: sender.value, subject: subject.value, body: body.value }),
  });
  const d = await res.json();
  if (!res.ok) { errBox.textContent = d.error; errBox.hidden = false; return; }
  empty.hidden = true; verdict.hidden = false;
  vClass.textContent = `${d.threat_class} (${d.confidence}%)`;
  vClass.className = `badge ${d.threat_class.replace("/", "-")}`;
  vRisk.textContent = `Risk Score: ${d.risk_score}/100`;
  vAction.textContent = `Recommended Action: ${d.action} • Model: ${d.model_used}`;
  vDist.innerHTML = d.distribution.map((x) => `<div class="d-row"><span>${x.class}</span><div class="bar-bg"><div class="bar-fg" style="width:${x.probability}%"></div></div><strong>${x.probability}%</strong></div>`).join("");
  vInd.innerHTML = d.indicators.length
    ? d.indicators.map((i) => `<li>${i.label} (${i.matches} match)</li>`).join("")
    : "<li>No high-risk URL, attachment, or urgency cues detected.</li>";
  loadHistory();
});

loadHistory();
