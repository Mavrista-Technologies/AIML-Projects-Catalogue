pCred.onclick = () => { headline.value = "Grid storage study released"; source.value = "nature.com"; body.value = "According to a peer-reviewed report in Nature, researchers documented measurable findings in renewable power storage."; };
pClick.onclick = () => { headline.value = "7 shocking truths!"; source.value = "viralbuzz.example"; body.value = "You won't believe the surprising reason experts are talking about inflation right now!"; };
pFake.onclick = () => { headline.value = "BREAKING HOAX EXPOSED!!"; source.value = "secrettruth.xyz"; body.value = "Miracle leaked cure proven to destroy disease 100% instantly without doctors—censored by media!! Wake up!"; };
async function loadH() {
  const rows = await fetch("/api/history").then((r) => r.json());
  hBody.innerHTML = rows.length ? rows.map((r) => `<tr><td>#${r.id}</td><td>${r.headline}</td><td>${r.source}</td><td><span class="badge ${r.verdict.replace("/","-")}">${r.verdict}</span></td><td>${r.credibility_score}/100</td><td>${r.created_at}</td></tr>`).join("") : `<tr><td colspan="6" class="muted">No verifications logged yet.</td></tr>`;
}
vBtn.onclick = async () => {
  err.hidden = true;
  const r = await fetch("/api/verify", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ headline: headline.value, source: source.value, body: body.value }) });
  const d = await r.json();
  if (!r.ok) { err.textContent = d.error; err.hidden = false; return; }
  empty.hidden = true; out.hidden = false;
  vBadge.textContent = d.verdict; vBadge.className = `badge ${d.verdict.replace("/", "-")}`;
  vScore.textContent = `Credibility: ${d.credibility_score}/100`;
  vDist.innerHTML = d.distribution.map((x) => `<div class="drow"><span>${x.class}</span><div class="dbg"><div class="dfg" style="width:${x.probability}%"></div></div><strong>${x.probability}%</strong></div>`).join("");
  vChecks.innerHTML = d.checks.map((c) => `<li><strong>[${c.status.toUpperCase()}] ${c.check}:</strong> ${c.note}</li>`).join("");
  loadH();
};
loadH();
