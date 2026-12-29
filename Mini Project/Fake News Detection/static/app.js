sFake.onclick = () => { newsText.value = "SHOCKING! Leaked memo proves miracle cure eliminates inflation overnight!! Share before they delete this!"; };
sReal.onclick = () => { newsText.value = "According to a peer-reviewed study published in Nature, researchers observed measurable trends in solar energy adoption."; };
checkBtn.onclick = async () => {
  err.hidden = true;
  const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: newsText.value }) });
  const d = await r.json();
  if (!r.ok) { err.textContent = d.error; err.hidden = false; return; }
  empty.hidden = true; res.hidden = false;
  badge.textContent = d.label; badge.className = `badge ${d.is_fake ? "fake" : "real"}`;
  pct.textContent = `${d.is_fake ? d.fake_probability : d.real_probability}%`;
  fill.style.width = `${d.fake_probability}%`; fill.style.background = d.is_fake ? "#dc2626" : "#059669";
  cues.innerHTML = d.cues.length ? d.cues.map((c) => `<span class="tag">${c}</span>`).join("") : `<span class="tag" style="background:#dcfce7;color:#166534;">Neutral factual tone</span>`;
};
