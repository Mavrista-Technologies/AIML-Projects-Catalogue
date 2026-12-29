const SAMPLES = {
  spam: "URGENT: Congratulations! You have WON a $5,000 Gift Card! Verify your PayPal account immediately at http://claim-now.xyz before midnight to claim your FREE reward!",
  ham: "Hi Priya, please find attached the project proposal for tomorrow's team standup at 10:00 AM. Let me know if any section needs edits before the review.",
  clear: "",
};
const emailInput = document.getElementById("emailInput");
const errBox = document.getElementById("errBox");
document.querySelectorAll(".btn-chip").forEach((b) => {
  b.addEventListener("click", () => { emailInput.value = SAMPLES[b.dataset.sample]; errBox.hidden = true; });
});
document.getElementById("checkBtn").addEventListener("click", async () => {
  errBox.hidden = true;
  const text = emailInput.value.trim();
  if (text.length < 5) { errBox.textContent = "Please paste at least 5 characters."; errBox.hidden = false; return; }
  const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
  const data = await res.json();
  if (!res.ok) { errBox.textContent = data.error; errBox.hidden = false; return; }
  document.getElementById("emptyState").hidden = true;
  document.getElementById("resultBox").hidden = false;
  const badge = document.getElementById("verdictBadge");
  badge.textContent = data.label;
  badge.className = `badge ${data.is_spam ? "spam" : "ham"}`;
  document.getElementById("verdictPct").textContent = `${data.is_spam ? data.spam_probability : data.safe_probability}% confidence`;
  const fill = document.getElementById("meterFill");
  fill.style.width = `${data.spam_probability}%`;
  fill.style.background = data.is_spam ? "#dc2626" : "#059669";
  document.getElementById("adviceText").textContent = data.advice;
  const tags = document.getElementById("triggerTags");
  tags.innerHTML = data.triggers.length
    ? data.triggers.map((t) => `<span class="tag">${t}</span>`).join("")
    : `<span class="tag none">No suspicious triggers detected</span>`;
});
