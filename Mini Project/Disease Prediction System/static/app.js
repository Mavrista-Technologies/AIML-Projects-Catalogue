const searchInput = document.getElementById("searchInput");
const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");
const selectedCounter = document.getElementById("selectedCounter");
const errorBox = document.getElementById("errorBox");
const emptyState = document.getElementById("emptyState");
const resultContent = document.getElementById("resultContent");

function getCheckboxes() {
  return Array.from(document.querySelectorAll('#symptomGrid input[type="checkbox"]'));
}

function updateCount() {
  const count = getCheckboxes().filter((cb) => cb.checked).length;
  selectedCounter.textContent = `${count} symptom${count === 1 ? "" : "s"} selected`;
}

document.getElementById("symptomGrid").addEventListener("change", updateCount);

searchInput.addEventListener("input", () => {
  const q = searchInput.value.trim().toLowerCase();
  document.querySelectorAll(".symptom-chip").forEach((chip) => {
    chip.style.display = chip.dataset.label.includes(q) ? "flex" : "none";
  });
});

clearBtn.addEventListener("click", () => {
  getCheckboxes().forEach((cb) => (cb.checked = false));
  searchInput.value = "";
  document.querySelectorAll(".symptom-chip").forEach((chip) => (chip.style.display = "flex"));
  errorBox.hidden = true;
  updateCount();
});

predictBtn.addEventListener("click", async () => {
  const symptoms = getCheckboxes().filter((cb) => cb.checked).map((cb) => cb.value);
  errorBox.hidden = true;

  if (symptoms.length === 0) {
    errorBox.textContent = "Please select at least one symptom before running analysis.";
    errorBox.hidden = false;
    return;
  }

  predictBtn.disabled = true;
  predictBtn.textContent = "Analyzing...";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symptoms }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed.");

    emptyState.hidden = true;
    resultContent.hidden = false;

    document.getElementById("primaryDisease").textContent = data.primary.disease;
    document.getElementById("primaryConfidence").textContent = `${data.primary.confidence}%`;
    document.getElementById("primarySpecialist").textContent = data.primary.specialist;
    document.getElementById("primaryBar").style.width = `${Math.min(data.primary.confidence, 100)}%`;

    const pList = document.getElementById("precautionsList");
    pList.innerHTML = "";
    data.primary.precautions.forEach((item) => {
      const li = document.createElement("li");
      li.textContent = item;
      pList.appendChild(li);
    });

    const aList = document.getElementById("alternativesList");
    aList.innerHTML = "";
    data.alternatives.forEach((alt) => {
      const div = document.createElement("div");
      div.className = "alt-item";
      div.innerHTML = `<span>${alt.disease} <small style="color:#64748b">(${alt.specialist})</small></span><strong>${alt.confidence}%</strong>`;
      aList.appendChild(div);
    });

    document.getElementById("disclaimerBox").textContent = data.disclaimer;
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.hidden = false;
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Analyze Symptoms";
  }
});
