let stream = null;
tabAttend.onclick = () => { tabAttend.classList.add("active"); tabReg.classList.remove("active"); attendPane.hidden = false; regPane.hidden = true; };
tabReg.onclick = () => { tabReg.classList.add("active"); tabAttend.classList.remove("active"); regPane.hidden = false; attendPane.hidden = true; };

function grabFrame() {
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext("2d").drawImage(video, 0, 0);
  return canvas.toDataURL("image/jpeg", 0.85);
}

startCam.onclick = async () => {
  errBox.hidden = true;
  try { stream = await navigator.mediaDevices.getUserMedia({ video: true }); video.srcObject = stream; }
  catch { errBox.textContent = "Webcam access denied or unavailable."; errBox.hidden = false; }
};
stopCam.onclick = () => { if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; video.srcObject = null; } };

markBtn.onclick = async () => {
  errBox.hidden = true;
  if (!stream) { errBox.textContent = "Start webcam first."; errBox.hidden = false; return; }
  const res = await fetch("/api/attendance/recognize", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_base64: grabFrame() }),
  });
  const d = await res.json();
  if (!res.ok) { errBox.textContent = d.error; errBox.hidden = false; return; }
  const list = (d.recognized || []).map((r) => `<div>• <strong>${r.name}</strong> (${r.roll_no}) — ${r.status} (${r.confidence}%)</div>`).join("");
  recResult.innerHTML = `${list || d.message}${d.annotated_image ? `<img src="${d.annotated_image}" />` : ""}`;
  refresh();
};

regBtn.onclick = async () => {
  errBox.hidden = true;
  if (!stream) { errBox.textContent = "Start webcam first."; errBox.hidden = false; return; }
  const images = [];
  for (let i = 0; i < 5; i++) {
    regStatus.textContent = `Capturing frame ${i + 1}/5...`;
    images.push(grabFrame());
    await new Promise((r) => setTimeout(r, 250));
  }
  const res = await fetch("/api/students/register", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ roll_no: regRoll.value, name: regName.value, department: regDept.value, images }),
  });
  const d = await res.json();
  if (!res.ok) { errBox.textContent = d.error; errBox.hidden = false; regStatus.textContent = ""; return; }
  regStatus.textContent = `Registered ${d.roll_no} with ${d.saved_samples} face samples (total: ${d.total_samples}).`;
  refresh();
};

async function refresh() {
  const [att, stu] = await Promise.all([
    fetch("/api/attendance/today").then((r) => r.json()),
    fetch("/api/students").then((r) => r.json()),
  ]);
  kStu.textContent = att.total_students;
  kPres.textContent = att.present_today;
  attBody.innerHTML = att.records.length
    ? att.records.map((r) => `<tr><td>${r.date}</td><td>${r.time}</td><td>${r.roll_no}</td><td>${r.name}</td><td>${r.confidence}%</td></tr>`).join("")
    : `<tr><td colspan="5" class="muted" style="text-align:center;">No attendance recorded yet.</td></tr>`;
  stuBody.innerHTML = stu.length
    ? stu.map((s) => `<tr><td>${s.roll_no}</td><td>${s.name}</td><td>${s.department}</td><td>${s.samples}</td></tr>`).join("")
    : `<tr><td colspan="4" class="muted" style="text-align:center;">No students registered yet.</td></tr>`;
}
refresh();
