let stream = null;
tabUpload.onclick = () => { tabUpload.classList.add("active"); tabCam.classList.remove("active"); uploadPane.hidden = false; camPane.hidden = true; };
tabCam.onclick = () => { tabCam.classList.add("active"); tabUpload.classList.remove("active"); camPane.hidden = false; uploadPane.hidden = true; };

function showResult(d) {
  kTotal.textContent = d.total_faces;
  kMask.textContent = d.mask_count;
  kNoMask.textContent = d.no_mask_count;
  emptyMsg.hidden = true;
  resultImg.src = d.annotated_image;
  resultImg.hidden = false;
}

detectBtn.onclick = async () => {
  errBox.hidden = true;
  const f = imgInput.files[0];
  if (!f) { errBox.textContent = "Please choose an image file."; errBox.hidden = false; return; }
  const fd = new FormData();
  fd.append("image", f);
  const res = await fetch("/api/detect", { method: "POST", body: fd });
  const d = await res.json();
  if (!res.ok) { errBox.textContent = d.error; errBox.hidden = false; return; }
  showResult(d);
};

startCamBtn.onclick = async () => {
  errBox.hidden = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
  } catch (e) { errBox.textContent = "Camera access denied or unavailable."; errBox.hidden = false; }
};

snapBtn.onclick = async () => {
  errBox.hidden = true;
  if (!stream) { errBox.textContent = "Start camera first."; errBox.hidden = false; return; }
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  const b64 = canvas.toDataURL("image/jpeg", 0.85);
  const res = await fetch("/api/detect", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image_base64: b64 }) });
  const d = await res.json();
  if (!res.ok) { errBox.textContent = d.error; errBox.hidden = false; return; }
  showResult(d);
};

stopCamBtn.onclick = () => {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; video.srcObject = null; }
};
