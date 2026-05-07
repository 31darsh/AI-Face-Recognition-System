// ================================================
//   FaceID Pro — app.js
//   AI Face Recognition & Identity System
//   Uses face-api.js (TensorFlow.js)
// ================================================

"use strict";

// ─── Config ─────────────────────────────────────
const MODEL_URL = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model";
const MATCH_THRESHOLD = 0.50;   // lower = stricter matching
const DETECT_INTERVAL = 600;    // ms between detections
const UNKNOWN_COOLDOWN = 8000;  // ms between repeated unknown alerts

// ─── State ──────────────────────────────────────
let db = [];                    // enrolled persons [{name,role,dept,...,descriptor[]}]
let faceMatcher = null;         // faceapi.FaceMatcher
let videoStream  = null;
let detectTimer  = null;
let isLive = false;
let totalDetections = 0;
let totalUnknowns   = 0;
let alerts = [];
let lastUnknownAlert = 0;
let fpsCount = 0, fpsLast = Date.now();
let captureStream = null;
let capturedPhoto = null;       // base64 image for enroll

// ─── Load DB from localStorage ──────────────────
function loadDB() {
  try {
    const raw = localStorage.getItem("faceid_db");
    if (raw) {
      const parsed = JSON.parse(raw);
      // Restore Float32Arrays from plain arrays
      db = parsed.map(p => ({
        ...p,
        descriptors: p.descriptors.map(d => new Float32Array(d))
      }));
    }
  } catch(e) { db = []; }
  rebuildMatcher();
  updateDBUI();
  updateSidebarStats();
}

function saveDB() {
  const serializable = db.map(p => ({
    ...p,
    descriptors: p.descriptors.map(d => Array.from(d))
  }));
  localStorage.setItem("faceid_db", JSON.stringify(serializable));
}

// ─── Load Alerts ────────────────────────────────
function loadAlerts() {
  try {
    const raw = localStorage.getItem("faceid_alerts");
    if (raw) alerts = JSON.parse(raw);
  } catch(e) { alerts = []; }
  renderAlerts();
  updateAlertBadge();
}

function saveAlerts() {
  localStorage.setItem("faceid_alerts", JSON.stringify(alerts.slice(0, 100)));
}

// ─── Rebuild Matcher ────────────────────────────
function rebuildMatcher() {
  if (!db.length) { faceMatcher = null; return; }
  const labeled = db.map(p =>
    new faceapi.LabeledFaceDescriptors(p.name, p.descriptors)
  );
  faceMatcher = new faceapi.FaceMatcher(labeled, MATCH_THRESHOLD);
}

// ─── Splash / Model Loading ──────────────────────
window.addEventListener("load", async () => {
  setProgress(5, "Waiting for face-api.js to initialise...");

  // Wait for faceapi to be defined (loaded via CDN defer)
  let waited = 0;
  while (typeof faceapi === "undefined" && waited < 15000) {
    await sleep(200); waited += 200;
  }
  if (typeof faceapi === "undefined") {
    setProgress(100, "❌ face-api.js failed to load. Check internet connection.");
    return;
  }

  setProgress(20, "Loading SSD MobileNet face detector...");
  try { await faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL); } catch(e) {
    // fallback to tinyFaceDetector if SSD fails
    try { await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL); } catch(e2) {}
  }

  setProgress(50, "Loading face landmark model (68 points)...");
  await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL);

  setProgress(75, "Loading FaceNet recognition model...");
  await faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL);

  setProgress(95, "Loading database & alerts...");
  loadDB();
  loadAlerts();

  setProgress(100, "Ready!");
  await sleep(600);

  document.getElementById("splash").classList.add("fade");
  setTimeout(() => {
    document.getElementById("splash").classList.add("hidden");
    document.getElementById("app").classList.remove("hidden");
  }, 600);

  document.getElementById("modelDot").className = "ms-dot ready";
  document.getElementById("modelStatusTxt").textContent = "Models ready";
});

function setProgress(pct, msg) {
  document.getElementById("splashProgress").style.width = pct + "%";
  document.getElementById("splashStatus").textContent = msg;
}

// ─── Page Navigation ────────────────────────────
function showPage(name) {
  document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("page-" + name).classList.add("active");
  document.querySelector(`[data-page="${name}"]`).classList.add("active");
  if (name === "database") updateDBUI();
  if (name === "alerts") renderAlerts();
}

// ─── Camera (Live Recognize) ─────────────────────
async function toggleCamera() {
  if (isLive) { stopCamera(); } else { await startCamera(); }
}
window.toggleCamera = toggleCamera;

async function startCamera() {
  const btn = document.getElementById("camBtn");
  btn.textContent = "⏳ Starting..."; btn.disabled = true;
  try {
    videoStream = await navigator.mediaDevices.getUserMedia({ video: { width:640, height:480 } });
    const video = document.getElementById("videoEl");
    video.srcObject = videoStream;
    await new Promise(r => video.onloadedmetadata = r);

    const canvas = document.getElementById("canvasEl");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    isLive = true;
    btn.textContent = "⏹ Stop Camera";
    btn.className = "btn-primary stop";
    btn.disabled = false;
    document.getElementById("camOverlay").classList.add("hidden");
    document.getElementById("scanLine").classList.add("active");
    document.getElementById("livePill").textContent = "● LIVE";
    document.getElementById("livePill").classList.add("on");

    detectTimer = setInterval(runDetection, DETECT_INTERVAL);
  } catch(e) {
    btn.textContent = "▶ Start Camera"; btn.disabled = false;
    alert("Camera error: " + e.message);
  }
}

function stopCamera() {
  clearInterval(detectTimer);
  if (videoStream) { videoStream.getTracks().forEach(t => t.stop()); videoStream = null; }
  isLive = false;
  const btn = document.getElementById("camBtn");
  btn.textContent = "▶ Start Camera"; btn.className = "btn-primary";
  document.getElementById("camOverlay").classList.remove("hidden");
  document.getElementById("scanLine").classList.remove("active");
  document.getElementById("livePill").textContent = "● OFF";
  document.getElementById("livePill").classList.remove("on");
  document.getElementById("facesLabel").textContent = "Faces: 0";
  document.getElementById("detectionCards").innerHTML = `<div class="empty-state"><div style="font-size:32px">⬡</div><p>Camera stopped.</p></div>`;
  const ctx = document.getElementById("canvasEl").getContext("2d");
  ctx.clearRect(0, 0, 640, 480);
}

// ─── Core Detection Loop ─────────────────────────
async function runDetection() {
  if (!isLive) return;
  const video = document.getElementById("videoEl");
  if (!video.videoWidth) return;

  const canvas = document.getElementById("canvasEl");
  const ctx = canvas.getContext("2d");
  const displaySize = { width: canvas.width, height: canvas.height };

  const detections = await faceapi
    .detectAllFaces(video, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 }))
    .withFaceLandmarks()
    .withFaceDescriptors();
  const resizedDetections = faceapi.resizeResults(detections, displaySize);

  // FPS
  fpsCount++;
  const now = Date.now();
  if (now - fpsLast >= 1000) {
    document.getElementById("fpsLabel").textContent = "FPS: " + fpsCount;
    fpsCount = 0; fpsLast = now;
  }

  document.getElementById("facesLabel").textContent = "Faces: " + resizedDetections.length;
  totalDetections++;
  document.getElementById("sbDetections").textContent = totalDetections;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const results = [];

  for (const det of resizedDetections) {
    const box = det.detection.box;
    let label = "Unknown";
    let confidence = 0;
    let person = null;

    if (faceMatcher) {
      const match = faceMatcher.findBestMatch(det.descriptor);
      if (match.label !== "unknown") {
        label = match.label;
        confidence = Math.round((1 - match.distance) * 100);
        person = db.find(p => p.name === label);
      }
    }

    const isKnown = label !== "Unknown";

    // Draw bounding box
    drawBox(ctx, box, isKnown, label, confidence);

    results.push({ label, isKnown, confidence, person, box });

    // Unknown alert
    if (!isKnown) {
      totalUnknowns++;
      document.getElementById("sbUnknowns").textContent = totalUnknowns;
      triggerUnknownAlert(video, box);
    }
  }

  renderDetectionCards(results);
  addToRecentLog(results);
}

function drawBox(ctx, box, isKnown, label, confidence) {
  const displayBox = mirrorBoxHorizontally(box, ctx.canvas.width);
  const color = isKnown ? "#00e676" : "#ff3d3d";
  const barH = 22;
  const labelY = Math.max(barH, displayBox.y);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.strokeRect(displayBox.x, displayBox.y, displayBox.width, displayBox.height);

  // Corner accents
  const cs = 14;
  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  [[displayBox.x, displayBox.y],[displayBox.x+displayBox.width, displayBox.y],[displayBox.x, displayBox.y+displayBox.height],[displayBox.x+displayBox.width, displayBox.y+displayBox.height]].forEach(([cx,cy]) => {
    const dx = cx === displayBox.x ? 1 : -1;
    const dy = cy === displayBox.y ? 1 : -1;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + dx*cs, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx, cy + dy*cs); ctx.stroke();
  });

  // Label bar
  ctx.fillStyle = isKnown ? "rgba(0,230,118,0.85)" : "rgba(255,61,61,0.85)";
  ctx.fillRect(displayBox.x, labelY - barH, displayBox.width, barH);
  ctx.fillStyle = "#000";
  ctx.font = "bold 12px 'DM Mono', monospace";
  ctx.fillText(
    isKnown ? `${label}  ${confidence}%` : "⚠ UNKNOWN",
    displayBox.x + 6, labelY - 6
  );
}

function mirrorBoxHorizontally(box, canvasWidth) {
  const width = Math.min(box.width, canvasWidth);
  const x = Math.max(0, Math.min(canvasWidth - width, canvasWidth - box.x - width));
  const y = Math.max(0, box.y);

  return {
    x,
    y,
    width,
    height: box.height
  };
}

// ─── Detection Cards ─────────────────────────────
function renderDetectionCards(results) {
  const container = document.getElementById("detectionCards");
  if (!results.length) {
    container.innerHTML = `<div class="empty-state"><div style="font-size:32px">⬡</div><p>Looking for faces...</p></div>`;
    return;
  }
  container.innerHTML = results.map(r => {
    const p = r.person;
    const avatarHtml = p?.photo
      ? `<img class="dc-avatar" src="${p.photo}" alt="${p.name}"/>`
      : `<div class="dc-avatar-placeholder">${r.isKnown ? "👤" : "❓"}</div>`;
    const conf = r.isKnown ? r.confidence : null;
    const confBar = conf ? `
      <div class="dc-confidence">Match confidence: ${conf}%
        <div class="conf-bar"><div class="conf-fill" style="width:${conf}%;background:${conf>70?"#00e676":conf>50?"#ffab00":"#ff3d3d"}"></div></div>
      </div>` : "";
    return `
      <div class="detection-card ${r.isKnown ? "known" : "unknown"}">
        <div class="dc-header">
          ${avatarHtml}
          <div>
            <div class="dc-name">${r.isKnown ? r.label : "Unknown Person"}</div>
            <div class="dc-role">${p?.role || (r.isKnown ? "" : "Not in database")}</div>
          </div>
          <span class="dc-badge ${r.isKnown ? "known" : "unknown"}">${r.isKnown ? "✓ KNOWN" : "⚠ UNKNOWN"}</span>
        </div>
        ${r.isKnown ? `<div class="dc-details">
          ${p?.dept ? `<span class="dc-tag">🏢 ${p.dept}</span>` : ""}
          ${p?.empId ? `<span class="dc-tag">🪪 ${p.empId}</span>` : ""}
          ${p?.access ? `<span class="dc-tag access-${p.access}">🔑 ${p.access}</span>` : ""}
          ${p?.phone ? `<span class="dc-tag">📞 ${p.phone}</span>` : ""}
        </div>` : ""}
        ${confBar}
      </div>`;
  }).join("");
}

// ─── Recent Activity Log ──────────────────────────
const recentEntries = [];
function addToRecentLog(results) {
  if (!results.length) return;
  const time = new Date().toLocaleTimeString();
  results.forEach(r => {
    recentEntries.unshift({ label: r.isKnown ? r.label : "Unknown", known: r.isKnown, time });
  });
  if (recentEntries.length > 10) recentEntries.length = 10;

  const log = document.getElementById("recentLog");
  log.innerHTML = recentEntries.map(e =>
    `<div class="log-entry">
      <div class="log-dot ${e.known ? "known" : "unknown"}"></div>
      <span>${e.known ? e.label : "⚠ Unknown detected"}</span>
      <span class="log-time">${e.time}</span>
    </div>`
  ).join("");
}

// ─── Unknown Alert ────────────────────────────────
function triggerUnknownAlert(video, box) {
  const now = Date.now();
  if (now - lastUnknownAlert < UNKNOWN_COOLDOWN) return;
  lastUnknownAlert = now;

  // Snapshot
  let snapshot = null;
  try {
    const snap = document.createElement("canvas");
    snap.width = box.width; snap.height = box.height;
    const sCtx = snap.getContext("2d");
    sCtx.drawImage(video, box.x, box.y, box.width, box.height, 0, 0, box.width, box.height);
    snapshot = snap.toDataURL("image/jpeg", 0.6);
  } catch(e) {}

  const entry = { time: new Date().toLocaleString(), snapshot, id: Date.now() };
  alerts.unshift(entry);
  saveAlerts();
  updateAlertBadge();

  // Toast
  const toast = document.getElementById("alertToast");
  document.getElementById("toastTime").textContent = entry.time;
  toast.classList.remove("hidden");
  setTimeout(() => toast.classList.add("hidden"), 5000);

  // Re-render if on alerts page
  const ap = document.getElementById("page-alerts");
  if (ap.classList.contains("active")) renderAlerts();
}

function dismissToast() {
  document.getElementById("alertToast").classList.add("hidden");
}
window.dismissToast = dismissToast;

function updateAlertBadge() {
  const badge = document.getElementById("alertBadge");
  badge.textContent = alerts.length;
  badge.setAttribute("data-count", alerts.length);
  document.getElementById("alertCount").textContent = alerts.length + " alert" + (alerts.length !== 1 ? "s" : "");
}

function renderAlerts() {
  const list = document.getElementById("alertsList");
  if (!alerts.length) {
    list.innerHTML = `<div class="empty-state"><div style="font-size:32px">◉</div><p>No alerts yet.</p></div>`;
    return;
  }
  list.innerHTML = alerts.map((a, i) => `
    <div class="alert-entry">
      ${a.snapshot
        ? `<img class="alert-snapshot" src="${a.snapshot}" alt="snapshot"/>`
        : `<div class="alert-snapshot-ph">❓</div>`}
      <div class="alert-body">
        <div class="alert-title">⚠ Unknown Person Detected</div>
        <div class="alert-meta">Face not found in identity database</div>
        <div class="alert-time">${a.time}</div>
      </div>
      <button class="btn-ghost small" onclick="deleteAlert(${i})">🗑</button>
    </div>`).join("");
}

function clearAlerts() {
  alerts = [];
  saveAlerts();
  updateAlertBadge();
  renderAlerts();
}
window.clearAlerts = clearAlerts;

function deleteAlert(i) {
  alerts.splice(i, 1);
  saveAlerts();
  updateAlertBadge();
  renderAlerts();
}
window.deleteAlert = deleteAlert;

// ─── Enroll Person ────────────────────────────────
function openWebcamCapture() {
  const modal = document.getElementById("captureModal");
  modal.classList.remove("hidden");
  navigator.mediaDevices.getUserMedia({ video: true }).then(stream => {
    captureStream = stream;
    document.getElementById("captureVideo").srcObject = stream;
  }).catch(e => { alert("Camera error: " + e.message); closeCaptureModal(); });
}
window.openWebcamCapture = openWebcamCapture;

function closeCaptureModal() {
  if (captureStream) { captureStream.getTracks().forEach(t => t.stop()); captureStream = null; }
  document.getElementById("captureModal").classList.add("hidden");
}
window.closeCaptureModal = closeCaptureModal;

function snapPhoto() {
  const video = document.getElementById("captureVideo");
  const canvas = document.getElementById("captureCanvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.scale(-1, 1); ctx.drawImage(video, -canvas.width, 0);
  capturedPhoto = canvas.toDataURL("image/jpeg", 0.85);
  showPhotoPreview(capturedPhoto);
  closeCaptureModal();
}
window.snapPhoto = snapPhoto;

function loadUploadedPhoto(e) {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    capturedPhoto = ev.target.result;
    showPhotoPreview(capturedPhoto);
  };
  reader.readAsDataURL(file);
}
window.loadUploadedPhoto = loadUploadedPhoto;

function showPhotoPreview(src) {
  const img = document.getElementById("photoPreview");
  img.src = src; img.style.display = "block";
  document.getElementById("photoPlaceholder").style.display = "none";
}

async function enrollPerson() {
  const name  = document.getElementById("fName").value.trim();
  const role  = document.getElementById("fRole").value.trim();
  const dept  = document.getElementById("fDept").value.trim();
  const empId = document.getElementById("fId").value.trim();
  const phone = document.getElementById("fPhone").value.trim();
  const email = document.getElementById("fEmail").value.trim();
  const access= document.getElementById("fAccess").value;
  const notes = document.getElementById("fNotes").value.trim();

  const msgEl = document.getElementById("enrollMsg");

  if (!name) { showMsg(msgEl, "error", "Full name is required."); return; }
  if (!capturedPhoto) { showMsg(msgEl, "error", "Please add a photo first."); return; }

  showMsg(msgEl, "success", "🔄 Extracting face descriptor... please wait.");

  // Load image and extract descriptor
  const img = await faceapi.fetchImage(capturedPhoto);
  const result = await faceapi
    .detectSingleFace(img, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.4 }))
    .withFaceLandmarks()
    .withFaceDescriptor();

  if (!result) {
    showMsg(msgEl, "error", "❌ No face detected in the photo. Try a clearer, front-facing photo.");
    return;
  }

  // Check duplicate
  const existing = db.findIndex(p => p.name.toLowerCase() === name.toLowerCase());
  if (existing >= 0) {
    // Add additional descriptor for same person (improves accuracy)
    db[existing].descriptors.push(result.descriptor);
    if (!db[existing].photo) db[existing].photo = capturedPhoto;
    showMsg(msgEl, "success", `✅ Additional face sample added for "${name}"`);
  } else {
    db.push({ name, role, dept, empId, phone, email, access, notes, photo: capturedPhoto, descriptors: [result.descriptor], enrolledAt: new Date().toLocaleString() });
    showMsg(msgEl, "success", `✅ "${name}" successfully enrolled!`);
  }

  saveDB();
  rebuildMatcher();
  updateSidebarStats();
  updateDBUI();
  setTimeout(() => clearEnrollForm(), 1500);
}
window.enrollPerson = enrollPerson;

function showMsg(el, type, text) {
  el.textContent = text;
  el.className = "enroll-msg " + type;
  el.classList.remove("hidden");
}

function clearEnrollForm() {
  ["fName","fRole","fDept","fId","fPhone","fEmail","fNotes"].forEach(id => document.getElementById(id).value = "");
  document.getElementById("fAccess").value = "standard";
  capturedPhoto = null;
  document.getElementById("photoPreview").style.display = "none";
  document.getElementById("photoPlaceholder").style.display = "flex";
  document.getElementById("enrollMsg").classList.add("hidden");
  document.getElementById("fileInput").value = "";
}
window.clearEnrollForm = clearEnrollForm;

// ─── Database UI ──────────────────────────────────
function updateDBUI() {
  const grid = document.getElementById("dbGrid");
  const search = (document.getElementById("dbSearch")?.value || "").toLowerCase();

  const filtered = db.filter(p =>
    p.name.toLowerCase().includes(search) ||
    (p.role||"").toLowerCase().includes(search) ||
    (p.dept||"").toLowerCase().includes(search)
  );

  document.getElementById("dbCount").textContent = db.length;

  if (!filtered.length) {
    grid.innerHTML = `<div class="empty-state"><div style="font-size:32px">▦</div><p>${db.length ? "No matches found." : "No persons enrolled yet."}</p></div>`;
    return;
  }

  grid.innerHTML = filtered.map((p, i) => {
    const idx = db.indexOf(p);
    const av = p.photo
      ? `<img class="db-card-avatar" src="${p.photo}" alt="${p.name}"/>`
      : `<div class="db-card-avatar-ph">👤</div>`;
    return `
      <div class="db-card" onclick="openPersonModal(${idx})">
        <button class="db-card-del" onclick="event.stopPropagation();deletePerson(${idx})">✕</button>
        ${av}
        <div class="db-card-name">${p.name}</div>
        <div class="db-card-role">${p.role || "—"}</div>
        <div class="db-card-dept">${p.dept || ""}</div>
        <div class="access-chip access-${p.access}">${(p.access||"guest").toUpperCase()}</div>
      </div>`;
  }).join("");
}

function filterDB() { updateDBUI(); }
window.filterDB = filterDB;

function deletePerson(i) {
  if (!confirm(`Remove "${db[i].name}" from the database?`)) return;
  db.splice(i, 1);
  saveDB();
  rebuildMatcher();
  updateSidebarStats();
  updateDBUI();
}
window.deletePerson = deletePerson;

function openPersonModal(i) {
  const p = db[i];
  const content = document.getElementById("personModalContent");
  const av = p.photo
    ? `<img class="pmodal-photo" src="${p.photo}" alt="${p.name}"/>`
    : `<div class="pmodal-photo-ph">👤</div>`;

  content.innerHTML = `
    ${av}
    <div class="pmodal-name">${p.name}</div>
    <div class="pmodal-role">${p.role || "No role set"}</div>
    <div class="pmodal-grid">
      <div class="pmodal-field"><label>Department</label><p>${p.dept || "—"}</p></div>
      <div class="pmodal-field"><label>Employee ID</label><p>${p.empId || "—"}</p></div>
      <div class="pmodal-field"><label>Phone</label><p>${p.phone || "—"}</p></div>
      <div class="pmodal-field"><label>Email</label><p>${p.email || "—"}</p></div>
      <div class="pmodal-field"><label>Access Level</label><p class="access-chip access-${p.access}">${(p.access||"guest").toUpperCase()}</p></div>
      <div class="pmodal-field"><label>Enrolled</label><p>${p.enrolledAt || "—"}</p></div>
      <div class="pmodal-field"><label>Face Samples</label><p>${p.descriptors.length}</p></div>
    </div>
    ${p.notes ? `<div style="margin-top:14px;font-size:13px;color:var(--text2)">${p.notes}</div>` : ""}
    <div class="pmodal-actions">
      <button class="btn-ghost small" onclick="document.getElementById('personModal').classList.add('hidden')">Close</button>
      <button class="btn-ghost small" style="color:var(--red)" onclick="deletePerson(${i});document.getElementById('personModal').classList.add('hidden')">🗑 Remove</button>
    </div>`;

  document.getElementById("personModal").classList.remove("hidden");
}
window.openPersonModal = openPersonModal;

function closePersonModal(e) {
  if (e.target.id === "personModal") document.getElementById("personModal").classList.add("hidden");
}
window.closePersonModal = closePersonModal;

// ─── Sidebar Stats ────────────────────────────────
function updateSidebarStats() {
  document.getElementById("sbEnrolled").textContent = db.length;
}

// ─── Utility ──────────────────────────────────────
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }
