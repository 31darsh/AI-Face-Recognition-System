# ◈ FaceID Pro — AI Face Recognition & Identity System

> Real-time face detection, identity management, and unknown person alerting  
> 100% browser-based · No server required · All AI runs locally

---

## ⚠️ Problem Statement

Traditional identity verification in offices, schools, hospitals, and secure facilities relies on:

- **ID cards** → Can be stolen, shared, or forged
- **PINs/passwords** → Forgotten, shared, or guessed
- **Manual registers** → Slow, error-prone, labor-intensive
- **Security guards** → Cannot identify all faces reliably
- **No real-time alerts** → Unauthorized access goes unnoticed

**Result:** Security gaps, slow attendance tracking, unauthorized access risks, and huge administrative overhead.

---

## ✅ Solution: FaceID Pro

An AI-powered face recognition system that:

1. **Detects faces** in real-time from webcam feed
2. **Matches them** against an enrolled identity database
3. **Shows identity cards** instantly for known persons
4. **Triggers alerts** (with snapshot) for unknown faces
5. **Stores all data** locally — no cloud, no privacy risk

---

## 🗂️ Project Structure

```
face-recognition-system/
├── index.html       ← Complete UI (4 pages)
├── style.css        ← Dark tactical theme
├── app.js           ← All AI logic
└── README.md        ← This file
```

---

## 🚀 How to Run (Step by Step)

### ✅ METHOD 1 — Python (Easiest)

```bash
# 1. Open terminal in the project folder
cd face-recognition-system

# 2. Run local server
python -m http.server 8080          # Windows
python3 -m http.server 8080         # Mac/Linux

# 3. Open browser
# Go to: http://localhost:8080
```

### ✅ METHOD 2 — VS Code Live Server

1. Install **VS Code** from https://code.visualstudio.com
2. Install **Live Server** extension (by Ritwick Dey)
3. Open `face-recognition-system` folder in VS Code
4. Right-click `index.html` → **Open with Live Server**
5. Browser auto-opens at `http://127.0.0.1:5500`

### ✅ METHOD 3 — Node.js

```bash
npm install -g http-server
cd face-recognition-system
http-server -p 8080
# Go to: http://localhost:8080
```

> ⚠️ **NEVER double-click index.html** — browser blocks webcam on `file://` URLs.

---

## 📖 How to Use

### Step 1: Wait for models to load
The splash screen shows progress as 3 AI models download from CDN:
- SSD MobileNet (face detection)
- Face Landmark 68-point model
- FaceNet recognition model

First load: ~5–15 seconds (models cached after first download)

### Step 2: Enroll persons
1. Go to **"⊕ Enroll Person"**
2. Capture photo via webcam OR upload a photo
3. Fill in details: Name, Role, Department, ID, Phone, Email, Access Level
4. Click **"Enroll Person"** — AI extracts the face descriptor
5. Person is saved to your browser's local database

**Tip:** Enroll multiple photos of the same person (different angles/lighting) for better accuracy.

### Step 3: Start Live Recognition
1. Go to **"⬡ Live Recognize"**
2. Click **"▶ Start Camera"**
3. Show your face — the AI detects and identifies in real-time
4. Known faces: green box + identity card with all details
5. Unknown faces: red box + automatic alert + snapshot saved

### Step 4: View Database
- **"▦ Identity Database"** — all enrolled persons, searchable grid
- Click any card to view full profile
- Delete persons with the ✕ button

### Step 5: Review Alerts
- **"◉ Alerts Log"** — all unknown face detections with timestamp and snapshot

---

## 🤖 AI/ML Technology

| Component | Technology |
|-----------|-----------|
| Face Detection | SSD MobileNet V1 (TensorFlow.js) |
| Face Landmarks | 68-point facial landmark model |
| Face Recognition | FaceNet — 128-dimensional embeddings |
| Matching Algorithm | Euclidean distance comparison |
| Threshold | Distance < 0.50 = Known person |
| Runtime | face-api.js (browser, no GPU needed) |
| Storage | localStorage (all data stays on device) |

### How matching works:
1. Camera frame → SSD MobileNet detects face bounding boxes
2. 68 facial landmarks extracted for alignment
3. FaceNet converts aligned face → 128-number vector (descriptor)
4. Vector compared to all enrolled descriptors using Euclidean distance
5. Distance < 0.50 → Identity confirmed | Distance ≥ 0.50 → Unknown → Alert!

---

## 🌍 Real-World Use Cases

| Scenario | Benefit |
|----------|---------|
| 🏢 Office security | Track entry/exit, alert on strangers |
| 🏫 School attendance | Automated roll call, no manual registers |
| 🏥 Hospital access | Staff verification, zone restrictions |
| 🔒 Server rooms | Unauthorized access alerts |
| 🏪 VIP retail | Recognize premium customers |
| 🎓 Exam halls | Verify student identity at entry |

---

## 💡 Tips for Best Recognition Accuracy

- ✅ Enroll **3–5 photos** per person (different angles)
- ✅ Good lighting — face a window or lamp
- ✅ Face directly at camera during enrollment
- ✅ Use **Chrome** for best performance
- ✅ Keep face **30–60 cm** from camera
- ✅ Avoid strong backlighting

---

## 🔧 Configuration (in app.js)

```javascript
const MATCH_THRESHOLD  = 0.50;   // Lower = stricter (0.4–0.6 recommended)
const DETECT_INTERVAL  = 600;    // ms between frames (lower = faster, more CPU)
const UNKNOWN_COOLDOWN = 8000;   // ms between repeated unknown alerts
```

---

## 🔒 Privacy

All face data, photos, and descriptors are stored **only in your browser's localStorage**.  
Nothing is sent to any server. Clearing browser data removes all enrolled persons.

---

Made with face-api.js · TensorFlow.js · Vanilla HTML/CSS/JS
