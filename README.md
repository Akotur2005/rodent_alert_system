# 🐀 RodentSentinel AI - Real-Time Rodent Detection & Alert Platform

A modern web platform built with **React**, **YOLOv8**, and the **Web Audio API** to detect rodents in uploaded images and trigger alerts.

## Repository

GitHub: [Akotur2005/rodent_alert_system](https://github.com/Akotur2005/rodent_alert_system)

---

## 🚀 Key Features

1. **Dual AI Neural Vision Engines**:
   - **YOLOv8 ONNX (`onnxruntime-web`)**: Pre-trained YOLOv8 nano model (`/models/yolov8n.onnx`) executing client-side in WebAssembly.
   - **TensorFlow.js COCO-SSD**: Ultra-fast GPU/WebGL-accelerated object detection engine capable of 30+ FPS in-browser.
   - **Target Pest Focus**: Automatically identifies rodents (`mouse` class 64 in COCO-80, covering mice and rats) and differentiates them from safe environments.

2. **Automated Alert System**:
   - 🚨 **Emergency Audio Siren**: Synthesized rising-and-falling two-tone fire-alarm siren, with mute and volume controls.
   - 🚨 **Visual Intrusion Banner**: Real-time flashing HUD warning displaying incident ID, confidence percentage, timestamp, and location.
   - 🔔 **Push Notifications**: Native browser notifications (`Notification.requestPermission()`).
   - ✉️ **Email Alerts**: Sends rodent detection and test alerts through configurable SMTP.

3. **Image Detection**:
   - 🖼️ Upload JPG, PNG, or WEBP images for rodent detection.
   - 📊 Review detection frequency by hour (last 24 hours) or by date (last 7 days) and inspect past incidents.

4. **Incident Audit & Logging**:
   - Captures snapshot evidence thumbnails of each intrusion.
   - Incident tracking with statuses (`UNRESOLVED`, `ACKNOWLEDGED`, `RESOLVED`).
   - Export reports to **CSV** or **JSON** for security compliance.

---

## 📊 Model Performance (Stage 1 Rat Detector — `stage1_clean_v4_darkmulti`)

Evaluated on **NVIDIA GeForce RTX 3050 A Laptop GPU** (`imgsz=640`, `backend/models/rodent_best.pt`):

| Metric | Training (`split=train`) | Validation (`split=val`) | Test (`split=test`) |
|---|---:|---:|---:|
| **Images (Split %)** | `3,334` (`73.3%`) | `811` (`17.8%`) | `406` (`8.9%`) |
| **Rats (Instances)** | `11,141` | `2,892` | `1,423` |
| **Precision (`P`)** | **`92.6%`** | **`89.9%`** | **`90.8%`** |
| **Recall (`R`)** | **`89.1%`** | **`86.5%`** | **`89.4%`** |
| **mAP@50** | **`94.9%`** | **`93.4%`** | **`94.2%`** |
| **mAP@50-95** | **`81.7%`** | **`76.9%`** | **`78.4%`** |
| **`box / cls / dfl` loss** | `0.649 / 0.516 / 1.071` | `0.685 / 0.510 / 1.015` | — |
| **GPU Inference** | `13.7 ms` | `7.2 ms` | `14.4 ms` |

---

## 📂 Project Directory Structure

```text
rodent-alert-system/
├── backend/
│   ├── models/
│   │   ├── rodent_best.pt
│   │   └── yolov8n.pt
│   ├── server.py
│   ├── detect.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── public/
│   │   ├── models/yolov8n.onnx
│   │   └── samples/
│   ├── src/
│   ├── package.json
│   ├── vite.config.js
│   ├── nginx.conf
│   └── Dockerfile
├── compose.yaml
└── README.md
```

---

## 🛠️ How to Run Locally

```bash
# From the project root, start the Python API
cd backend
python -m pip install -r requirements.txt
python server.py
```

In a second terminal, start the React frontend:

```bash
cd frontend
npm ci
npm run dev
```

Open **http://localhost:3000**.

## Run with Docker

Install and start Docker Desktop, then run these commands from the project
directory:

```bash
docker compose up --build
```

Open **http://localhost:3000**. Docker Compose builds the React web app and
Python/YOLO API separately; the web app routes API requests to the backend.
The backend uses the specialized model in `backend/models/rodent_best.pt` when
present, and otherwise uses `backend/models/yolov8n.pt`.

Alert settings and detection history are stored in the persistent
`rodent_data` Docker volume, so they remain available after containers restart.
Use **Edit Contacts** in the app to configure alert credentials. To stop the
containers, press `Ctrl+C` and run `docker compose down`. To also remove saved
settings and history, run `docker compose down --volumes`.

## Email Alert Configuration

In the app, choose **Edit Contacts** to set the receiving email and paste the
Gmail App Password into the password field. The sender account is fixed in
`backend/server.py` as `SMTP_SENDER_EMAIL`; the app displays it as read-only.
For Gmail, use a Google App Password (requires 2-Step Verification), not your
normal account password. Use **Test Email Alert** to verify delivery. Without
an App Password, the backend reports the email as simulated rather than
sending it.

The recipient and App Password are stored in the backend's alert
configuration. When running with Docker Compose, they are persisted in the
`rodent_data` volume. Incident reports can be exported from the incident log
as CSV or JSON.

## Contributing

Contributions are welcome! Start by visiting the
[rodent_alert_system repository on GitHub](https://github.com/Akotur2005/rodent_alert_system).
Fork this repository, create a branch for your changes, and open a pull request
with a description of the updates.
