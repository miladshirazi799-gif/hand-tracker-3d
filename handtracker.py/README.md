# AirCanvas Studio — AI Hand Tracking & Air Drawing

A real-time computer vision desktop application built with **Python**, **OpenCV**, **MediaPipe Tasks**, **NumPy**, and **PySide6**. Track your hand through a webcam and draw smoothly on a persistent virtual canvas using natural mid-air gestures—no mouse, stylus, or touchscreen required.

---

## Features

- **Real-Time 21-Landmark Hand Tracking**
  - Powered by MediaPipe Tasks `HandLandmarker` in low-latency `VIDEO` mode.
  - Supports both **left and right hands** with handedness detection and confidence display.
  - Adaptive **One-Euro Filter** finger smoothing for jitter-free curves without lag.
  - Graceful temporary hand-loss handling with a configurable grace period.
  - Optional crisp 21-landmark skeleton overlay.
- **Intuitive Air-Drawing Gestures**
  - **Index finger only:** Draw smoothly on the persistent canvas (quadratic Bezier stroke smoothing).
  - **Index + middle fingers raised:** Enter Selection Mode (hover cursor & target Air HUD controls without drawing).
  - **Thumb + index finger pinch:** Click and select tools/colors on the floating Air HUD bar.
  - **Closed fist:** Immediately stop drawing.
- **Full Drawing Engine**
  - Curated studio color palette + custom RGB color picker.
  - Adjustable brush thickness (slider, quick presets, and air-pinch `Size -` / `Size +`).
  - True alpha **Eraser** tool over live video.
  - Persistent BGRA canvas with **Undo / Redo** history (up to 30 steps) and **Clear Canvas**.
  - **Save as PNG** with White, Transparent, Dark, or Live Camera Composite backgrounds.
- **Modern Studio Desktop Interface (PySide6)**
  - Dedicated background `QThread` camera/tracking pipeline—the UI stays responsive at 30–60 FPS.
  - Live telemetry bar: hand tracking status, active gesture badge, real-time FPS, latency, and resolution.
  - Multiple view modes: **Live Overlay**, **Clean Canvas** (with floating PiP webcam preview), and **Split View**.
  - Camera device scanner, resolution switcher, mirror toggle, and clean hardware resource release on exit.

---

## Project Architecture

```text
.
├── main.py                     # Application entry point
├── config.py                   # Centralized settings, palette, thresholds
├── requirements.txt            # Python dependencies
├── README.md
├── core/
│   ├── camera.py               # OpenCV webcam capture & camera enumeration
│   ├── hand_detection.py       # MediaPipe 21-landmark detection & overlay renderer
│   ├── gesture_recognition.py  # Scale/handedness-invariant gesture classifier
│   └── drawing_engine.py       # Thread-safe premultiplied-BGRA canvas & PNG export
├── ui/
│   ├── main_window.py          # Main window & threaded CameraPipelineWorker
│   ├── canvas_widget.py        # High-FPS viewport, Air-Pinch HUD & virtual cursor
│   └── toolbar.py              # Modern dark-theme tools, palette & camera sidebar
├── utils/
│   ├── smoothing.py            # One-Euro Filter, 2D PointSmoother & EMA
│   └── coordinates.py          # Coordinate transforms & geometric math
├── assets/
│   └── hand_landmarker.task    # MediaPipe Hand Landmarker model (auto-downloaded if missing)
└── tests/
    ├── test_gestures.py        # Unit tests for gesture recognition & debouncing
    └── test_drawing.py         # Unit tests for drawing engine, undo/redo, export & utils
```

---

## Installation

### Requirements
- **Python 3.11+**
- A connected webcam

### Windows Download & Setup

1. **Download Python for Windows**
   - Download the latest Python 3.11+ installer from [python.org/downloads/windows](https://www.python.org/downloads/windows/).
   - During installation, check **"Add python.exe to PATH"** and click **Install Now**.

2. **Create a Virtual Environment & Install Dependencies**

   **PowerShell:**
   ```powershell
   # Create virtual environment
   python -m venv .venv

   # Activate virtual environment
   .\.venv\Scripts\Activate.ps1

   # Install dependencies
   pip install -r requirements.txt
   ```
   > If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry activating `.venv`.

   **Command Prompt (CMD):**
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   pip install -r requirements.txt
   ```

### macOS / Linux Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **MediaPipe Model Note:** The hand tracking model (`assets/hand_landmarker.task`) is downloaded automatically on first launch if missing. You can also download it manually from the [MediaPipe Hand Landmarker model URL](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) and place it in `assets/hand_landmarker.task`.

---

## Running the Application

**Windows (PowerShell / CMD):**
```powershell
.\.venv\Scripts\python.exe main.py
```

**Or with the virtual environment activated (all platforms):**
```bash
python main.py
```

Optional CLI flags:
- `python main.py --no-camera` — Open the interface without auto-starting the webcam (mouse drawing remains available).
- `python main.py --verbose` — Enable verbose debug logging.

---

## Controls & Shortcuts

### Air Gestures
| Gesture | Action |
|---|---|
| **Index finger only** | Draw / erase on canvas |
| **Index + middle fingers raised** | Selection mode (move cursor without drawing) |
| **Thumb + index finger pinch** | Select highlighted Air HUD color or tool |
| **Closed fist** | Stop drawing |

### Keyboard Shortcuts
| Shortcut | Action |
|---|---|
| `B` | Select Brush |
| `E` | Select Eraser |
| `Ctrl + Z` | Undo |
| `Ctrl + Y` / `Ctrl + Shift + Z` | Redo |
| `C` | Clear Canvas |
| `Ctrl + S` | Save PNG |
| `L` | Toggle 21-Landmark Overlay |
| `Space` | Start / Stop Camera |

---

## Running Tests

```bash
pytest -v
```
