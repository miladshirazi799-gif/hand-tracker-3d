# hand-tracker-3d
hand tracker and drawer
AirCanvas Studio — AI Hand Tracking & Air Drawing
A real-time computer vision desktop application built with Python, OpenCV, MediaPipe Tasks, NumPy, and PySide6. Track your hand through a webcam and draw smoothly on a persistent virtual canvas using natural mid-air gestures—no mouse, stylus, or touchscreen required.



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
Installation
Requirements
Python 3.11+
A connected webcam
Windows Download & Setup
Download Python for Windows

Download the latest Python 3.11+ installer from python.org/downloads/windows.
During installation, check "Add python.exe to PATH" and click Install Now.
Create a Virtual Environment & Install Dependencies

PowerShell:

# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
If PowerShell blocks script execution, run Set-ExecutionPolicy -Scope CurrentUser RemoteSigned once and retry activating .venv.

Command Prompt (CMD):

python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
macOS / Linux Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
MediaPipe Model Note: The hand tracking model (assets/hand_landmarker.task) is downloaded automatically on first launch if missing. You can also download it manually from the MediaPipe Hand Landmarker model URL and place it in assets/hand_landmarker.task.

Running the Application
Windows (PowerShell / CMD):

.\.venv\Scripts\python.exe main.py
Or with the virtual environment activated (all platforms):

python main.py
Optional CLI flags:

python main.py --no-camera — Open the interface without auto-starting the webcam (mouse drawing remains available).
python main.py --verbose — Enable verbose debug logging.
Controls & Shortcuts
Air Gestures
Gesture	Action
Index finger only	Draw / erase on canvas
Index + middle fingers raised	Selection mode (move cursor without drawing)
Thumb + index finger pinch	Select highlighted Air HUD color or tool
Closed fist	Stop drawing
Keyboard Shortcuts
Shortcut	Action
B	Select Brush
E	Select Eraser
Ctrl + Z	Undo
Ctrl + Y / Ctrl + Shift + Z	Redo
C	Clear Canvas
Ctrl + S	Save PNG
L	Toggle 21-Landmark Overlay
Space	Start / Stop Camera
Running Tests
pytest -v
