"""Shared configuration for capture, tracking, and MCU-style VFX."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
HAND_LANDMARKER_MODEL = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_LANDMARKER_MODEL = MODELS_DIR / "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
# MediaPipe Face Mesh indices useful for forehead / third-eye placement
FACE_FOREHEAD = 10  # upper mid-face (glabella / forehead center)
FACE_NOSE_BRIDGE = 6
FACE_LEFT_EYE_OUTER = 33
FACE_RIGHT_EYE_OUTER = 263
FACE_LEFT_EYE_INNER = 133
FACE_RIGHT_EYE_INNER = 362
FACE_LEFT_EYE_TOP = 159
FACE_LEFT_EYE_BOTTOM = 145
FACE_RIGHT_EYE_TOP = 386
FACE_RIGHT_EYE_BOTTOM = 374
# Iris centers (present when face landmarker returns refined mesh)
FACE_LEFT_IRIS = 468
FACE_RIGHT_IRIS = 473

GESTURE_DATA_DIR = ROOT / "data" / "gestures"

# Capture
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MIRROR = True
TARGET_FPS = 30

# Tracking
MAX_HANDS = 2
MIN_HAND_DETECTION_CONFIDENCE = 0.55
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# MCU palette (BGR for OpenCV; RGB tuples noted)
# Sanctum gold / sling-ring amber
GOLD_CORE = (40, 210, 255)  # BGR bright gold
GOLD_MID = (0, 160, 255)
GOLD_EDGE = (0, 70, 180)
EMBER = (20, 140, 255)
# Eye of Agamotto / Time Stone
TIME_CORE = (120, 255, 80)
TIME_MID = (60, 200, 40)
TIME_EDGE = (20, 90, 10)
# Shield glass
SHIELD_FILL = (30, 120, 220)

# Time rewind buffer (~10s @ 30fps)
REWIND_SECONDS = 10.0
REWIND_PLAYBACK_FPS = 30.0

# Landmark indices (MediaPipe Hands)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Sanskrit / Devanagari glyphs used as mystical rune characters (authentic script forms)
RUNE_GLYPHS = list(
    "ॐअआइईउऊऋएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहक्षज्ञत्र"
)

WINDOW_NAME = "Doctor Strange AR"
