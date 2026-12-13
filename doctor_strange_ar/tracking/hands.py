"""MediaPipe Hands (21 landmarks) via the Tasks HandLandmarker API."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np

from doctor_strange_ar import config

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

Handedness = Literal["Left", "Right"]


@dataclass
class Landmark:
    x: float  # pixel
    y: float  # pixel
    z: float  # relative depth (wrist origin); more negative = closer to camera
    visibility: float = 1.0


@dataclass
class TrackedHand:
    handedness: Handedness
    landmarks: list[Landmark]  # length 21
    score: float = 1.0
    # Palm / grip helpers
    palm_center: tuple[float, float] = (0.0, 0.0)
    palm_normal_approx: float = 0.0  # use z of middle MCP vs wrist for facing
    pinch_gap: float = 0.0  # thumb–index tip distance in pixels
    twist_angle: float = 0.0  # radians, wrist→middle for time-gem twist
    grip_roi: tuple[int, int, int, int] = (0, 0, 0, 0)  # x0,y0,x1,y1 around held area
    held_prop_anchor: tuple[float, float] | None = None

    def tip(self, idx: int) -> Landmark:
        return self.landmarks[idx]

    def px(self, idx: int) -> tuple[int, int]:
        lm = self.landmarks[idx]
        return int(lm.x), int(lm.y)


@dataclass
class HandTracker:
    """Tracks up to two hands with 21 landmarks each + grip/prop anchors."""

    model_path: Path = field(default_factory=lambda: config.HAND_LANDMARKER_MODEL)
    _landmarker: HandLandmarker | None = field(default=None, init=False, repr=False)
    _t0: float = field(default_factory=time.perf_counter, init=False, repr=False)
    _prev_twist: dict[str, float] = field(default_factory=dict, init=False, repr=False)

    def ensure_model(self) -> Path:
        path = self.model_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 1_000_000:
            return path
        print(f"Downloading Hand Landmarker model → {path}")
        urllib.request.urlretrieve(config.HAND_LANDMARKER_URL, path)
        return path

    def open(self) -> None:
        model = self.ensure_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=config.MAX_HANDS,
            min_hand_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def process(self, frame_bgr: np.ndarray) -> list[TrackedHand]:
        if self._landmarker is None:
            raise RuntimeError("HandTracker.open() was not called")

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.perf_counter() - self._t0) * 1000)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        hands: list[TrackedHand] = []
        if not result.hand_landmarks:
            return hands

        for i, lms in enumerate(result.hand_landmarks):
            label = "Right"
            score = 1.0
            if result.handedness and i < len(result.handedness):
                cats = result.handedness[i]
                if cats:
                    # Mirrored webcam: MediaPipe label is from the subject's POV;
                    # with a mirrored preview we keep the reported label so
                    # raising the physical right hand appears on the right.
                    label = cats[0].category_name
                    score = float(cats[0].score)

            landmarks = [
                Landmark(x=lm.x * w, y=lm.y * h, z=lm.z, visibility=getattr(lm, "visibility", 1.0) or 1.0)
                for lm in lms
            ]
            hand = self._enrich(label, landmarks, score, frame_bgr)
            hands.append(hand)
        return hands

    def _enrich(
        self,
        label: str,
        landmarks: list[Landmark],
        score: float,
        frame_bgr: np.ndarray,
    ) -> TrackedHand:
        palm_ids = [
            config.WRIST,
            config.INDEX_MCP,
            config.MIDDLE_MCP,
            config.RING_MCP,
            config.PINKY_MCP,
        ]
        cx = sum(landmarks[i].x for i in palm_ids) / len(palm_ids)
        cy = sum(landmarks[i].y for i in palm_ids) / len(palm_ids)
        palm_normal = landmarks[config.MIDDLE_MCP].z - landmarks[config.WRIST].z

        thumb = landmarks[config.THUMB_TIP]
        index = landmarks[config.INDEX_TIP]
        pinch = float(np.hypot(thumb.x - index.x, thumb.y - index.y))

        wrist = landmarks[config.WRIST]
        mid = landmarks[config.MIDDLE_MCP]
        twist = float(np.arctan2(mid.y - wrist.y, mid.x - wrist.x))

        # Grip ROI: convex region covering palm + fingers (for held props)
        xs = [int(lm.x) for lm in landmarks]
        ys = [int(lm.y) for lm in landmarks]
        pad = 18
        x0, y0 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        x1, y1 = min(frame_bgr.shape[1] - 1, max(xs) + pad), min(frame_bgr.shape[0] - 1, max(ys) + pad)

        # Prop anchor: midpoint of thumb tip ↔ index tip (object pinched / held)
        # Prefer non-skin blob centroid inside grip when available (filled by PropTracker).
        prop_anchor = ((thumb.x + index.x) * 0.5, (thumb.y + index.y) * 0.5)

        return TrackedHand(
            handedness=label if label in ("Left", "Right") else "Right",
            landmarks=landmarks,
            score=score,
            palm_center=(cx, cy),
            palm_normal_approx=palm_normal,
            pinch_gap=pinch,
            twist_angle=twist,
            grip_roi=(x0, y0, x1, y1),
            held_prop_anchor=prop_anchor,
        )
