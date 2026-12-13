"""MediaPipe Face Landmarker — forehead + eye regions for third-eye compositing."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from doctor_strange_ar import config

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


@dataclass
class FacePose:
    forehead: tuple[float, float]
    nose: tuple[float, float]
    eye_span: float
    yaw_approx: float
    # Live eye patches (pixel coords)
    left_eye_center: tuple[float, float] = (0.0, 0.0)
    right_eye_center: tuple[float, float] = (0.0, 0.0)
    left_eye_box: tuple[int, int, int, int] = (0, 0, 0, 0)  # x0,y0,x1,y1
    right_eye_box: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class FaceTracker:
    model_path: Path = field(default_factory=lambda: config.FACE_LANDMARKER_MODEL)
    _landmarker: FaceLandmarker | None = field(default=None, init=False, repr=False)
    _t0: float = field(default_factory=time.perf_counter, init=False, repr=False)

    def ensure_model(self) -> Path:
        path = self.model_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 500_000:
            return path
        print(f"Downloading Face Landmarker model → {path}")
        urllib.request.urlretrieve(config.FACE_LANDMARKER_URL, path)
        return path

    def open(self) -> None:
        model = self.ensure_model()
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FaceTracker":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def process(self, frame_bgr: np.ndarray) -> FacePose | None:
        if self._landmarker is None:
            raise RuntimeError("FaceTracker.open() was not called")
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.perf_counter() - self._t0) * 1000)
        result = self._landmarker.detect_for_video(mp_image, ts)
        if not result.face_landmarks:
            return None
        lms = result.face_landmarks[0]
        n = len(lms)

        def px(idx: int) -> tuple[float, float]:
            lm = lms[idx]
            return lm.x * w, lm.y * h

        def safe_px(idx: int, fallback: tuple[float, float]) -> tuple[float, float]:
            return px(idx) if idx < n else fallback

        fx, fy = px(config.FACE_FOREHEAD)
        nx, ny = px(config.FACE_NOSE_BRIDGE)
        lx, ly = px(config.FACE_LEFT_EYE_OUTER)
        rx, ry = px(config.FACE_RIGHT_EYE_OUTER)
        eye_span = float(np.hypot(lx - rx, ly - ry))
        # Eye centers: prefer iris landmarks when available
        left_inner = px(config.FACE_LEFT_EYE_INNER)
        right_inner = px(config.FACE_RIGHT_EYE_INNER)
        # MCU third-eye seat: high center forehead (landmark 10), slightly
        # above the brows — matches Multiverse of Madness placement.
        mid_brow_x = (left_inner[0] + right_inner[0]) * 0.5
        mid_eye_y = (ly + ry) * 0.5
        # Blend landmark-10 (upper forehead) with a point above mid-eye
        high_y = fy + eye_span * 0.02  # landmark 10 is already high; nudge slightly
        brow_y = mid_eye_y - eye_span * 0.42
        forehead = (0.55 * fx + 0.45 * mid_brow_x, 0.65 * high_y + 0.35 * brow_y)
        yaw = (lx + rx) * 0.5 - w * 0.5
        left_top = px(config.FACE_LEFT_EYE_TOP)
        left_bot = px(config.FACE_LEFT_EYE_BOTTOM)
        right_top = px(config.FACE_RIGHT_EYE_TOP)
        right_bot = px(config.FACE_RIGHT_EYE_BOTTOM)

        left_c = safe_px(
            config.FACE_LEFT_IRIS,
            ((lx + left_inner[0]) * 0.5, (left_top[1] + left_bot[1]) * 0.5),
        )
        right_c = safe_px(
            config.FACE_RIGHT_IRIS,
            ((rx + right_inner[0]) * 0.5, (right_top[1] + right_bot[1]) * 0.5),
        )

        def eye_box(outer, inner, top, bot, pad_frac: float = 0.55) -> tuple[int, int, int, int]:
            xs = [outer[0], inner[0], top[0], bot[0]]
            ys = [outer[1], inner[1], top[1], bot[1]]
            bw = max(xs) - min(xs)
            bh = max(ys) - min(ys)
            pad_x = bw * pad_frac + 4
            pad_y = bh * pad_frac + 4
            x0 = int(np.clip(min(xs) - pad_x, 0, w - 1))
            y0 = int(np.clip(min(ys) - pad_y, 0, h - 1))
            x1 = int(np.clip(max(xs) + pad_x, 0, w - 1))
            y1 = int(np.clip(max(ys) + pad_y, 0, h - 1))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                return 0, 0, 0, 0
            return x0, y0, x1, y1

        return FacePose(
            forehead=forehead,
            nose=(nx, ny),
            eye_span=eye_span,
            yaw_approx=yaw,
            left_eye_center=left_c,
            right_eye_center=right_c,
            left_eye_box=eye_box((lx, ly), left_inner, left_top, left_bot),
            right_eye_box=eye_box((rx, ry), right_inner, right_top, right_bot),
        )
