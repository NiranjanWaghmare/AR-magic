"""OpenCV webcam capture for macOS (AVFoundation), with disconnect recovery."""

from __future__ import annotations

import time

import cv2
import numpy as np

from doctor_strange_ar import config


class WebcamCapture:
    """Owns the OpenCV VideoCapture handle and returns BGR frames."""

    def __init__(
        self,
        index: int = config.CAMERA_INDEX,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        mirror: bool = config.MIRROR,
        video_path: str | None = None,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.mirror = mirror
        self.video_path = video_path
        self._cap: cv2.VideoCapture | None = None
        self.source_label = "webcam"
        self.connected = False
        self._fail_streak = 0
        self._last_reconnect_at = 0.0
        self._reconnect_cooldown_s = 1.0

    def open(self) -> None:
        """Open the camera. Raises only for video files; webcam may soft-fail later."""
        if self.video_path:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video file: {self.video_path}")
            self._cap = cap
            self.source_label = f"video:{self.video_path}"
            self.mirror = False
            self.connected = True
            return

        self._open_webcam()

    def _open_webcam(self) -> bool:
        self.release()
        try:
            cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                self.connected = False
                self.source_label = f"webcam:{self.index} (disconnected)"
                return False
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
            # Prefer low-latency queue so the loop isn't stuck on stale 15fps-ish buffers
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            print(
                f"Webcam opened: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS "
                f"(target {config.TARGET_FPS})",
                flush=True,
            )
            self._cap = cap
            self.source_label = f"webcam:{self.index}"
            self.connected = True
            self._fail_streak = 0
            return True
        except Exception as exc:
            print(f"Webcam open failed: {exc}")
            self._cap = None
            self.connected = False
            self.source_label = f"webcam:{self.index} (error)"
            return False

    def try_reconnect(self) -> bool:
        """Attempt to re-open the camera after a disconnect (rate-limited)."""
        if self.video_path:
            return False
        now = time.perf_counter()
        if now - self._last_reconnect_at < self._reconnect_cooldown_s:
            return False
        self._last_reconnect_at = now
        print("Camera disconnected — attempting reconnect…")
        ok = self._open_webcam()
        if ok:
            print("Camera reconnected.")
        return ok

    def read(self) -> np.ndarray | None:
        """
        Return a BGR frame, or None if temporarily unavailable.
        Never raises on disconnect — callers should keep looping.
        """
        try:
            if self._cap is None or not self._cap.isOpened():
                self.connected = False
                self._fail_streak += 1
                self.try_reconnect()
                return None

            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._fail_streak += 1
                # Loop video sources for continuous smoke tests
                if self.video_path:
                    try:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = self._cap.read()
                        if ok and frame is not None:
                            self._fail_streak = 0
                            self.connected = True
                            return frame
                    except Exception:
                        pass
                    return None

                # Treat repeated failures as disconnect
                if self._fail_streak >= 3:
                    self.connected = False
                    try:
                        self._cap.release()
                    except Exception:
                        pass
                    self._cap = None
                    self.try_reconnect()
                return None

            self._fail_streak = 0
            self.connected = True
            if self.mirror:
                frame = cv2.flip(frame, 1)
            return frame
        except Exception as exc:
            print(f"Webcam read error (ignored): {exc}")
            self.connected = False
            self._fail_streak += 1
            try:
                if self._cap is not None:
                    self._cap.release()
            except Exception:
                pass
            self._cap = None
            self.try_reconnect()
            return None

    def placeholder_frame(self, message: str = "Camera disconnected — reconnecting…") -> np.ndarray:
        """Black frame with status text so the UI window stays alive."""
        h, w = self.height, self.width
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (18, 12, 8)
        cv2.putText(
            frame,
            message,
            (40, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (40, 180, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Plug the camera back in — app will recover. Press Q to quit.",
            (40, h // 2 + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        return frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.connected = False

    def __enter__(self) -> "WebcamCapture":
        # Soft-open: if webcam missing at start, stay alive and retry in read()
        if self.video_path:
            self.open()
        else:
            if not self._open_webcam():
                print(
                    f"Could not open webcam index {self.index} yet — "
                    "will keep retrying. Grant Camera access if prompted."
                )
        return self

    def __exit__(self, *args) -> None:
        self.release()
