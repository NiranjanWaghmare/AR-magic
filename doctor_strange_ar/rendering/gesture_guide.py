"""Animated on-screen gesture coach — looping landmark-style hand demos."""

from __future__ import annotations

import math

import cv2
import numpy as np


# Relative 21-landmark hand templates (wrist at origin, fingers up = -Y)
def _base_open() -> np.ndarray:
    return np.array(
        [
            [0, 0],
            [-0.28, -0.08],
            [-0.42, -0.22],
            [-0.52, -0.38],
            [-0.58, -0.52],
            [-0.22, -0.32],
            [-0.22, -0.52],
            [-0.22, -0.68],
            [-0.22, -0.84],
            [0.0, -0.34],
            [0.0, -0.55],
            [0.0, -0.72],
            [0.0, -0.9],
            [0.2, -0.3],
            [0.24, -0.5],
            [0.26, -0.66],
            [0.28, -0.8],
            [0.38, -0.24],
            [0.45, -0.4],
            [0.5, -0.52],
            [0.54, -0.62],
        ],
        dtype=np.float32,
    )


def _pose_ring(t: float) -> np.ndarray:
    p = _base_open().copy()
    # Curl last three
    for tip, pip, mcp in ((12, 11, 10), (16, 15, 14), (20, 19, 18)):
        p[tip] = p[mcp] * 0.9 + np.array([0.02, -0.05])
        p[pip] = (p[mcp] + p[tip]) * 0.5
    # Animate thumb–index circle pulse
    pulse = 0.12 * math.sin(t * 3.0)
    p[4] = np.array([-0.5, -0.42 + pulse])
    p[8] = np.array([-0.08, -0.72 - pulse])
    return p


def _pose_palm(t: float) -> np.ndarray:
    p = _base_open().copy()
    # Gentle finger wave
    for i, tip in enumerate((8, 12, 16, 20)):
        p[tip, 1] -= 0.04 * math.sin(t * 2.5 + i)
    return p


def _pose_dual_hint(t: float) -> np.ndarray:
    return _pose_ring(t)


def _pose_fist(t: float) -> np.ndarray:
    p = _base_open().copy()
    for tip, mcp in ((4, 2), (8, 5), (12, 9), (16, 13), (20, 17)):
        p[tip] = p[mcp] + np.array([0.02, -0.05])
    # Twist animation
    ang = 0.35 * math.sin(t * 2.0)
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return (p @ rot.T).astype(np.float32)


def _pose_snap(t: float) -> np.ndarray:
    p = _base_open().copy()
    # Curl others; thumb flick cycle
    for tip, mcp in ((12, 9), (16, 13), (20, 17)):
        p[tip] = p[mcp] + np.array([0.02, -0.04])
    phase = (t * 2.5) % 1.0
    if phase < 0.45:
        p[4] = np.array([-0.55, -0.35])
        p[8] = np.array([-0.15, -0.75])
    else:
        p[4] = np.array([-0.2, -0.45])
        p[8] = np.array([-0.18, -0.5])
    return p


def _pose_two_up(t: float) -> np.ndarray:
    p = _base_open().copy()
    for tip, mcp in ((16, 13), (20, 17)):
        p[tip] = p[mcp] + np.array([0.02, -0.04])
    p[8, 1] -= 0.05 * math.sin(t * 2)
    p[12, 1] -= 0.05 * math.sin(t * 2 + 0.4)
    return p


_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
]


class GestureGuidePanel:
    """Toggle with H — cycles animated demos of each gesture."""

    def __init__(self) -> None:
        self.visible = False  # off by default — H toggles on
        self._demos = [
            ("Sling ring → Arc", _pose_ring, (40, 200, 255)),
            ("Open palm → Shield", _pose_palm, (40, 180, 255)),
            ("Both rings → Portals L/R", _pose_dual_hint, (30, 160, 255)),
            ("Fist / twist → Time", _pose_fist, (80, 255, 120)),
            ("✌️ fwd + spin → Portal", _pose_two_up, (40, 210, 255)),
        ]

    def toggle(self) -> bool:
        self.visible = not self.visible
        return self.visible

    def draw(self, frame_bgr: np.ndarray, t: float) -> np.ndarray:
        if not self.visible:
            return frame_bgr
        out = frame_bgr
        h, w = out.shape[:2]
        panel_w = 210
        panel_h = min(h - 24, 52 + len(self._demos) * 78)
        x0 = w - panel_w - 12
        y0 = 12
        overlay = out.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 12, 8), -1)
        out = cv2.addWeighted(overlay, 0.72, out, 0.28, 0)
        cv2.putText(
            out,
            "GESTURE GUIDE (H)",
            (x0 + 10, y0 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 220, 255),
            1,
            cv2.LINE_AA,
        )

        for i, (label, pose_fn, color) in enumerate(self._demos):
            cy = y0 + 55 + i * 78
            cx = x0 + 48
            pts = pose_fn(t + i * 0.7)
            scale = 38.0
            pix = [(int(cx + p[0] * scale), int(cy + p[1] * scale)) for p in pts]
            for a, b in _CONNECTIONS:
                cv2.line(out, pix[a], pix[b], color, 1, cv2.LINE_AA)
            for p in pix:
                cv2.circle(out, p, 2, (220, 240, 255), -1, cv2.LINE_AA)
            # Dual-hand hint for portals row
            if i == 2:
                pts2 = pose_fn(t + 1.1)
                pix2 = [(int(cx + 70 + p[0] * scale * 0.85), int(cy + p[1] * scale * 0.85)) for p in pts2]
                for a, b in _CONNECTIONS:
                    cv2.line(out, pix2[a], pix2[b], color, 1, cv2.LINE_AA)
            cv2.putText(
                out,
                label,
                (x0 + 100 if i != 2 else x0 + 118, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
        return out
