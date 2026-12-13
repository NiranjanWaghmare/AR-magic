"""Eldritch pinch plasma — thumb↔index arc + two-hand energy string (MCU sparks).

Clean elastic filament between tip anchors — lengthens as tips move apart.
No external fingertip strum / rubber-band pull.
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from doctor_strange_ar import config
from doctor_strange_ar.tracking.gestures import PinchPlasmaState
from doctor_strange_ar.tracking.hands import TrackedHand


def _bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    n: int = 28,
) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    for i in range(n):
        t = i / (n - 1)
        u = 1.0 - t
        x = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0]
        y = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]
        pts.append((int(x), int(y)))
    return pts


def _crackling_control(
    a: tuple[float, float],
    b: tuple[float, float],
    t: float,
    seed: float,
) -> tuple[float, float]:
    mx = (a[0] + b[0]) * 0.5
    my = (a[1] + b[1]) * 0.5
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy) + 1e-6
    nx, ny = -dy / length, dx / length
    wobble = math.sin(t * 14.0 + seed) * length * 0.18
    wobble += math.sin(t * 23.0 + seed * 1.7) * length * 0.08
    return (mx + nx * wobble, my + ny * wobble)


def _stroke_polyline(
    frame: np.ndarray,
    pts: list[tuple[int, int]],
    intensity: float,
) -> np.ndarray:
    """Soft gold halo → amber → white-yellow core (shield language)."""
    if len(pts) < 2:
        return frame
    out = frame.copy()
    layers = (
        (7, (12, 90, 220), 0.22 * intensity),
        (4, (20, 150, 255), 0.4 * intensity),
        (2, (160, 230, 255), 0.7 * intensity),
        (1, (230, 250, 255), 0.95 * intensity),
    )
    for thick, bgr, alpha in layers:
        overlay = out.copy()
        for i in range(len(pts) - 1):
            cv2.line(overlay, pts[i], pts[i + 1], bgr, thick, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)
    return out


def _endpoint_glow(
    frame: np.ndarray,
    center: tuple[float, float],
    radius: float,
    pulse: float,
) -> np.ndarray:
    """Finger-source subsurface glow (RISE: power originates between fingers)."""
    h, w = frame.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = max(8, int(radius))
    y0, x0 = max(0, cy - r), max(0, cx - r)
    y1, x1 = min(h, cy + r), min(w, cx + r)
    if y1 <= y0 or x1 <= x0:
        return frame
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    fall = np.clip(1.0 - dist / float(r), 0, 1) ** 1.6
    strength = (0.35 + 0.2 * pulse) * fall
    plate = np.stack(
        [strength * 18.0, strength * 130.0, strength * 240.0],
        axis=-1,
    )
    out = frame.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi + plate, 0, 255).astype(np.uint8)
    return out


def _point_glow(
    frame: np.ndarray,
    center: tuple[float, float],
    radius: float,
    intensity: float,
    pulse: float = 0.5,
) -> np.ndarray:
    """
    Single concentrated point of light (not a filament). Hot white-yellow core,
    tight falloff — used at the pinch creation point.
    """
    h, w = frame.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = max(6, int(radius))
    y0, x0 = max(0, cy - r), max(0, cx - r)
    y1, x1 = min(h, cy + r), min(w, cx + r)
    if y1 <= y0 or x1 <= x0:
        return frame
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    # Steep radial fall — reads as a point, not a blob/string
    fall = np.clip(1.0 - dist / float(r), 0, 1) ** 2.4
    core = np.exp(-(dist ** 2) / (2.0 * (r * 0.22) ** 2))
    strength = float(intensity) * (0.55 + 0.25 * pulse) * (fall * 0.55 + core * 0.9)
    plate = np.stack(
        [strength * 40.0, strength * 200.0, strength * 255.0],
        axis=-1,
    )
    out = frame.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi + plate, 0, 255).astype(np.uint8)
    return out


def _hold_glow_ramp(charge_01: float) -> float:
    """
    Pinch-hold visibility: silent 0–50% of hold (≈0–1s), then ramp 50–100%
    (≈1–2s) so full intensity lands exactly at string spawn.
    """
    c = float(np.clip(charge_01, 0.0, 1.0))
    if c < 0.5:
        return 0.0
    t = (c - 0.5) / 0.5
    return float(t * t * (3.0 - 2.0 * t))  # smoothstep


def _pinch_creation_glow(
    frame: np.ndarray,
    a: tuple[float, float],
    b: tuple[float, float],
    pulse: float,
    path: list[tuple[int, int]] | None = None,
    intensity_scale: float = 1.0,
) -> np.ndarray:
    """
    Bright point at the pinch mid when tips are close. As the string stretches,
    that same light disperses into traveling points along the filament path —
    never drawn as a continuous glow string itself.
    """
    scale = float(np.clip(intensity_scale, 0.0, 1.0))
    if scale < 1e-3:
        return frame
    gap = math.hypot(b[0] - a[0], b[1] - a[1])
    mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
    # 0 = tight pinch (single hot point); 1 = fully stretched (dispersed)
    disperse = float(np.clip((gap - 12.0) / 160.0, 0.0, 1.0))
    out = frame

    if disperse < 0.08:
        # One concentrated creation point between tips
        out = _point_glow(
            out, mid, radius=22 + 6 * pulse, intensity=1.55 * scale, pulse=pulse
        )
        return out

    # Travel + disperse: sample points along the string, brighter near mid early,
    # then spread toward the ends as disperse → 1
    pts = path
    if not pts or len(pts) < 4:
        n = 12
        pts = [
            (
                int(a[0] + (b[0] - a[0]) * (i / (n - 1))),
                int(a[1] + (b[1] - a[1]) * (i / (n - 1))),
            )
            for i in range(n)
        ]
    n = len(pts)
    # Number of traveling light points grows with stretch
    count = 1 + int(round(disperse * 5))
    for k in range(count):
        # Spread from center (0.5) toward endpoints as disperse increases
        spread = 0.08 + 0.42 * disperse
        if count == 1:
            u = 0.5
        else:
            u = 0.5 + (k / (count - 1) - 0.5) * 2.0 * spread
        u = float(np.clip(u, 0.02, 0.98))
        idx = int(u * (n - 1))
        p = pts[idx]
        # Intensity drops as light splits along the string
        inten = scale * (1.35 * (1.0 - 0.55 * disperse)) / (0.65 + 0.35 * count)
        rad = 16.0 + 8.0 * (1.0 - disperse) + 3.0 * pulse
        out = _point_glow(out, (float(p[0]), float(p[1])), radius=rad, intensity=inten, pulse=pulse)
    return out


def _spark_ticks(
    frame: np.ndarray,
    pts: list[tuple[int, int]],
    t: float,
    rng: random.Random,
) -> np.ndarray:
    """Short welding-spark dashes along the path (Framestore Eldritch look)."""
    if len(pts) < 4:
        return frame
    out = frame.copy()
    n = len(pts)
    for k in range(6):
        i = int((t * 18 + k * 7) % (n - 2))
        p0, p1 = pts[i], pts[min(i + 1, n - 1)]
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) + rng.uniform(-0.8, 0.8)
        length = rng.uniform(6, 14)
        q = (
            int(p0[0] + math.cos(ang) * length),
            int(p0[1] + math.sin(ang) * length),
        )
        cv2.line(out, p0, q, (40, 180, 255), 1, cv2.LINE_AA)
        cv2.line(out, p0, q, (200, 245, 255), 1, cv2.LINE_AA)
    return out


class PinchPlasmaEffect:
    """
    Mode 1: single-hand arc — thumb↔index only (gestures.solo_pinch_ok); stretch OK.
    Mode 2: two-hand string — palm-open break on anchor tips.
    Drawing follows plasma.*_active from gestures (fist / other-tip contact already gated).
    """

    def __init__(self) -> None:
        self._rng = random.Random(42)
        self._prev_l: tuple[float, float] | None = None
        self._prev_r: tuple[float, float] | None = None
        self._prev_span: float = 0.0
        self._motion_ema: float = 0.0  # smoothed tip/stretch activity (px/s)
        # Per-hand single-arc motion state: tip positions + gap
        self._arc_prev: dict[str, tuple[tuple[float, float], tuple[float, float], float]] = {}
        self._arc_motion_ema: dict[str, float] = {}

    def apply(
        self,
        frame_bgr: np.ndarray,
        hands: list[TrackedHand],
        plasma: PinchPlasmaState,
        t: float,
        dt: float,
    ) -> np.ndarray:
        if not plasma.any_active:
            self._prev_l = self._prev_r = None
            self._prev_span = 0.0
            self._motion_ema = 0.0
            return frame_bgr

        out = frame_bgr
        pulse = 0.5 + 0.5 * math.sin(t * 9.0)
        by_label = {h.handedness: h for h in hands}

        # Two-hand pre-spawn: silent 0–1s, point glow ramps 1–2s (no filament yet)
        if (
            not plasma.two_hand_string
            and plasma._string_pinch_hold_s > 0.0
            and "Left" in by_label
            and "Right" in by_label
        ):
            left, right = by_label["Left"], by_label["Right"]
            la = self._pinch_anchor(left)
            ra = self._pinch_anchor(right)
            ramp = _hold_glow_ramp(plasma.string_hold_charge)
            if ramp > 0.0:
                out = _pinch_creation_glow(out, la, ra, pulse, path=None, intensity_scale=ramp)
            # Still allow single-hand charging below if only one hand is also holding
            # (fall through)

        # Two-hand string: both tips pinched — midpoints already seeded on latch frame
        if plasma.two_hand_string:
            left = by_label.get("Left")
            right = by_label.get("Right")
            la = plasma.left_mid if plasma.left_mid != (0.0, 0.0) else (
                self._pinch_anchor(left) if left is not None else None
            )
            ra = plasma.right_mid if plasma.right_mid != (0.0, 0.0) else (
                self._pinch_anchor(right) if right is not None else None
            )
            if la is not None and ra is not None:
                span = plasma.string_span or math.hypot(ra[0] - la[0], ra[1] - la[1])
                out, path_pts = self._draw_physics_string(
                    out,
                    la,
                    ra,
                    t,
                    pulse,
                    span,
                    dt,
                    return_path=True,
                )
                # Creation-point light: hot point at pinch → disperses along string
                out = _pinch_creation_glow(out, la, ra, pulse, path=path_pts)
                out = _endpoint_glow(out, la, 18, pulse * 0.7)
                out = _endpoint_glow(out, ra, 18, pulse * 0.7)
                return out
        else:
            self._prev_l = self._prev_r = None
            self._prev_span = 0.0
            self._motion_ema = 0.0

        active_labels: set[str] = set()
        for hand in hands:
            label = hand.handedness
            spawned = plasma.left_active if label == "Left" else plasma.right_active
            charging = plasma.left_charging if label == "Left" else plasma.right_charging
            charge = plasma.left_charge if label == "Left" else plasma.right_charge
            if not spawned and not charging:
                continue
            active_labels.add(label)
            thumb = hand.landmarks[config.THUMB_TIP]
            index = hand.landmarks[config.INDEX_TIP]
            a = (thumb.x, thumb.y)
            b = (index.x, index.y)
            # Holdover tips from gestures if live landmarks glitch (match two-hand mids)
            held = plasma._arc_last_tips.get(label)
            if held is not None:
                a, b = held
            gap = math.hypot(b[0] - a[0], b[1] - a[1])
            mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)

            # --- Press-to-glow: nothing 0–1s; point light ramps 1–2s; full at spawn ---
            if charging and not spawned:
                ramp = _hold_glow_ramp(charge)
                if ramp > 0.0:
                    out = _pinch_creation_glow(
                        out, a, b, pulse, path=None, intensity_scale=ramp
                    )
                continue

            # Motion-driven drive (same idea as two-hand string)
            dt_safe = max(dt, 1e-3)
            tip_spd = 0.0
            gap_rate = 0.0
            prev = self._arc_prev.get(label)
            if prev is not None:
                pa, pb, pg = prev
                tip_spd = (
                    math.hypot(a[0] - pa[0], a[1] - pa[1])
                    + math.hypot(b[0] - pb[0], b[1] - pb[1])
                ) / dt_safe
                gap_rate = abs(gap - pg) / dt_safe
            self._arc_prev[label] = (a, b, gap)
            activity = tip_spd * 0.55 + gap_rate * 0.85
            ema = 0.72 * self._arc_motion_ema.get(label, 0.0) + 0.28 * activity
            self._arc_motion_ema[label] = ema
            drive = float(np.clip((ema - 25.0) / 220.0, 0.0, 1.0))

            # Tight pinch: single bright creation point (not a filament glow)
            if gap < 6:
                out = _pinch_creation_glow(out, a, b, pulse, path=None)
                continue

            # Clean elastic chord between thumb ↔ index (no external strum)
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy) + 1e-6
            nx, ny = -dy / length, dx / length
            intensity = float(np.clip(0.75 + 0.35 * drive + gap / 220.0, 0.75, 1.3))

            main_pts: list[tuple[int, int]] | None = None
            for s in range(2):
                off = (s - 0.5) * (1.0 + 2.0 * drive)
                aa = (a[0] + nx * off, a[1] + ny * off)
                bb = (b[0] + nx * off, b[1] + ny * off)
                if drive < 0.08:
                    cc = (mid[0] + nx * off, mid[1] + ny * off)
                    pts = _bezier(aa, cc, bb, n=26)
                else:
                    wobble = _crackling_control(
                        a, b, t + s * 0.25, seed=(hash(label) % 100) + s * 11
                    )
                    w = 0.10 + 0.40 * drive
                    cc = (
                        mid[0] * (1 - w) + wobble[0] * w,
                        mid[1] * (1 - w) + wobble[1] * w,
                    )
                    pts = _bezier(aa, cc, bb, n=28)
                if s == 0:
                    main_pts = pts
                out = _stroke_polyline(out, pts, intensity * (1.0 - 0.4 * s))
                if drive > 0.25 and s == 0:
                    out = _spark_ticks(out, pts, t, self._rng)
            # Point light at pinch mid → disperses along filament as tips stretch
            out = _pinch_creation_glow(out, a, b, pulse, path=main_pts)

        # Drop motion state for hands no longer drawing
        for k in list(self._arc_prev.keys()):
            if k not in active_labels:
                del self._arc_prev[k]
                self._arc_motion_ema.pop(k, None)

        return out

    def _pinch_anchor(self, hand: TrackedHand) -> tuple[float, float]:
        thumb = hand.landmarks[config.THUMB_TIP]
        index = hand.landmarks[config.INDEX_TIP]
        return ((thumb.x + index.x) * 0.5, (thumb.y + index.y) * 0.5)

    def _draw_physics_string(
        self,
        frame: np.ndarray,
        a: tuple[float, float],
        b: tuple[float, float],
        t: float,
        pulse: float,
        span: float,
        dt: float,
        return_path: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, list[tuple[int, int]]]:
        """Motion-driven elastic filament between tip anchors (no strum pull)."""
        dt = max(dt, 1e-3)
        tip_spd = 0.0
        span_rate = 0.0
        if self._prev_l is not None and self._prev_r is not None:
            tip_spd = (
                math.hypot(a[0] - self._prev_l[0], a[1] - self._prev_l[1])
                + math.hypot(b[0] - self._prev_r[0], b[1] - self._prev_r[1])
            ) / dt
            span_rate = abs(span - self._prev_span) / dt
        self._prev_l, self._prev_r = a, b
        self._prev_span = span

        activity = tip_spd * 0.55 + span_rate * 0.85
        self._motion_ema = 0.72 * self._motion_ema + 0.28 * activity
        drive = float(np.clip((self._motion_ema - 25.0) / 220.0, 0.0, 1.0))

        out = frame
        tightness = float(np.clip(1.15 - (span or 0.0) / 700.0, 0.7, 1.2))
        intensity = (0.75 + 0.35 * drive) * tightness

        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy) + 1e-6
        nx, ny = -dy / length, dx / length
        mx = (a[0] + b[0]) * 0.5
        my = (a[1] + b[1]) * 0.5

        bulge = 0.0
        if self._prev_span > 0:
            bulge = drive * min(14.0, 0.035 * self._motion_ema)
        base_ctrl = (mx + nx * bulge * 0.5, my + ny * bulge * 0.5)

        main_pts: list[tuple[int, int]] = []
        for s in range(2):
            off = (s - 0.5) * (1.2 + 2.5 * drive)
            aa = (a[0] + nx * off, a[1] + ny * off)
            bb = (b[0] + nx * off, b[1] + ny * off)
            if drive < 0.08:
                pts = _bezier(aa, (mx + nx * off, my + ny * off), bb, n=36)
            else:
                wobble = _crackling_control(a, b, t + s * 0.15, seed=17.0 + s * 9.0)
                w = 0.10 + 0.40 * drive
                cc = (
                    base_ctrl[0] * (1 - w) + wobble[0] * w,
                    base_ctrl[1] * (1 - w) + wobble[1] * w,
                )
                pts = _bezier(aa, cc, bb, n=40)
            if s == 0:
                main_pts = pts
            out = _stroke_polyline(out, pts, intensity * (1.0 - 0.12 * s))
            if drive > 0.25:
                out = _spark_ticks(out, pts, t + s * 0.3, self._rng)
        if return_path:
            return out, main_pts
        return out
