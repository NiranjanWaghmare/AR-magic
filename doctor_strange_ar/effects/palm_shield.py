"""Translucent palm shield — MCU Tao Mandala with smoothed 24fps motion."""

from __future__ import annotations

import math

import cv2
import numpy as np

from doctor_strange_ar import config
from doctor_strange_ar.rendering.overlay import OverlayCompositor
from doctor_strange_ar.rendering.particles import EmberSystem
from doctor_strange_ar.rendering.runes import RuneRenderer
from doctor_strange_ar.rendering.sprites import (
    _circular_alpha_matte,
    add_gold_aura,
    overlay_named,
)
from doctor_strange_ar.tracking.gestures import (
    analyze_hand,
    both_namaste_palms,
    namaste_palm_ok,
    shield_hold_ok,
)
from doctor_strange_ar.tracking.hands import TrackedHand


def _charge_seam_line(
    frame: np.ndarray,
    pts: list[tuple[int, int]],
    intensity: float,
    *,
    ready: bool = False,
) -> np.ndarray:
    """Straight gold light along the palm joining plane."""
    if len(pts) < 2:
        return frame
    out = frame.copy()
    # Outer halo → amber → white-gold core (reads as a seam, not blobs)
    if ready:
        layers = (
            (9, (18, 110, 240), 0.28 * intensity),
            (5, (30, 170, 255), 0.45 * intensity),
            (3, (170, 235, 255), 0.75 * intensity),
            (1, (235, 250, 255), 0.98 * intensity),
        )
    else:
        layers = (
            (7, (12, 90, 220), 0.22 * intensity),
            (4, (20, 145, 255), 0.40 * intensity),
            (2, (150, 220, 255), 0.65 * intensity),
            (1, (220, 245, 255), 0.90 * intensity),
        )
    for thick, bgr, alpha in layers:
        overlay = out.copy()
        for i in range(len(pts) - 1):
            cv2.line(overlay, pts[i], pts[i + 1], bgr, thick, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)
    return out


def _charge_point_glow(
    frame: np.ndarray,
    center: tuple[float, float],
    radius: float,
    intensity: float,
    pulse: float,
    *,
    ready: bool = False,
) -> np.ndarray:
    """Gold charge orb on palm / between hands — brighter pulse when armed/ready."""
    h, w = frame.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = max(8, int(radius))
    y0, x0 = max(0, cy - r), max(0, cx - r)
    y1, x1 = min(h, cy + r), min(w, cx + r)
    if y1 <= y0 or x1 <= x0:
        return frame
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    fall = np.clip(1.0 - dist / float(r), 0, 1) ** 1.8
    core = np.exp(-(dist ** 2) / (2.0 * (r * 0.28) ** 2))
    boost = 1.25 if ready else 1.0
    strength = (
        float(intensity)
        * boost
        * (0.5 + 0.35 * pulse)
        * (fall * 0.5 + core * 0.95)
    )
    # Ready = hotter white-gold; charging = deeper orange-gold
    if ready:
        plate = np.stack(
            [strength * 50.0, strength * 210.0, strength * 255.0], axis=-1
        )
    else:
        plate = np.stack(
            [strength * 20.0, strength * 140.0, strength * 255.0], axis=-1
        )
    out = frame.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi + plate, 0, 255).astype(np.uint8)
    return out


def _boost_overlay_strokes(overlay_bgra: np.ndarray) -> np.ndarray:
    """Brighten mandala stroke pixels toward white-yellow without widening bloom."""
    out = overlay_bgra.astype(np.float32)
    a = out[..., 3]
    b, g, r = out[..., 0], out[..., 1], out[..., 2]
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    warm = (r - b) + 0.15 * (g - b)
    line = (a > 50) & (warm > 15) & (luma > 40)
    if not np.any(line):
        return overlay_bgra
    t = np.clip((luma[line] - 40.0) / 160.0, 0, 1)
    out[line, 0] = np.clip(28 + 190 * t, 0, 255)
    out[line, 1] = np.clip(170 + 70 * t, 0, 255)
    out[line, 2] = np.clip(230 + 25 * t, 0, 255)
    out[line, 3] = np.clip(a[line] * 1.2 + 25.0, 0, 255)
    return np.clip(out, 0, 255).astype(np.uint8)


def _gold_bloom_roi(
    frame_bgr: np.ndarray,
    center: tuple[float, float],
    radius: float,
    amount: float = 0.22,
) -> np.ndarray:
    """Warm gold bloom — circular falloff so the ROI never shows a square edge."""
    h, w = frame_bgr.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    pad = max(24, int(radius * 1.35))
    x0, y0 = max(0, cx - pad), max(0, cy - pad)
    x1, y1 = min(w, cx + pad), min(h, cy + pad)
    if x1 <= x0 or y1 <= y0:
        return frame_bgr
    roi = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
    heat = np.clip((r * 0.55 + g * 0.35 - b * 0.4) / 255.0, 0, 1)
    glow = cv2.GaussianBlur((heat * 255).astype(np.uint8), (0, 0), sigmaX=6)
    glow_f = glow.astype(np.float32) / 255.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    circ = np.clip(1.0 - dist / float(pad), 0, 1) ** 1.6
    glow_f = glow_f * circ
    gold = np.stack([glow_f * 22.0, glow_f * 155.0, glow_f * 255.0], axis=-1)
    base = roi / 255.0
    screened = 1.0 - (1.0 - base) * (1.0 - (gold / 255.0) * amount)
    # Soft-mix only inside circle; leave ROI corners untouched
    mix = circ[..., None]
    blended = screened * 255.0 * mix + roi * (1.0 - mix)
    out = frame_bgr.copy()
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _outer_gold_aura(
    frame_bgr: np.ndarray,
    center: tuple[float, float],
    radius: float,
    pulse: float,
) -> np.ndarray:
    """Subtle outer aura — ROI only, no full-frame copies for ring strokes."""
    h, w = frame_bgr.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    aura_r = max(20, int(radius * 1.25))
    y0 = max(0, cy - aura_r)
    x0 = max(0, cx - aura_r)
    y1 = min(h, cy + aura_r)
    x1 = min(w, cx + aura_r)
    if y1 <= y0 or x1 <= x0:
        return frame_bgr

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    fall = np.clip(1.0 - dist / float(aura_r), 0, 1) ** 1.8
    strength = (0.18 + 0.08 * pulse) * fall

    plate = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    plate[..., 0] = strength * 16.0
    plate[..., 1] = strength * 120.0
    plate[..., 2] = strength * 230.0
    rim = np.exp(-((dist - radius * 1.02) ** 2) / (2.0 * (radius * 0.12) ** 2))
    plate[..., 0] += rim * 6.0
    plate[..., 1] += rim * 55.0
    plate[..., 2] += rim * 120.0

    out = frame_bgr
    # Mutate copy only if caller passed a shared buffer — always copy ROI write
    out = frame_bgr.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi + plate * 0.85, 0, 255).astype(np.uint8)

    # Draw rings into ROI only via mask on full frame (cheap circle strokes)
    for i, (scale, thick, bgr) in enumerate(
        (
            (1.12, 2, (20, 140, 255)),
            (1.28, 3, (14, 100, 220)),
        )
    ):
        a = 0.22 - i * 0.05 + 0.04 * pulse
        overlay = out.copy()
        cv2.circle(
            overlay,
            (cx, cy),
            int(radius * scale),
            bgr,
            thickness=thick,
            lineType=cv2.LINE_AA,
        )
        out = cv2.addWeighted(overlay, a, out, 1.0 - a, 0)
    return out


def _lerp(a: float, b: float, k: float) -> float:
    return a + (b - a) * k


def _blit_tile(
    frame_bgr: np.ndarray,
    tile_bgra: np.ndarray,
    center: tuple[float, float],
) -> np.ndarray:
    """Alpha-blit a local BGRA tile — circular matte kills square-frame fringe."""
    if tile_bgra is None or tile_bgra.size == 0:
        return frame_bgr
    tile = _circular_alpha_matte(tile_bgra, soft_px=max(2.0, tile_bgra.shape[0] * 0.012))
    h, w = frame_bgr.shape[:2]
    th, tw = tile.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    x0, y0 = cx - tw // 2, cy - th // 2
    x1, y1 = x0 + tw, y0 + th
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(w, x1), min(h, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return frame_bgr
    patch = tile[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)].astype(np.float32)
    alpha = patch[..., 3:4] / 255.0
    if float(alpha.max()) < 1e-4:
        return frame_bgr
    out = frame_bgr.copy()
    roi = out[dy0:dy1, dx0:dx1].astype(np.float32)
    rgb = patch[..., :3]
    out[dy0:dy1, dx0:dx1] = np.clip(rgb * alpha + roi * (1.0 - alpha), 0, 255).astype(
        np.uint8
    )
    return out


class PalmShieldEffect:
    def __init__(self) -> None:
        self.runes = RuneRenderer(seed=21)
        self.embers = EmberSystem(max_particles=90)
        self.compositor = OverlayCompositor()
        self._emit_accum = 0.0
        # Smoothed pose per handedness — 24fps film feel (no teleport)
        self._smooth: dict[str, dict[str, float]] = {}
        self._latched: dict[str, float] = {}  # key → seconds since last hard open
        self._tile_cache: np.ndarray | None = None
        self._tile_cache_key: tuple | None = None

    def apply(
        self,
        frame_bgr: np.ndarray,
        hands: list[TrackedHand],
        t: float,
        dt: float,
        *,
        engaged: bool = False,
    ) -> np.ndarray:
        try:
            return self._apply_inner(frame_bgr, hands, t, dt, engaged=engaged)
        except Exception as exc:
            print(f"[palm_shield] apply failed (skipping frame FX): {type(exc).__name__}: {exc}")
            return frame_bgr

    def apply_charge(
        self,
        frame_bgr: np.ndarray,
        hands: list[TrackedHand],
        charge_01: float,
        t: float,
        *,
        armed: bool = False,
    ) -> np.ndarray:
        """
        Charge light along the joining plane of the two palms — a straight
        gold line in the seam. When you open, circular mandalas take over.
        """
        c = float(max(0.0, min(1.0, charge_01)))
        if c < 0.02 or len(hands) < 2:
            return frame_bgr
        # Same as strings: silent 0–1s (charge < 0.5), ramp 1–2s, full at spawn
        if armed:
            ramp = 1.0
        elif c < 0.5:
            return frame_bgr
        else:
            u = (c - 0.5) / 0.5
            ramp = u * u * (3.0 - 2.0 * u)  # smoothstep
        pulse = 0.5 + 0.5 * math.sin(t * (11.0 if armed else 7.0))
        a, b = hands[0], hands[1]
        p0 = a.palm_center
        p1 = b.palm_center
        mx = 0.5 * (p0[0] + p1[0])
        my = 0.5 * (p0[1] + p1[1])

        # Seam direction: along the fingers (wrist → middle tip), averaged.
        # Fallback: perpendicular to palm-to-palm so the join reads as a line.
        ux, uy = 0.0, -1.0
        try:
            def _up(h: TrackedHand) -> tuple[float, float]:
                w = h.landmarks[config.WRIST]
                m = h.landmarks[config.MIDDLE_TIP]
                dx, dy = m.x - w.x, m.y - w.y
                n = math.hypot(dx, dy) + 1e-6
                return dx / n, dy / n

            u0 = _up(a)
            u1 = _up(b)
            ux, uy = u0[0] + u1[0], u0[1] + u1[1]
            n = math.hypot(ux, uy)
            if n < 1e-3:
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                ux, uy = -dy, dx
                n = math.hypot(ux, uy) + 1e-6
            ux, uy = ux / n, uy / n
        except Exception:
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            ux, uy = -dy, dx
            n = math.hypot(ux, uy) + 1e-6
            ux, uy = ux / n, uy / n

        # Line length from hand size — grows with charge
        span = 0.5 * (
            math.hypot(
                a.landmarks[config.INDEX_MCP].x - a.landmarks[config.PINKY_MCP].x,
                a.landmarks[config.INDEX_MCP].y - a.landmarks[config.PINKY_MCP].y,
            )
            + math.hypot(
                b.landmarks[config.INDEX_MCP].x - b.landmarks[config.PINKY_MCP].x,
                b.landmarks[config.INDEX_MCP].y - b.landmarks[config.PINKY_MCP].y,
            )
        )
        half = max(55.0, span * 1.35) * (0.55 + 0.45 * ramp)
        x0, y0 = mx - ux * half, my - uy * half
        x1, y1 = mx + ux * half, my + uy * half
        pts = [
            (int(x0 + (x1 - x0) * i / 24), int(y0 + (y1 - y0) * i / 24))
            for i in range(25)
        ]
        inten = (0.75 + 0.45 * ramp) * (1.2 if armed else 0.9) * (0.75 + 0.35 * pulse)
        out = _charge_seam_line(frame_bgr, pts, inten, ready=armed)
        # Soft hot core at the join mid (plane center)
        out = _charge_point_glow(
            out,
            (mx, my),
            18.0 + 14.0 * ramp,
            (0.9 if armed else 0.55) * ramp,
            pulse,
            ready=armed,
        )
        return out

    def _smooth_pose(
        self, key: str, cx: float, cy: float, radius: float, spin: float, dt: float
    ) -> tuple[float, float, float, float]:
        # Critically-damped-ish exp lerp — ~3–4 frames of trail at 30fps
        k = 1.0 - math.exp(-12.0 * max(dt, 1e-3))
        st = self._smooth.get(key)
        if st is None:
            self._smooth[key] = {"cx": cx, "cy": cy, "r": radius, "spin": spin}
            return cx, cy, radius, spin
        # Unwrap spin for shortest-path lerp
        dspin = ((spin - st["spin"] + 180) % 360) - 180
        st["cx"] = _lerp(st["cx"], cx, k)
        st["cy"] = _lerp(st["cy"], cy, k)
        st["r"] = _lerp(st["r"], radius, k)
        st["spin"] = st["spin"] + dspin * k
        return st["cx"], st["cy"], st["r"], st["spin"]

    def _apply_inner(
        self,
        frame_bgr: np.ndarray,
        hands: list[TrackedHand],
        t: float,
        dt: float,
        *,
        engaged: bool = False,
    ) -> np.ndarray:
        out = frame_bgr
        self._emit_accum += dt
        pulse = 0.5 + 0.5 * math.sin(t * 2.4)
        seen: set[str] = set()

        # Fold path: fresh engage when BOTH palms open, OR app already latched
        # SHIELD mode (engaged) so brief classify flicker doesn't blank the draw.
        feats = [analyze_hand(h) for h in hands]
        feat_by = {f.label: f for f in feats}
        namaste_ready = both_namaste_palms(feats)

        for hand in hands:
            key = hand.handedness
            feat = feat_by.get(key) or analyze_hand(hand)
            # SHIELD mode (engaged) always draws — gesture fold path owns arm/disarm.
            # Dual open palms can also engage before mode latches.
            engage = bool(engaged) or (namaste_ready and namaste_palm_ok(feat))
            if engage:
                self._latched[key] = 0.0
            elif key in self._latched:
                if feat.is_fist or not shield_hold_ok(feat):
                    self._latched[key] = self._latched.get(key, 0.0) + dt
                else:
                    self._latched[key] = 0.0
                if self._latched[key] >= 0.28:
                    del self._latched[key]
                    self._smooth.pop(key, None)
                    continue
            else:
                self._smooth.pop(key, None)
                continue

            seen.add(key)
            try:
                out = self._draw_hand_shield(out, hand, key, t, dt, pulse)
            except Exception as exc:
                print(f"[palm_shield] hand shield failed: {type(exc).__name__}: {exc}")
                continue

            if self._emit_accum > 0.08:
                st = self._smooth.get(key)
                if st:
                    self.embers.emit_ring(
                        (st["cx"], st["cy"]),
                        st["r"] * 0.95,
                        count=3,
                        t=t,
                        palette="gold",
                        speed=0.7,
                    )

        # Drop smoothers / latches for hands that left
        for k in list(self._smooth.keys()):
            if k not in seen:
                del self._smooth[k]
        for k in list(self._latched.keys()):
            if k not in seen:
                del self._latched[k]

        if self._emit_accum > 0.08:
            self._emit_accum = 0.0
        self.embers.step(dt)
        return self.embers.draw(out, blend=0.5)

    def _draw_hand_shield(
        self,
        frame_bgr: np.ndarray,
        hand: TrackedHand,
        key: str,
        t: float,
        dt: float,
        pulse: float,
    ) -> np.ndarray:
        raw_cx, raw_cy = hand.palm_center
        i_mcp = hand.landmarks[config.INDEX_MCP]
        p_mcp = hand.landmarks[config.PINKY_MCP]
        span = float(np.hypot(i_mcp.x - p_mcp.x, i_mcp.y - p_mcp.y))
        raw_r = max(110.0, span * 2.55)
        depth = hand.landmarks[config.MIDDLE_MCP].z
        raw_spin = math.degrees(t * 0.7)

        cx, cy, radius, spin = self._smooth_pose(key, raw_cx, raw_cy, raw_r, raw_spin, dt)

        out = _outer_gold_aura(frame_bgr, (cx, cy), radius, pulse)
        out = add_gold_aura(out, (cx, cy), radius, intensity=0.42 + 0.1 * pulse)

        # Single PNG underlay (was two full rotates — cut one for FPS)
        out = overlay_named(
            out, "shield", (cx, cy), radius, angle_deg=spin, opacity=0.5, emissive=False
        )

        # Local-tile Cairo mandala (not full 1280×720 surface)
        # Quantize time/radius for light caching without killing spin feel
        cache_r = int(radius / 8) * 8
        cache_t = int(t * 12)  # ~12Hz redraw of procedural layer
        cache_key = (cache_r, cache_t, round(depth, 2))
        if self._tile_cache is None or self._tile_cache_key != cache_key:
            tile = self.runes.render_palm_shield_tile(radius, depth, t)
            tile = _boost_overlay_strokes(tile)
            self._tile_cache = tile
            self._tile_cache_key = cache_key
        else:
            tile = self._tile_cache

        out = _blit_tile(out, tile, (cx, cy))
        out = _gold_bloom_roi(out, (cx, cy), radius, amount=0.2)
        return out
