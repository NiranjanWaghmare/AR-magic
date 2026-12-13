"""Yellow sling-ring spell arcs between thumb and index (MCU style)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from doctor_strange_ar import config
from doctor_strange_ar.rendering.particles import EmberSystem
from doctor_strange_ar.rendering.runes import RuneRenderer
from doctor_strange_ar.rendering.sprites import add_gold_aura, overlay_named
from doctor_strange_ar.tracking.hands import TrackedHand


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
    amount: float = 0.2,
) -> np.ndarray:
    """Warm gold bloom limited to a ROI around the ring."""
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
    glow = cv2.GaussianBlur((heat * 255).astype(np.uint8), (0, 0), sigmaX=5)
    glow_f = glow.astype(np.float32) / 255.0
    gold = np.stack([glow_f * 22.0, glow_f * 155.0, glow_f * 255.0], axis=-1)
    base = roi / 255.0
    screened = 1.0 - (1.0 - base) * (1.0 - (gold / 255.0) * amount)
    out = frame_bgr.copy()
    out[y0:y1, x0:x1] = np.clip(screened * 255.0, 0, 255).astype(np.uint8)
    return out


def _ring_geometry_aura(
    frame_bgr: np.ndarray,
    center: tuple[float, float],
    radius: float,
    pulse: float,
) -> np.ndarray:
    """Aura that follows the ring rim (not a filled disc wash)."""
    h, w = frame_bgr.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    aura_r = max(20, int(radius * 1.28))
    y0 = max(0, cy - aura_r)
    x0 = max(0, cx - aura_r)
    y1 = min(h, cy + aura_r)
    x1 = min(w, cx + aura_r)
    if y1 <= y0 or x1 <= x0:
        return frame_bgr

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    # Soft shell around the ring path
    rim = np.exp(-((dist - radius * 1.0) ** 2) / (2.0 * (radius * 0.14) ** 2))
    fall = np.clip(1.0 - dist / float(aura_r), 0, 1) ** 2.0
    strength = (0.16 + 0.08 * pulse) * fall * (0.35 + 0.65 * rim)

    plate = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    plate[..., 0] = strength * 14.0
    plate[..., 1] = strength * 115.0
    plate[..., 2] = strength * 225.0
    plate[..., 0] += rim * 8.0
    plate[..., 1] += rim * 60.0
    plate[..., 2] += rim * 130.0

    out = frame_bgr.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi + plate * 0.9, 0, 255).astype(np.uint8)

    for i, (scale, thick, bgr) in enumerate(
        (
            (1.08, 2, (18, 135, 255)),
            (1.22, 3, (12, 95, 220)),
        )
    ):
        a = 0.2 - i * 0.05 + 0.04 * pulse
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


def _blit_tile(
    frame_bgr: np.ndarray,
    tile_bgra: np.ndarray,
    center: tuple[float, float],
) -> np.ndarray:
    if tile_bgra is None or tile_bgra.size == 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    th, tw = tile_bgra.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    x0, y0 = cx - tw // 2, cy - th // 2
    x1, y1 = x0 + tw, y0 + th
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(w, x1), min(h, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return frame_bgr
    patch = tile_bgra[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    alpha = patch[..., 3:4].astype(np.float32) / 255.0
    if float(alpha.max()) < 1e-4:
        return frame_bgr
    out = frame_bgr.copy()
    roi = out[dy0:dy1, dx0:dx1].astype(np.float32)
    rgb = patch[..., :3].astype(np.float32)
    out[dy0:dy1, dx0:dx1] = np.clip(rgb * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out


class SpellArcEffect:
    def __init__(self) -> None:
        self.runes = RuneRenderer(seed=3)
        self.embers = EmberSystem(max_particles=220)
        self._emit_accum = 0.0
        self._tile_cache: np.ndarray | None = None
        self._tile_cache_key: tuple | None = None

    def apply(
        self,
        frame_bgr: np.ndarray,
        hands: list[TrackedHand],
        t: float,
        dt: float,
    ) -> np.ndarray:
        # Temporarily disabled — green sling-ring aura was false-firing on pinch.
        # Pinch glow timing (silent 0–1s, ramp 1–2s) lives in pinch_plasma.
        return frame_bgr
        out = frame_bgr  # noqa: F841 — unreachable until re-enabled
        self._emit_accum += dt
        pulse = 0.5 + 0.5 * math.sin(t * 2.8)

        for hand in hands:
            thumb = hand.landmarks[config.THUMB_TIP]
            index = hand.landmarks[config.INDEX_TIP]
            if hand.held_prop_anchor is not None and hand.pinch_gap < 120:
                cx, cy = hand.held_prop_anchor
            else:
                cx = (thumb.x + index.x) * 0.5
                cy = (thumb.y + index.y) * 0.5

            radius = max(32.0, hand.pinch_gap * 0.78)
            ang = math.atan2(index.y - thumb.y, index.x - thumb.x)
            depth = (thumb.z + index.z) * 0.5
            spin_deg = math.degrees(ang + t * 2.2)

            out = _ring_geometry_aura(out, (cx, cy), radius, pulse)
            out = add_gold_aura(out, (cx, cy), radius, intensity=0.4 + 0.1 * pulse)

            out = overlay_named(
                out,
                "ring",
                (cx, cy),
                radius,
                angle_deg=spin_deg,
                opacity=0.55,
                emissive=False,
            )

            cache_r = int(radius / 6) * 6
            cache_t = int(t * 14)
            cache_key = (cache_r, cache_t, round(depth, 2), round(ang, 1))
            if self._tile_cache is None or self._tile_cache_key != cache_key:
                tile = self.runes.render_spell_arc_tile(
                    radius, depth, t, rotation=ang + t * 1.8
                )
                tile = _boost_overlay_strokes(tile)
                self._tile_cache = tile
                self._tile_cache_key = cache_key
            else:
                tile = self._tile_cache

            out = _blit_tile(out, tile, (cx, cy))
            out = _gold_bloom_roi(out, (cx, cy), radius, amount=0.2)
            out = self._ribbon(out, thumb, index, depth)

            if self._emit_accum > 0.03:
                self.embers.emit_arc_embers((cx, cy), radius * 0.95, count=5, speed=1.0)

        if self._emit_accum > 0.03:
            self._emit_accum = 0.0
        self.embers.step(dt)
        out = self.embers.draw(out)
        return out

    def _ribbon(self, frame: np.ndarray, thumb, index, depth: float) -> np.ndarray:
        overlay = frame.copy()
        pts = []
        for i in range(12):
            u = i / 11
            x = thumb.x * (1 - u) + index.x * u
            y = thumb.y * (1 - u) + index.y * u
            mid = 1.0 - abs(u - 0.5) * 2
            nx = -(index.y - thumb.y)
            ny = index.x - thumb.x
            nlen = math.hypot(nx, ny) + 1e-6
            bulge = 12 * mid
            x += (nx / nlen) * bulge
            y += (ny / nlen) * bulge
            pts.append((int(x), int(y)))
        intensity = float(np.clip(1.1 - depth * 4.0, 0.5, 1.3))
        # Soft gold outer → bright white-yellow core (MCU sling energy)
        outer = (int(18 * intensity), int(120 * intensity), int(240 * intensity))
        core = (int(200 * intensity), int(245 * intensity), int(255 * intensity))
        for i in range(len(pts) - 1):
            cv2.line(overlay, pts[i], pts[i + 1], outer, 4, cv2.LINE_AA)
        for i in range(len(pts) - 1):
            cv2.line(overlay, pts[i], pts[i + 1], core, 1, cv2.LINE_AA)
        return cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
