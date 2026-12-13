"""MCU sling-ring portals — detailed spinning rims, cast in front of the hand.

Gated on GestureController portal cast sequence (two-up forward + rear hand + spin).
Opens a primary gateway in front of the casting hand and a twin on the opposite side.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from doctor_strange_ar.rendering.overlay import OverlayCompositor
from doctor_strange_ar.rendering.runes import RuneRenderer
from doctor_strange_ar.rendering.sprites import overlay_named
from doctor_strange_ar.tracking.hands import TrackedHand


class PortalEffect:
    def __init__(self) -> None:
        self.runes = RuneRenderer(seed=42)
        self.compositor = OverlayCompositor()
        self._open = 0.0
        self.active = False
        self.cast_center: tuple[float, float] | None = None

    def apply(
        self,
        frame_bgr: np.ndarray,
        hands: list[TrackedHand],
        t: float,
        dt: float,
    ) -> np.ndarray:
        if not self.active:
            return frame_bgr

        self._open = min(1.0, self._open + dt * 2.2)
        h, w = frame_bgr.shape[:2]
        # Scale-in as the ring "spins open"
        open_ease = self._open * self._open * (3 - 2 * self._open)
        radius = int(min(h, w) * 0.20 * (0.25 + 0.75 * open_ease))

        if self.cast_center is not None:
            fx, fy = self.cast_center
            mid_x, mid_y = w * 0.5, h * 0.45
            primary = (
                int(np.clip(fx * 0.70 + mid_x * 0.30, radius + 4, w - radius - 4)),
                int(np.clip(fy * 0.82 + mid_y * 0.18, radius + 4, h - radius - 4)),
            )
        else:
            primary = (int(w * 0.35), int(h * 0.48))

        if primary[0] < w * 0.5:
            twin = (int(w * 0.78), int(h * 0.48))
        else:
            twin = (int(w * 0.22), int(h * 0.48))

        out = frame_bgr.copy()
        # Spin faster while opening, then settle into continuous rotation
        spin_t = t * (2.0 + 2.5 * (1.0 - open_ease))
        out = self._draw_gateway(
            out, frame_bgr, center=primary, radius=radius, t=spin_t, twin_center=twin
        )
        out = self._draw_gateway(
            out,
            frame_bgr,
            center=twin,
            radius=int(radius * 0.92),
            t=spin_t + 1.7,
            twin_center=primary,
        )
        return out

    def reset(self) -> None:
        self._open = 0.0
        self.active = False
        self.cast_center = None

    def set_active(self, on: bool, cast_center: tuple[float, float] | None = None) -> None:
        if on and not self.active:
            self._open = 0.0
        self.active = bool(on)
        if cast_center is not None:
            self.cast_center = cast_center
        if not on:
            self._open = 0.0
            self.cast_center = None

    def _draw_gateway(
        self,
        out: np.ndarray,
        src: np.ndarray,
        center: tuple[int, int],
        radius: int,
        t: float,
        twin_center: tuple[int, int],
    ) -> np.ndarray:
        h, w = out.shape[:2]
        cx, cy = center
        r = max(10, radius)

        sample = cv2.flip(src.copy(), 1)
        mask = np.zeros((h, w), dtype=np.uint8)
        # Inner aperture slightly smaller than ornate rim
        cv2.circle(mask, (cx, cy), int(r * 0.72), 255, -1, lineType=cv2.LINE_AA)
        soft = cv2.GaussianBlur(mask, (0, 0), sigmaX=5)

        void = np.zeros_like(out)
        void[:] = (6, 3, 2)
        alpha = (soft.astype(np.float32) / 255.0)[..., None]
        look = sample.astype(np.float32) * 0.32 + void.astype(np.float32) * 0.68
        ripple = 0.05 * math.sin(t * 5.5)
        look[..., 2] = np.clip(look[..., 2] * (1.12 + ripple), 0, 255)
        look[..., 1] = np.clip(look[..., 1] * (1.02 + ripple * 0.5), 0, 255)
        look[..., 0] = np.clip(look[..., 0] * (0.82 - ripple), 0, 255)
        out = np.clip(look * alpha + out.astype(np.float32) * (1.0 - alpha), 0, 255).astype(
            np.uint8
        )

        # PNG sling-ring underlay (keyed gold) — spinning
        out = overlay_named(
            out,
            "portal_ring",
            (float(cx), float(cy)),
            float(r * 1.05),
            angle_deg=math.degrees(t * 1.8),
            opacity=0.75,
        )
        out = overlay_named(
            out,
            "portal_ring",
            (float(cx), float(cy)),
            float(r * 0.88),
            angle_deg=math.degrees(-t * 2.4),
            opacity=0.45,
        )

        # Dense procedural rim (glow is stroke-path based inside render_portal_border)
        rim = self.runes.render_portal_border(
            w,
            h,
            (float(cx), float(cy)),
            (float(r), float(r) * 0.98),
            t=t,
            depth=-0.05,
        )
        out = self.compositor.blit_bgra(out, rim, (float(cx), float(cy)), float(r), -0.05)
        # Ring-conforming aura: blur ONLY the rim alpha (follows geometry), not a disc
        out = self._rim_follow_glow(out, rim, amount=0.42)

        # Hot spark flecks racing on the outer ring path
        for i in range(28):
            ang = t * 3.2 + i * (math.tau / 28)
            jitter = 1.0 + 0.04 * math.sin(t * 9 + i * 1.7)
            px = int(cx + math.cos(ang) * r * jitter)
            py = int(cy + math.sin(ang) * r * jitter)
            cv2.circle(out, (px, py), 2, (30, 170, 255), -1, cv2.LINE_AA)
        return out

    @staticmethod
    def _rim_follow_glow(
        frame_bgr: np.ndarray, rim_bgra: np.ndarray, amount: float = 0.4
    ) -> np.ndarray:
        """Soft gold glow that follows rim strokes — no filled circular bloom."""
        if rim_bgra is None or amount <= 0:
            return frame_bgr
        a = rim_bgra[..., 3].astype(np.float32) / 255.0
        if a.max() < 1e-4:
            return frame_bgr
        # Extract warm energy from rim RGB, weighted by alpha (path-shaped)
        rgb = rim_bgra[..., :3].astype(np.float32)
        energy = (rgb[..., 2] * 0.55 + rgb[..., 1] * 0.35) * a  # R/G warm
        glow = cv2.GaussianBlur(energy, (0, 0), sigmaX=3.5)
        glow = glow / max(float(glow.max()), 1.0)
        plate = np.stack(
            [glow * 18.0, glow * 130.0, glow * 255.0],
            axis=-1,
        )
        base = frame_bgr.astype(np.float32)
        screened = 1.0 - (1.0 - base / 255.0) * (1.0 - (plate / 255.0) * amount)
        return np.clip(screened * 255.0, 0, 255).astype(np.uint8)
