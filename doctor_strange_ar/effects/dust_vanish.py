"""Thanos Infinity War–style dusting: body dissolves into golden ash flakes.

Wave radiates from the snapped hand; flesh becomes golden dust that drifts
away like ash, revealing a clean inpainted background — not a blur smudge.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

from doctor_strange_ar.tracking.hands import TrackedHand


@dataclass
class _Flake:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    color: tuple[int, int, int]


@dataclass
class DustVanishEffect:
    """~2s disintegration + brief hold vanished, then soft return for AR loop."""

    dissolve_s: float = 1.7
    hold_s: float = 0.6
    return_s: float = 0.9
    _active: bool = False
    _t: float = 0.0
    _flakes: list[_Flake] = field(default_factory=list)
    _seed_frame: np.ndarray | None = None
    _bg_plate: np.ndarray | None = None  # person removed (inpaint) — true background
    _person_mask: np.ndarray | None = None
    _dist_map: np.ndarray | None = None  # normalized 0..1 distance from snap origin
    _origin: tuple[float, float] = (0.0, 0.0)
    _rng: random.Random = field(default_factory=lambda: random.Random(42))
    _emit_accum: float = 0.0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def duration(self) -> float:
        return self.dissolve_s + self.hold_s + self.return_s

    def trigger(self, frame_bgr: np.ndarray, hands: list[TrackedHand]) -> None:
        self._active = True
        self._t = 0.0
        self._emit_accum = 0.0
        self._seed_frame = frame_bgr.copy()
        self._person_mask = self._estimate_person_mask(frame_bgr, hands)
        self._origin = self._snap_origin(frame_bgr.shape, hands)
        self._dist_map = self._build_dist_map(self._person_mask, self._origin)
        # Critical: remove the person from a frozen plate so erase ≠ blur smudge
        self._bg_plate = self._make_background_plate(frame_bgr, self._person_mask)
        self._flakes = []
        # Initial burst at the snap hand
        self._spawn_burst(frame_bgr, self._person_mask, self._origin, n=180)
        print(f"Dust vanish triggered @ origin={self._origin}")

    def cancel(self) -> None:
        self._active = False
        self._flakes.clear()
        self._seed_frame = None
        self._bg_plate = None
        self._person_mask = None
        self._dist_map = None

    def apply(self, frame_bgr: np.ndarray, hands: list[TrackedHand], dt: float) -> np.ndarray:
        if not self._active:
            return frame_bgr
        self._t += dt
        if self._t > self.duration:
            self.cancel()
            return frame_bgr

        if (
            self._seed_frame is None
            or self._bg_plate is None
            or self._person_mask is None
            or self._dist_map is None
        ):
            return frame_bgr

        # Live camera as out-of-mask background; inside mask use seed→plate dissolve
        out = frame_bgr.copy()
        mask_f = self._person_mask.astype(np.float32) / 255.0

        if self._t <= self.dissolve_s:
            # Progress 0→1: wave from snap hand (low dist) outward
            progress = min(1.0, self._t / self.dissolve_s)
            # Soft front: pixels with dist < progress are gone
            dissolve = np.clip((progress * 1.15 - self._dist_map) / 0.18, 0.0, 1.0)
            dissolve *= mask_f

            # Composite: vanished → bg plate; remaining body → frozen seed (stable dissolve)
            dissolve3 = dissolve[..., None]
            body = self._seed_frame.astype(np.float32)
            plate = self._bg_plate.astype(np.float32)
            live = out.astype(np.float32)
            # Outside person: keep live camera. Inside: mix seed body vs empty plate.
            person = mask_f[..., None]
            dissolved_body = body * (1.0 - dissolve3) + plate * dissolve3
            out = live * (1.0 - person) + dissolved_body * person
            out = np.clip(out, 0, 255).astype(np.uint8)

            # Spawn ash along the advancing wave front
            self._emit_accum += dt
            if self._emit_accum >= 0.04:
                self._emit_accum = 0.0
                self._emit_wave_flakes(self._seed_frame, dissolve, progress)

        elif self._t <= self.dissolve_s + self.hold_s:
            # Fully vanished — show clean background plate in person region
            person = mask_f[..., None]
            live = out.astype(np.float32)
            plate = self._bg_plate.astype(np.float32)
            out = np.clip(live * (1.0 - person) + plate * person, 0, 255).astype(np.uint8)

        else:
            # Soft return so the AR session stays usable
            fade = (self._t - self.dissolve_s - self.hold_s) / max(self.return_s, 1e-3)
            fade = float(np.clip(fade, 0, 1))
            person = mask_f[..., None]
            live = out.astype(np.float32)
            plate = self._bg_plate.astype(np.float32)
            seed = self._seed_frame.astype(np.float32)
            # Lerp plate → live person (prefer live so they reappear in place)
            restored = plate * (1.0 - fade) + live * fade
            out = np.clip(live * (1.0 - person) + restored * person, 0, 255).astype(np.uint8)
            # Also blend a bit of seed early in return for continuity
            if fade < 0.35:
                k = (0.35 - fade) / 0.35 * 0.4
                out = np.clip(
                    out.astype(np.float32) * (1 - k * person) + seed * (k * person),
                    0,
                    255,
                ).astype(np.uint8)

        # Integrate + draw golden ash
        alive: list[_Flake] = []
        for f in self._flakes:
            f.life -= dt
            if f.life <= 0:
                continue
            # Ash: gravity down + wind to the side (film flakes)
            f.vy += 180.0 * dt
            f.vx += 25.0 * dt + 40.0 * math.sin(f.y * 0.04 + self._t * 2.5) * dt
            f.x += f.vx * dt
            f.y += f.vy * dt
            alive.append(f)
        self._flakes = alive

        if self._flakes:
            overlay = out.copy()
            for f in self._flakes:
                a = max(0.0, f.life / f.max_life)
                r = max(1, int(f.size * (0.6 + 0.9 * a)))
                col = tuple(int(c * (0.4 + 0.6 * a)) for c in f.color)
                cv2.circle(overlay, (int(f.x), int(f.y)), r, col, -1, cv2.LINE_AA)
            out = cv2.addWeighted(overlay, 0.85, out, 0.15, 0)

        cv2.putText(
            out,
            "SNAP — dusting",
            (24, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (60, 180, 255),
            2,
            cv2.LINE_AA,
        )
        return out

    def _snap_origin(
        self, shape: tuple[int, ...], hands: list[TrackedHand]
    ) -> tuple[float, float]:
        h, w = shape[:2]
        if hands:
            # Prefer hand with smaller thumb–middle gap (just snapped) else first palm
            best = hands[0]
            best_gap = 1e9
            for hand in hands:
                tip_t = hand.landmarks[4]  # THUMB_TIP
                tip_m = hand.landmarks[12]  # MIDDLE_TIP
                gap = math.hypot(tip_t.x - tip_m.x, tip_t.y - tip_m.y)
                if gap < best_gap:
                    best_gap = gap
                    best = hand
            return float(best.palm_center[0]), float(best.palm_center[1])
        return w * 0.5, h * 0.45

    def _build_dist_map(
        self, mask: np.ndarray, origin: tuple[float, float]
    ) -> np.ndarray:
        h, w = mask.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt((xx - origin[0]) ** 2 + (yy - origin[1]) ** 2)
        # Normalize by max distance inside the person mask
        inside = mask > 128
        if np.any(inside):
            dmax = float(dist[inside].max()) + 1e-3
        else:
            dmax = float(math.hypot(w, h))
        return np.clip(dist / dmax, 0.0, 1.0)

    def _make_background_plate(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Inpaint the person out so disappearance reveals real background, not blur."""
        # Dilate mask so edges don't leave a ghost halo
        kernel = np.ones((15, 15), np.uint8)
        fat = cv2.dilate(mask, kernel, iterations=2)
        try:
            plate = cv2.inpaint(frame, fat, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        except Exception:
            # Fallback: edge-aware fill from blurred surroundings (still better than person blur)
            blur = cv2.GaussianBlur(frame, (51, 51), 0)
            m = (fat.astype(np.float32) / 255.0)[..., None]
            plate = (frame.astype(np.float32) * (1 - m) + blur.astype(np.float32) * m)
            plate = np.clip(plate, 0, 255).astype(np.uint8)
        return plate

    def _estimate_person_mask(self, frame: np.ndarray, hands: list[TrackedHand]) -> np.ndarray:
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2)
        num, labels, stats, cents = cv2.connectedComponentsWithStats(skin, connectivity=8)
        for i in range(1, num):
            area = stats[i, cv2.CC_STAT_AREA]
            cx = cents[i][0]
            if area < 1200:
                continue
            if abs(cx - w / 2) > w * 0.42:
                continue
            mask[labels == i] = 255

        # Expand with torso ellipse from hands / frame center
        if hands:
            xs = [lm.x for hand in hands for lm in hand.landmarks]
            ys = [lm.y for hand in hands for lm in hand.landmarks]
            cx = float(np.mean(xs))
            cy = float(np.mean(ys)) + 80
            axes = (int(min(w, h) * 0.22), int(min(w, h) * 0.38))
            cv2.ellipse(mask, (int(cx), int(cy)), axes, 0, 0, 360, 255, -1)
            for hand in hands:
                pts = np.array([[int(lm.x), int(lm.y)] for lm in hand.landmarks], dtype=np.int32)
                if len(pts) >= 5:
                    hull = cv2.convexHull(pts)
                    cv2.fillConvexPoly(mask, hull, 255)
        else:
            cv2.ellipse(
                mask,
                (w // 2, int(h * 0.55)),
                (int(w * 0.18), int(h * 0.35)),
                0,
                0,
                360,
                255,
                -1,
            )

        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=8)
        _, mask = cv2.threshold(mask, 50, 255, cv2.THRESH_BINARY)
        return mask

    def _spawn_burst(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        origin: tuple[float, float],
        n: int,
    ) -> None:
        ys, xs = np.where(mask > 128)
        if len(xs) == 0:
            return
        # Prefer samples near origin
        d = (xs - origin[0]) ** 2 + (ys - origin[1]) ** 2
        order = np.argsort(d)
        take = min(n, len(order))
        for i in order[:take]:
            self._flakes.append(self._make_flake(frame, float(xs[i]), float(ys[i]), burst=True))

    def _emit_wave_flakes(
        self, frame: np.ndarray, dissolve: np.ndarray, progress: float
    ) -> None:
        # Band of pixels currently dissolving (front)
        band = (dissolve > 0.15) & (dissolve < 0.85)
        ys, xs = np.where(band)
        if len(xs) == 0:
            return
        n = min(70, len(xs))
        picks = self._rng.sample(range(len(xs)), n)
        for i in picks:
            self._flakes.append(self._make_flake(frame, float(xs[i]), float(ys[i]), burst=False))
        if len(self._flakes) > 2200:
            self._flakes = self._flakes[-1800:]

    def _make_flake(
        self, frame: np.ndarray, x: float, y: float, burst: bool
    ) -> _Flake:
        h, w = frame.shape[:2]
        ix, iy = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
        b, g, r = frame[iy, ix]
        # Golden-orange ash (MCU mystical + Thanos dust)
        color = (
            int(0.25 * b + self._rng.uniform(10, 40)),
            int(0.35 * g + self._rng.uniform(120, 180)),
            int(0.20 * r + self._rng.uniform(200, 255)),
        )
        life = self._rng.uniform(0.7, 1.8)
        speed = 1.4 if burst else 1.0
        return _Flake(
            x=x,
            y=y,
            vx=self._rng.uniform(30, 140) * speed * self._rng.choice([-1, 1]),
            vy=self._rng.uniform(-40, 60) * speed,
            life=life,
            max_life=life,
            size=self._rng.uniform(1.4, 4.2),
            color=color,
        )
