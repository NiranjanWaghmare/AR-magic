"""Load and composite MCU-style PNG overlays (shields, sling rings)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from doctor_strange_ar import config

FX_DIR = config.ROOT / "assets" / "fx"


def _runtime_key_bgra(bgra: np.ndarray) -> np.ndarray:
    """
    Final safety key: drop non-gold / dark / cold pixels to full transparency.
    Operates in BGRA channel order.
    """
    out = bgra.copy()
    b = out[..., 0].astype(np.float32)
    g = out[..., 1].astype(np.float32)
    r = out[..., 2].astype(np.float32)
    a = out[..., 3].astype(np.float32)
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    warm = (r - b) + 0.25 * (r - g)
    keep = (a > 40) & (warm >= 28) & (luma >= 55) & (r >= 80)
    a2 = np.where(keep, a, 0.0)
    a2[a2 < 45] = 0
    h, w = a2.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.sqrt((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2)
    a2[rad > min(w, h) * 0.495] = 0
    out[..., 3] = a2.astype(np.uint8)
    out[out[..., 3] == 0, :3] = 0
    return out


def _tint_gold_bgra(bgra: np.ndarray) -> np.ndarray:
    """Push remaining RGB toward MCU gold/amber; kill blue dominance."""
    out = bgra.astype(np.float32)
    a = out[..., 3:4] / 255.0
    b, g, r = out[..., 0], out[..., 1], out[..., 2]
    # Reduce blue, boost red/amber
    b2 = np.minimum(b, g * 0.45)
    g2 = np.clip(g * 0.95 + r * 0.08, 0, 255)
    r2 = np.clip(r * 1.05, 0, 255)
    out[..., 0] = b2
    out[..., 1] = g2
    out[..., 2] = r2
    out[..., :3] *= a  # keep premultiplied-ish clean edges
    out[..., 3:4] = bgra[..., 3:4]
    # restore color where alpha > 0 (undo premult for blender)
    mask = out[..., 3] > 0
    out[mask, 0] = b2[mask]
    out[mask, 1] = g2[mask]
    out[mask, 2] = r2[mask]
    return np.clip(out, 0, 255).astype(np.uint8)


def _brighten_mandala_strokes(bgra: np.ndarray) -> np.ndarray:
    """
    Lift mandala line pixels toward luminous white-yellow cores.
    Does not widen bloom — only recolors opaque stroke samples.
    """
    out = bgra.astype(np.float32)
    a = out[..., 3]
    b, g, r = out[..., 0], out[..., 1], out[..., 2]
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    warm = (r - b) + 0.2 * (g - b)
    # Line-like: opaque + warm/gold enough to be stroke, not soft fill
    line = (a > 90) & (warm > 20) & (luma > 70)
    if not np.any(line):
        return bgra
    # Map stroke luma → white-yellow: bright core, yellow shoulder
    # Index with the same boolean mask everywhere — never mix (N,) with (H,W)
    t = np.clip((luma[line] - 70.0) / 140.0, 0, 1)
    core_b = 210.0 + 35.0 * t
    core_g = 235.0 + 20.0 * t
    core_r = 255.0
    outer_w = (1.0 - t) * 0.55
    out[line, 0] = out[line, 0] * (1.0 - outer_w) * 0.25 + core_b * (0.75 + 0.25 * t)
    out[line, 1] = np.clip(out[line, 1] * 0.2 + core_g * 0.8 + 40.0 * (1.0 - t), 0, 255)
    out[line, 2] = np.clip(out[line, 2] * 0.15 + core_r * 0.85, 0, 255)
    out[line, 3] = np.clip(a[line] * 1.15 + 20.0, 0, 255)
    return np.clip(out, 0, 255).astype(np.uint8)


class SpriteLibrary:
    """Caches transparent PNGs used by mystical effects."""

    def __init__(self) -> None:
        self._cache: dict[str, np.ndarray] = {}

    def load(self, name: str) -> np.ndarray | None:
        """Return BGRA uint8 image or None if missing."""
        if name in self._cache:
            return self._cache[name]
        candidates = [
            FX_DIR / name,
            FX_DIR / f"{Path(name).stem}.png",
        ]
        # Prefer clean Cairo seal first for shield (true alpha), then keyed art
        aliases = {
            "shield": ["shield_cairo.png", "shield_mandala.png", "shield_stock_gif.png"],
            "ring": ["sling_ring_cairo.png", "sling_ring.png"],
            "portal_ring": ["sling_ring_cairo.png", "sling_ring.png"],
        }
        stem = Path(name).stem
        for alt in aliases.get(stem, []):
            candidates.append(FX_DIR / alt)

        for path in candidates:
            if not path.exists():
                continue
            try:
                from PIL import Image

                rgba = np.array(Image.open(path).convert("RGBA"))
                bgra = rgba[:, :, [2, 1, 0, 3]].copy()
            except Exception:
                img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA) if img.shape[2] == 3 else img
            bgra = _runtime_key_bgra(bgra)
            bgra = _tint_gold_bgra(bgra)
            brighten = (
                stem in (
                    "shield",
                    "shield_cairo",
                    "shield_mandala",
                    "shield_stock_gif",
                    "ring",
                    "sling_ring",
                    "sling_ring_cairo",
                    "portal_ring",
                )
                or name.startswith("shield")
                or name.startswith("ring")
                or name.startswith("sling")
            )
            if brighten:
                bgra = _brighten_mandala_strokes(bgra)
            self._cache[name] = bgra
            return bgra
        return None

    def clear(self) -> None:
        self._cache.clear()


_LIB = SpriteLibrary()


def _circular_alpha_matte(bgra: np.ndarray, soft_px: float = 4.0) -> np.ndarray:
    """
    Kill square-frame bleed: zero alpha outside a soft circle inscribed in the tile,
    hard-kill near-zero alpha, and clear RGB on fully transparent pixels.
    """
    out = bgra.copy()
    h, w = out.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_max = min(w, h) * 0.5 - 0.5
    soft = max(1.0, float(soft_px))
    # 1 inside, 0 outside, soft rim
    gate = np.clip((r_max - rad) / soft, 0.0, 1.0)
    a = out[..., 3].astype(np.float32) * gate
    a[a < 12.0] = 0.0
    out[..., 3] = np.clip(a, 0, 255).astype(np.uint8)
    out[out[..., 3] == 0, :3] = 0
    return out


def blit_sprite(
    frame_bgr: np.ndarray,
    sprite_bgra: np.ndarray,
    center: tuple[float, float],
    radius: float,
    angle_deg: float = 0.0,
    opacity: float = 1.0,
) -> np.ndarray:
    """Rotate/scale sprite so it fits ~2*radius, alpha-blend onto frame."""
    if sprite_bgra is None or radius < 8:
        return frame_bgr
    size = max(16, int(radius * 2.15))
    scaled = cv2.resize(sprite_bgra, (size, size), interpolation=cv2.INTER_AREA)
    if abs(angle_deg) > 0.05:
        m = cv2.getRotationMatrix2D((size / 2, size / 2), angle_deg, 1.0)
        scaled = cv2.warpAffine(
            scaled,
            m,
            (size, size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
    # Rotation/resize can leave a faint rectangular fringe — matte it out
    scaled = _circular_alpha_matte(scaled, soft_px=max(2.0, size * 0.012))

    h, w = frame_bgr.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    x0, y0 = cx - size // 2, cy - size // 2
    x1, y1 = x0 + size, y0 + size
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(w, x1)
    dy1 = min(h, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return frame_bgr

    patch = scaled[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)].astype(np.float32)
    alpha = (patch[..., 3:4] / 255.0) * float(np.clip(opacity, 0, 1))
    if float(alpha.max()) < 1e-4:
        return frame_bgr
    rgb = patch[..., :3]
    roi = frame_bgr[dy0:dy1, dx0:dx1].astype(np.float32)
    blended = rgb * alpha + roi * (1.0 - alpha)
    out = frame_bgr.copy()
    out[dy0:dy1, dx0:dx1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def add_gold_aura(
    frame_bgr: np.ndarray,
    center: tuple[float, float],
    radius: float,
    intensity: float = 0.6,
) -> np.ndarray:
    """Soft additive MCU gold/amber aura around a seal center (kept subtle)."""
    h, w = frame_bgr.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    aura_r = max(16, int(radius * 1.2))
    y0, x0 = max(0, cy - aura_r), max(0, cx - aura_r)
    y1, x1 = min(h, cy + aura_r), min(w, cx + aura_r)
    if y1 <= y0 or x1 <= x0:
        return frame_bgr
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    fall = np.clip(1.0 - dist / float(aura_r), 0, 1) ** 1.85
    strength = float(intensity) * fall
    plate = np.stack(
        [strength * 12.0, strength * 100.0, strength * 200.0],
        axis=-1,
    )
    out = frame_bgr.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi + plate, 0, 255).astype(np.uint8)
    return out


def overlay_named(
    frame_bgr: np.ndarray,
    name: str,
    center: tuple[float, float],
    radius: float,
    angle_deg: float = 0.0,
    opacity: float = 0.92,
    emissive: bool = False,
) -> np.ndarray:
    sprite = _LIB.load(name)
    if sprite is None:
        return frame_bgr
    out = blit_sprite(frame_bgr, sprite, center, radius, angle_deg, opacity)
    if emissive:
        # Light local gold wash only — no double-bright pass
        out = add_gold_aura(out, center, radius, intensity=0.45)
    return out
