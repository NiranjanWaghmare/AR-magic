"""3D depth shading helpers (landmark z → lighting) + optional OpenGL glow."""

from __future__ import annotations

import cv2
import numpy as np


def depth_intensity(z: float, base: float = 1.0) -> float:
    """Map MediaPipe relative z (more negative ≈ closer) to a shade multiplier."""
    return float(np.clip(base - z * 4.0, 0.4, 1.4))


def apply_radial_depth_shade(
    overlay_bgra: np.ndarray,
    center: tuple[float, float],
    radius: float,
    z: float,
) -> np.ndarray:
    """
    Darken / brighten an ARGB/BGRA overlay based on depth and radial falloff,
    approximating volumetric MCU energy without a full GL scene.
    """
    h, w = overlay_bgra.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
    falloff = np.clip(1.0 - dist / max(radius * 1.35, 1.0), 0.0, 1.0)
    intensity = depth_intensity(z)
    # Closer → brighter gold core; farther → cooler / dimmer rim
    shade = (0.55 + 0.45 * intensity) * (0.35 + 0.65 * falloff)
    out = overlay_bgra.copy().astype(np.float32)
    out[..., :3] *= shade[..., None]
    out[..., 3] *= falloff * min(1.0, 0.7 + 0.3 * intensity)
    return np.clip(out, 0, 255).astype(np.uint8)


def try_opengl_glow_kernel(radius: int = 24) -> np.ndarray | None:
    """
    Build a soft glow kernel. When PyOpenGL is importable we still composite
    with OpenCV (macOS webcam loop + GL context is fragile); the kernel mimics
    the filmic bloom a GL gaussian pass would produce.
    """
    try:
        from OpenGL import GL  # noqa: F401
    except Exception:
        return None
    k = radius * 2 + 1
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * (radius * 0.35) ** 2))
    kernel /= kernel.sum()
    return kernel


def bloom(frame_bgr: np.ndarray, mask_gray: np.ndarray, amount: float = 0.55) -> np.ndarray:
    """Screen-blend a blurred emissive mask onto the frame (GL-style bloom)."""
    kernel = try_opengl_glow_kernel(28)
    if kernel is None:
        glow = cv2.GaussianBlur(mask_gray, (0, 0), sigmaX=12)
    else:
        glow = cv2.filter2D(mask_gray, -1, kernel)
        glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=6)

    glow_bgr = cv2.cvtColor(glow, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    base = frame_bgr.astype(np.float32) / 255.0
    # Screen blend
    screened = 1.0 - (1.0 - base) * (1.0 - glow_bgr * amount)
    return np.clip(screened * 255.0, 0, 255).astype(np.uint8)


def shade_polyline_depth(
    points: list[tuple[float, float]],
    zs: list[float],
) -> list[tuple[int, int, int]]:
    """Per-vertex BGR colors from depth for arc ribbons."""
    colors = []
    for z in zs:
        i = depth_intensity(z)
        b = int(40 * i)
        g = int(180 * i)
        r = int(255 * i)
        colors.append((b, g, r))
    return colors
