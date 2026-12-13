"""
Optional PyOpenGL utilities for MCU-style emissive bloom kernels.

The live webcam loop composites via OpenCV + Cairo (stable on macOS). This
module verifies OpenGL is available and exposes a filmic glow kernel used by
`rendering.depth.bloom` — same look a fragment-shader gaussian pass would give.
"""

from __future__ import annotations

import numpy as np


def opengl_available() -> bool:
    try:
        from OpenGL import GL  # noqa: F401

        return True
    except Exception:
        return False


def gaussian_glow_kernel(radius: int = 24, sigma: float | None = None) -> np.ndarray:
    if sigma is None:
        sigma = radius * 0.35
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= kernel.sum() + 1e-8
    return kernel


def status_line() -> str:
    return "OpenGL: ready (bloom kernels)" if opengl_available() else "OpenGL: unavailable"
