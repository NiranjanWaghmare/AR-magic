"""Composite Cairo BGRA overlays onto OpenCV BGR frames."""

from __future__ import annotations

import cv2
import numpy as np

from doctor_strange_ar.rendering.depth import apply_radial_depth_shade, bloom


class OverlayCompositor:
    """Alpha-blends mystical layers and optional bloom onto the camera frame."""

    def blit_bgra(
        self,
        frame_bgr: np.ndarray,
        overlay_bgra: np.ndarray,
        center: tuple[float, float] | None = None,
        radius: float | None = None,
        z: float = 0.0,
        use_depth_shade: bool = True,
    ) -> np.ndarray:
        if overlay_bgra is None or overlay_bgra.size == 0:
            return frame_bgr
        layer = overlay_bgra
        if use_depth_shade and center is not None and radius is not None:
            layer = apply_radial_depth_shade(layer, center, radius, z)

        alpha = layer[..., 3:4].astype(np.float32) / 255.0
        if alpha.max() < 1e-4:
            return frame_bgr
        rgb = layer[..., :3].astype(np.float32)
        base = frame_bgr.astype(np.float32)
        # Premultiplied-style over
        out = rgb * alpha + base * (1.0 - alpha)
        return np.clip(out, 0, 255).astype(np.uint8)

    def emissive_bloom(self, frame_bgr: np.ndarray, overlay_bgra: np.ndarray, amount: float = 0.45) -> np.ndarray:
        if overlay_bgra is None:
            return frame_bgr
        gray = cv2.cvtColor(overlay_bgra[..., :3], cv2.COLOR_BGR2GRAY)
        gray = (gray.astype(np.float32) * (overlay_bgra[..., 3] / 255.0)).astype(np.uint8)
        return bloom(frame_bgr, gray, amount=amount)
