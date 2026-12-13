"""Soft mystical face illumination cast by active spell effects (shield / plasma)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from doctor_strange_ar.tracking.face import FacePose


def _point_to_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> tuple[float, float, float, float]:
    """Return (dist, t, closest_x, closest_y) for point → segment A–B."""
    dx, dy = bx - ax, by - ay
    len2 = dx * dx + dy * dy
    if len2 < 1e-6:
        return math.hypot(px - ax, py - ay), 0.0, ax, ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy), t, cx, cy


def _emit_string_point(
    frame: np.ndarray,
    center: tuple[float, float],
    radius: float,
    intensity: float,
) -> np.ndarray:
    """One luminous sample on the string — soft spherical falloff (tube building block)."""
    if intensity < 1e-3:
        return frame
    h, w = frame.shape[:2]
    cx, cy = float(center[0]), float(center[1])
    r = max(4.0, float(radius))
    x0 = max(0, int(cx - r * 1.35))
    y0 = max(0, int(cy - r * 1.35))
    x1 = min(w, int(cx + r * 1.35))
    y1 = min(h, int(cy + r * 1.35))
    if x1 <= x0 or y1 <= y0:
        return frame
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)
    # Spherical emitter — no flat/rectangular cap
    fall = np.clip(1.0 - dist / r, 0.0, 1.0) ** 2.1
    core = np.exp(-(dist ** 2) / (2.0 * (r * 0.26) ** 2))
    strength = float(intensity) * (fall * 0.5 + core * 0.95)
    plate = np.stack(
        [strength * 32.0, strength * 175.0, strength * 255.0],
        axis=-1,
    )
    out = frame.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi + plate, 0, 255).astype(np.uint8)
    return out


def apply_string_cylinder_glow(
    frame_bgr: np.ndarray,
    face: FacePose | None,
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
    *,
    cylinder_radius: float | None = None,
    intensity: float = 1.0,
    pulse: float = 0.5,
) -> np.ndarray:
    """
    Slim 3D glow tube: every sample along the string emits a soft sphere of light.
    Overlapping emitters form a continuous cylindrical tube following the path.
    Activates when the face intersects the tube; lights brightest near contact
    and fades smoothly along the string (never a flat rectangular overlay).
    """
    if face is None or not segments or intensity <= 1e-4:
        return frame_bgr

    span = max(40.0, float(face.eye_span))
    # Slim tube radius — reads as a sheath around the filament, not a fat blob
    tube_r = float(cylinder_radius) if cylinder_radius is not None else max(22.0, span * 0.48)

    face_pts = [
        (float(face.forehead[0]), float(face.forehead[1])),
        (float(face.nose[0]), float(face.nose[1])),
        (float(face.left_eye_center[0]), float(face.left_eye_center[1])),
        (float(face.right_eye_center[0]), float(face.right_eye_center[1])),
        (
            float(face.forehead[0]),
            float(face.forehead[1]) + span * 0.55,
        ),
    ]

    # Best face↔string contact
    best: tuple[float, float, float, float, float, float, float] | None = None
    for (a, b) in segments:
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 8.0:
            continue
        for fx, fy in face_pts:
            if fx < 1.0 and fy < 1.0:
                continue
            d, t, _, _ = _point_to_segment(fx, fy, ax, ay, bx, by)
            if d > tube_r:
                continue
            if best is None or d < best[0]:
                best = (d, t, ax, ay, bx, by, seg_len)

    if best is None:
        return frame_bgr

    radial_d, t_hit, ax, ay, bx, by, seg_len = best
    enter = float(np.clip(1.0 - radial_d / tube_r, 0.0, 1.0))
    enter = enter * enter * (3.0 - 2.0 * enter)
    if enter < 0.05:
        return frame_bgr

    # Along-string influence: gaussian centered on face hit (soft ends, no hard cut)
    sigma_t = float(np.clip(0.14 + 0.16 * enter, 0.12, 0.32))
    # Sample density ~ every few px so spheres overlap into a continuous tube
    n = int(np.clip(seg_len / 7.0, 12, 64))
    base_r = tube_r * (0.72 + 0.18 * pulse)
    base_i = float(intensity) * enter * (0.55 + 0.35 * pulse)

    out = frame_bgr
    for i in range(n):
        t = i / max(n - 1, 1)
        # Soft envelope — never a hard window edge
        along = math.exp(-0.5 * ((t - t_hit) / sigma_t) ** 2)
        if along < 0.04:
            continue
        px = ax + (bx - ax) * t
        py = ay + (by - ay) * t
        # Slightly fatter near contact, thinner toward faded ends
        local_r = base_r * (0.55 + 0.55 * along)
        local_i = base_i * along * along  # extra soft tips
        out = _emit_string_point(out, (px, py), local_r, local_i)
    return out


def apply_shield_face_light(
    frame_bgr: np.ndarray,
    face: FacePose | None,
    light_center: tuple[float, float],
    intensity: float = 0.35,
    reach: float | None = None,
) -> np.ndarray:
    """
    Soft radial orange-gold wash from the shield onto the face.

    Blends a warm MCU gold tint into skin-toned pixels near the face, fading
    with distance from `light_center` (usually the palm / mandala). Subtle —
    illuminates without washing out features.
    """
    if face is None or intensity <= 1e-4:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    fx, fy = face.forehead
    # Face ROI roughly spanning brows → chin using eye_span
    span = max(40.0, face.eye_span)
    if reach is None:
        reach = span * 2.8

    # Bound work to a face box + light influence radius
    lx, ly = float(light_center[0]), float(light_center[1])
    pad = int(reach * 1.15)
    x0 = max(0, int(min(fx, lx) - pad))
    y0 = max(0, int(min(fy, ly) - pad * 0.7))
    x1 = min(w, int(max(fx, lx) + pad))
    y1 = min(h, int(max(fy + span * 1.6, ly) + pad * 0.5))
    if x1 <= x0 or y1 <= y0:
        return frame_bgr

    roi = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    # Distance from shield light
    dist_l = np.sqrt((xx - lx) ** 2 + (yy - ly) ** 2).astype(np.float32)
    fall_l = np.clip(1.0 - dist_l / float(reach), 0, 1) ** 1.6

    # Soft face mask centered between forehead and mid-face
    face_cy = fy + span * 0.55
    face_cx = fx
    dist_f = np.sqrt((xx - face_cx) ** 2 + (yy - face_cy) ** 2).astype(np.float32)
    face_r = span * 1.35
    fall_f = np.clip(1.0 - dist_f / face_r, 0, 1) ** 1.25
    fall_f = cv2.GaussianBlur(fall_f, (0, 0), sigmaX=span * 0.08)

    # Prefer skin-like pixels (avoid hair / dark voids)
    b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    skin = ((luma > 35) & (luma < 230) & (r >= g * 0.85) & (r >= b * 0.9)).astype(np.float32)
    skin = cv2.GaussianBlur(skin, (0, 0), sigmaX=3)

    weight = fall_l * fall_f * skin * float(np.clip(intensity, 0, 1))
    weight = weight[..., None]

    # MCU gold light plate (BGR) — warm, not white
    gold = np.array([28.0, 140.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
    # Screen-ish blend toward gold so skin still reads
    lit = roi * (1.0 - weight * 0.55) + gold * (weight * 0.55)
    # Slight additive warmth on cheeks
    lit = lit + gold * (weight * 0.18)

    out = frame_bgr.copy()
    out[y0:y1, x0:x1] = np.clip(lit, 0, 255).astype(np.uint8)
    return out
