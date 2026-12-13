"""Third eye — hybrid real-iris + skin-toned base on the glabella."""

from __future__ import annotations

import math

import cv2
import numpy as np

from doctor_strange_ar.tracking.face import FacePose


class ThirdEyeEffect:
    def __init__(self) -> None:
        self.enabled = False
        self.prefer_right_eye = False

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled

    def apply(self, frame_bgr: np.ndarray, face: FacePose | None, t: float) -> np.ndarray:
        if not self.enabled or face is None:
            return frame_bgr

        # Size proportional to face (inter-ocular span)
        dest_r = float(np.clip(face.eye_span * 0.16, 16.0, 48.0))
        dest_size = max(32, int(dest_r * 2.0))
        cx, cy = face.forehead

        skin = self._sample_skin(frame_bgr, face)
        iris_patch = self._extract_iris(frame_bgr, face, dest_size)

        # Soft circular canvas: skin base → iris → pupil → quiet gold rim
        canvas = self._build_hybrid(dest_size, skin, iris_patch, t)
        mask = self._soft_disc_mask(dest_size)

        angle = float(np.clip(face.yaw_approx / max(frame_bgr.shape[1], 1) * 18.0, -10, 10))
        if abs(angle) > 0.4:
            m = cv2.getRotationMatrix2D((dest_size / 2, dest_size / 2), angle, 1.0)
            canvas = cv2.warpAffine(
                canvas, m, (dest_size, dest_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
            mask = cv2.warpAffine(
                mask, m, (dest_size, dest_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )

        out = self._blit_matched(frame_bgr, canvas, mask, (cx, cy), skin)
        out = self._whisper_ring(out, (cx, cy), dest_r, t)
        return out

    @staticmethod
    def _sample_skin(frame: np.ndarray, face: FacePose) -> np.ndarray:
        """Average BGR skin tone from a small forehead neighborhood."""
        h, w = frame.shape[:2]
        cx, cy = int(face.forehead[0]), int(face.forehead[1])
        # Sample slightly above the destination so we don't recurse into the eye itself
        r = max(6, int(face.eye_span * 0.08))
        x0, y0 = max(0, cx - r), max(0, cy - r - r // 2)
        x1, y1 = min(w, cx + r), min(h, cy + r // 3)
        roi = frame[y0:y1, x0:x1]
        if roi.size == 0:
            return np.array([90.0, 120.0, 160.0], dtype=np.float32)
        # Reject very dark / saturated outliers (hair, brows)
        flat = roi.reshape(-1, 3).astype(np.float32)
        luma = 0.114 * flat[:, 0] + 0.587 * flat[:, 1] + 0.299 * flat[:, 2]
        keep = (luma > 40) & (luma < 230)
        if keep.sum() < 8:
            return flat.mean(axis=0)
        return flat[keep].mean(axis=0)

    def _extract_iris(
        self, frame: np.ndarray, face: FacePose, dest_size: int
    ) -> np.ndarray | None:
        """Tight circular crop around the iris — discard lids / white that look pasted."""
        boxes = sorted(
            [face.left_eye_box, face.right_eye_box],
            key=lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1]),
            reverse=True,
        )
        centers = [face.left_eye_center, face.right_eye_center]
        # Prefer larger box; use matching center when possible
        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = box
            if x1 - x0 < 8 or y1 - y0 < 6:
                continue
            # Tighten to iris: use center of eye, crop ~55% of eye box
            if i < len(centers) and centers[i][0] > 0:
                ecx, ecy = centers[i]
            else:
                ecx, ecy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            ew, eh = x1 - x0, y1 - y0
            ir = max(4, int(min(ew, eh) * 0.38))
            ix0 = int(np.clip(ecx - ir, 0, frame.shape[1] - 1))
            iy0 = int(np.clip(ecy - ir, 0, frame.shape[0] - 1))
            ix1 = int(np.clip(ecx + ir, 0, frame.shape[1] - 1))
            iy1 = int(np.clip(ecy + ir, 0, frame.shape[0] - 1))
            crop = frame[iy0:iy1, ix0:ix1]
            if crop.size == 0 or crop.shape[0] < 4:
                continue
            iris = cv2.resize(crop, (dest_size, dest_size), interpolation=cv2.INTER_LINEAR)
            return iris
        return None

    def _build_hybrid(
        self,
        size: int,
        skin: np.ndarray,
        iris: np.ndarray | None,
        t: float,
    ) -> np.ndarray:
        """Skin-toned disc + real iris center + stylized pupil — reads as your eye, clean edges."""
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        # Soft radial skin fill
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        c = (size - 1) / 2.0
        rad = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.48)
        skin_f = skin.reshape(1, 1, 3)
        # Slightly darker toward center so the iris sits naturally
        shade = 0.92 + 0.08 * np.clip(1.0 - rad, 0, 1)
        canvas[:] = skin_f * shade[..., None]

        # Iris layer: circular soft mask in the middle ~70% of disc
        iris_mask = np.clip(1.0 - (rad - 0.55) / 0.22, 0.0, 1.0)
        iris_mask = cv2.GaussianBlur(iris_mask, (0, 0), sigmaX=size * 0.05)

        if iris is not None:
            iris_f = iris.astype(np.float32)
            # Color-harmonize iris toward a mild warmth so it doesn't clash with skin
            iris_f = self._harmonize_to_skin(iris_f, skin, strength=0.28)
            for c_i in range(3):
                canvas[..., c_i] = (
                    iris_f[..., c_i] * iris_mask + canvas[..., c_i] * (1.0 - iris_mask)
                )
        else:
            # Fallback stylized iris (amber-brown, MCU-adjacent mystical)
            tone = np.array(
                [
                    skin[0] * 0.35 + 30,
                    skin[1] * 0.45 + 70,
                    skin[2] * 0.4 + 90,
                ],
                dtype=np.float32,
            )
            for c_i in range(3):
                canvas[..., c_i] = tone[c_i] * iris_mask + canvas[..., c_i] * (1.0 - iris_mask)
            # Concentric rings
            rings = (np.sin(rad * 18.0 + t * 1.5) * 0.5 + 0.5) * iris_mask * 18.0
            canvas[..., 1] = np.clip(canvas[..., 1] + rings * 0.4, 0, 255)
            canvas[..., 2] = np.clip(canvas[..., 2] + rings * 0.6, 0, 255)

        # Pupil — dark soft disc
        pupil = np.clip(1.0 - rad / 0.22, 0.0, 1.0) ** 1.4
        pupil = cv2.GaussianBlur(pupil, (0, 0), sigmaX=size * 0.03)
        for c_i in range(3):
            canvas[..., c_i] *= 1.0 - pupil * 0.88

        # Specular catchlight (tiny)
        sx = c + size * 0.08
        sy = c - size * 0.1
        speck = np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * (size * 0.04) ** 2)))
        canvas += speck[..., None] * 180.0

        # Whisper gold rim (mystical cue, not a sticker border)
        edge = np.clip((rad - 0.72) / 0.18, 0, 1) * np.clip((1.05 - rad) / 0.2, 0, 1)
        edge = cv2.GaussianBlur(edge, (0, 0), sigmaX=size * 0.03)
        glow = 0.18 + 0.05 * math.sin(t * 2.0)
        canvas[..., 0] = canvas[..., 0] * (1 - edge * 0.25) + 20 * edge * glow
        canvas[..., 1] = canvas[..., 1] * (1 - edge * 0.25) + 130 * edge * glow
        canvas[..., 2] = canvas[..., 2] * (1 - edge * 0.25) + 210 * edge * glow

        return np.clip(canvas, 0, 255).astype(np.uint8)

    @staticmethod
    def _harmonize_to_skin(iris: np.ndarray, skin: np.ndarray, strength: float) -> np.ndarray:
        """Pull iris mean color slightly toward skin so the paste doesn't look foreign."""
        mean = iris.reshape(-1, 3).mean(axis=0)
        target = skin * 0.35 + mean * 0.65
        delta = (target - mean) * strength
        return np.clip(iris + delta.reshape(1, 1, 3), 0, 255)

    @staticmethod
    def _soft_disc_mask(size: int) -> np.ndarray:
        """Heavily feathered circular alpha — no harsh almond sticker edge."""
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        c = (size - 1) / 2.0
        rad = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.48)
        mask = np.clip(1.0 - (rad - 0.55) / 0.45, 0.0, 1.0)
        mask = mask ** 1.15
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=size * 0.08)
        return mask

    @staticmethod
    def _blit_matched(
        frame: np.ndarray,
        eye: np.ndarray,
        mask: np.ndarray,
        center: tuple[float, float],
        skin: np.ndarray,
    ) -> np.ndarray:
        """Alpha-blend with edge luminance match so the patch merges into forehead skin."""
        h, w = frame.shape[:2]
        size = eye.shape[0]
        cx, cy = int(center[0]), int(center[1])
        x0, y0 = cx - size // 2, cy - size // 2
        x1, y1 = x0 + size, y0 + size
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(w, x1), min(h, y1)
        if dx1 <= dx0 or dy1 <= dy0:
            return frame

        out = frame.copy()
        patch = eye[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)].astype(np.float32)
        a = mask[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
        roi = out[dy0:dy1, dx0:dx1].astype(np.float32)

        # Edge-only color bridge: pull patch periphery toward live ROI skin
        edge_w = (1.0 - a) * 0.0 + np.clip((0.85 - a) / 0.85, 0, 1)  # stronger near fringe
        # Actually use soft rim of the mask for bridging
        rim = a * (1.0 - a) * 4.0
        rim = np.clip(rim, 0, 1)
        for c_i in range(3):
            bridge = roi[..., c_i] * 0.55 + skin[c_i] * 0.45
            patch[..., c_i] = patch[..., c_i] * (1.0 - rim * 0.65) + bridge * (rim * 0.65)

        a3 = a[..., None]
        # Slight overall transparency so pores/lighting of skin still show through
        a3 = a3 * 0.88
        blended = patch * a3 + roi * (1.0 - a3)
        out[dy0:dy1, dx0:dx1] = np.clip(blended, 0, 255).astype(np.uint8)
        return out

    @staticmethod
    def _whisper_ring(
        frame: np.ndarray, center: tuple[float, float], radius: float, t: float
    ) -> np.ndarray:
        """Barely-there gold accent — no heavy sticker ring."""
        out = frame.copy()
        cx, cy = int(center[0]), int(center[1])
        r = max(6, int(radius * 0.95))
        pulse = 0.20 + 0.08 * abs(math.sin(t * 2.0))
        color = (int(18 * pulse), int(100 * pulse), int(190 * pulse))
        cv2.circle(out, (cx, cy), r, color, 1, cv2.LINE_AA)
        return cv2.addWeighted(out, 0.22, frame, 0.78, 0)
