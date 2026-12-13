"""Detect non-skin props held in the hand grip (bottle, wand, phone, etc.)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from doctor_strange_ar.tracking.hands import TrackedHand


@dataclass
class HeldProp:
    hand_label: str
    centroid: tuple[float, float]
    area: float
    bbox: tuple[int, int, int, int]


class PropTracker:
    """
    Skin-vs-object segmentation inside each hand's grip ROI.

    MediaPipe tracks skin landmarks; this layer finds held objects so spell
    anchors can follow a prop (e.g. bottle) rather than only fingertips.
    """

    def __init__(self, min_area: float = 350.0) -> None:
        self.min_area = min_area

    def update(self, frame_bgr: np.ndarray, hands: list[TrackedHand]) -> list[HeldProp]:
        props: list[HeldProp] = []
        for hand in hands:
            prop = self._find_in_grip(frame_bgr, hand)
            if prop is not None:
                hand.held_prop_anchor = prop.centroid
                props.append(prop)
        return props

    def _find_in_grip(self, frame_bgr: np.ndarray, hand: TrackedHand) -> HeldProp | None:
        x0, y0, x1, y1 = hand.grip_roi
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None

        roi = frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return None

        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        # Broad skin ellipse in YCrCb; invert to isolate non-skin (held props).
        skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        non_skin = cv2.bitwise_not(skin)

        # Keep only interior of hand hull so background does not count as a prop.
        hull_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        pts = []
        for lm in hand.landmarks:
            px = int(lm.x) - x0
            py = int(lm.y) - y0
            if 0 <= px < roi.shape[1] and 0 <= py < roi.shape[0]:
                pts.append([px, py])
        if len(pts) < 5:
            return None
        hull = cv2.convexHull(np.array(pts, dtype=np.int32))
        cv2.fillConvexPoly(hull_mask, hull, 255)
        non_skin = cv2.bitwise_and(non_skin, hull_mask)

        non_skin = cv2.morphologyEx(
            non_skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1
        )
        non_skin = cv2.morphologyEx(
            non_skin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1
        )

        contours, _ = cv2.findContours(non_skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        best = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(best))
        if area < self.min_area:
            return None

        m = cv2.moments(best)
        if m["m00"] <= 1e-3:
            return None
        cx = m["m10"] / m["m00"] + x0
        cy = m["m01"] / m["m00"] + y0
        bx, by, bw, bh = cv2.boundingRect(best)
        return HeldProp(
            hand_label=hand.handedness,
            centroid=(cx, cy),
            area=area,
            bbox=(x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh),
        )
