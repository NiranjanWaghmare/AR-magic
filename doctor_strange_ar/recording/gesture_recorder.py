"""Record labeled hand-landmark sequences for future gesture training."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from doctor_strange_ar import config
from doctor_strange_ar.tracking.hands import TrackedHand


@dataclass
class GestureRecorder:
    """
    In-app / CLI recorder.

    Flow
    ----
    1. start()           — begin buffering landmark frames
    2. push(hands, t)    — append each frame while recording
    3. stop_and_save(label) — write JSON (+ optional .npz) under data/gestures/
    """

    out_dir: Path = field(default_factory=lambda: config.GESTURE_DATA_DIR)
    recording: bool = False
    label_draft: str = ""
    awaiting_label: bool = False
    _frames: list[dict] = field(default_factory=list)
    _t0: float = 0.0
    last_saved: Path | None = None
    status: str = "REC idle — press M to record"

    def start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._frames = []
        self._t0 = time.perf_counter()
        self.recording = True
        self.awaiting_label = False
        self.label_draft = ""
        self.status = "RECORDING… press M to stop"
        print(self.status)

    def cancel(self) -> None:
        self.recording = False
        self.awaiting_label = False
        self._frames = []
        self.label_draft = ""
        self.status = "REC cancelled"
        print(self.status)

    def push(self, hands: list[TrackedHand], timestamp: float | None = None) -> None:
        if not self.recording:
            return
        t = time.perf_counter() - self._t0 if timestamp is None else timestamp
        hand_payload = []
        for hand in hands:
            hand_payload.append(
                {
                    "handedness": hand.handedness,
                    "score": hand.score,
                    "pinch_gap": hand.pinch_gap,
                    "twist_angle": hand.twist_angle,
                    "palm_center": list(hand.palm_center),
                    "landmarks": [
                        {"x": lm.x, "y": lm.y, "z": lm.z, "visibility": lm.visibility}
                        for lm in hand.landmarks
                    ],
                }
            )
        self._frames.append({"t": t, "hands": hand_payload})

    def stop_for_label(self) -> None:
        """Stop buffering and wait for the user to type a label."""
        self.recording = False
        if not self._frames:
            self.status = "REC empty — nothing saved"
            print(self.status)
            return
        self.awaiting_label = True
        self.label_draft = ""
        self.status = f"Type label ({len(self._frames)} frames), Enter=save Esc=cancel"
        print(self.status)

    def handle_label_key(self, key: int) -> bool:
        """
        Handle key while awaiting_label.
        Returns True if the key was consumed.
        """
        if not self.awaiting_label:
            return False
        if key in (27,):  # Esc
            self.cancel()
            return True
        if key in (13, 10):  # Enter
            label = self.label_draft.strip() or "unlabeled"
            self.save(label)
            return True
        if key in (8, 127):  # backspace
            self.label_draft = self.label_draft[:-1]
            self.status = f"Label: {self.label_draft}_"
            return True
        # Printable ASCII
        if 32 <= key <= 126:
            ch = chr(key)
            # allow letters, digits, space, underscore, dash
            if ch.isalnum() or ch in (" ", "_", "-", "/"):
                self.label_draft += ch
                self.status = f"Label: {self.label_draft}_"
            return True
        return False

    def toggle(self) -> None:
        if self.awaiting_label:
            return
        if self.recording:
            self.stop_for_label()
        else:
            self.start()

    def save(self, label: str) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label.strip())[:64]
        safe = safe or "unlabeled"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        uid = uuid.uuid4().hex[:8]
        base = self.out_dir / f"{safe}_{stamp}_{uid}"

        payload = {
            "label": label.strip(),
            "created_utc": stamp,
            "num_frames": len(self._frames),
            "duration_s": self._frames[-1]["t"] if self._frames else 0.0,
            "format": "doctor_strange_ar.gesture_v1",
            "frames": self._frames,
        }
        json_path = base.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        # Compact numpy companion: (T, hands<=2, 21, 3) padded
        arr = self._to_numpy()
        npz_path = base.with_suffix(".npz")
        np.savez_compressed(npz_path, landmarks=arr, label=np.array(label.strip()))

        self.last_saved = json_path
        self.awaiting_label = False
        self.recording = False
        self._frames = []
        self.label_draft = ""
        self.status = f"Saved {json_path.name}"
        print(f"Gesture sample saved → {json_path} (+ {npz_path.name})")
        return json_path

    def _to_numpy(self) -> np.ndarray:
        """Shape (T, 2, 21, 3) float32 — missing hands are zeros."""
        t_count = len(self._frames)
        out = np.zeros((t_count, 2, 21, 3), dtype=np.float32)
        for i, fr in enumerate(self._frames):
            for hi, hand in enumerate(fr["hands"][:2]):
                for li, lm in enumerate(hand["landmarks"][:21]):
                    out[i, hi, li] = (lm["x"], lm["y"], lm["z"])
        return out
