"""Green time-gem mandala + rolling frame buffer rewind."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field

import cv2
import numpy as np

from doctor_strange_ar import config
from doctor_strange_ar.rendering.overlay import OverlayCompositor
from doctor_strange_ar.rendering.particles import EmberSystem
from doctor_strange_ar.rendering.runes import RuneRenderer
from doctor_strange_ar.tracking.hands import TrackedHand


@dataclass
class TimeGemEffect:
    """
    Eye-of-Agamotto aura + ~10s rewind.

    IMPORTANT: Only motion that occurred inside the rolling buffer window can
    be rewound. Objects that moved before the buffer (or never appeared in it)
    will not reverse — e.g. a bottle only rewinds through poses captured in
    the last ~10 seconds of frames.
    """

    buffer_seconds: float = config.REWIND_SECONDS
    fps_estimate: float = config.TARGET_FPS
    runes: RuneRenderer = field(default_factory=lambda: RuneRenderer(seed=9))
    embers: EmberSystem = field(default_factory=lambda: EmberSystem(max_particles=320))
    compositor: OverlayCompositor = field(default_factory=OverlayCompositor)

    _frames: collections.deque = field(default_factory=collections.deque, init=False, repr=False)
    _rewinding: bool = field(default=False, init=False)
    _rewind_frames: list[np.ndarray] = field(default_factory=list, init=False)
    _rewind_index: int = field(default=0, init=False)
    _prev_twist: dict[str, float] = field(default_factory=dict, init=False)
    _twist_speed: float = field(default=0.0, init=False)
    _emit_accum: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        maxlen = max(30, int(self.buffer_seconds * self.fps_estimate))
        self._frames = collections.deque(maxlen=maxlen)

    @property
    def is_rewinding(self) -> bool:
        return self._rewinding

    @property
    def buffer_len(self) -> int:
        return len(self._frames)

    def trigger_rewind(self) -> bool:
        """Start playing the rolling buffer backward. Returns False if empty."""
        if len(self._frames) < 2:
            return False
        # Newest → oldest for reverse playback of recent history
        self._rewind_frames = list(reversed(self._frames))
        self._rewind_index = 0
        self._rewinding = True
        return True

    def cancel_rewind(self) -> None:
        self._rewinding = False
        self._rewind_frames = []
        self._rewind_index = 0

    def push_frame(self, frame_bgr: np.ndarray) -> None:
        """Record a clean (pre-VFX or post) frame into the rolling buffer."""
        if not self._rewinding:
            self._frames.append(frame_bgr.copy())

    def apply(
        self,
        frame_bgr: np.ndarray,
        hands: list[TrackedHand],
        t: float,
        dt: float,
    ) -> np.ndarray:
        # Update twist speed from wrist→middle angle deltas
        speeds = []
        for hand in hands:
            key = hand.handedness
            prev = self._prev_twist.get(key)
            ang = hand.twist_angle
            if prev is not None:
                d = ang - prev
                # wrap
                d = (d + np.pi) % (2 * np.pi) - np.pi
                speeds.append(abs(d) / max(dt, 1e-3))
            self._prev_twist[key] = ang
        if speeds:
            self._twist_speed = 0.75 * self._twist_speed + 0.25 * float(np.mean(speeds))
        else:
            self._twist_speed *= 0.9

        if self._rewinding:
            return self._play_rewind(frame_bgr, hands, t, dt)

        out = frame_bgr
        h, w = out.shape[:2]
        self._emit_accum += dt
        particle_speed = 0.6 + min(4.0, self._twist_speed) * 0.85

        for hand in hands:
            cx, cy = hand.palm_center
            if hand.held_prop_anchor is not None:
                # Time aura can cling to a held object (bottle, etc.)
                cx, cy = hand.held_prop_anchor
            i_mcp = hand.landmarks[config.INDEX_MCP]
            p_mcp = hand.landmarks[config.PINKY_MCP]
            span = float(np.hypot(i_mcp.x - p_mcp.x, i_mcp.y - p_mcp.y))
            radius = max(60.0, span * 1.5)
            depth = hand.landmarks[config.MIDDLE_MCP].z

            overlay = self.runes.render_time_mandala(
                w,
                h,
                (cx, cy),
                radius,
                depth=depth,
                t=t,
                twist_speed=self._twist_speed,
            )
            out = self.compositor.blit_bgra(out, overlay, (cx, cy), radius, depth)
            out = self.compositor.emissive_bloom(out, overlay, amount=0.55)

            if self._emit_accum > 0.04:
                self.embers.emit_ring(
                    (cx, cy),
                    radius * 0.95,
                    count=8,
                    t=t,
                    palette="green",
                    speed=particle_speed,
                )

        if self._emit_accum > 0.04:
            self._emit_accum = 0.0
        self.embers.step(dt * particle_speed)
        return self.embers.draw(out)

    def _play_rewind(
        self,
        live_frame: np.ndarray,
        hands: list[TrackedHand],
        t: float,
        dt: float,
    ) -> np.ndarray:
        if self._rewind_index >= len(self._rewind_frames):
            self.cancel_rewind()
            return live_frame

        frame = self._rewind_frames[self._rewind_index].copy()
        self._rewind_index += max(1, int(round(config.REWIND_PLAYBACK_FPS * dt * 1.15)))

        # Keep green mandala over the rewinding image for readability
        h, w = frame.shape[:2]
        if hands:
            hand = hands[0]
            cx, cy = hand.palm_center
            radius = 90.0
            overlay = self.runes.render_time_mandala(
                w, h, (cx, cy), radius, depth=0.0, t=t * 2.0, twist_speed=3.0
            )
            frame = self.compositor.blit_bgra(frame, overlay, (cx, cy), radius, 0.0)

        # HUD note
        remaining = max(0, len(self._rewind_frames) - self._rewind_index)
        cv2.putText(
            frame,
            f"REWIND {remaining}f (buffer only)",
            (24, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (80, 255, 120),
            2,
            cv2.LINE_AA,
        )
        return frame
