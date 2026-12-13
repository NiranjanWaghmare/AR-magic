"""Clap detector — audio spike + optional visual two-hand clap."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from doctor_strange_ar.tracking.hands import TrackedHand


@dataclass
class ClapDetector:
    """
    Toggle sessions with a clap.

    Primary: short loud transient on the default microphone.
    Fallback: both hands slam together then separate (visual).
    """

    sample_rate: int = 16000
    block_size: int = 512
    energy_threshold: float = 0.045  # RMS of float32 block
    relative_spike: float = 4.5  # vs recent baseline
    cooldown_s: float = 0.85
    visual_close_px: float = 70.0
    visual_open_px: float = 140.0

    _stream: object | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _pending_claps: int = field(default=0, init=False)
    _last_clap_at: float = field(default=0.0, init=False)
    _baseline: float = field(default=0.005, init=False)
    _audio_ok: bool = field(default=False, init=False)
    _recent_energy: deque = field(default_factory=lambda: deque(maxlen=40), init=False)
    _visual_was_close: bool = field(default=False, init=False)
    status: str = field(default="mic: starting…", init=False)

    def start(self) -> None:
        try:
            import sounddevice as sd

            def _callback(indata, frames, time_info, status) -> None:  # noqa: ARG001
                try:
                    mono = indata[:, 0] if indata.ndim > 1 else indata
                    energy = float(np.sqrt(np.mean(np.square(mono.astype(np.float64)))))
                    self._on_energy(energy)
                except Exception:
                    pass

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=self.block_size,
                dtype="float32",
                callback=_callback,
            )
            self._stream.start()
            self._audio_ok = True
            self.status = "mic: listening for claps"
            print("Clap detector: microphone armed")
        except Exception as exc:
            self._audio_ok = False
            self.status = f"mic unavailable ({exc}) — use visual clap"
            print(f"Clap detector: audio unavailable ({exc}); visual clap only")

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _on_energy(self, energy: float) -> None:
        self._recent_energy.append(energy)
        if len(self._recent_energy) >= 8:
            base = float(np.median(list(self._recent_energy)[:-1]))
            self._baseline = max(0.002, 0.9 * self._baseline + 0.1 * base)
        now = time.perf_counter()
        if now - self._last_clap_at < self.cooldown_s:
            return
        spiked = energy >= self.energy_threshold and energy >= self._baseline * self.relative_spike
        if spiked:
            with self._lock:
                self._pending_claps += 1
            self._last_clap_at = now

    def poll(self) -> bool:
        """Return True once per detected clap (audio queue)."""
        with self._lock:
            if self._pending_claps > 0:
                self._pending_claps -= 1
                return True
        return False

    def update_visual(self, hands: list[TrackedHand]) -> bool:
        """
        Visual clap: two hands get very close then open again quickly.
        Only used as fallback / supplement; respects cooldown.
        """
        now = time.perf_counter()
        if now - self._last_clap_at < self.cooldown_s:
            return False
        if len(hands) < 2:
            self._visual_was_close = False
            return False
        a, b = hands[0], hands[1]
        d = math.hypot(
            a.palm_center[0] - b.palm_center[0],
            a.palm_center[1] - b.palm_center[1],
        )
        if d < self.visual_close_px:
            self._visual_was_close = True
            return False
        if self._visual_was_close and d > self.visual_open_px:
            self._visual_was_close = False
            self._last_clap_at = now
            return True
        return False
