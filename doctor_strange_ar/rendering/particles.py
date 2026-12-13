"""Ember / chronal particle systems for MCU-style energy."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    color: tuple[int, int, int]  # BGR
    kind: str = "ember"


@dataclass
class EmberSystem:
    max_particles: int = 400
    particles: list[Particle] = field(default_factory=list)
    rng: random.Random = field(default_factory=lambda: random.Random(7))

    def emit_ring(
        self,
        center: tuple[float, float],
        radius: float,
        count: int,
        t: float,
        palette: str = "gold",
        speed: float = 1.0,
    ) -> None:
        cx, cy = center
        for i in range(count):
            if len(self.particles) >= self.max_particles:
                self.particles.pop(0)
            ang = self.rng.random() * math.tau
            jitter = radius * (0.85 + 0.3 * self.rng.random())
            x = cx + math.cos(ang) * jitter
            y = cy + math.sin(ang) * jitter
            tangential = 40.0 * speed
            radial = self.rng.uniform(-25, 55) * speed
            vx = math.cos(ang) * radial - math.sin(ang) * tangential * 0.15
            vy = math.sin(ang) * radial + math.cos(ang) * tangential * 0.15 - 20
            life = self.rng.uniform(0.35, 1.1)
            if palette == "green":
                color = (
                    int(self.rng.uniform(40, 100)),
                    int(self.rng.uniform(200, 255)),
                    int(self.rng.uniform(60, 140)),
                )
            else:
                # Ember: deep orange → bright gold
                color = (
                    int(self.rng.uniform(10, 60)),
                    int(self.rng.uniform(100, 200)),
                    int(self.rng.uniform(220, 255)),
                )
            self.particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=vx,
                    vy=vy,
                    life=life,
                    max_life=life,
                    size=self.rng.uniform(1.5, 4.5),
                    color=color,
                    kind="ember" if palette == "gold" else "chronal",
                )
            )

    def emit_arc_embers(
        self,
        center: tuple[float, float],
        radius: float,
        count: int = 8,
        speed: float = 1.0,
    ) -> None:
        self.emit_ring(center, radius, count, t=0.0, palette="gold", speed=speed)

    def clear(self) -> None:
        self.particles.clear()

    def step(self, dt: float) -> None:
        alive: list[Particle] = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vy += 35.0 * dt  # slight gravity on embers
            p.vx *= 0.98
            alive.append(p)
        self.particles = alive

    def draw(self, frame_bgr: np.ndarray, blend: float = 0.65) -> np.ndarray:
        if not self.particles:
            return frame_bgr
        overlay = frame_bgr.copy()
        for p in self.particles:
            a = max(0.0, p.life / p.max_life)
            r = max(1, int(p.size * (0.8 + 1.2 * a)))
            # Brighter gold/amber particles (keep chronal green only for time gem)
            if p.kind == "ember":
                color = tuple(int(min(255, c * (0.55 + 0.7 * a))) for c in p.color)
                core = (40, 200, 255)  # hot amber core (BGR)
            else:
                color = tuple(int(c * (0.4 + 0.6 * a)) for c in p.color)
                core = (200, 255, 200)
            cv2.circle(overlay, (int(p.x), int(p.y)), r, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(
                overlay,
                (int(p.x), int(p.y)),
                max(1, r // 2),
                core,
                -1,
                lineType=cv2.LINE_AA,
            )
        b = float(np.clip(blend, 0.0, 1.0))
        return cv2.addWeighted(overlay, b, frame_bgr, 1.0 - b, 0)
