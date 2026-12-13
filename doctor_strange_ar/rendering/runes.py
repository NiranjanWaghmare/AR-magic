"""MCU-authentic mystical rune / Sanskrit glyph vector drawing via Cairo."""

from __future__ import annotations

import math
import random
from typing import Sequence

import cairo
import numpy as np

from doctor_strange_ar import config


def _surface_to_bgra(surface: cairo.ImageSurface) -> np.ndarray:
    """Cairo ARGB32 (native endian) → BGRA uint8 HxWx4."""
    buf = surface.get_data()
    h, w = surface.get_height(), surface.get_width()
    # On little-endian macOS, ARGB32 is stored as BGRA in memory.
    arr = np.ndarray(shape=(h, w, 4), dtype=np.uint8, buffer=buf).copy()
    return arr


class RuneRenderer:
    """Draws sling-ring arcs, shields, mandalas, and Sanskrit-style glyphs."""

    def __init__(self, seed: int = 13) -> None:
        self.rng = random.Random(seed)
        self.glyphs = config.RUNE_GLYPHS

    def blank(self, width: int, height: int) -> tuple[cairo.ImageSurface, cairo.Context]:
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        ctx = cairo.Context(surface)
        ctx.set_operator(cairo.OPERATOR_CLEAR)
        ctx.paint()
        ctx.set_operator(cairo.OPERATOR_OVER)
        return surface, ctx

    def render_spell_arc(
        self,
        width: int,
        height: int,
        center: tuple[float, float],
        radius: float,
        depth: float,
        t: float,
        rotation: float = 0.0,
    ) -> np.ndarray:
        """Full-frame sling ring (compat). Prefer render_spell_arc_tile for speed."""
        return self._draw_sling_ring_mandala(
            width, height, center, radius, depth, t, rotation
        )

    def render_spell_arc_tile(
        self, radius: float, depth: float, t: float, rotation: float = 0.0
    ) -> np.ndarray:
        """Local-tile sling ring (~2.35×radius) — same look budget as the palm shield."""
        size = max(96, int(radius * 2.35))
        if size % 2:
            size += 1
        return self._draw_sling_ring_mandala(
            size, size, (size * 0.5, size * 0.5), radius, depth, t, rotation
        )

    def _draw_sling_ring_mandala(
        self,
        width: int,
        height: int,
        center: tuple[float, float],
        radius: float,
        depth: float,
        t: float,
        rotation: float = 0.0,
    ) -> np.ndarray:
        """
        MCU sling-ring parity with palm shield: luminous white-yellow cores,
        soft yellow glow, layered mandala + runes, orange-gold palette.
        """
        surface, ctx = self.blank(width, height)
        cx, cy = center
        intensity = float(np.clip(1.15 - depth * 4.0, 0.55, 1.4))
        spin_a = rotation + t * 1.15
        spin_b = rotation - t * 1.55
        spin_c = rotation + t * 0.7

        # Soft orange-gold wash (annulus energy, not a solid disc)
        ctx.set_source_rgba(1.0, 0.42, 0.05, 0.12 * intensity)
        ctx.arc(cx, cy, radius * 1.02, 0, math.tau)
        ctx.fill()
        ctx.set_operator(cairo.OPERATOR_DEST_OUT)
        ctx.set_source_rgba(0, 0, 0, 1)
        ctx.arc(cx, cy, radius * 0.38, 0, math.tau)
        ctx.fill()
        ctx.set_operator(cairo.OPERATOR_OVER)

        ctx.set_source_rgba(1.0, 0.72, 0.18, 0.08 * intensity)
        ctx.arc(cx, cy, radius * 0.72, 0, math.tau)
        ctx.fill()
        ctx.set_operator(cairo.OPERATOR_DEST_OUT)
        ctx.set_source_rgba(0, 0, 0, 1)
        ctx.arc(cx, cy, radius * 0.42, 0, math.tau)
        ctx.fill()
        ctx.set_operator(cairo.OPERATOR_OVER)

        # Outer rim + nested rings
        self._glow_circle(ctx, cx, cy, radius * 1.02, 0.6 * intensity, thickness=3.4)
        self._glow_circle(ctx, cx, cy, radius * 0.985, 0.45 * intensity, thickness=1.8)
        ring_scales = (0.92, 0.80, 0.68, 0.56, 0.46)
        for i, sc in enumerate(ring_scales):
            thick = 2.5 if i % 2 == 0 else 1.55
            self._glow_circle(
                ctx, cx, cy, radius * sc, (0.4 + 0.05 * i) * intensity, thickness=thick
            )

        # Lattice geometry (matches shield language)
        self._rotated_poly_ring(
            ctx, cx, cy, radius * 0.86, sides=4, rot=spin_a, intensity=intensity
        )
        self._rotated_poly_ring(
            ctx, cx, cy, radius * 0.86, sides=4, rot=spin_a + math.pi / 4, intensity=intensity * 0.9
        )
        self._rotated_poly_ring(
            ctx, cx, cy, radius * 0.62, sides=8, rot=spin_b, intensity=intensity
        )
        self._rotated_poly_ring(
            ctx, cx, cy, radius * 0.48, sides=6, rot=spin_a * 1.25, intensity=intensity * 0.95
        )

        self._mandala_petals(
            ctx, cx, cy, radius * 0.70, radius * 0.92, petals=14, rot=spin_a, intensity=intensity
        )
        self._mandala_petals(
            ctx, cx, cy, radius * 0.50, radius * 0.66, petals=10, rot=spin_b, intensity=intensity
        )

        self._mandala_spokes(
            ctx, cx, cy, radius * 0.94, spokes=16, t=t, gold=True, intensity=intensity
        )

        # Counter-rotating rune bands
        self._rune_ring(
            ctx, cx, cy, radius * 0.96, count=18, t=t, rotation=spin_a, scale=0.68, gold=True
        )
        self._rune_ring(
            ctx, cx, cy, radius * 0.74, count=14, t=-t, rotation=spin_b, scale=0.55, gold=True
        )
        self._rune_ring(
            ctx, cx, cy, radius * 0.52, count=10, t=t * 1.2, rotation=spin_c, scale=0.45, gold=True
        )

        # Spark dashes racing the outer rim
        for s in range(16):
            phase = spin_a + s * (math.tau / 16)
            ctx.new_path()
            for i in range(6):
                a = phase + i * 0.03
                x = cx + math.cos(a) * radius * 1.0
                y = cy + math.sin(a) * radius * 1.0
                if i == 0:
                    ctx.move_to(x, y)
                else:
                    ctx.line_to(x, y)
            self._luminous_stroke(ctx, thickness=1.35, intensity=0.85 * intensity, green=False)

        self._inner_sigil(ctx, cx, cy, radius * 0.24, t * 1.5, gold=True)
        self._glow_circle(ctx, cx, cy, radius * 0.18, 0.72 * intensity, thickness=2.0)
        return _surface_to_bgra(surface)

    def render_palm_shield(
        self,
        width: int,
        height: int,
        center: tuple[float, float],
        radius: float,
        depth: float,
        t: float,
    ) -> np.ndarray:
        """Full-frame variant (compat). Prefer render_palm_shield_tile for speed."""
        return self._draw_palm_mandala(width, height, center, radius, depth, t)

    def render_palm_shield_tile(
        self, radius: float, depth: float, t: float
    ) -> np.ndarray:
        """
        Local tile mandala (~2.3×radius). Avoids allocating a full webcam-sized
        Cairo surface every frame — the main FPS bottleneck.
        """
        size = max(96, int(radius * 2.35))
        # Even size helps rotation blits
        if size % 2:
            size += 1
        return self._draw_palm_mandala(size, size, (size * 0.5, size * 0.5), radius, depth, t)

    def _draw_palm_mandala(
        self,
        width: int,
        height: int,
        center: tuple[float, float],
        radius: float,
        depth: float,
        t: float,
    ) -> np.ndarray:
        """
        MCU Tao Mandala: concentric rings, lattice, petals, counter-rotating runes.
        """
        surface, ctx = self.blank(width, height)
        cx, cy = center
        intensity = float(np.clip(1.1 - depth * 4.0, 0.55, 1.35))
        spin_a = t * 0.55
        spin_b = -t * 0.85

        ctx.set_source_rgba(1.0, 0.45, 0.05, 0.10 * intensity)
        ctx.arc(cx, cy, radius * 0.98, 0, math.tau)
        ctx.fill()
        ctx.set_source_rgba(1.0, 0.7, 0.15, 0.07 * intensity)
        ctx.arc(cx, cy, radius * 0.55, 0, math.tau)
        ctx.fill()

        self._glow_circle(ctx, cx, cy, radius * 1.0, 0.55 * intensity, thickness=3.2)
        self._glow_circle(ctx, cx, cy, radius * 0.965, 0.4 * intensity, thickness=1.6)

        ring_scales = (0.90, 0.78, 0.66, 0.54, 0.42, 0.30)
        for i, sc in enumerate(ring_scales):
            thick = 2.4 if i % 2 == 0 else 1.5
            self._glow_circle(
                ctx, cx, cy, radius * sc, (0.38 + 0.04 * i) * intensity, thickness=thick
            )

        self._rotated_poly_ring(
            ctx, cx, cy, radius * 0.82, sides=4, rot=spin_a, intensity=intensity
        )
        self._rotated_poly_ring(
            ctx, cx, cy, radius * 0.82, sides=4, rot=spin_a + math.pi / 4, intensity=intensity * 0.9
        )
        self._rotated_poly_ring(
            ctx, cx, cy, radius * 0.58, sides=8, rot=spin_b, intensity=intensity
        )
        self._rotated_poly_ring(
            ctx, cx, cy, radius * 0.40, sides=6, rot=spin_a * 1.3, intensity=intensity * 0.95
        )

        self._mandala_petals(
            ctx, cx, cy, radius * 0.72, radius * 0.88, petals=12, rot=spin_a, intensity=intensity
        )
        self._mandala_petals(
            ctx, cx, cy, radius * 0.48, radius * 0.62, petals=8, rot=spin_b, intensity=intensity
        )

        self._mandala_spokes(
            ctx, cx, cy, radius * 0.92, spokes=16, t=t, gold=True, intensity=intensity
        )

        self._rune_ring(
            ctx, cx, cy, radius * 0.94, count=20, t=t, rotation=spin_a, scale=0.72, gold=True
        )
        self._rune_ring(
            ctx, cx, cy, radius * 0.70, count=14, t=-t, rotation=spin_b, scale=0.58, gold=True
        )
        self._rune_ring(
            ctx, cx, cy, radius * 0.48, count=10, t=t * 1.2, rotation=spin_a * 1.5, scale=0.48, gold=True
        )

        self._inner_sigil(ctx, cx, cy, radius * 0.22, t * 1.4, gold=True)
        self._glow_circle(ctx, cx, cy, radius * 0.16, 0.7 * intensity, thickness=2.0)
        return _surface_to_bgra(surface)

    def render_portal_border(
        self,
        width: int,
        height: int,
        center: tuple[float, float],
        axes: tuple[float, float],
        t: float,
        depth: float,
    ) -> np.ndarray:
        """
        MCU sling-ring from scratch: dense concentric ring bands with runic
        fill BETWEEN rings, petal sigils, and path-traced luminous glow that
        follows each stroke (no star polygons, no generic circular bloom plate).
        """
        surface, ctx = self.blank(width, height)
        cx, cy = center
        rx, ry = axes
        r = max(rx, ry, 8.0)
        intensity = float(np.clip(1.1 - depth * 4.0, 0.55, 1.4))
        spin_a = t * 2.6
        spin_b = -t * 3.4
        spin_c = t * 1.9

        def _ellipse_path(scale: float) -> None:
            ctx.new_path()
            ctx.save()
            ctx.translate(cx, cy)
            ctx.scale(rx / r, ry / r)
            ctx.arc(0, 0, r * scale, 0, math.tau)
            ctx.restore()

        # Band energy wash ONLY between outer and inner aperture (annulus)
        ctx.set_source_rgba(1.0, 0.42, 0.04, 0.14 * intensity)
        _ellipse_path(1.05)
        ctx.fill()
        ctx.set_operator(cairo.OPERATOR_DEST_OUT)
        ctx.set_source_rgba(0, 0, 0, 1)
        _ellipse_path(0.70)
        ctx.fill()
        ctx.set_operator(cairo.OPERATOR_OVER)

        # Concentric rings of varying thickness (outer → inner aperture)
        ring_specs = (
            (1.04, 3.8),
            (1.00, 2.2),
            (0.96, 2.8),
            (0.92, 1.6),
            (0.88, 2.5),
            (0.84, 1.5),
            (0.80, 2.2),
            (0.76, 1.4),
            (0.72, 3.2),  # bright inner lip
        )
        for i, (sc, th) in enumerate(ring_specs):
            wobble = 1.0 + 0.008 * math.sin(t * 6.0 + i * 0.9)
            _ellipse_path(sc * wobble)
            self._luminous_stroke(
                ctx,
                thickness=th,
                intensity=(0.72 + 0.04 * (i % 3)) * intensity,
                green=False,
            )

        # Runic inscriptions filling BETWEEN ring bands (not only on the strokes)
        band_radii = (0.98, 0.90, 0.84, 0.78)
        for bi, br in enumerate(band_radii):
            rot = spin_a if bi % 2 == 0 else spin_b
            count = 20 - bi * 2
            self._rune_band_fill(
                ctx,
                cx,
                cy,
                rx * br,
                ry * br,
                count=count,
                rotation=rot,
                scale=0.55 + 0.05 * bi,
                intensity=intensity,
            )

        # Sacred-geometry petals / arc segments (no star polygons)
        self._mandala_petals(
            ctx, cx, cy, r * 0.78, r * 0.96, petals=18, rot=spin_a, intensity=intensity
        )
        self._mandala_petals(
            ctx, cx, cy, r * 0.72, r * 0.86, petals=14, rot=spin_b, intensity=intensity * 0.92
        )
        # Small radial ticks between petals for density
        for i in range(36):
            a = spin_c + i * (math.tau / 36)
            r0, r1 = r * 0.86, r * 0.94
            ctx.new_path()
            ctx.move_to(cx + math.cos(a) * rx / r * r0, cy + math.sin(a) * ry / r * r0)
            ctx.line_to(cx + math.cos(a) * rx / r * r1, cy + math.sin(a) * ry / r * r1)
            self._luminous_stroke(ctx, thickness=1.0, intensity=0.55 * intensity, green=False)

        # Short spark dashes racing along the outer ring path
        for s in range(20):
            phase = spin_a + s * (math.tau / 20)
            ctx.new_path()
            for i in range(7):
                a = phase + i * 0.028
                x = cx + math.cos(a) * rx * 1.01
                y = cy + math.sin(a) * ry * 1.01
                if i == 0:
                    ctx.move_to(x, y)
                else:
                    ctx.line_to(x, y)
            self._luminous_stroke(ctx, thickness=1.4, intensity=0.8 * intensity, green=False)

        return _surface_to_bgra(surface)

    def _rune_band_fill(
        self,
        ctx: cairo.Context,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        count: int,
        rotation: float,
        scale: float,
        intensity: float,
    ) -> None:
        """Place glyphs along an elliptical band BETWEEN concentric rings."""
        for i in range(count):
            ang = rotation + (i / count) * math.tau
            gx = cx + math.cos(ang) * rx
            gy = cy + math.sin(ang) * ry
            glyph = self.glyphs[(i * 7 + 3) % len(self.glyphs)]
            # Slightly brighter alpha via gold draw + underglow already in _draw_glyph
            self._draw_glyph(ctx, glyph, gx, gy, ang + math.pi / 2, 10 * scale, gold=True)
            # Tiny tick under each glyph for energy texture density
            ctx.new_path()
            ctx.move_to(gx - 3, gy)
            ctx.line_to(gx + 3, gy)
            self._luminous_stroke(ctx, thickness=0.9, intensity=0.4 * intensity, green=False)

    def render_time_mandala(
        self,
        width: int,
        height: int,
        center: tuple[float, float],
        radius: float,
        depth: float,
        t: float,
        twist_speed: float,
    ) -> np.ndarray:
        """Green Eye-of-Agamotto style rotating mandala."""
        surface, ctx = self.blank(width, height)
        cx, cy = center
        intensity = float(np.clip(1.1 - depth * 4.0, 0.5, 1.35))
        spin = t * (0.8 + twist_speed * 2.5)

        ctx.set_source_rgba(0.2, 0.95, 0.35, 0.14 * intensity)
        ctx.arc(cx, cy, radius, 0, math.tau)
        ctx.fill()

        for i, scale in enumerate((1.0, 0.78, 0.55, 0.32)):
            self._glow_circle(
                ctx,
                cx,
                cy,
                radius * scale,
                alpha=0.28 * intensity,
                thickness=2.0 + i * 0.5,
                green=True,
            )
            self._rune_ring(
                ctx,
                cx,
                cy,
                radius * scale,
                count=9 + i * 2,
                t=spin * (1 if i % 2 == 0 else -1),
                rotation=spin * (0.5 if i % 2 == 0 else -0.7),
                scale=0.5 + 0.1 * i,
                gold=False,
            )

        self._mandala_spokes(
            ctx, cx, cy, radius * 0.9, spokes=18, t=spin, gold=False, intensity=intensity
        )
        # Inner chronal sigil
        self._inner_sigil(ctx, cx, cy, radius * 0.2, spin * 1.5, gold=False)
        return _surface_to_bgra(surface)

    # --- primitives -----------------------------------------------------

    def _rotated_poly_ring(
        self,
        ctx: cairo.Context,
        cx: float,
        cy: float,
        radius: float,
        sides: int,
        rot: float,
        intensity: float,
    ) -> None:
        """Nested regular polygon — film Tao Mandala lattice piece."""
        ctx.new_path()
        for i in range(sides + 1):
            a = rot + (i % sides) * (math.tau / sides)
            x = cx + math.cos(a) * radius
            y = cy + math.sin(a) * radius
            if i == 0:
                ctx.move_to(x, y)
            else:
                ctx.line_to(x, y)
        ctx.close_path()
        self._luminous_stroke(ctx, thickness=1.8, intensity=0.95 * intensity, green=False)

    def _mandala_petals(
        self,
        ctx: cairo.Context,
        cx: float,
        cy: float,
        r_inner: float,
        r_outer: float,
        petals: int,
        rot: float,
        intensity: float,
    ) -> None:
        """Segmented petal arcs between concentric rings (MCU geometry chunks)."""
        step = math.tau / petals
        for i in range(petals):
            a0 = rot + i * step
            a1 = a0 + step * 0.72
            # Outer arc
            ctx.new_path()
            ctx.arc(cx, cy, r_outer, a0, a1)
            self._luminous_stroke(ctx, thickness=1.4, intensity=0.85 * intensity, green=False)
            # Radial connectors at arc ends
            for a in (a0, a1):
                ctx.new_path()
                ctx.move_to(cx + math.cos(a) * r_inner, cy + math.sin(a) * r_inner)
                ctx.line_to(cx + math.cos(a) * r_outer, cy + math.sin(a) * r_outer)
                self._luminous_stroke(ctx, thickness=1.2, intensity=0.8 * intensity, green=False)

    def _luminous_stroke(
        self,
        ctx: cairo.Context,
        thickness: float,
        intensity: float = 1.0,
        green: bool = False,
    ) -> None:
        """Stroke current path: soft yellow halo → gold → bright white-yellow core."""
        path = ctx.copy_path()
        if green:
            layers = (
                (thickness * 3.2, (0.15, 0.85, 0.3, 0.28 * intensity)),
                (thickness * 1.6, (0.35, 1.0, 0.45, 0.55 * intensity)),
                (thickness * 0.7, (0.85, 1.0, 0.9, 0.95 * intensity)),
            )
        else:
            layers = (
                (thickness * 3.4, (1.0, 0.78, 0.12, 0.32 * intensity)),
                (thickness * 1.7, (1.0, 0.92, 0.35, 0.75 * intensity)),
                (thickness * 0.75, (1.0, 1.0, 0.92, 0.98 * intensity)),
            )
        for width, rgba in layers:
            ctx.new_path()
            ctx.append_path(path)
            ctx.set_line_width(width)
            ctx.set_source_rgba(*rgba)
            ctx.stroke()

    def _glow_circle(
        self,
        ctx: cairo.Context,
        cx: float,
        cy: float,
        r: float,
        alpha: float,
        thickness: float = 2.0,
        green: bool = False,
    ) -> None:
        ctx.new_path()
        ctx.arc(cx, cy, r, 0, math.tau)
        self._luminous_stroke(
            ctx, thickness, intensity=max(0.5, alpha * 2.4), green=green
        )

    def _glow_ellipse(
        self,
        ctx: cairo.Context,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        alpha: float,
        thickness: float,
    ) -> None:
        ctx.save()
        ctx.translate(cx, cy)
        ctx.scale(rx, ry)
        ctx.set_source_rgba(1.0, 0.7, 0.12, alpha)
        ctx.set_line_width(thickness / max(rx, ry))
        ctx.arc(0, 0, 1.0, 0, math.tau)
        ctx.stroke()
        ctx.restore()

    def _rune_ring(
        self,
        ctx: cairo.Context,
        cx: float,
        cy: float,
        r: float,
        count: int,
        t: float,
        rotation: float,
        scale: float,
        gold: bool,
    ) -> None:
        for i in range(count):
            ang = rotation + (i / count) * math.tau + 0.15 * math.sin(t + i)
            gx = cx + math.cos(ang) * r
            gy = cy + math.sin(ang) * r
            glyph = self.glyphs[(i * 7 + int(t * 3)) % len(self.glyphs)]
            self._draw_glyph(ctx, glyph, gx, gy, ang + math.pi / 2, 11 * scale, gold)

    def _rune_ellipse(
        self,
        ctx: cairo.Context,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        count: int,
        t: float,
        gold: bool,
    ) -> None:
        for i in range(count):
            ang = (i / count) * math.tau + t * 0.6
            gx = cx + math.cos(ang) * rx
            gy = cy + math.sin(ang) * ry
            glyph = self.glyphs[(i * 5 + 3) % len(self.glyphs)]
            self._draw_glyph(ctx, glyph, gx, gy, ang + math.pi / 2, 12, gold)

    def _draw_glyph(
        self,
        ctx: cairo.Context,
        glyph: str,
        x: float,
        y: float,
        angle: float,
        size: float,
        gold: bool,
    ) -> None:
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(angle)
        if gold:
            ctx.set_source_rgba(1.0, 0.85, 0.25, 0.9)
        else:
            ctx.set_source_rgba(0.45, 1.0, 0.55, 0.9)
        ctx.select_font_face("Devanagari MT", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(size)
        # Fallback metrics if font missing — still draws something glyph-like
        try:
            ext = ctx.text_extents(glyph)
            ctx.move_to(-ext.width / 2, ext.height / 2)
            ctx.show_text(glyph)
        except Exception:
            self._stroke_sigil_mark(ctx, size, gold)
        # Under-glow stroke for filmic edge
        if gold:
            ctx.set_source_rgba(1.0, 0.4, 0.05, 0.35)
        else:
            ctx.set_source_rgba(0.1, 0.7, 0.25, 0.35)
        ctx.set_font_size(size * 1.05)
        try:
            ext = ctx.text_extents(glyph)
            ctx.move_to(-ext.width / 2, ext.height / 2)
            ctx.show_text(glyph)
        except Exception:
            pass
        ctx.restore()

    def _stroke_sigil_mark(self, ctx: cairo.Context, size: float, gold: bool) -> None:
        """Vector sigil used when Devanagari fonts are unavailable."""
        if gold:
            ctx.set_source_rgba(1.0, 0.8, 0.2, 0.95)
        else:
            ctx.set_source_rgba(0.4, 1.0, 0.5, 0.95)
        ctx.set_line_width(1.4)
        s = size * 0.45
        ctx.move_to(-s, 0)
        ctx.curve_to(-s * 0.2, -s, s * 0.2, s, s, 0)
        ctx.curve_to(s * 0.3, s * 0.8, -s * 0.3, -s * 0.8, -s, 0)
        ctx.stroke()
        ctx.arc(0, -s * 0.2, s * 0.25, 0, math.tau)
        ctx.stroke()

    def _mandala_spokes(
        self,
        ctx: cairo.Context,
        cx: float,
        cy: float,
        radius: float,
        spokes: int,
        t: float,
        gold: bool,
        intensity: float,
    ) -> None:
        for i in range(spokes):
            ang = (i / spokes) * math.tau + t * 0.35
            inner = radius * 0.18
            ctx.new_path()
            ctx.move_to(cx + math.cos(ang) * inner, cy + math.sin(ang) * inner)
            ctx.line_to(cx + math.cos(ang) * radius, cy + math.sin(ang) * radius)
            self._luminous_stroke(
                ctx, thickness=1.35, intensity=0.95 * intensity, green=not gold
            )
            # Arc bridges between spokes
            a0 = ang
            a1 = ang + (math.tau / spokes) * 0.85
            mid_r = radius * (0.55 + 0.08 * math.sin(t * 2 + i))
            ctx.new_path()
            ctx.arc(cx, cy, mid_r, a0, a1)
            self._luminous_stroke(
                ctx, thickness=1.25, intensity=0.9 * intensity, green=not gold
            )

    def _inner_sigil(
        self, ctx: cairo.Context, cx: float, cy: float, radius: float, t: float, gold: bool
    ) -> None:
        pts = 6
        for ring in (1.0, 0.55):
            ctx.new_path()
            for i in range(pts * 2):
                a = t + i * math.pi / pts
                r = radius * ring * (1.0 if i % 2 == 0 else 0.45)
                x = cx + math.cos(a) * r
                y = cy + math.sin(a) * r
                if i == 0:
                    ctx.move_to(x, y)
                else:
                    ctx.line_to(x, y)
            ctx.close_path()
            self._luminous_stroke(ctx, thickness=1.7, intensity=1.05, green=not gold)
