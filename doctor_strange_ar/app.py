"""Main application loop: capture → track → gestures → effects → render."""

from __future__ import annotations

import math
import time
from enum import Enum, auto

import cv2
import numpy as np

from doctor_strange_ar import config
from doctor_strange_ar.capture import WebcamCapture
from doctor_strange_ar.effects import (
    PalmShieldEffect,
    PinchPlasmaEffect,
    PortalEffect,
    SpellArcEffect,
    TimeGemEffect,
)
from doctor_strange_ar.rendering.face_light import (
    apply_shield_face_light,
    apply_string_cylinder_glow,
)
from doctor_strange_ar.rendering.gesture_guide import GestureGuidePanel
from doctor_strange_ar.rendering.gl_overlay import status_line as gl_status
from doctor_strange_ar.tracking import HandTracker, PropTracker
from doctor_strange_ar.tracking.clap import ClapDetector
from doctor_strange_ar.tracking.face import FaceTracker
from doctor_strange_ar.tracking.gestures import Gesture, GestureController, PinchPlasmaState


class EffectMode(Enum):
    SPELL_ARC = auto()
    SHIELD = auto()
    PORTAL = auto()
    TIME = auto()


MODE_LABELS = {
    EffectMode.SPELL_ARC: "Spell Arc",
    EffectMode.SHIELD: "Palm Shield",
    EffectMode.PORTAL: "Portals L/R",
    EffectMode.TIME: "Time Gem / Rewind",
}

GESTURE_HINT = "clap→open palms=shield | pinch=plasma  (arc/time/portal off)"


def smoke_test(
    camera_index: int = config.CAMERA_INDEX,
    frames: int = 45,
    video_path: str | None = None,
) -> int:
    import traceback
    from pathlib import Path

    print(f"Smoke test: {frames} frames, camera {camera_index}")
    print(gl_status())
    fallback = Path(__file__).resolve().parent.parent / "assets" / "synthetic_webcam.mp4"
    try:
        video = video_path
        try:
            probe = WebcamCapture(index=camera_index, video_path=video)
            probe.open()
            probe.release()
        except RuntimeError as cam_err:
            if video_path:
                raise
            if not fallback.exists():
                raise cam_err
            print(f"Webcam unavailable ({cam_err}); falling back to {fallback}")
            video = str(fallback)

        with (
            WebcamCapture(index=camera_index, video_path=video) as cam,
            HandTracker() as tracker,
            FaceTracker() as face_tracker,
        ):
            print(f"Source: {cam.source_label}")
            props = PropTracker()
            gestures = GestureController()
            spell, shield, portals, time_gem = (
                SpellArcEffect(),
                PalmShieldEffect(),
                PortalEffect(),
                TimeGemEffect(),
            )
            guide = GestureGuidePanel()
            t0 = time.perf_counter()
            prev = t0
            ok_frames = 0
            for i in range(frames):
                frame = cam.read()
                if frame is None:
                    continue
                now = time.perf_counter()
                dt = min(0.1, now - prev)
                prev = now
                t = now - t0
                time_gem.push_frame(frame)
                hands = tracker.process(frame)
                face = face_tracker.process(frame)
                props.update(frame, hands)
                g = gestures.update(hands, dt)
                out = frame
                if g == Gesture.SPELL_RING:
                    out = spell.apply(frame, hands, t, dt)
                elif g == Gesture.OPEN_PALM:
                    out = shield.apply(frame, hands, t, dt)
                elif g == Gesture.DUAL_RINGS:
                    out = portals.apply(frame, hands, t, dt)
                elif g in (Gesture.TIME_FIST, Gesture.REWIND_TWIST):
                    out = time_gem.apply(frame, hands, t, dt)
                out = guide.draw(out, t)
                assert out.shape == frame.shape
                ok_frames += 1
                if i % 10 == 0:
                    print(f"  frame {i}: hands={len(hands)} face={face is not None} g={g.name}")
            print(f"Smoke test OK — {ok_frames}/{frames} via {cam.source_label}")
            return 0 if ok_frames > 0 else 1
    except Exception as exc:
        print(f"Smoke test FAILED: {exc}")
        traceback.print_exc()
        return 1


class DoctorStrangeApp:
    def __init__(self, camera_index: int = config.CAMERA_INDEX) -> None:
        self.camera_index = camera_index
        self.mode: EffectMode | None = None
        self.spell = SpellArcEffect()
        self.shield = PalmShieldEffect()
        self.portals = PortalEffect()
        self.time_gem = TimeGemEffect()
        self.plasma = PinchPlasmaEffect()
        self.guide = GestureGuidePanel()
        self.guide.visible = False  # side gesture guide off
        self.props = PropTracker()
        self.gestures = GestureController()
        self._show_landmarks = False  # hand skeleton / T/I overlay off
        self._running = False
        self._gesture_mode = True
        self._last_rewind_gesture_at = 0.0
        self._key_hold_effect = False
        self._prev_gesture = Gesture.NONE
        self.tracking_active = False  # clap starts; clap stops
        self.clap = ClapDetector()
        self._fps_ema: float = 30.0
        self._perf_log_t: float = 0.0

    def run(self) -> None:
        print(gl_status())
        print("CLAP to start tracking — CLAP again to stop.")
        print("Gestures:", GESTURE_HINT)
        print("0 clear | Q quit  (H=guide L=landmarks off by default)")
        self.clap.start()
        try:
            with (
                WebcamCapture(index=self.camera_index) as cam,
                HandTracker() as tracker,
                FaceTracker() as face_tracker,
            ):
                self._running = True
                prev = time.perf_counter()
                t0 = prev
                frame_budget = 1.0 / float(config.TARGET_FPS)
                while self._running:
                    loop_t0 = time.perf_counter()
                    try:
                        frame = cam.read()
                    except Exception as exc:
                        print(f"Capture error (continuing): {exc}")
                        frame = None

                    if frame is None:
                        out = cam.placeholder_frame()
                        try:
                            self._draw_clap_banner(out, active=self.tracking_active)
                            out = self.guide.draw(out, time.perf_counter() - t0)
                            cv2.imshow(config.WINDOW_NAME, out)
                            self._handle_key(cv2.waitKey(1) & 0xFF)
                        except Exception as exc:
                            print(f"UI error while disconnected (continuing): {exc}")
                        time.sleep(0.05)
                        continue

                    now = time.perf_counter()
                    dt = min(0.1, now - prev)
                    prev = now
                    t = now - t0

                    try:
                        # Clap toggles the tracking session — but the same physical
                        # clap that arms namaste shield must NOT kill tracking.
                        clapped = self.clap.poll()
                        if clapped:
                            if not self.tracking_active:
                                self._toggle_tracking()
                            elif self.gestures.namaste_audio_suppress_active:
                                print(
                                    "[shield-dbg] audio clap swallowed (namaste shield)",
                                    flush=True,
                                )
                            elif self.mode == EffectMode.SHIELD:
                                # Holding shields: ignore mic clap; Space still stops
                                print(
                                    "[shield-dbg] audio clap swallowed (shield active)",
                                    flush=True,
                                )
                            else:
                                self._toggle_tracking()

                        if not self.tracking_active:
                            # No MediaPipe / no FX — clean camera only
                            out = frame.copy()
                            self._draw_clap_banner(out, active=False)
                            out = self.guide.draw(out, t)
                            self._hud(out, [], dt, face_ok=False)
                            cv2.imshow(config.WINDOW_NAME, out)
                            self._handle_key(cv2.waitKey(1) & 0xFF)
                            # Pace idle loop toward TARGET_FPS
                            elapsed = time.perf_counter() - loop_t0
                            if elapsed < frame_budget:
                                time.sleep(frame_budget - elapsed)
                            continue

                        # Time buffer only while TIME mode is live (was copying every frame)
                        if self.mode == EffectMode.TIME or self.time_gem.is_rewinding:
                            self.time_gem.push_frame(frame)
                        hands = tracker.process(frame)
                        # Visual two-hand clap while tracking arms namaste shield in
                        # gestures — do NOT treat it as a session stop. Audio clap /
                        # Space still toggles tracking on/off.
                        self.clap.update_visual(hands)

                        # Prop blob scan is unused while spell/time are gated — skip for FPS
                        gesture = self.gestures.update(hands, dt)
                        # Smoothed FPS for HUD / tuning
                        inst_fps = 1.0 / dt if dt > 1e-6 else 0.0
                        self._fps_ema = 0.85 * self._fps_ema + 0.15 * inst_fps

                        if self._gesture_mode:
                            self._apply_gesture(gesture, now)
                        self._prev_gesture = gesture

                        # Face mesh only when shield lighting or plasma↔face glow needs it
                        need_face = (
                            self.mode == EffectMode.SHIELD
                            or self.gestures.plasma.any_active
                        )
                        face = face_tracker.process(frame) if need_face else None

                        cast = self.gestures.portal_cast
                        cast_xy = cast.forward_center
                        # Portals only after full MCU cast sequence completes
                        if self.mode == EffectMode.PORTAL and gesture == Gesture.DUAL_RINGS:
                            self.portals.set_active(True, cast_center=cast_xy)
                        else:
                            if self.portals.active and self.mode != EffectMode.PORTAL:
                                self.portals.set_active(False)
                            elif self.mode == EffectMode.PORTAL and gesture != Gesture.DUAL_RINGS:
                                if not self._key_hold_effect:
                                    self.portals.set_active(False)
                                    self.mode = None

                        if self.mode is None:
                            out = frame
                        elif self.mode == EffectMode.SPELL_ARC:
                            # Spell arc disabled — pass-through (see spell_arc.apply)
                            out = frame
                        elif self.mode == EffectMode.SHIELD:
                            out = self.shield.apply(
                                frame, hands, t, dt, engaged=True
                            )
                            # Soft orange-gold face illumination from the mandala
                            if hands and face is not None:
                                pc = hands[0].palm_center
                                out = apply_shield_face_light(
                                    out, face, pc, intensity=0.32, reach=face.eye_span * 3.0
                                )
                        elif self.mode == EffectMode.PORTAL:
                            if cast_xy is not None:
                                self.portals.cast_center = cast_xy
                            out = self.portals.apply(frame, hands, t, dt)
                        elif self.mode == EffectMode.TIME:
                            # Time gem disabled — pass-through
                            out = frame
                        else:
                            out = frame

                        # Eldritch pinch plasma overlays idle/spell — never steals shield/portal
                        if (
                            self.mode not in (EffectMode.SHIELD, EffectMode.PORTAL)
                            and self.gestures.plasma.any_active
                        ):
                            out = self.plasma.apply(
                                out, hands, self.gestures.plasma, t, dt
                            )
                            # Cylinder glow along string where face intersects
                            if face is not None:
                                segs = self._plasma_string_segments(
                                    hands, self.gestures.plasma
                                )
                                pulse = 0.5 + 0.5 * math.sin(t * 9.0)
                                out = apply_string_cylinder_glow(
                                    out, face, segs, intensity=1.05, pulse=pulse
                                )

                        out = self.guide.draw(out, t)

                        if self._show_landmarks:
                            out = self._draw_landmarks(out, hands)

                        self._draw_clap_banner(out, active=True)
                        self._hud(out, hands, dt, face_ok=face is not None)
                        cv2.imshow(config.WINDOW_NAME, out)
                        self._handle_key(cv2.waitKey(1) & 0xFF)

                        # Periodic FPS log for verification
                        if now - self._perf_log_t >= 2.0:
                            self._perf_log_t = now
                            print(
                                f"[fps] ema={self._fps_ema:.1f} target={config.TARGET_FPS}",
                                flush=True,
                            )

                        # Pace to TARGET_FPS when the pipeline finishes early
                        elapsed = time.perf_counter() - loop_t0
                        if elapsed < frame_budget:
                            time.sleep(frame_budget - elapsed)
                    except Exception as exc:
                        print(f"Frame pipeline error (continuing): {exc}")
                        try:
                            cv2.imshow(
                                config.WINDOW_NAME,
                                cam.placeholder_frame(f"Recovering… {exc}"),
                            )
                            self._handle_key(cv2.waitKey(1) & 0xFF)
                        except Exception:
                            pass
                        time.sleep(0.05)

                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
        finally:
            self.clap.stop()

    def _toggle_tracking(self) -> None:
        self.tracking_active = not self.tracking_active
        if self.tracking_active:
            print("CLAP → tracking ON")
        else:
            print("CLAP → tracking OFF")
            self._clear_fx()
            self._key_hold_effect = False

    def _draw_clap_banner(self, frame: np.ndarray, active: bool) -> None:
        h, w = frame.shape[:2]
        if active:
            msg = "TRACKING ON — clap to stop"
            color = (80, 255, 140)
        else:
            msg = "CLAP TO START"
            color = (40, 200, 255)
            # Dim the feed slightly so the prompt reads clearly
            frame[:] = (frame.astype(np.float32) * 0.55).astype(np.uint8)
            cv2.putText(
                frame,
                msg,
                (max(20, w // 2 - 180), h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                color,
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                self.clap.status[:70],
                (max(20, w // 2 - 200), h // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )
            return
        cv2.putText(
            frame,
            msg,
            (16, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    def _plasma_string_segments(
        self, hands, plasma: PinchPlasmaState
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """String endpoints for cylinder glow (single-hand + two-hand)."""
        segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        by = {h.handedness: h for h in hands}

        def _tips(hand) -> tuple[tuple[float, float], tuple[float, float]]:
            th = hand.landmarks[config.THUMB_TIP]
            ix = hand.landmarks[config.INDEX_TIP]
            return (th.x, th.y), (ix.x, ix.y)

        if plasma.two_hand_string:
            la, ra = plasma.left_mid, plasma.right_mid
            if la != (0.0, 0.0) and ra != (0.0, 0.0):
                segs.append((la, ra))
            return segs

        for label, active in (
            ("Left", plasma.left_active),
            ("Right", plasma.right_active),
        ):
            if not active:
                continue
            held = plasma._arc_last_tips.get(label)
            if held is not None:
                segs.append(held)
            elif label in by:
                segs.append(_tips(by[label]))
        return segs

    def _clear_fx(self) -> None:
        self.mode = None
        self.time_gem.cancel_rewind()
        self.spell.embers.clear()
        self.shield.embers.clear()
        self.time_gem.embers.clear()
        self.portals.reset()
        self.gestures.plasma = PinchPlasmaState()

    def _apply_gesture(self, gesture: Gesture, now: float) -> None:
        if gesture == Gesture.NONE:
            if self._key_hold_effect:
                return
            # Brief NONE flicker must not kill an active shield
            if self.mode == EffectMode.SHIELD:
                prev_t = getattr(self, "_shield_none_t", None)
                if prev_t is None:
                    self._shield_none_s = 0.0
                else:
                    self._shield_none_s = getattr(self, "_shield_none_s", 0.0) + max(
                        now - prev_t, 0.0
                    )
                self._shield_none_t = now
                if self._shield_none_s < 0.30:
                    return
            self._shield_none_s = 0.0
            self._shield_none_t = now
            if self.mode is not None:
                self._clear_fx()
            return

        self._shield_none_s = 0.0
        self._shield_none_t = now
        self._key_hold_effect = False
        if gesture == Gesture.SPELL_RING:
            # Spell arc gated off (false-fired on pinch) — do not enter SPELL_ARC
            return
        elif gesture == Gesture.OPEN_PALM:
            self.time_gem.cancel_rewind()
            self.mode = EffectMode.SHIELD
        elif gesture == Gesture.DUAL_RINGS:
            # Portal temporarily disabled
            return
        elif gesture == Gesture.TIME_FIST:
            # Time gem temporarily disabled
            return
        elif gesture == Gesture.REWIND_TWIST:
            # Time gem / rewind temporarily disabled
            return

    def _handle_key(self, key: int) -> None:
        if key in (ord("q"), ord("Q"), 27):
            self._running = False
        elif key == ord("0"):
            self._clear_fx()
            self._key_hold_effect = False
        elif key == ord("1"):
            # Spell arc temporarily disabled
            pass
        elif key == ord("2"):
            self.time_gem.cancel_rewind()
            self.mode = EffectMode.SHIELD
            self._key_hold_effect = True
        elif key == ord("3"):
            # Portal temporarily disabled
            pass
        elif key == ord("4"):
            # Time gem temporarily disabled
            pass
        elif key in (ord("h"), ord("H")):
            print("Guide:", "ON" if self.guide.toggle() else "OFF")
        elif key in (ord("g"), ord("G")):
            self._gesture_mode = not self._gesture_mode
            if self._gesture_mode:
                self._clear_fx()
            print("Gesture control:", "ON" if self._gesture_mode else "OFF")
        elif key in (ord("l"), ord("L")):
            self._show_landmarks = not self._show_landmarks
        elif key in (ord("r"), ord("R")):
            # Time gem / rewind temporarily disabled
            pass
        elif key == ord(" "):
            # Space = manual clap toggle (for quiet rooms / no mic)
            self._toggle_tracking()

    def _draw_landmarks(self, frame: np.ndarray, hands) -> np.ndarray:
        """MediaPipe-style skeleton overlay — lime bones, cyan joints, T/I pinch tips."""
        # Hand connections (MediaPipe Hands topology)
        bones = (
            (0, 1), (1, 2), (2, 3), (3, 4),  # thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # index
            (0, 9), (9, 10), (10, 11), (11, 12),  # middle
            (0, 13), (13, 14), (14, 15), (15, 16),  # ring
            (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
            (5, 9), (9, 13), (13, 17),  # palm
        )
        lime = (0, 255, 80)
        cyan = (255, 255, 0)
        tip_col = (0, 255, 255)
        out = frame.copy()
        for hand in hands:
            lms = hand.landmarks
            if len(lms) < 21:
                continue
            for a, b in bones:
                pa = (int(lms[a].x), int(lms[a].y))
                pb = (int(lms[b].x), int(lms[b].y))
                cv2.line(out, pa, pb, lime, 2, cv2.LINE_AA)
            for i, lm in enumerate(lms):
                pt = (int(lm.x), int(lm.y))
                r = 5 if i in (config.THUMB_TIP, config.INDEX_TIP) else 3
                col = tip_col if i in (config.THUMB_TIP, config.INDEX_TIP) else cyan
                cv2.circle(out, pt, r, col, -1, cv2.LINE_AA)
            # Label thumb tip (T) and index tip (I) for pinch training
            t_pt = (int(lms[config.THUMB_TIP].x) + 6, int(lms[config.THUMB_TIP].y) - 6)
            i_pt = (int(lms[config.INDEX_TIP].x) + 6, int(lms[config.INDEX_TIP].y) - 6)
            cv2.putText(out, "T", t_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, tip_col, 2, cv2.LINE_AA)
            cv2.putText(out, "I", i_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, tip_col, 2, cv2.LINE_AA)
            # Pinch distance readout between T and I
            gap = float(
                ((lms[config.THUMB_TIP].x - lms[config.INDEX_TIP].x) ** 2
                 + (lms[config.THUMB_TIP].y - lms[config.INDEX_TIP].y) ** 2) ** 0.5
            )
            mid = (
                int((lms[config.THUMB_TIP].x + lms[config.INDEX_TIP].x) * 0.5),
                int((lms[config.THUMB_TIP].y + lms[config.INDEX_TIP].y) * 0.5) - 10,
            )
            cv2.putText(
                out,
                f"{hand.handedness} {gap:.0f}px",
                mid,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                lime,
                1,
                cv2.LINE_AA,
            )
        return out

    def _hud(self, frame: np.ndarray, hands, dt: float, face_ok: bool) -> None:
        fps = self._fps_ema if self._fps_ema > 1e-3 else (1.0 / dt if dt > 1e-6 else 0.0)
        label = MODE_LABELS[self.mode] if self.mode is not None else "Idle (no FX)"
        lines = [
            f"{label} | {self.gestures.last_gesture.name}"
            + (" | G:on" if self._gesture_mode else " | G:off"),
            f"FPS {fps:4.1f} | hands {len(hands)} | face {'yes' if face_ok else 'no'} | buf {self.time_gem.buffer_len}f",
            GESTURE_HINT,
            "CLAP start/stop  |  Space=clap  0 clear  Q quit",
        ]
        cv2.putText(
            frame,
            self.gestures.status_text[:88],
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 220, 255),
            1,
            cv2.LINE_AA,
        )
        y = frame.shape[0] - 18 * len(lines) - 8
        for i, text in enumerate(lines):
            cv2.putText(
                frame,
                text,
                (16, y + i * 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (40, 220, 255) if i == 0 else (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
