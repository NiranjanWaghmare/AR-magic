"""Hand-gesture classifiers that trigger Doctor Strange AR modes."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto

from doctor_strange_ar import config
from doctor_strange_ar.tracking.hands import TrackedHand


class Gesture(Enum):
    NONE = auto()
    SPELL_RING = auto()  # thumb–index circle → spell arc
    OPEN_PALM = auto()  # flat shield
    DUAL_RINGS = auto()  # completed sling-ring portal cast sequence
    TIME_FIST = auto()  # closed fist → time gem
    REWIND_TWIST = auto()  # fist + fast twist → rewind
    SNAP = auto()  # deprecated / unwired — kept for enum stability only
    THIRD_EYE = auto()  # deprecated / unwired — kept for enum stability only


class PortalCastPhase(Enum):
    IDLE = auto()
    POSE = auto()  # forward hand raised (two fingers) + rear hand back
    SPINNING = auto()  # accumulating forward-hand rotation
    OPEN = auto()  # sequence complete — portal may stay briefly


@dataclass
class GestureFeatures:
    label: str
    pinch_gap: float
    palm_span: float
    finger_extended: tuple[bool, bool, bool, bool, bool]
    open_count: int
    is_fist: bool
    is_ring: bool
    is_open_palm: bool
    is_two_up: bool  # index+middle extended, others curled
    twist_angle: float
    twist_speed: float = 0.0
    curl_score: float = 0.0
    pinch_velocity: float = 0.0  # px/s closing positive
    palm_xy: tuple[float, float] = (0.0, 0.0)
    depth_z: float = 0.0  # more negative ≈ closer to camera
    palm_facing_camera: bool = False
    palm_facing_score: float = 0.0
    fingers_raised: bool = False
    pinch_closed: bool = False
    pinch_spread: bool = False
    tip_pinch_px: float = 0.0  # direct thumb-tip ↔ index-tip distance (px)
    pinch_mid: tuple[float, float] = (0.0, 0.0)
    thumb_tip_xy: tuple[float, float] = (0.0, 0.0)
    index_tip_xy: tuple[float, float] = (0.0, 0.0)
    tips_visible: bool = True  # thumb tip + index tip present / in-frame
    # Single-hand arc: thumb↔index pinch only — no fist / other tips on T or I
    solo_pinch_ok: bool = False


@dataclass
class PinchPlasmaState:
    """Pinch→spread plasma: single-hand arc and/or two-hand string."""

    left_active: bool = False
    right_active: bool = False
    two_hand_string: bool = False
    string_span: float = 0.0
    left_mid: tuple[float, float] = (0.0, 0.0)
    right_mid: tuple[float, float] = (0.0, 0.0)
    # Press-to-glow: 0→1 during 2s pinch hold; 1.0 once arc is spawned
    left_charge: float = 0.0
    right_charge: float = 0.0
    left_charging: bool = False
    right_charging: bool = False
    # Per-hand: IDLE → HOLD → ACTIVE
    _phase: dict[str, str] = field(default_factory=dict)
    _pinch_hold: dict[str, float] = field(default_factory=dict)
    _active_hold: dict[str, float] = field(default_factory=dict)
    _min_gap: dict[str, float] = field(default_factory=dict)
    # Sticky two-hand string (no inter-hand distance cutoff)
    _string_latched: bool = False
    _string_missing_s: float = 0.0
    _string_open_s: float = 0.0  # consecutive time a hand's pinch is clearly open
    _string_pinch_hold_s: float = 0.0  # both-hands continuous pinch before spawn
    # Sticky single-hand arc — tip distance + visibility only (no pose/orientation)
    _arc_latched: dict[str, bool] = field(default_factory=dict)
    # Last known tip endpoints for flicker holdover (like two-hand midpoints)
    _arc_last_tips: dict[str, tuple[tuple[float, float], tuple[float, float]]] = field(
        default_factory=dict
    )
    _arc_missing_s: dict[str, float] = field(default_factory=dict)
    # After spawn: True once tips have stretched — enables close-to-kill
    _arc_did_stretch: dict[str, bool] = field(default_factory=dict)
    # Solo-pinch (thumb-index only) violation timer — grace against landmark jitter
    _arc_solo_bad_s: dict[str, float] = field(default_factory=dict)
    last_cutoff: str = ""  # why plasma just ended (consumed by UI)
    # Continuous pinch required before any string/arc appears
    PINCH_SPAWN_HOLD_S: float = 2.0
    # Sustained fist / other-tip contact before kill (noise holdover)
    ARC_SOLO_GRACE_S: float = 0.28

    @property
    def any_active(self) -> bool:
        return (
            self.left_active
            or self.right_active
            or self.two_hand_string
            or self.left_charging
            or self.right_charging
            or self._string_pinch_hold_s > 0.0  # two-hand pre-spawn glow window
        )

    @property
    def string_hold_charge(self) -> float:
        """0→1 during two-hand pinch hold before string spawn."""
        need = max(self.PINCH_SPAWN_HOLD_S, 1e-3)
        return float(max(0.0, min(1.0, self._string_pinch_hold_s / need)))

    def take_cutoff(self) -> str:
        msg = self.last_cutoff
        self.last_cutoff = ""
        return msg

def _dist(a, b) -> float:
    return float(math.hypot(a.x - b.x, a.y - b.y))


def _finger_extended(hand: TrackedHand, tip: int, pip: int, mcp: int) -> bool:
    tip_lm = hand.landmarks[tip]
    pip_lm = hand.landmarks[pip]
    mcp_lm = hand.landmarks[mcp]
    return _dist(tip_lm, mcp_lm) > _dist(pip_lm, mcp_lm) * 1.25


def _finger_curl(hand: TrackedHand, tip: int, mcp: int, palm_span: float) -> float:
    reach = _dist(hand.landmarks[tip], hand.landmarks[mcp]) / max(palm_span, 1.0)
    return float(max(0.0, min(1.0, 1.35 - reach)))


def _palm_normal(hand: TrackedHand) -> tuple[float, float, float]:
    """Palm normal from wrist→index_mcp × wrist→pinky_mcp (image + relative z)."""
    w = hand.landmarks[config.WRIST]
    i = hand.landmarks[config.INDEX_MCP]
    p = hand.landmarks[config.PINKY_MCP]
    v1 = (i.x - w.x, i.y - w.y, (i.z - w.z) * 400.0)
    v2 = (p.x - w.x, p.y - w.y, (p.z - w.z) * 400.0)
    nx = v1[1] * v2[2] - v1[2] * v2[1]
    ny = v1[2] * v2[0] - v1[0] * v2[2]
    nz = v1[0] * v2[1] - v1[1] * v2[0]
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
    return nx / nlen, ny / nlen, nz / nlen


def _palm_facing_camera(hand: TrackedHand) -> tuple[bool, float]:
    """
    MCU shield: palm (inner hand) must face the camera — not the dorsum/backhand.
    Normal = (wrist→index_mcp) × (wrist→pinky_mcp). Mirrored webcam chirality:
    Right palm-to-camera → nz < 0; Left palm-to-camera → nz > 0.
    """
    nx, ny, nz = _palm_normal(hand)
    facing_mag = abs(nz)
    # Flip from prior (wrong) dorsum-accepting sign
    if hand.handedness == "Right":
        signed = -nz
    else:
        signed = nz
    score = float(signed * facing_mag)
    # Soft engage — brief edge-on flicker shouldn't kill a latched shield
    ok = facing_mag > 0.28 and signed > 0.06
    return ok, score


def _fingers_raised(hand: TrackedHand, palm_span: float) -> bool:
    """Reject arms-down / hanging fingers — tips should sit above the wrist."""
    lms = hand.landmarks
    tips_y = (
        lms[config.INDEX_TIP].y
        + lms[config.MIDDLE_TIP].y
        + lms[config.RING_TIP].y
        + lms[config.PINKY_TIP].y
    ) * 0.25
    wrist_y = lms[config.WRIST].y
    # Soft: natural raised / slightly tilted palms still pass
    return tips_y < wrist_y - palm_span * 0.06


def shield_hold_ok(f: GestureFeatures) -> bool:
    """Looser than engage — keep a latched shield through brief landmark flicker."""
    if f.is_fist:
        return False
    if f.open_count < 4:
        return False
    if f.curl_score > 0.45:
        return False
    # Reject clear dorsum; allow brief facing drops while fingers stay open
    if f.palm_facing_score < -0.04 and not f.palm_facing_camera:
        return False
    # Pinch / string tips — not a shield palm
    if f.pinch_closed or f.tip_pinch_px < max(36.0, f.palm_span * 0.35):
        return False
    return True


def namaste_palm_ok(f: GestureFeatures) -> bool:
    """One hand of fold→open shield: open palm facing camera, not pinching."""
    if f.is_fist or not f.palm_facing_camera:
        return False
    if f.pinch_closed or f.tip_pinch_px < max(40.0, f.palm_span * 0.38):
        return False
    if f.is_open_palm:
        return True
    # After clap, is_open_palm can flicker — allow near-open facing palms
    return (
        f.open_count >= 4
        and f.curl_score <= 0.40
        and f.fingers_raised
        and not f.is_ring
    )


def both_namaste_palms(feats: list[GestureFeatures]) -> bool:
    """Both Left + Right open toward camera (namaste), no pinch tips."""
    by = {f.label: f for f in feats}
    left, right = by.get("Left"), by.get("Right")
    if left is None or right is None:
        return False
    return namaste_palm_ok(left) and namaste_palm_ok(right)


def analyze_hand(
    hand: TrackedHand, twist_speed: float = 0.0, pinch_velocity: float = 0.0
) -> GestureFeatures:
    lms = hand.landmarks
    palm_span = max(_dist(lms[config.INDEX_MCP], lms[config.PINKY_MCP]), 1.0)
    pinch = hand.pinch_gap

    thumb_ext = _dist(lms[config.THUMB_TIP], lms[config.INDEX_MCP]) > palm_span * 0.42
    index_ext = _finger_extended(hand, config.INDEX_TIP, config.INDEX_PIP, config.INDEX_MCP)
    middle_ext = _finger_extended(hand, config.MIDDLE_TIP, config.MIDDLE_PIP, config.MIDDLE_MCP)
    ring_ext = _finger_extended(hand, config.RING_TIP, config.RING_PIP, config.RING_MCP)
    pinky_ext = _finger_extended(hand, config.PINKY_TIP, config.PINKY_PIP, config.PINKY_MCP)
    ext = (thumb_ext, index_ext, middle_ext, ring_ext, pinky_ext)
    open_count = sum(1 for e in ext if e)

    curls = [
        _finger_curl(hand, config.INDEX_TIP, config.INDEX_MCP, palm_span),
        _finger_curl(hand, config.MIDDLE_TIP, config.MIDDLE_MCP, palm_span),
        _finger_curl(hand, config.RING_TIP, config.RING_MCP, palm_span),
        _finger_curl(hand, config.PINKY_TIP, config.PINKY_MCP, palm_span),
    ]
    curl_score = sum(curls) / 4.0
    last_three_curled = curls[1] > 0.45 and curls[2] > 0.45 and curls[3] > 0.45
    ring_pinky_curled = curls[2] > 0.45 and curls[3] > 0.45

    tip_spread = _dist(lms[config.INDEX_TIP], lms[config.PINKY_TIP])
    fingers_extended = index_ext and middle_ext and ring_ext and pinky_ext
    fingers_mostly_curled = sum(1 for c in curls if c > 0.48) >= 3
    is_fist = fingers_mostly_curled and curl_score > 0.48 and not fingers_extended

    ring_gap_ok = palm_span * 0.18 <= pinch <= palm_span * 1.05
    index_for_ring = index_ext or curls[0] < 0.5
    is_ring = (
        ring_gap_ok and thumb_ext and index_for_ring and last_three_curled and not is_fist
    )

    palm_facing, facing_score = _palm_facing_camera(hand)
    fingers_up = _fingers_raised(hand, palm_span)

    # MCU open-palm shield: five tips out (engage). Hold uses shield_hold_ok().
    low_curl = all(c < 0.38 for c in curls) and curl_score <= 0.34
    thumb_clearly_out = thumb_ext and _dist(
        lms[config.THUMB_TIP], lms[config.INDEX_TIP]
    ) > palm_span * 0.28
    is_open_palm = (
        fingers_extended
        and thumb_ext
        and thumb_clearly_out
        and open_count >= 5  # thumb + four fingers
        and low_curl
        and tip_spread > palm_span * 0.78
        and pinch > palm_span * 0.30
        and palm_facing
        and fingers_up
        and not is_ring
        and not is_fist
    )

    # Portal cast cue: index+middle up (film: forward hand raised while other swirls)
    is_two_up = (
        index_ext
        and middle_ext
        and ring_pinky_curled
        and not is_ring
        and not is_fist
    )

    # Direct landmark distance: thumb tip ↔ index tip (not angles)
    thumb_tip = lms[config.THUMB_TIP]
    index_tip = lms[config.INDEX_TIP]
    tip_pinch_px = _dist(thumb_tip, index_tip)
    pinch_mid = (
        (thumb_tip.x + index_tip.x) * 0.5,
        (thumb_tip.y + index_tip.y) * 0.5,
    )
    # Tips "visible" if tracked with reasonable presence (no orientation gate)
    tips_visible = (
        float(getattr(thumb_tip, "visibility", 1.0) or 0.0) > 0.35
        and float(getattr(index_tip, "visibility", 1.0) or 0.0) > 0.35
        and thumb_tip.x > -20
        and index_tip.x > -20
        and thumb_tip.y > -20
        and index_tip.y > -20
    )
    # Tight join for two-hand string; slightly looser "closed" for single-hand arm
    pinch_closed = tip_pinch_px < max(22.0, palm_span * 0.30)
    pinch_spread = tip_pinch_px > max(36.0, palm_span * 0.40)

    # Other fingertips must NOT touch thumb or index (one-hand string gate).
    # Tight threshold — loose values false-fired from MediaPipe 2D projection
    # when the arc was stretched / hand rotated (same class of bug as is_fist).
    other_contact_px = max(18.0, palm_span * 0.20)
    other_tips_on_pinch = False
    for tip_id in (config.MIDDLE_TIP, config.RING_TIP, config.PINKY_TIP):
        tip = lms[tip_id]
        if (
            _dist(tip, thumb_tip) < other_contact_px
            or _dist(tip, index_tip) < other_contact_px
        ):
            other_tips_on_pinch = True
            break
    solo_pinch_ok = (not is_fist) and (not other_tips_on_pinch)

    return GestureFeatures(
        label=hand.handedness,
        pinch_gap=tip_pinch_px,
        palm_span=palm_span,
        finger_extended=ext,
        open_count=open_count,
        is_fist=is_fist,
        is_ring=is_ring,
        is_open_palm=is_open_palm,
        is_two_up=is_two_up,
        twist_angle=hand.twist_angle,
        twist_speed=twist_speed,
        curl_score=curl_score,
        pinch_velocity=pinch_velocity,
        palm_xy=hand.palm_center,
        depth_z=float(lms[config.MIDDLE_MCP].z),
        palm_facing_camera=palm_facing,
        palm_facing_score=facing_score,
        fingers_raised=fingers_up,
        pinch_closed=pinch_closed,
        pinch_spread=pinch_spread,
        tip_pinch_px=tip_pinch_px,
        pinch_mid=pinch_mid,
        thumb_tip_xy=(float(thumb_tip.x), float(thumb_tip.y)),
        index_tip_xy=(float(index_tip.x), float(index_tip.y)),
        tips_visible=tips_visible,
        solo_pinch_ok=solo_pinch_ok,
    )


@dataclass
class PortalCastState:
    """
    MCU sling-ring cast sequence:
      1) Raise forward hand with two fingers up
      2) Other hand held back
      3) Spin / rotate the forward hand
      → portal opens in front of the forward hand (+ twin opposite)
    """

    phase: PortalCastPhase = PortalCastPhase.IDLE
    spin_accum: float = 0.0  # radians of |Δtwist| on forward hand
    pose_frames: int = 0
    open_hold_s: float = 0.0
    forward_label: str | None = None
    forward_center: tuple[float, float] | None = None
    rear_center: tuple[float, float] | None = None
    _last_twist: float | None = None
    status: str = ""

    # Tunables
    spin_need_rad: float = 1.75  # ~100° of rotation to open
    min_pose_frames: int = 4
    depth_sep: float = 0.02  # forward closer (more negative z) than rear
    raise_sep_px: float = 25.0  # forward hand higher on screen (smaller y)
    open_hold_max_s: float = 4.0
    timeout_s: float = 2.2
    _phase_t: float = 0.0


@dataclass
class GestureController:
    """
    Spell Arc   : sling ring
    Palm Shield : open palm
    Portals     : MCU cast sequence (two-up forward + rear hand + spin)
    Time Gem    : fist / twist fist rewind
    """

    confirm_frames: int = 5
    rewind_twist_threshold: float = 4.0
    _history: deque[Gesture] = field(default_factory=lambda: deque(maxlen=16))
    _prev_twist: dict[str, float] = field(default_factory=dict)
    _twist_speed: dict[str, float] = field(default_factory=dict)
    _prev_pinch: dict[str, float] = field(default_factory=dict)
    _pinch_vel: dict[str, float] = field(default_factory=dict)
    _clock: float = field(default=0.0)
    _shield_latched: bool = False
    _shield_lost_s: float = 0.0
    # Fold-hands charge = same cadence as plasma strings (2s hold)
    shield_fold_charge_s: float = 2.0  # 1s silent + 1s glow → charged
    shield_fold_close_s: float = 0.35  # quick fold to dismiss once open
    shield_fold_close_px: float = 160.0
    shield_fold_open_px: float = 180.0
    fold_charged_hold_s: float = 4.0  # time to open palms after charged
    _shield_fold_s: float = 0.0
    _fold_charged: bool = False  # 2s done — waiting for palms toward camera
    _fold_charged_s: float = 0.0
    # After spawn/close, ignore fold until palms separate
    _fold_needs_release: bool = False
    _fold_close_pending: bool = False
    _fold_dbg_t: float = 0.0
    last_gesture: Gesture = Gesture.NONE
    last_features: list[GestureFeatures] = field(default_factory=list)
    status_text: str = "Show a gesture…"
    portal_cast: PortalCastState = field(default_factory=PortalCastState)
    plasma: PinchPlasmaState = field(default_factory=PinchPlasmaState)

    def update(self, hands: list[TrackedHand], dt: float) -> Gesture:
        self._clock += dt
        feats: list[GestureFeatures] = []
        hand_by_label: dict[str, TrackedHand] = {}
        for hand in hands:
            key = hand.handedness
            hand_by_label[key] = hand
            prev = self._prev_twist.get(key)
            speed = 0.0
            if prev is not None and dt > 1e-4:
                d = hand.twist_angle - prev
                d = (d + math.pi) % (2 * math.pi) - math.pi
                instant = abs(d) / dt
                prev_s = self._twist_speed.get(key, 0.0)
                speed = 0.65 * prev_s + 0.35 * instant
            self._prev_twist[key] = hand.twist_angle
            self._twist_speed[key] = speed

            prev_p = self._prev_pinch.get(key)
            pvel = 0.0
            if prev_p is not None and dt > 1e-4:
                raw_v = (prev_p - hand.pinch_gap) / dt
                pvel = 0.5 * self._pinch_vel.get(key, 0.0) + 0.5 * raw_v
            self._prev_pinch[key] = hand.pinch_gap
            self._pinch_vel[key] = pvel

            feats.append(analyze_hand(hand, twist_speed=speed, pinch_velocity=pvel))

        self.last_features = feats

        # Portal cast gated off — do not run sequence / emit DUAL_RINGS
        if self.portal_cast.phase != PortalCastPhase.IDLE:
            self._reset_portal_cast("")

        # Shield: fold-hands proximity only (no clap). Open = fold then palms out; close = fold.
        fold_fire = self._update_fold_shield(feats, hand_by_label, dt)
        raw = Gesture.OPEN_PALM if fold_fire else self._classify(feats)
        self._history.append(raw)
        # Fold sequence already validated — confirm immediately (no 5-frame debounce)
        if fold_fire or raw == Gesture.OPEN_PALM:
            confirmed = Gesture.OPEN_PALM
        else:
            confirmed = self._debounce(raw)

        # Shield latch/holdover once fold-triggered
        if confirmed == Gesture.OPEN_PALM and (fold_fire or self._shield_latched):
            self._shield_latched = True
            self._shield_lost_s = 0.0
            confirmed = Gesture.OPEN_PALM
        elif self._shield_latched:
            fist_off = any(f.is_fist for f in feats)
            hands_gone = not feats
            by = {f.label: f for f in feats}
            left_f, right_f = by.get("Left"), by.get("Right")
            if left_f is not None and right_f is not None:
                soft_ok = shield_hold_ok(left_f) and shield_hold_ok(right_f)
            else:
                soft_ok = any(shield_hold_ok(f) for f in feats)

            folding, _fold_d = self._fold_proximity(hand_by_label)
            fold_close = getattr(self, "_fold_close_pending", False)
            self._fold_close_pending = False

            # Fist = intentional dismiss (short confirm). Don't soft-kill while folded.
            if fist_off:
                self._shield_lost_s += dt
            elif hands_gone:
                self._shield_lost_s += dt
            elif folding:
                self._shield_lost_s = 0.0
            elif not soft_ok:
                self._shield_lost_s += dt
            else:
                self._shield_lost_s = 0.0

            fist_close = fist_off and self._shield_lost_s >= 0.12
            soft_close = (not fist_off) and self._shield_lost_s >= 0.55
            if fold_close or fist_close or soft_close:
                if fist_close:
                    reason = "fist-close"
                elif fold_close:
                    reason = "fold-close"
                else:
                    reason = "soft-close"
                print(
                    f"[shield-dbg] {reason} (lost={self._shield_lost_s:.2f}s)",
                    flush=True,
                )
                self._shield_latched = False
                self._shield_lost_s = 0.0
                self._shield_fold_s = 0.0
                self._fold_charged = False
                self._fold_charged_s = 0.0
                self._fold_needs_release = True
            else:
                confirmed = Gesture.OPEN_PALM
        else:
            # Never promote raw OPEN_PALM without fold path
            if confirmed == Gesture.OPEN_PALM and not fold_fire:
                confirmed = Gesture.NONE
        if confirmed in (Gesture.DUAL_RINGS, Gesture.TIME_FIST, Gesture.REWIND_TWIST):
            self._shield_latched = False
            self._shield_lost_s = 0.0
            self._shield_fold_s = 0.0
            self._fold_charged = False
            self._fold_charged_s = 0.0

        self.last_gesture = confirmed
        # Plasma overlays idle / spell. OPEN_PALM only from fold path (classify gated)
        # — shield wins and always clears plasma, including latched arcs.
        if confirmed == Gesture.DUAL_RINGS:
            if self.plasma.any_active:
                print(
                    f"[plasma-dbg] END all plasma reason=cleared because gesture=DUAL_RINGS",
                    flush=True,
                )
            self.plasma = PinchPlasmaState()
        elif confirmed == Gesture.OPEN_PALM:
            if (
                self.plasma.any_active
                or self.plasma._string_latched
                or any(self.plasma._arc_latched.values())
            ):
                print(
                    f"[plasma-dbg] END plasma reason=OPEN_PALM/fold shield",
                    flush=True,
                )
            self.plasma = PinchPlasmaState()
        else:
            self._update_plasma(feats, dt)
        self.status_text = self._describe(confirmed, feats)
        return confirmed

    def _update_plasma(self, feats: list[GestureFeatures], dt: float) -> None:
        """
        Spawn after ~2s continuous pinch hold (both paths).
        After spawn, both single-hand and two-hand hold through wide tip stretch.
        Break only on real palm-open / deliberate tip release (not the ~72px
        hysteresis cap — that was still killing single-hand arcs mid-stretch).
        """
        ps = self.plasma
        hold_need = float(getattr(ps, "PINCH_SPAWN_HOLD_S", 2.0))
        seen: set[str] = set()
        by_label = {f.label: f for f in feats}
        left_f = by_label.get("Left")
        right_f = by_label.get("Right")

        def _engage_pinch(f: GestureFeatures) -> bool:
            """Tight tip join — used to start the 2s spawn hold only."""
            if not f.tips_visible:
                return False
            return f.pinch_closed or f.tip_pinch_px < max(42.0, f.palm_span * 0.42)

        def _arc_close_kill(f: GestureFeatures) -> bool:
            """
            Deliberate thumb↔index CLOSE after stretch — NOT the spawn engage gate.
            Spawn engage (~0.42×span) false-fires mid-stretch when tips settle
            above stretch_arm but still under the loose engage distance.
            """
            if not f.tips_visible:
                return False
            # Match pinch_closed scale — true tip contact only
            return f.pinch_closed or f.tip_pinch_px < max(22.0, f.palm_span * 0.28)

        def _cross_hand_tip_contact(a: GestureFeatures, b: GestureFeatures) -> bool:
            """
            Two-hand string engage: the two pinch points must actually touch
            (near-zero mid-to-mid gap). Far-apart dual pinches stay single-hand only.
            """
            # Closest tip-to-tip across hands (thumb/index of L ↔ thumb/index of R)
            tips_a = (a.thumb_tip_xy, a.index_tip_xy)
            tips_b = (b.thumb_tip_xy, b.index_tip_xy)
            min_tip = min(
                math.hypot(pa[0] - pb[0], pa[1] - pb[1])
                for pa in tips_a
                for pb in tips_b
            )
            mid_gap = math.hypot(
                a.pinch_mid[0] - b.pinch_mid[0],
                a.pinch_mid[1] - b.pinch_mid[1],
            )
            # Match single-hand contact scale: ~pinch_closed tightness
            span = 0.5 * (a.palm_span + b.palm_span)
            contact_px = max(28.0, span * 0.32)
            return min_tip < contact_px or mid_gap < contact_px

        def _palm_open_break(f: GestureFeatures) -> bool:
            """Real open / wide release — not mid-stretch tip gap."""
            # Tip still joined: never break. is_open_palm false-fires during
            # two-hand tip-contact (landmark flicker) and was killing the string
            # ~0.13s after START while tip_px stayed ~6–9.
            if f.tips_visible and (
                f.pinch_closed or f.tip_pinch_px < max(70.0, f.palm_span * 0.85)
            ):
                return False
            if f.is_open_palm:
                return True
            return f.tips_visible and f.tip_pinch_px >= max(110.0, f.palm_span * 1.35)

        # --- Two-hand string: both pinched AND pinch-points touching for hold_need ---
        both_pinching_now = (
            left_f is not None
            and right_f is not None
            and _engage_pinch(left_f)
            and _engage_pinch(right_f)
            and _cross_hand_tip_contact(left_f, right_f)
        )
        if not ps._string_latched:
            if both_pinching_now:
                ps._string_pinch_hold_s += dt
                if ps._string_pinch_hold_s >= hold_need:
                    ps._string_latched = True
                    ps._string_missing_s = 0.0
                    ps._string_open_s = 0.0
                    ps._string_pinch_hold_s = 0.0
                    ps.left_mid = left_f.pinch_mid  # type: ignore[union-attr]
                    ps.right_mid = right_f.pinch_mid  # type: ignore[union-attr]
                    ps.string_span = float(
                        math.hypot(
                            ps.right_mid[0] - ps.left_mid[0],
                            ps.right_mid[1] - ps.left_mid[1],
                        )
                    )
                    ps.two_hand_string = True
                    ps._arc_latched["Left"] = False
                    ps._arc_latched["Right"] = False
                    ps._phase["Left"] = "IDLE"
                    ps._phase["Right"] = "IDLE"
                    ps._pinch_hold["Left"] = 0.0
                    ps._pinch_hold["Right"] = 0.0
                    ps.left_active = False
                    ps.right_active = False
                    print(
                        f"[plasma-dbg] START two-hand string after {hold_need:.1f}s hold "
                        f"Ltip={left_f.tip_pinch_px:.1f} Rtip={right_f.tip_pinch_px:.1f} "  # type: ignore[union-attr]
                        f"mid_gap={ps.string_span:.1f}",
                        flush=True,
                    )
            else:
                if ps._string_pinch_hold_s > 0.0:
                    print(
                        f"[plasma-dbg] RESET two-hand pinch hold "
                        f"({ps._string_pinch_hold_s:.2f}s < {hold_need:.1f}s)",
                        flush=True,
                    )
                ps._string_pinch_hold_s = 0.0


        if ps._string_latched:
            # Stay up through tip stretch; break only on palm-open rule (not tip contact)
            left_open = left_f is not None and _palm_open_break(left_f)
            right_open = right_f is not None and _palm_open_break(right_f)
            if left_open or right_open:
                ps._string_open_s += dt
            else:
                ps._string_open_s = 0.0

            if ps._string_open_s >= 0.12:
                which = "left" if left_open else "right"
                tip = (left_f or right_f).tip_pinch_px  # type: ignore[union-attr]
                print(
                    f"[plasma-dbg] END string reason={which} palm open "
                    f"tip_px={tip:.1f} held={ps._string_open_s:.2f}s",
                    flush=True,
                )
                ps.last_cutoff = "Plasma string off: palm open"
                ps._string_latched = False
                ps._string_missing_s = 0.0
                ps._string_open_s = 0.0
                ps._string_pinch_hold_s = 0.0
                ps.two_hand_string = False
                ps.string_span = 0.0
            else:
                if left_f is not None and left_f.tips_visible:
                    ps.left_mid = left_f.pinch_mid
                if right_f is not None and right_f.tips_visible:
                    ps.right_mid = right_f.pinch_mid
                if left_f is None or right_f is None or not left_f.tips_visible or not right_f.tips_visible:
                    ps._string_missing_s += dt
                else:
                    ps._string_missing_s = 0.0
                if ps.left_mid != (0.0, 0.0) and ps.right_mid != (0.0, 0.0):
                    ps.string_span = float(
                        math.hypot(
                            ps.right_mid[0] - ps.left_mid[0],
                            ps.right_mid[1] - ps.left_mid[1],
                        )
                    )
                ps.two_hand_string = True
                ps.left_active = False
                ps.right_active = False
                return
        else:
            ps.two_hand_string = False
            ps.string_span = 0.0
            ps._string_open_s = 0.0

        # --- Single-hand arc ---
        # Spawn gate: thumb↔index pinch with no other tips on T/I (and not a fist).
        # After latch: ignore other fingertips — track T/I only; break on close-after-stretch.
        # Two-hand still breaks on tip OPEN/spread via _palm_open_break above.
        stretch_arm_px = lambda f: max(55.0, f.palm_span * 0.55)

        solo_grace = float(getattr(ps, "ARC_SOLO_GRACE_S", 0.28))

        def _clear_arc(key: str, reason: str, tip_px: float, held: float = 0.0) -> None:
            print(
                f"[plasma-dbg] END arc hand={key} reason={reason} "
                f"tip_px={tip_px:.1f} held={held:.2f}s",
                flush=True,
            )
            ps.last_cutoff = f"Plasma arc off: {reason} ({key})"
            ps._arc_latched[key] = False
            ps._phase[key] = "IDLE"
            ps._active_hold[key] = 0.0
            ps._pinch_hold[key] = 0.0
            ps._arc_missing_s[key] = 0.0
            ps._arc_solo_bad_s.pop(key, None)
            ps._arc_did_stretch.pop(key, None)
            ps._arc_last_tips.pop(key, None)

        for f in feats:
            key = f.label
            seen.add(key)
            latched = ps._arc_latched.get(key, False)
            tips_ok = f.tips_visible
            tip_px = f.tip_pinch_px
            pinched = tips_ok and _engage_pinch(f)
            solo_ok = bool(f.solo_pinch_ok)
            ps._arc_last_tips[key] = (f.thumb_tip_xy, f.index_tip_xy)

            if not latched:
                # Solo-pinch grace only during pre-spawn hold (not after latch)
                if solo_ok:
                    ps._arc_solo_bad_s[key] = 0.0
                else:
                    ps._arc_solo_bad_s[key] = ps._arc_solo_bad_s.get(key, 0.0) + dt
                solo_fail = ps._arc_solo_bad_s.get(key, 0.0) >= solo_grace

                if not tips_ok:
                    ps._pinch_hold[key] = 0.0
                    ps._phase[key] = "IDLE"
                    continue
                # Brief solo noise: pause hold clock, don't wipe progress
                if not solo_ok and not solo_fail:
                    if pinched:
                        ps._phase[key] = "HOLD"
                    continue
                if solo_fail:
                    if ps._pinch_hold.get(key, 0.0) > 0.0:
                        print(
                            f"[plasma-dbg] RESET arc pinch hold hand={key} "
                            f"reason=not thumb-index-only "
                            f"(fist={f.is_fist} bad={ps._arc_solo_bad_s.get(key, 0.0):.2f}s)",
                            flush=True,
                        )
                    ps._pinch_hold[key] = 0.0
                    ps._phase[key] = "IDLE"
                    continue
                if pinched and solo_ok:
                    ps._pinch_hold[key] = ps._pinch_hold.get(key, 0.0) + dt
                    ps._phase[key] = "HOLD"
                    if ps._pinch_hold[key] >= hold_need:
                        # Final spawn gate: other tips still on T/I → do not latch
                        if not solo_ok:
                            ps._pinch_hold[key] = 0.0
                            ps._phase[key] = "IDLE"
                            continue
                        ps._arc_latched[key] = True
                        ps._phase[key] = "ACTIVE"
                        ps._pinch_hold[key] = 0.0
                        ps._arc_missing_s[key] = 0.0
                        ps._active_hold[key] = 0.0
                        ps._arc_solo_bad_s[key] = 0.0
                        ps._arc_did_stretch[key] = False  # must stretch before close-to-kill
                        print(
                            f"[plasma-dbg] START arc hand={key} after {hold_need:.1f}s hold "
                            f"tip_px={tip_px:.1f}",
                            flush=True,
                        )
                else:
                    if ps._pinch_hold.get(key, 0.0) > 0.0:
                        print(
                            f"[plasma-dbg] RESET arc pinch hold hand={key} "
                            f"({ps._pinch_hold.get(key, 0.0):.2f}s < {hold_need:.1f}s)",
                            flush=True,
                        )
                    ps._pinch_hold[key] = 0.0
                    ps._phase[key] = "IDLE"
            else:
                # Latched: other-fingertip / fist / loose engage do NOT kill — T/I only
                ps._arc_solo_bad_s[key] = 0.0
                # Arm close-to-kill once tips have clearly stretched (filament open)
                if tip_px >= stretch_arm_px(f):
                    ps._arc_did_stretch[key] = True
                # Break ONLY on deliberate tip close (tight), not spawn-engage distance
                if ps._arc_did_stretch.get(key) and _arc_close_kill(f):
                    ps._active_hold[key] = ps._active_hold.get(key, 0.0) + dt
                    if ps._active_hold[key] >= 0.28:
                        _clear_arc(key, "thumb-index closed", tip_px, ps._active_hold[key])
                    else:
                        ps._phase[key] = "ACTIVE"
                else:
                    ps._active_hold[key] = 0.0
                    ps._arc_missing_s[key] = 0.0
                    ps._phase[key] = "ACTIVE"

        # Hand lost: holdover for tracker flicker / handedness flip (not a break rule)
        for key in list(ps._arc_latched.keys()):
            if key in seen:
                continue
            if not ps._arc_latched.get(key):
                continue
            ps._arc_missing_s[key] = ps._arc_missing_s.get(key, 0.0) + dt
            if ps._arc_missing_s[key] >= 0.45:
                reason = f"hand {key} lost from tracker"
                ps.last_cutoff = f"Plasma arc off: {reason}"
                print(
                    f"[plasma-dbg] END arc hand={key} reason={reason} "
                    f"held={ps._arc_missing_s[key]:.2f}s",
                    flush=True,
                )
                del ps._arc_latched[key]
                ps._phase.pop(key, None)
                ps._pinch_hold.pop(key, None)
                ps._active_hold.pop(key, None)
                ps._min_gap.pop(key, None)
                ps._arc_missing_s.pop(key, None)
                ps._arc_solo_bad_s.pop(key, None)
                ps._arc_did_stretch.pop(key, None)
                ps._arc_last_tips.pop(key, None)
            else:
                ps._phase[key] = "ACTIVE"
        for key in list(ps._phase.keys()):
            if key not in seen and key not in ps._arc_latched:
                del ps._phase[key]
                ps._pinch_hold.pop(key, None)
                ps._active_hold.pop(key, None)
                ps._min_gap.pop(key, None)
                ps._arc_solo_bad_s.pop(key, None)

        ps.left_active = ps._phase.get("Left") == "ACTIVE"
        ps.right_active = ps._phase.get("Right") == "ACTIVE"
        # Press-to-glow charge: ramp 0→1 during HOLD, full once ACTIVE
        for label, set_charge, set_charging in (
            ("Left", "left_charge", "left_charging"),
            ("Right", "right_charge", "right_charging"),
        ):
            phase = ps._phase.get(label, "IDLE")
            if phase == "ACTIVE":
                setattr(ps, set_charge, 1.0)
                setattr(ps, set_charging, False)
            elif phase == "HOLD":
                held = ps._pinch_hold.get(label, 0.0)
                setattr(
                    ps,
                    set_charge,
                    float(max(0.0, min(1.0, held / max(hold_need, 1e-3)))),
                )
                setattr(ps, set_charging, True)
            else:
                setattr(ps, set_charge, 0.0)
                setattr(ps, set_charging, False)
        if left_f is not None:
            ps.left_mid = left_f.pinch_mid
        if right_f is not None:
            ps.right_mid = right_f.pinch_mid

    @property
    def shield_fold_charge(self) -> float:
        """0→1 over 2s fold; stays 1.0 while charged waiting for palms."""
        if self._shield_latched:
            return 0.0
        if self._fold_charged:
            return 1.0
        need = max(self.shield_fold_charge_s, 1e-3)
        return float(max(0.0, min(1.0, self._shield_fold_s / need)))

    @property
    def shield_fold_armed(self) -> bool:
        """True when 2s charge done — seam fully lit, waiting for open palms."""
        return self._fold_charged and not self._shield_latched

    def _fold_proximity(
        self, hands: dict[str, TrackedHand]
    ) -> tuple[bool, float]:
        """Return (folding, palm_distance_px). Uses any two tracked hands."""
        if len(hands) < 2:
            return False, 1e9
        vals = list(hands.values())
        a, b = vals[0], vals[1]
        d = math.hypot(
            a.palm_center[0] - b.palm_center[0],
            a.palm_center[1] - b.palm_center[1],
        )
        return d < self.shield_fold_close_px, d

    @staticmethod
    def _fold_open_palms_ok(feats: list[GestureFeatures]) -> bool:
        """Both palms open-ish toward camera — required before mandalas."""
        if len(feats) < 2:
            return False
        ok = 0
        for f in feats:
            if f.is_fist:
                continue
            if f.palm_facing_camera and f.open_count >= 3 and f.curl_score <= 0.55:
                ok += 1
            elif f.is_open_palm:
                ok += 1
        return ok >= 2

    def _update_fold_shield(
        self,
        feats: list[GestureFeatures],
        hands: dict[str, TrackedHand],
        dt: float,
    ) -> bool:
        """
        String-like charge, then palms-out for mandalas:
          0–1s fold — silent
          1–2s fold — seam charge glow
          2s      — CHARGED (seam bright) — mandalas NOT yet
          open palms toward camera — mandalas appear
        Fold again (~0.35s) after opening to dismiss.
        """
        self._fold_close_pending = False
        if self._fold_charged and not self._shield_latched:
            self._fold_charged_s = max(0.0, self._fold_charged_s - dt)
            if self._fold_charged_s <= 0.0:
                self._fold_charged = False
                print("[shield-dbg] charged expired — fold again", flush=True)

        if len(hands) < 2:
            if self._clock - self._fold_dbg_t >= 1.0:
                self._fold_dbg_t = self._clock
                print(
                    f"[shield-dbg] waiting: need 2 hands (have {len(hands)}) "
                    f"charge={self.shield_fold_charge:.2f} charged={self._fold_charged}",
                    flush=True,
                )
            return False

        folding, d = self._fold_proximity(hands)
        if not folding and d > self.shield_fold_open_px:
            self._fold_needs_release = False

        if folding:
            if self._fold_needs_release:
                self._shield_fold_s = 0.0
            else:
                self._shield_fold_s += dt
                if self._shield_latched:
                    if self._shield_fold_s >= self.shield_fold_close_s:
                        self._fold_close_pending = True
                elif (
                    not self._fold_charged
                    and self._shield_fold_s >= self.shield_fold_charge_s
                ):
                    # Charged only — wait for palms toward camera for mandalas
                    self._fold_charged = True
                    self._fold_charged_s = self.fold_charged_hold_s
                    self._shield_fold_s = self.shield_fold_charge_s
                    print(
                        "[shield-dbg] CHARGED — open both palms toward camera",
                        flush=True,
                    )
        else:
            if not self._fold_charged:
                self._shield_fold_s = 0.0

        if self._clock - self._fold_dbg_t >= 0.75:
            self._fold_dbg_t = self._clock
            print(
                f"[shield-dbg] d={d:.0f} fold={folding} "
                f"charge={self.shield_fold_charge:.2f} charged={self._fold_charged} "
                f"palms={self._fold_open_palms_ok(feats)} "
                f"latched={self._shield_latched} release={self._fold_needs_release}",
                flush=True,
            )

        # Mandalas only after charge AND palms open toward camera (not while folded)
        if (
            self._fold_charged
            and not self._shield_latched
            and not folding
            and self._fold_open_palms_ok(feats)
        ):
            self._fold_charged = False
            self._fold_charged_s = 0.0
            self._shield_fold_s = 0.0
            self._fold_needs_release = True
            print(f"[shield-dbg] palms open → mandalas (d={d:.0f})", flush=True)
            return True
        return False

    def _update_portal_cast(
        self,
        feats: list[GestureFeatures],
        hands: dict[str, TrackedHand],
        dt: float,
    ) -> bool:
        """
        Returns True once the MCU portal sequence has completed (OPEN phase).
        Idle / sitting / mere two-hand presence never returns True.
        """
        pc = self.portal_cast
        pc._phase_t += dt

        pair = self._find_portal_pose(feats)
        if pair is None:
            # Allow brief OPEN hold after cast even if hands move
            if pc.phase == PortalCastPhase.OPEN:
                pc.open_hold_s += dt
                if pc.open_hold_s > pc.open_hold_max_s:
                    self._reset_portal_cast("Portal closed")
                return pc.phase == PortalCastPhase.OPEN
            if pc.phase != PortalCastPhase.IDLE and pc._phase_t > pc.timeout_s:
                self._reset_portal_cast("")
            elif pc.phase in (PortalCastPhase.POSE, PortalCastPhase.SPINNING):
                # Lost pose — soft reset if gone too long
                if pc._phase_t > 0.45:
                    self._reset_portal_cast("")
            return False

        fwd_f, rear_f = pair
        pc.forward_label = fwd_f.label
        pc.forward_center = fwd_f.palm_xy
        pc.rear_center = rear_f.palm_xy
        hand = hands.get(fwd_f.label)

        if pc.phase == PortalCastPhase.IDLE:
            pc.phase = PortalCastPhase.POSE
            pc.pose_frames = 1
            pc.spin_accum = 0.0
            pc._last_twist = fwd_f.twist_angle if hand is None else hand.twist_angle
            pc._phase_t = 0.0
            pc.status = "Portal cast: hold pose…"
            return False

        if pc.phase == PortalCastPhase.POSE:
            pc.pose_frames += 1
            pc._last_twist = fwd_f.twist_angle if hand is None else hand.twist_angle
            pc.status = f"Portal cast: pose OK ({pc.pose_frames}) — spin forward hand"
            if pc.pose_frames >= pc.min_pose_frames:
                pc.phase = PortalCastPhase.SPINNING
                pc.spin_accum = 0.0
                pc._phase_t = 0.0
            return False

        if pc.phase == PortalCastPhase.SPINNING:
            twist = fwd_f.twist_angle if hand is None else hand.twist_angle
            if pc._last_twist is not None:
                d = twist - pc._last_twist
                d = (d + math.pi) % (2 * math.pi) - math.pi
                # Count deliberate spin (ignore tiny jitter)
                if abs(d) > 0.02:
                    pc.spin_accum += abs(d)
            pc._last_twist = twist
            # Also credit sustained high twist speed
            if fwd_f.twist_speed > 2.5:
                pc.spin_accum += dt * 0.85
            pct = min(1.0, pc.spin_accum / pc.spin_need_rad)
            pc.status = f"Portal cast: spinning… {int(pct * 100)}%"
            if pc.spin_accum >= pc.spin_need_rad:
                pc.phase = PortalCastPhase.OPEN
                pc.open_hold_s = 0.0
                pc._phase_t = 0.0
                pc.status = "Portal OPEN"
                print("Portal cast complete → L/R gateways")
                return True
            return False

        if pc.phase == PortalCastPhase.OPEN:
            pc.open_hold_s += dt
            pc.forward_center = fwd_f.palm_xy
            pc.status = "Portal OPEN"
            if pc.open_hold_s > pc.open_hold_max_s:
                self._reset_portal_cast("Portal closed")
                return False
            return True

        return False

    def _find_portal_pose(
        self, feats: list[GestureFeatures]
    ) -> tuple[GestureFeatures, GestureFeatures] | None:
        """
        Forward hand: two fingers up, raised / closer.
        Rear hand: the other hand, farther back (depth or lower).
        Rejects single-hand and idle symmetric two-hand poses.
        """
        if len(feats) < 2:
            return None

        candidates: list[tuple[GestureFeatures, GestureFeatures]] = []
        for i, a in enumerate(feats):
            if not a.is_two_up:
                continue
            for j, b in enumerate(feats):
                if i == j:
                    continue
                # Rear hand should not also be a clear open palm facing camera
                # (sitting with both palms up) — prefer curled / back / lower
                if b.is_open_palm and b.open_count >= 4 and abs(a.depth_z - b.depth_z) < 0.01:
                    continue
                # Depth: forward closer to camera (more negative z)
                depth_ok = a.depth_z <= b.depth_z - self.portal_cast.depth_sep
                # Or raised: forward higher on screen (smaller y)
                raise_ok = a.palm_xy[1] <= b.palm_xy[1] - self.portal_cast.raise_sep_px
                # Or clearly in upper half while rear is lower
                upper_ok = a.palm_xy[1] < b.palm_xy[1] and a.palm_xy[1] < (
                    min(a.palm_xy[1], b.palm_xy[1]) + abs(a.palm_xy[1] - b.palm_xy[1]) * 0.5
                )
                if depth_ok or raise_ok or (upper_ok and a.depth_z <= b.depth_z):
                    candidates.append((a, b))

        if not candidates:
            return None
        # Prefer largest depth separation
        candidates.sort(key=lambda pair: pair[0].depth_z - pair[1].depth_z)
        return candidates[0]

    def _reset_portal_cast(self, msg: str = "") -> None:
        self.portal_cast = PortalCastState(status=msg)

    def _classify(self, feats: list[GestureFeatures]) -> Gesture:
        if not feats:
            return Gesture.NONE

        # While a portal cast is in progress, don't steal to other modes
        if self.portal_cast.phase in (
            PortalCastPhase.POSE,
            PortalCastPhase.SPINNING,
            PortalCastPhase.OPEN,
        ):
            return Gesture.NONE

        palms = [f for f in feats if f.is_open_palm]
        fists = [f for f in feats if f.is_fist]
        rings = [f for f in feats if f.is_ring]

        for f in fists:
            if f.twist_speed >= self.rewind_twist_threshold:
                return Gesture.REWIND_TWIST

        # Never open portals from dual palms / dual rings alone — sequence only
        if fists:
            return Gesture.TIME_FIST
        if rings and len(rings) == 1:
            return Gesture.SPELL_RING
        # Open-palm alone does NOT raise shield — fold-hands path only
        _ = palms  # kept for diagnostics / future dual-palm cues
        return Gesture.NONE

    def _debounce(self, raw: Gesture) -> Gesture:
        if raw == Gesture.NONE:
            return Gesture.NONE
        if raw == Gesture.DUAL_RINGS:
            # Sequence already validated — open immediately
            return Gesture.DUAL_RINGS
        need = 3 if raw == Gesture.REWIND_TWIST else self.confirm_frames
        recent = list(self._history)[-need:]
        if len(recent) >= need and all(g == raw for g in recent):
            return raw
        return Gesture.NONE

    def _describe(self, g: Gesture, feats: list[GestureFeatures]) -> str:
        names = {
            Gesture.NONE: "Gestures: ring=arc | palm=shield | ✌️fwd+spin=portal | fist=time",
            Gesture.SPELL_RING: "Gesture: SLING RING → Spell Arc",
            Gesture.OPEN_PALM: "Gesture: OPEN PALM → Shield",
            Gesture.DUAL_RINGS: "Gesture: PORTAL CAST → Gateways",
            Gesture.TIME_FIST: "Gesture: FIST → Time Gem (twist to rewind)",
            Gesture.REWIND_TWIST: "Gesture: TWIST FIST → REWIND",
        }
        base = names.get(g, "")
        if self.portal_cast.phase != PortalCastPhase.IDLE and self.portal_cast.status:
            base = f"{base} | {self.portal_cast.status}" if g != Gesture.NONE else self.portal_cast.status
        if feats:
            tip = ", ".join(
                f"{f.label}:{'ring' if f.is_ring else 'palm' if f.is_open_palm else 'fist' if f.is_fist else '✌️' if f.is_two_up else '—'}"
                for f in feats
            )
            return f"{base}  [{tip}]"
        return base
