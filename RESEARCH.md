# MCU Doctor Strange — Gesture & VFX Research

Research pass for aligning `doctor-strange-ar` with film references from *Doctor Strange* (2016), *Avengers: Infinity War / Endgame*, and *Doctor Strange in the Multiverse of Madness* (2022). Sources: Art of VFX interviews (Method, RISE, Framestore, Ceretti), Sci-fi Interfaces sling-ring notes, Derrickson/JayFunk gesture choreography coverage, Marvel.com / Waldron on the third eye, Infinity War dusting VFX notes.

**Implementation policy:** Third eye and snap-to-vanish are documented here for reference only. Both remain **fully removed** from the running app (user rejected visual quality).

---

## 1. Sling ring portal

### Film behavior
- Sorcerer visualizes destination, holds the **sling-ring hand upright / steady**, and **swirls the free hand in a circle** (often described as widdershins) until a gateway opens ([Sci-fi Interfaces](https://scifiinterfaces.com/2017/08/08/sling-ring/); Kamar-Taj training scene descriptions).
- Portal rim is a **rotating ring of yellow/orange sparks** with tangential emission, slight asymmetry/wobble, and physical spark behavior—not abstract “pixie dust” (Blender community recreations matching Method/RISE look; [Art of VFX — RISE](https://www.artofvfx.com/doctor-strange-florian-gellinger-vfx-supervisor-rise-visual-effects-studios/)).
- Endgame scaled the same recognizable spark-ring language to army-sized portals (Weta / Matt Aitken).

### App mapping
- **Gesture:** two-finger forward hand raised + rear hand back + spin accumulation (`PortalCastPhase`) — webcam stand-in for “ring hand steady / free hand circle.”
- **Look:** dense concentric bands, rune fill between rings, path-following luminous strokes, orange-gold palette (`portals.py` + `runes.render_portal_border`).
- **Sling-ring spell arc** (thumb–index circle, not full portal): upgraded to shield-parity mandala tile — white-yellow cores, soft yellow glow, layered geometry, ring-following aura (`spell_arc.py`, `runes._draw_sling_ring_mandala`, sprite stroke brighten).

---

## 2. Open-palm energy shield / Tao Mandala

### Film behavior
- Ancient One / Strange **draw mandalas with precise finger-tutting** timed to spline geometry; particles “draw on” the shape ([Method Studios — Chad Wiebe](https://www.artofvfx.com/doctor-strange-chad-wiebe-vfx-supervisor-method-studios/)).
- Shields project from an **open, facing palm** as intricate orange-gold mandalas of light (comics-inspired rune shields; Ceretti: Eldritch magic as light-painting / real sparks acting supernaturally).
- Choreography by JayFunk; Derrickson designed gestures to *build* the mandala piece by piece (Vulture / Stack Exchange summaries).

### App mapping
- **Trigger tightened:** all four fingers extended + spread, low curl, **palm normal facing camera**, **fingers raised** (rejects arms-down / partial open / edge-on). See `analyze_hand` + `_palm_facing_camera` / `_fingers_raised` in `tracking/gestures.py`; `palm_shield.py` still gates on `is_open_palm`.
- **Look:** Tao Mandala tile, luminous strokes, gold aura, ROI bloom, optional face wash (`face_light.apply_shield_face_light`).

---

## 3. Pinch / plasma between fingers

### Film behavior
- Zealots / sorcerers form **Eldritch whips between the fingers**; energy origin emphasized with hand subsurface glow ([RISE — Florian Gellinger](https://www.artofvfx.com/doctor-strange-florian-gellinger-vfx-supervisor-rise-visual-effects-studios/)).
- Whips: multi-strand, oscillating when slack, straighter when pulled; orange sparks (welding + ember mix), cool/fade; smoke + interactive light (RISE / Framestore).
- Training scenes show failed casts as **small sparks from fingertip motions** before full sigils form.

### App mapping
- **Gesture:** pinch thumb–index closed → brief hold → spread open → plasma active (`PinchPlasmaState` in `gestures.py`).
- **Single hand:** crackling Bézier arc between thumb tip and index tip + endpoint glow + spark ticks (`effects/pinch_plasma.py`).
- **Two hands:** multi-strand plasma string between left/right pinch midpoints.
- Wired as overlay in `app.py` when not in shield/portal mode; does not steal open-palm or portal cast.

---

## 4. Snap / vanish (reference only — **NOT implemented**)

### Film behavior
- Thanos Infinity Gauntlet snap (*Infinity War*): victims **dust / flake away** in a wave; designed for finality, not teleport (Weta / Dan DeLeeuw; Feige: avoid “beamed away” look). Power-Stone-led ash after earlier multi-stone light versions were rejected.

### App status
- `dust_vanish.py` may remain on disk; **unwired** from `app.py` / gesture controller. No snap detection, no S-key, no dust draw. **Do not restore.**

---

## 5. Two-hand plasma / energy string

### Film behavior
- Same Eldritch whip language spanning between hands or from hand to target; strands split, oscillate, pull taut; orange spark emission along guides (RISE opening sequence / Zealot restraints).

### App mapping
- Dual `PinchPlasmaState` ACTIVE on Left + Right → `two_hand_string` multi-strand draw in `pinch_plasma.py`.

---

## 6. Third eye (reference only — **NOT implemented**)

### Film behavior
- *Multiverse of Madness*: after Darkhold dreamwalking, Strange sprouts a **third eye on the forehead** (same corruption mark as Sinister Strange). Waldron: Darkhold toll; for Strange the eye, for Wanda burnt fingers ([Marvel.com](https://www.marvel.com/articles/movies/doctor-strange-in-the-multiverse-of-madness-dreamwalking-incursions)). Mid-credits: eye opens again entering the Dark Dimension with Clea.

### App status
- `third_eye.py` may remain on disk; **fully unwired**. No forehead draw, no gesture. **Do not restore.**

---

## 7. Color palette & glow treatment

### Film language
- **Eldritch magic:** fiery **yellow / orange / amber**, light-based, photographic sparks (Framestore; Ceretti: mundane sparks behaving magically).
- Shorter sparks preferred over long-exposure fantasy streaks.
- Portals & mandalas share the same spark family so audiences instantly recognize the magic system (Endgame portal continuity).

### App mapping
- Shared MCU gold pipeline: luminous white-yellow stroke cores, soft yellow halo, orange-gold fills (`runes._luminous_stroke`, sprite tint/brighten, ROI gold bloom, face light wash).

---

## Changes applied from this pass

| Area | Change |
|------|--------|
| Sling ring / spell arc | Shield-parity mandala tile, stroke boost, ring-geometry aura, gold bloom |
| Palm shield trigger | Palm-facing-camera + fingers-raised + stricter open/spread |
| Portal | Existing MCU cast sequence + rebuilt spark rim retained |
| Pinch plasma | New effect + gesture state; single + two-hand string |
| Face lighting | Retained on shield mode |
| Third eye / snap | Documented only; remain removed |

---

## Primary sources

1. https://scifiinterfaces.com/2017/08/08/sling-ring/
2. https://www.artofvfx.com/doctor-strange-chad-wiebe-vfx-supervisor-method-studios/
3. https://www.artofvfx.com/doctor-strange-florian-gellinger-vfx-supervisor-rise-visual-effects-studios/
4. https://www.artofvfx.com/doctor-strange-stephane-ceretti-production-vfx-supervisor/
5. https://www.framestore.com/work/doctor-strange
6. https://www.marvel.com/articles/movies/doctor-strange-in-the-multiverse-of-madness-dreamwalking-incursions
7. Infinity War dusting: VFX Voice / ComicBook Feige & DeLeeuw interviews
8. Derrickson + JayFunk gesture choreography (Vulture / CheatSheet summaries)
