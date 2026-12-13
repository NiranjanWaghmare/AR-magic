# Plasma Debug — Single-Hand Arc Mid-Stretch Drop

**Date:** 2026-12-13  
**Mode:** Diagnose only (no behavior change applied)  
**App PID during capture:** 29361  
**Artifacts:**
- Screen capture: [`plasma_debug.mov`](plasma_debug.mov) (~15MB, ~30s, full display Capture screen 0 @ 15fps)
- Frame logs: `/tmp/plasma_diag.log` (`[plasma-dbg]` lines)
- Meta: `/tmp/plasma_diag_meta.txt` (`DIAG_ISO=2026-12-13T13:34:52+0530`, `REC_T0=1797149102.365`)

Video and log share wall-clock start around the Terminal relaunch; ffmpeg `REC_T0` marks recording start. Open `plasma_debug.mov` alongside END events below to visually confirm arcs vanishing as fingers spread.

---

## Root cause (single-hand only)

**The single-hand arc is killed by a tip–tip distance release gate.**

In `tracking/gestures.py` → `_update_plasma` (single-hand branch):

```text
engage  = max(34.0, palm_span * 0.36)
release = max(58.0, palm_span * 0.65)

# while latched:
if tip_pinch_px >= release:   # ← THIS ENDS THE ARC
    clear ACTIVE / unlatch
```

Stretching thumb and index **is** increasing `tip_pinch_px`. As soon as it crosses ~**58 px** (dominant floor; `0.65 * palm_span` was ~37–46 px in this session so the floor won), the code treats that as “pinch released” and clears the arc — even though both tips remain visible (`tips_vis=True` on the frames leading into END).

### Log evidence (dominant pattern)

Of **17** `END arc` events in the 30s capture, **13** were:

```text
tip distance Npx >= release threshold 58.0px (max(58, 0.65*palm_span=…))
```

Examples from `/tmp/plasma_diag.log`:

| tip_px at END | release lim | notes |
|---------------|-------------|--------|
| 58.4–64.4     | 58.0        | dies right at stretch past ~58px |
| 75.9, 91.1, 103.1, 113.6 | 58.0 | clear mid-stretch while tips still tracked |

Secondary (not the mid-stretch bug):
- **3×** `hand … lost from tracker` (hand left MediaPipe feats)
- **2×** `END all plasma … gesture=OPEN_PALM took over` (shield mode wipes plasma)

---

## Single-hand vs two-hand — what differs

| | **Two-hand string** (works) | **Single-hand arc** (drops) |
|--|-----------------------------|------------------------------|
| What “stretch” means | Distance **between hands** (`string_span` = left pinch_mid ↔ right pinch_mid) | Distance **between thumb tip & index tip** (`tip_pinch_px`) |
| What must stay pinched | Each hand’s tip–tip gap stays **small** | Same metric is also used as stretch → conflict |
| Max stretch cutoff | **None** (explicitly no inter-hand max) | **Yes:** `tip_pinch_px >= max(58, 0.65*palm_span)` ends the effect |
| Latch lifetime | Stays while both hands tip-pinched; grace if hand flickers | Stays only while `tip_pinch_px < release` |

**Specific condition the single-hand path has that two-hand does not:**

> A **hard upper bound on thumb↔index pixel distance** (`release = max(58, 0.65 * palm_span)`) that clears `ACTIVE` when crossed.

Two-hand never applies an upper bound to stretch distance; it only requires each hand’s local pinch to stay closed. Single-hand incorrectly uses “tips far apart” as release, which is the same motion as stretching the arc.

Lifecycle lives in `gestures._update_plasma`, not in `effects/pinch_plasma.py` draw code. The effect file only skips drawing when inactive; the mid-stretch kill is the gesture gate above.

---

## Proposed minimal fix (not implemented)

1. **Engage** when tips visible and `tip_pinch_px < engage` (keep current engage).
2. Once **latched**, keep `ACTIVE` while tips stay visible — **do not** clear when `tip_pinch_px` grows (remove / ignore the `tip_px >= release` branch for ending).
3. **End only when:**
   - `tips_visible` becomes false / hand lost from tracker, **or**
   - deliberate end: e.g. tips return to a tight re-pinch after having spread (optional), or an explicit “released” gesture — **not** “tips got farther apart”.
4. Leave **two-hand string** logic unchanged.

Optional: keep a very large safety cap only for absurd tracking jumps; do not use ~58px.

---

## How to verify after a future fix

1. Pinch → latch (log `START arc`).
2. Spread tips past 58px, 100px, full open — arc must stay; no `END … release threshold`.
3. Hide hand / lose tips — expect `END … tips_visible` or hand lost.
4. Diff video `plasma_debug.mov` against new session for visual confirmation.

---

## Shield note

Shield sticky/cutoff was separately reported; this doc focuses on **single-hand plasma** per latest scope. Shield logging was not required for this analysis pass.
