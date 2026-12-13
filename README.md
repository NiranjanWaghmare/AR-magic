# Doctor Strange AR

Real-time mystical AR effects over your Mac webcam — sling-ring spell arcs, palm shields, dual portals, and an Eye-of-Agamotto time rewind — driven by **OpenCV** capture, **MediaPipe Hands** (21 landmarks / hand + held-prop tracking), and **Cairo / OpenGL-style** overlays.

## Effects

| Key | Mode | What you see |
|-----|------|----------------|
| `1` | Spell Arc | Golden MCU-style concentric rings between thumb & index, Sanskrit/Devanagari runes, ember particles, depth shading |
| `2` | Palm Shield | Translucent golden energy disc on the palm with the same rune treatment + glow |
| `3` | Portals | Dual ovals: **right** portal shows the view around the **left** hand and vice versa, with a swirling sling-ring border |
| `4` | Time Gem | Green rotating mandala; orbiting particles speed up when you twist your hand. Press `4` again (or `R`) to play the ~10s buffer **backward** |

### Rewind limitation (important)

The time gem keeps a rolling frame buffer of about **10 seconds**. Rewind only reverses motion that was captured **inside that buffer**. A half-full water bottle will visibly un-pour / un-move only for poses recorded in the last ~10s — older motion is outside the window and cannot rewind.

Held objects (bottles, wands, phones) are tracked via non-skin blobs inside the hand grip ROI so effects can anchor to the **prop**, not only skin landmarks.

## Requirements

- macOS with a webcam
- Python **3.11 or 3.12**
- Homebrew packages for Cairo:

```bash
brew install cairo pkg-config
```

- Camera permission for Terminal / iTerm / Cursor (System Settings → Privacy & Security → Camera)

## Setup

```bash
cd ~/doctor-strange-ar
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The first run downloads the MediaPipe `hand_landmarker.task` model into `models/`.

## Run

```bash
source .venv/bin/activate
python main.py
```

Optional camera index:

```bash
python main.py --camera 0
```

## Hand gestures (primary)

| Gesture | Effect |
|---------|--------|
| **Sling ring** — thumb + index circle, other fingers curled | Spell arc |
| **Open palm** — fingers spread | Palm shield |
| **Dual rings** — both hands (or two open palms) | Twin portals on the **left & right** of the screen (MCU sling-ring style, not on the hands) |
| **Closed fist** | Time gem mandala |
| **Twist a closed fist** | Rewind (~10s buffer) |
| **Snap** — quick thumb flick / pinch close | Thanos-style golden dust disintegration |
| **✌️ Two fingers up** | Toggle third eye on the forehead |

**Clap once to start** hand tracking; **clap again to stop** (microphone, or smash both hands together). Spacebar also toggles. While stopped, the webcam stays up with no tracking/FX.

Idle hands (while tracking) draw **no** FX until a gesture. Press `H` for the animated gesture guide panel.

## Keybindings

| Key | Action |
|-----|--------|
| `1` | Spell arc |
| `2` | Palm shield |
| `3` | Left/right portals |
| `4` | Time gem / rewind |
| `5` | Toggle third eye |
| `H` | Toggle gesture guide |
| `S` | Force snap / dust test |
| `0` | Clear FX / idle |
| `R` | Rewind |
| `G` | Toggle gesture control |
| `L` | Landmark debug |
| `Q` / `Esc` | Quit |

## Package layout

```
doctor-strange-ar/
├── main.py                 # Entry point
├── requirements.txt        # Pinned macOS deps
├── README.md
├── models/                 # Downloaded Hand Landmarker model
└── doctor_strange_ar/
    ├── app.py              # Capture → track → effects loop
    ├── config.py
    ├── capture/            # OpenCV webcam
    ├── tracking/           # MediaPipe Hands + held-prop ROI
    ├── effects/            # Spell arc, shield, portals, time gem
    └── rendering/          # Cairo runes, particles, depth/OpenGL bloom
```

## Art direction

Overlays use Sanctum gold / sling-ring amber and Time Stone green, concentric rune rings, Devanagari glyph placement, ember/chronal particles, oval portal swirl borders, and depth shading from landmark `z` — not placeholder cubes or flat HUDs.

## Troubleshooting

- **Black window / no camera**: grant Camera access, try `--camera 1` if Continuity Camera stole index 0.
- **`cairo` import error**: `brew install cairo pkg-config` then reinstall `pycairo` inside the venv.
- **Slow FPS**: close other camera apps; 720p is the default in `config.py`.
