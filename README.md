# EmberDrift v0.1

> **Alpha.** The mathematics is tested. The visuals and Windows sound capture have
> not yet been tested on real hardware, so try it before you rely on it at a show.

Offline, audio-reactive **fractal-flame visualizer** for live DJ sets.
Captures whatever Windows is playing (WASAPI loopback — no virtual cables,
no drivers, no network), renders a continuously **evolving** flame on your
projector, and wraps a polar **spectrograph ring** around it covering
subsonic through ultrasonic content.

Design pillars, in order:

1. **Never shuffle.** The visible image is always an interpolation between
   two validated genomes (Electric-Sheep-style crossfade). There is no code
   path that hard-cuts to a new preset — even the "next" hotkey only
   compresses the current fade. See `emberdrift/genome/evolve.py`.
2. **Fully offline.** Zero network code anywhere in the project. `pip
   install` needs internet once; the running app never does. Mountainside-safe.
3. **A live tool.** Fullscreen to any monitor, hotkeys for everything,
   1080p native and 4K-capable, and it *stays up* — degenerate genomes are
   rejected before they render, capture failure falls back to demo visuals
   instead of exiting.
4. **Auditable.** ~2,750 lines across 11 focused Python modules + 7 small
   shaders; every module
   header documents its data flow; `docs/ARCHITECTURE.md` maps the whole
   system; the math core is unit-tested headless.

---

## Requirements

* Windows 10/11 (capture path is Windows-only in v0.1; see Roadmap)
* Python 3.10+
* A GPU/driver with OpenGL 3.3 (anything from the last ~15 years)

```
pip install -r requirements.txt
```

---

## ⚠ Audio routing — read this before your first show

**WASAPI loopback can only hear what passes through the Windows shared
mixer.** Most DJ software (Serato, Traktor, rekordbox…) talks to your audio
interface via **ASIO** or **WASAPI exclusive mode**, which *bypasses* the
Windows mixer entirely — EmberDrift would capture silence.

Pick one fix:

1. **Route a second output through Windows** *(recommended)* — send your
   booth/monitor output to a normal Windows playback device (your
   interface's secondary outs, or even the laptop's own output) and point
   EmberDrift at it with `--audio-device "substring"`. Master chain stays
   on ASIO, untouched.
2. **Hardware loopback** — many interfaces (e.g. most RME, MOTU, Focusrite
   via their mixer apps) expose a loopback channel that appears as a
   Windows recording device.
3. **VB-Audio Cable** — a free local virtual device (not a network
   protocol; offline-safe). Send a copy of your output to the cable, set
   `--audio-device "CABLE"`.

If your DJ app outputs via plain shared-mode WASAPI or DirectSound, none of
this applies — the default device capture just works.

Verify with `python main.py --list-audio`, then watch the 1 Hz console
stats: the `bands` digits should dance when music plays.

---

## Quickstart

```bash
python main.py --list-monitors          # find the projector index
python main.py --list-audio             # find your loopback device

# Soundcheck in a window, synthetic demo features (no capture needed):
python main.py --no-audio

# The show: fullscreen on monitor 1, default output device capture:
python main.py --monitor 1

# Explicit device + saved starting genome:
python main.py --monitor 1 --audio-device "CABLE" --genome genomes/fav.json
```

## Hotkeys

| Key       | Action                                                      |
|-----------|-------------------------------------------------------------|
| `ESC`     | quit                                                        |
| `SPACE`   | freeze/unfreeze evolution (audio reactivity keeps running)  |
| `N`       | next genome — compresses the fade to ~3 s (smooth, no cut)  |
| `S`       | spectrograph ring on/off                                    |
| `-` / `=` | exposure down/up                                            |
| `[` / `]` | evolution speed down/up                                     |
| `G`       | save the currently visible genome → `genomes/*.json`        |
| `P`       | screenshot → `screenshots/` (needs Pillow)                  |
| `D`       | print debug stats now                                       |
| `F11`     | toggle fullscreen                                           |

---

## Performance & 4K

Defaults (1 M points × 4 iterations, render scale 1.0) target 1080p60 on a
mid-range GPU with headroom. For 4K:

* Try native first: `--monitor N`. The accumulation buffer is RGBA16F at
  output resolution; modern cards handle it.
* If frames drop: `--scale 0.75` (renders at 75 %, upscales — in motion,
  with this content, effectively invisible) before reducing `--points`.
* More GPU than you need? `--points 2000000 --iters 6` densifies the flame.

Brightness is density-normalized: changing points/iters/scale/resolution
does not silently re-expose the image (`render/engine.py` header).

## Sample rates, subsonics, ultrasonics

Analysis spans **16 Hz → 0.95 × Nyquist** of the *capture* stream. WASAPI
loopback delivers the device's mix format, so the ceiling is set in Windows:
Sound settings → your device → Advanced → e.g. **24-bit, 192000 Hz** gives
analysis up to ~91 kHz; the FFT auto-grows (up to 65536 points) to keep
~3 Hz resolution in the subsonic band. At a standard 48 kHz the ceiling is
~22.8 kHz — that limit is physics (Nyquist), not software.

## Configuration

Every tunable lives in `emberdrift/config.py` (documented inline).

```bash
python main.py --dump-config my.json    # write all defaults
python main.py --config my.json        # run with overrides
```

Crossfade/hold timing (`evolve`), audio→visual gains (`map`), band edges
(`analysis`), tonemapping (`render`) are all there. Unknown keys warn at
startup instead of failing — typo protection for 2 a.m. edits.

## Troubleshooting

* **Black/sparse flame, audio fine** — wait one crossfade; if persistent,
  press `N`. Pre-flight validation makes this rare.
* **`bands 0000000` while music plays** — you're in the ASIO trap above.
* **Beats not detected** (`beats/s 0`) — onset detector watches 30–200 Hz
  flux; for kickless material lower `analysis.onset_threshold_k` to ~1.6.
* **Banding on the projector** — set `render.accum_dtype` to `"f4"`.
* **Window opens then closes** — read the console; usually the OpenGL 3.3
  or device-resolution message.

## Validation status (honesty section)

* Built and reviewed against moderngl 5.x / GLFW / PyAudioWPatch APIs; the
  **math core** (DSP, genome, evolution, mapping — everything in
  `tests/test_core.py`) is unit-tested and passing.
* The **GL and audio-device paths cannot execute in the build sandbox** (no
  GPU/audio hardware there), so first run on real hardware may surface
  driver/format quirks. The code fails loudly with actionable messages;
  please include the console output when you report a problem.

## Roadmap

* **Spout output** — share the rendered texture with OBS/Resolume (local,
  offline) for recording or VJ mixing.
* **MIDI control** — map controller knobs onto `mapping.py` parameters
  (python-rtmidi); the patchbay was structured for this.
* **Cross-platform capture** — Linux (PipeWire monitor sources) / macOS;
  render/UI layers are already portable.
* Final-xform support and a larger variation library.

## Attribution

Variation formulas follow Scott Draves & Erik Reckase, *The Fractal Flame
Algorithm* (the flam3 paper). Implementation is original to this project.
EmberDrift is a working title — rename at will.

## Licence

**The visuals you make with EmberDrift are yours to use, including at paid shows.** You do not need a commercial licence for that.

Licensed under AGPL-3.0; see [LICENSE](LICENSE). Commercial licences are available from Griswold & Hamilton Technologies LLC.
