# EmberDrift Architecture

Companion to the module-header docstrings — read those for per-file detail;
read this for the system view and the extension recipes.

## 1. Data flow

```
 Windows mixer (DJ software output)
        │  WASAPI loopback (pyaudiowpatch)
        ▼
 ┌─ audio thread ────────────────────────────────────────────────┐
 │ capture.AudioCapture._callback: int16/float32 → float32 mono  │
 │                  └─► RingBuffer.write()      [the ONE lock]   │
 └───────────────────────────────────────────────────────────────┘
        │ ring.snapshot(n_big)            (render thread, per frame)
        ▼
 analysis.AudioAnalyzer.process ──► Features
   big FFT (≤3 Hz bins) → 7 band envelopes (linear AGC → log shape)
   small FFT (43 ms)    → RMS, spectral flux, onset detector
   big spectrum         → log-f spectrograph column
        │
        ▼
 mapping.Mapper.update ──► RenderParams        ◄── THE PATCHBAY
   zoom spring, rotation kicks, exposure, decay, palette phase,
   evolution-speed multiplier, wobble amount, ring radii
        │                                 │
        │                                 ▼
        │                  evolve.Evolver.update / .current
        │                    A→B crossfade clock → blended Genome
        │                    (pre-flight validated, wobbled)
        ▼                                 │
 genome.pack_uniforms(Genome) ────────────┘
        │
        ▼
 engine.RenderEngine.frame
   decay → N×(iterate TF → splat add) → ring column → tonemap → spectro
        │
        ▼
 GLFW window on the projector (ui/window.py)
```

## 2. Threading model

Exactly **two** threads touch shared state:

| Thread          | Owns                                   | Shares                |
|-----------------|----------------------------------------|-----------------------|
| PortAudio audio | format conversion, downmix             | `RingBuffer` (writer) |
| render/main     | everything else: DSP, evolution, GL, UI| `RingBuffer` (reader) |

The ring buffer's single `threading.Lock` is held only for short numpy
copies. GLFW callbacks execute inside `poll()` on the render thread, so
`Controls` needs no synchronization. There are no other threads, queues,
or shared objects — if you add one, document it here.

## 3. Module map

```
main.py                 CLI, wiring, the loop, console stats
emberdrift/
  config.py             all tunables (dataclasses + JSON overrides)
  audio/capture.py      WASAPI loopback, RingBuffer
  audio/analysis.py     FFTs → Features (bands/rms/centroid/flux/onset/col)
  mapping.py            Features → RenderParams (routing table in header)
  genome/genome.py      XForm/Genome, variations (CPU), palettes, packing
  genome/evolve.py      Evolver (crossfade clock, validation, wobble)
  render/engine.py      moderngl objects + frame graph
  render/spectro.py     ring history texture
  render/glsl/*.vert/frag  the five GPU programs (heavily commented)
  ui/window.py          GLFW, monitors, hotkeys
tests/test_core.py      headless math tests
```

Dependency direction is strictly downward in that listing: `render/` and
`ui/` import nothing from each other; `mapping`/`genome`/`audio` are
GL-free and import only `config` (+ numpy). That separation is what makes
the math testable without a GPU — preserve it.

## 4. Anatomy of one frame

1. `poll()` — drain hotkeys, maybe `engine.resize()`.
2. `ring.snapshot(n_big)` → `analyzer.process()` → `Features` (~0.5 ms CPU).
3. `mapper.update()` → `RenderParams`; user trims (exposure/evo) applied.
4. `evolver.update(dt, evo_speed_mult)` advances the crossfade clock;
   `evolver.current(now, wobble_mult)` returns the blended+wobbled genome.
5. `pack_uniforms()` → flat float32 arrays.
6. `engine.frame()`:
   * palette strip upload (256×3 bytes);
   * decay pass (accumulator ×= decay — the trails);
   * ×`iters_per_frame`: transform-feedback iterate, additive point splat;
   * spectrograph column upload (1×bins texels);
   * tonemap to screen (log-density develop);
   * optional additive spectro ring.
7. `swap()` (vsync), stats once per second.

GPU cost is dominated by splatting `points × iters` additive points; CPU
cost by two rFFTs. Both are far under a 60 fps budget on target hardware.

## 5. Extension recipes

### Add a flame variation  ⚠ two-file parity contract
1. `genome/genome.py`: append the numpy function to `VARIATION_FUNCS`,
   its name to `VARIATION_NAMES`, bump `NUM_VARIATIONS`.
2. `render/glsl/iterate.vert`: bump `NUM_VAR`, add the matching
   `w = u_var[base + K]` branch **with identical math and the
   theta = atan2(x, y) convention**.
3. Optionally weight it in `_VAR_SAMPLING_W` so the generator picks it.
4. Run `python -m tests.test_core` (CPU side), then `--no-audio --seed 1`
   and eyeball it (GPU side).
The CPU copy isn't decoration — pre-flight validation simulates genomes
with it, so a mismatch means validation approves things the GPU then
renders differently.

### Add an audio→visual route
All in `mapping.py`: add a gain to `config.MapCfg`, compute in
`Mapper.update()`, document the row in the header routing table. If the
target is a new shader knob, add a field to `RenderParams`, a uniform to
the shader, and a `_set()` line in `engine.frame()`.

### Add a hotkey
`ui/window.py` (`Controls` flag + `_on_key` branch + header table) →
handle it in `main.py`'s control block → add the row to README's table.

## 6. Invariants & gotchas

* **No instant genome swaps.** Anything that changes the visible genome
  must go through the Evolver's fade clock. Grep for `lerp_genome` — it
  should have exactly one render-path caller.
* **CPU/GPU variation parity** (recipe above).
* **AGC is linear-domain first, log-shaping second** — see the comment in
  `analysis.process()`; reversing the order silently kills band contrast.
* **Decay-in-place blend trick**: the decay pass writes the FBO it samples
  *only via blending* (`ZERO, SRC_COLOR`), which is legal; sampling the
  attached texture in that pass would not be.
* **Uniform writes tolerate KeyError** — GLSL compilers prune unused
  uniforms; `_set`/`_write` are deliberately forgiving.
* **Latency**: features lag audio by roughly the small-FFT half-window
  (~21 ms) + one frame — below human AV-sync perception (~45 ms); the big
  FFT's longer window only smooths *band* values, it doesn't delay onsets.
* `ctx.point_size` is set host-side; shaders never write `gl_PointSize`
  (avoids `GL_PROGRAM_POINT_SIZE` driver variance).
