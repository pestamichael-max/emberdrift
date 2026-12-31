"""
config.py — Single source of truth for every tunable in EmberDrift.

AUDIT NOTES
-----------
* Nothing else in the codebase hardcodes a "magic number" that a user might
  reasonably want to change. If you find one elsewhere, it belongs here.
* Config is plain dataclasses → trivially serializable to/from JSON.
* `load_config(path)` performs a *shallow per-section* merge: unknown keys in
  the JSON file are reported (typo protection) rather than silently ignored.
* No network access anywhere in this module (or the project). Fully offline.

Sections
--------
AudioCfg    — capture device / sample handling
AnalysisCfg — FFT sizes, band edges, envelope time constants
RenderCfg   — resolution scaling, point counts, tonemapping
EvolveCfg   — genome crossfade / drift timing ("no shuffle" behavior lives here)
MapCfg      — audio→visual routing gains (see mapping.py for the patchbay)
"""

from __future__ import annotations

import dataclasses
import json
import sys
from dataclasses import dataclass, field


# --------------------------------------------------------------------------- #
# Audio capture
# --------------------------------------------------------------------------- #
@dataclass
class AudioCfg:
    # Substring match against WASAPI loopback device names ("" = default
    # output device's loopback). See README "Audio routing" — this is the
    # most important runtime setting in the whole app.
    device_substring: str = ""
    # Callback chunk size in frames. 480 ≈ 10 ms @ 48 kHz. Smaller = lower
    # latency, more callback overhead. 256–1024 are all reasonable.
    chunk_frames: int = 480
    # Ring buffer length in seconds. Must exceed the largest FFT window.
    ring_seconds: float = 2.0
    # If True, run with a silent synthetic source (visuals still evolve).
    # Also reachable via --no-audio. Useful for testing GL before routing.
    no_audio: bool = False


# --------------------------------------------------------------------------- #
# Audio analysis
# --------------------------------------------------------------------------- #
@dataclass
class AnalysisCfg:
    # "Big" FFT: frequency-resolution workhorse (sub-bass needs narrow bins).
    # Auto-scaled upward for high sample rates in analysis.py so that bin
    # width stays ≤ ~3 Hz (e.g. 16384 @ 48 kHz → 2.93 Hz/bin).
    fft_big: int = 16384
    # "Small" FFT: time-resolution workhorse for onset/flux detection
    # (2048 @ 48 kHz ≈ 43 ms window → snappy beat response).
    fft_small: int = 2048

    # Band edges in Hz. The last edge is clamped to 0.95 × Nyquist at runtime
    # so the "air" band automatically extends into ultrasonic territory when
    # the capture device runs at 96/192 kHz. Names are documented here and
    # used by index everywhere else (see Features in analysis.py).
    #   0 sub      16–60 Hz      (subsonic / sub-bass)
    #   1 bass     60–160 Hz     (kick fundamentals)
    #   2 lowmid   160–500 Hz
    #   3 mid      500–2000 Hz
    #   4 himid    2k–6k Hz
    #   5 treble   6k–14k Hz
    #   6 air      14k–0.95·Nyquist  (≥ 20 kHz content lands here at 96k+)
    band_edges_hz: tuple = (16.0, 60.0, 160.0, 500.0, 2000.0, 6000.0, 14000.0, 1.0e9)

    # Envelope followers (seconds). Attack fast so hits punch; release slow
    # so visuals decay musically instead of flickering.
    env_attack_s: float = 0.015
    env_release_s: float = 0.250

    # Automatic gain control: per-band running reference decays with this
    # half-life so a quiet ambient set and a slammed techno set both use the
    # full 0..1 visual range. Longer = more stable, shorter = more adaptive.
    agc_halflife_s: float = 12.0
    agc_floor: float = 1e-7  # reference never decays below this (silence guard)
    # Cross-band link: each band's AGC reference is floored at this
    # fraction of the LOUDEST band's LINEAR energy reference (-40 dB).
    # Kills FFT leakage/noise reading as "loud" in idle bands, while still
    # letting naturally quieter bands (treble vs bass) self-adapt to full
    # range. Found+fixed via tests/test_core.py::test_band_mapping.
    agc_band_link: float = 1e-4

    # Onset (beat) detection via positive spectral flux in the kick band.
    onset_band_hz: tuple = (30.0, 200.0)
    onset_history_s: float = 1.5     # adaptive-threshold statistics window
    onset_threshold_k: float = 2.2   # fire when flux > mean + k·std
    onset_refractory_s: float = 0.12 # minimum gap between onsets

    # Spectrograph ring: number of log-spaced frequency bins and history
    # columns kept for the polar spectrogram texture.
    spectro_bins: int = 160
    spectro_history: int = 540       # ≈ 9 s of history at 60 fps
    spectro_fmin_hz: float = 30.0


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
@dataclass
class RenderCfg:
    # Internal render scale relative to the output surface. 1.0 = native.
    # At 4K on a mid-range GPU, 0.75 is usually indistinguishable in motion.
    scale: float = 1.0
    # Number of IFS points iterated on the GPU. More points = denser flame.
    points: int = 1_000_000
    # IFS iterations (iterate→splat passes) per displayed frame.
    # Effective splats/frame = points × iters_per_frame.
    iters_per_frame: int = 4
    # Splat size in pixels (set via glPointSize from Python each frame; the
    # mapping layer may modulate this slightly with bass energy).
    point_px: float = 1.0
    # Accumulation buffer texture precision: 'f2' (RGBA16F, fast) or
    # 'f4' (RGBA32F, use if you ever see hue banding at very long trails).
    accum_dtype: str = "f2"

    # Tonemap defaults (runtime-adjustable via hotkeys, see ui/window.py).
    exposure: float = 3.0
    gamma: float = 2.2
    saturation: float = 1.25
    vignette: float = 0.25

    # Per-frame multiplicative decay of the accumulation buffer. This is the
    # "trail length" control and is also modulated by sub-bass in mapping.py.
    # 1.0 would never fade; 0.0 clears every frame. Stay in [0.85, 0.985].
    decay_base: float = 0.94

    # Spectrograph ring overlay.
    spectro_enabled: bool = True
    spectro_r0: float = 0.78   # inner radius (NDC-ish units, 1.0 = half-height)
    spectro_r1: float = 0.97   # outer radius
    spectro_gain: float = 0.55 # overlay brightness

    fps_cap: float = 0.0       # 0 = uncapped (vsync still applies)


# --------------------------------------------------------------------------- #
# Genome evolution — the anti-"MilkDrop shuffle" section
# --------------------------------------------------------------------------- #
@dataclass
class EvolveCfg:
    # A→B crossfade duration in seconds at evolution speed 1.0. Every visible
    # state is an interpolation between two valid genomes; there is no code
    # path that performs an instant preset switch.
    crossfade_s: float = 50.0
    # Hold time at a fully-arrived genome before the next crossfade begins.
    hold_s: float = 12.0
    # When the user requests "next" (N key), the remaining crossfade is
    # compressed to this duration — fast, but still continuous.
    skip_s: float = 3.0
    # Probability that the next genome is a *mutation* of the current one
    # (visual continuity) vs. a fresh random genome (variety).
    mutate_prob: float = 0.55
    mutate_amount: float = 0.35
    # Organic per-xform wobble (slow sinusoidal perturbation of affine
    # translation/rotation). Base amplitude; mapping.py scales it with audio.
    wobble_amount: float = 0.030
    # Genome validation (CPU pre-flight, see evolve.py): max sampling retries
    # before falling back to a known-good library genome.
    max_sample_tries: int = 40
    rng_seed: int = 0  # 0 = nondeterministic


# --------------------------------------------------------------------------- #
# Audio → visual routing gains (the knobs of the patchbay in mapping.py)
# --------------------------------------------------------------------------- #
@dataclass
class MapCfg:
    zoom_base: float = 0.55          # world→clip scale with no audio
    zoom_bass_amt: float = 0.16      # bass envelope → zoom target offset
    zoom_spring_k: float = 30.0      # spring stiffness for zoom pulsing
    zoom_spring_c: float = 7.0       # spring damping
    onset_zoom_kick: float = 0.55    # velocity impulse to zoom on a beat
    rot_base_speed: float = 0.035    # rad/s baseline rotation drift
    rot_treble_amt: float = 0.22     # treble envelope → extra rotation speed
    onset_rot_kick: float = 0.50     # rad/s impulse on a beat (alternating sign)
    rot_damping: float = 0.8         # 1/s exponential decay of kick velocity
    exposure_rms_amt: float = 0.9    # loudness → exposure swell
    decay_sub_amt: float = 0.035     # sub-bass extends trails (adds to decay)
    palette_base_speed: float = 0.02 # palette phase drift (cycles/s)
    palette_centroid_amt: float = 0.25  # brightness of music → color motion
    evo_flux_amt: float = 2.5        # spectral flux → evolution speed multiplier
    point_gain_base: float = 1.0
    point_gain_rms_amt: float = 0.8
    spectro_pulse_amt: float = 0.06  # rms → ring radius breathing


# --------------------------------------------------------------------------- #
# Top-level container + JSON I/O
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    audio: AudioCfg = field(default_factory=AudioCfg)
    analysis: AnalysisCfg = field(default_factory=AnalysisCfg)
    render: RenderCfg = field(default_factory=RenderCfg)
    evolve: EvolveCfg = field(default_factory=EvolveCfg)
    map: MapCfg = field(default_factory=MapCfg)


def config_to_dict(cfg: Config) -> dict:
    """Dataclass tree → plain dict (for --dump-config)."""
    return dataclasses.asdict(cfg)


def load_config(path: str) -> Config:
    """
    Load JSON overrides on top of defaults.

    The file may contain any subset of sections/keys, e.g.:
        { "render": { "points": 2000000 }, "evolve": { "crossfade_s": 90 } }
    Unknown sections/keys print a warning to stderr (typo protection) and
    are otherwise ignored — startup never hard-fails on config content.
    """
    cfg = Config()
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    for section, values in data.items():
        if not hasattr(cfg, section):
            print(f"[config] WARNING: unknown section '{section}'", file=sys.stderr)
            continue
        sub = getattr(cfg, section)
        if not isinstance(values, dict):
            print(f"[config] WARNING: section '{section}' is not an object", file=sys.stderr)
            continue
        for key, val in values.items():
            if not hasattr(sub, key):
                print(f"[config] WARNING: unknown key '{section}.{key}'", file=sys.stderr)
                continue
            # Tuples round-trip through JSON as lists; restore the type so
            # downstream code can rely on it.
            cur = getattr(sub, key)
            if isinstance(cur, tuple) and isinstance(val, list):
                val = tuple(val)
            setattr(sub, key, val)
    return cfg


def dump_default_config(path: str) -> None:
    """Write the full default config as commented-by-structure JSON."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config_to_dict(Config()), fh, indent=2)
        fh.write("\n")
