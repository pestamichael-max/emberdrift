"""
mapping.py — THE PATCHBAY. Every audio→visual routing lives in this file.

If you want to change *how the visuals react to your music*, this is the
only file you need to read. Gains live in config.MapCfg; the routing logic
lives here. Nothing else in the codebase converts sound into motion.

ROUTING TABLE (v0.1)
--------------------
 source feature        →  visual parameter            mechanism
 ---------------------    --------------------------  ---------------------------
 bass envelope (60-160) →  zoom target                 damped spring (pulses, no jitter)
 onset (beat)           →  zoom velocity kick          impulse into the same spring
 onset (beat)           →  rotation velocity kick      alternating-sign impulse, decays
 treble env (6-14k)     →  rotation drift speed        additive
 RMS loudness           →  exposure swell, splat gain  additive
 sub envelope (16-60)   →  trail length (decay ↑)      additive, clamped ≤ 0.985
 spectral centroid      →  palette motion speed        additive phase rate
 spectral flux          →  EVOLUTION speed multiplier  busy music ⇒ faster genome morph
 mid envelope (.5-2k)   →  wobble amplitude            organic affine wobble (evolve.py)
 RMS                    →  spectrograph ring breathing radius offset

WHY A SPRING FOR ZOOM
---------------------
Mapping bass directly to zoom looks like camera shake. A critically-ish
damped spring (stiffness k, damping c in MapCfg) integrates kicks into a
musical *pulse*: punchy attack, smooth settle, frame-rate independent
(semi-implicit Euler with dt clamping).

DEMO MODE
---------
With --no-audio, slow LFOs stand in for features so you can verify the GL
pipeline before audio routing is set up. Demo code is isolated at the
bottom and clearly marked.

AUDIT NOTES — pure stdlib/numpy; stateful but small; headless-testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .audio.analysis import AIR, BASS, Features, HIMID, MID, SUB, TREBLE
from .config import MapCfg, RenderCfg


@dataclass
class RenderParams:
    """Everything render/engine.py needs from the outside, per frame."""
    zoom: float = 0.55
    rot: float = 0.0
    exposure: float = 3.0
    decay: float = 0.94
    palette_phase: float = 0.0
    point_gain: float = 1.0
    point_px: float = 1.0
    evo_speed_mult: float = 1.0
    wobble_mult: float = 1.0
    spectro_r0: float = 0.78
    spectro_r1: float = 0.97
    spectro_gain: float = 0.55


class Mapper:
    def __init__(self, mcfg: MapCfg, rcfg: RenderCfg, demo_mode: bool = False):
        self.m = mcfg
        self.r = rcfg
        self.demo = demo_mode
        # Spring state for zoom.
        self._z = mcfg.zoom_base
        self._zv = 0.0
        # Rotation: absolute angle + decaying kick velocity.
        self._rot = 0.0
        self._rot_kick_v = 0.0
        self._kick_sign = 1.0
        # Palette phase accumulator (cycles).
        self._pal = 0.0
        self._t = 0.0

    # ------------------------------------------------------------------ #
    def update(self, f: Features, dt: float) -> RenderParams:
        m, r = self.m, self.r
        dt = min(max(dt, 1e-4), 0.05)
        self._t += dt
        if self.demo:
            f = self._demo_features(self._t)

        # --- zoom: spring toward bass-offset target -------------------- #
        target = m.zoom_base + m.zoom_bass_amt * float(f.bands[BASS])
        acc = m.zoom_spring_k * (target - self._z) - m.zoom_spring_c * self._zv
        if f.onset:                                    # beat → inward kick
            self._zv += m.onset_zoom_kick * f.onset_strength * m.zoom_bass_amt
        self._zv += acc * dt
        self._z += self._zv * dt
        self._z = min(max(self._z, 0.15), 1.6)

        # --- rotation: drift + alternating beat kicks ------------------ #
        if f.onset:
            self._kick_sign *= -1.0
            self._rot_kick_v += self._kick_sign * m.onset_rot_kick * \
                min(f.onset_strength, 2.0)
        self._rot_kick_v *= math.exp(-m.rot_damping * dt)
        drift = m.rot_base_speed + m.rot_treble_amt * float(f.bands[TREBLE])
        self._rot += (drift + self._rot_kick_v) * dt

        # --- exposure / splat gain (loudness swell) -------------------- #
        exposure = r.exposure * (0.6 + m.exposure_rms_amt * f.rms)
        point_gain = m.point_gain_base * (0.7 + m.point_gain_rms_amt * f.rms)

        # --- trails: sub-bass lengthens decay --------------------------- #
        decay = min(r.decay_base + m.decay_sub_amt * float(f.bands[SUB]), 0.985)

        # --- palette motion: brightness of music drives color motion ---- #
        self._pal += dt * (m.palette_base_speed
                           + m.palette_centroid_amt * f.centroid * 0.1)

        # --- evolution & wobble ----------------------------------------- #
        evo = 1.0 + m.evo_flux_amt * min(f.flux, 1.2)
        wob = 0.5 + 1.5 * float(f.bands[MID])

        # --- spectrograph ring breathing -------------------------------- #
        pulse = m.spectro_pulse_amt * f.rms
        return RenderParams(
            zoom=self._z,
            rot=self._rot,
            exposure=exposure,
            decay=decay,
            palette_phase=self._pal,
            point_gain=point_gain,
            point_px=r.point_px * (1.0 + 0.6 * float(f.bands[BASS])),
            evo_speed_mult=evo,
            wobble_mult=wob,
            spectro_r0=r.spectro_r0 - pulse,
            spectro_r1=r.spectro_r1 + pulse,
            spectro_gain=r.spectro_gain,
        )

    # ------------------------------------------------------------------ #
    # DEMO MODE ONLY — synthetic features when --no-audio. Not used in
    # normal operation; kept here so the fake signal path is obvious.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _demo_features(t: float) -> Features:
        import numpy as np
        f = Features()
        beat = (t % 0.5) < 0.04                       # fake 120 BPM kick
        f.bands = np.array([
            0.4 + 0.3 * math.sin(t * 0.7),            # sub
            0.7 if beat else 0.35,                    # bass
            0.4, 0.45 + 0.2 * math.sin(t * 0.31),     # lowmid, mid
            0.4, 0.45 + 0.25 * math.sin(t * 1.3),     # himid, treble
            0.3,                                      # air
        ], dtype=np.float32)
        f.rms = 0.55 + 0.2 * math.sin(t * 0.5)
        f.centroid = 0.5 + 0.25 * math.sin(t * 0.21)
        f.flux = 0.25 + 0.15 * math.sin(t * 0.9)
        f.onset = beat and (t % 0.5) < 0.017
        f.onset_strength = 1.2 if f.onset else 0.0
        f.time = t
        return f
