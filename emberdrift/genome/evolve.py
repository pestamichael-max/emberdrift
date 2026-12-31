"""
genome/evolve.py — Continuous genome evolution. The anti-"MilkDrop shuffle".

DESIGN
------
MilkDrop-style visualizers hard-cut (or fast-blend) between unrelated
presets on a timer, which reads as a "shuffle" mid-set. EmberDrift instead
holds TWO genomes, A and B, and the rendered genome is ALWAYS
        lerp(A, B, smoothstep(t))
with t crawling 0→1 over `crossfade_s` seconds. When t reaches 1, B is
promoted to A and a *new* B is sampled — usually a mutation of A
(`mutate_prob`), so structure tends to morph rather than teleport. There is
no code path that swaps the visible genome instantaneously:

    [A]──hold──╮
               ╰── fade t:0→1 ──► [B promoted to A] ── hold ── fade ──► ...

Even the "next" hotkey (N) only *compresses the remaining fade* to
`skip_s` seconds — fast-forward, never a cut.

PRE-FLIGHT VALIDATION
---------------------
Random IFS genomes can be degenerate (everything diverges, or collapses to
a dot). Before a genome is ever scheduled, `_validate` runs a few thousand
CPU iterations (genome.cpu_iterate — the same math as the GPU) and checks:
    * escape fraction < 25 %  (not blowing up)
    * median radius within (0.02, 20)  (not a dot, not off-screen)
    * radius spread > 1e-3  (has actual structure)
Fail ⇒ resample, up to `max_sample_tries`, then fall back to KNOWN_GOOD.
This is why the projector never shows a black screen mid-set.

ORGANIC WOBBLE
--------------
Independent slow sinusoids perturb each xform slot's translation and
rotation (amplitude = cfg.wobble_amount × an audio-driven multiplier from
mapping.py). Frequencies/phases are fixed per slot at startup so wobble is
continuous across genome promotions.

AUDIT NOTES — pure numpy/stdlib; headless-testable; rng injectable.
"""

from __future__ import annotations

import json
import math
import os
import time as _time

import numpy as np

from ..config import EvolveCfg
from .genome import (Genome, KNOWN_GOOD, MAX_XFORMS, cpu_iterate,
                     genome_to_dict, lerp_genome, mutate_genome,
                     random_genome)

_HOLD, _FADE = 0, 1


def _smoothstep(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Evolver:
    def __init__(self, cfg: EvolveCfg, rng: np.random.Generator | None = None,
                 start: Genome | None = None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng(
            cfg.rng_seed if cfg.rng_seed else None)
        self.A: Genome = start if start is not None else self._sample()
        self.B: Genome = self._next_from(self.A)
        self.t = 0.0
        self.phase = _HOLD
        self.hold_left = cfg.hold_s
        self.fade_dur = cfg.crossfade_s
        self.frozen = False
        # Per-slot wobble oscillators (fixed for app lifetime → continuity).
        r = np.random.default_rng(1234)
        self._wob_freq = r.uniform(0.06, 0.22, (MAX_XFORMS, 3))   # tx, ty, rot
        self._wob_phase = r.uniform(0, 2 * math.pi, (MAX_XFORMS, 3))

    # ------------------------------------------------------------------ #
    # Sampling with validation
    # ------------------------------------------------------------------ #
    def _validate(self, g: Genome) -> bool:
        pts, esc = cpu_iterate(g, n_points=400, n_iters=60, rng=self.rng)
        if esc > 0.25:
            return False
        r = np.linalg.norm(pts, axis=1)
        med = float(np.median(r))
        return (0.02 < med < 20.0) and (float(r.std()) > 1e-3)

    def _sample(self) -> Genome:
        for _ in range(self.cfg.max_sample_tries):
            g = random_genome(self.rng)
            if self._validate(g):
                return g
        return KNOWN_GOOD.copy()          # never fail to produce *something*

    def _next_from(self, base: Genome) -> Genome:
        if self.rng.random() < self.cfg.mutate_prob:
            for _ in range(self.cfg.max_sample_tries):
                g = mutate_genome(base, self.rng, self.cfg.mutate_amount)
                if self._validate(g):
                    return g
        return self._sample()

    # ------------------------------------------------------------------ #
    # User controls (wired in ui/window.py)
    # ------------------------------------------------------------------ #
    def toggle_freeze(self) -> bool:
        """SPACE — pin the current visual state (evolution pauses; audio
        reactivity continues). Returns new frozen state."""
        self.frozen = not self.frozen
        return self.frozen

    def request_skip(self) -> None:
        """N — fast-forward to the next genome over cfg.skip_s seconds.
        Still a continuous fade; never a cut."""
        if self.phase == _HOLD:
            self.hold_left = 0.0
            self.fade_dur = self.cfg.skip_s
            self.phase = _FADE
            self.t = 0.0
        else:
            remaining = max(1.0 - self.t, 1e-3)
            self.fade_dur = max(self.cfg.skip_s / remaining, 0.1)

    # ------------------------------------------------------------------ #
    def update(self, dt: float, speed_mult: float = 1.0) -> None:
        """Advance evolution clock. speed_mult comes from mapping.py
        (spectral flux: busy music ⇒ faster morphing)."""
        if self.frozen:
            return
        step = dt * max(speed_mult, 0.0)
        if self.phase == _HOLD:
            self.hold_left -= step
            if self.hold_left <= 0.0:
                self.phase = _FADE
                self.t = 0.0
                self.fade_dur = self.cfg.crossfade_s
        else:
            self.t += step / max(self.fade_dur, 1e-3)
            if self.t >= 1.0:
                self.A = self.B
                self.B = self._next_from(self.A)
                self.t = 0.0
                self.phase = _HOLD
                self.hold_left = self.cfg.hold_s

    # ------------------------------------------------------------------ #
    def current(self, now: float, wobble_mult: float = 1.0) -> Genome:
        """The genome to render this frame: eased blend + organic wobble."""
        t = _smoothstep(self.t) if self.phase == _FADE else 0.0
        g = lerp_genome(self.A, self.B, t)
        amp = self.cfg.wobble_amount * max(wobble_mult, 0.0)
        if amp > 1e-6:
            for i, xf in enumerate(g.xforms):
                if xf.weight <= 1e-6:
                    continue
                fx, fy, fr = self._wob_freq[i]
                px, py, pr = self._wob_phase[i]
                xf.affine[0, 2] += amp * math.sin(now * fx * 2 * math.pi + px)
                xf.affine[1, 2] += amp * math.sin(now * fy * 2 * math.pi + py)
                a = 0.6 * amp * math.sin(now * fr * 2 * math.pi + pr)
                c, s = math.cos(a), math.sin(a)
                rot = np.array([[c, -s], [s, c]])
                xf.affine[:, :2] = rot @ xf.affine[:, :2]
        return g

    def status(self) -> str:
        ph = "HOLD" if self.phase == _HOLD else f"FADE {self.t * 100:4.0f}%"
        return f"{'FROZEN ' if self.frozen else ''}{ph}"


# --------------------------------------------------------------------------- #
def save_genome(g: Genome, directory: str = "genomes") -> str:
    """Persist the *currently visible* genome (G key) as timestamped JSON."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory,
                        _time.strftime("genome_%Y%m%d_%H%M%S.json"))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(genome_to_dict(g), fh, indent=2)
    return path
