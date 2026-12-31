"""
tests/test_core.py — headless tests for every GL/audio-free component.

These run anywhere with numpy (CI, a Debian machine, this very build
machine) — no GPU, no audio device, no extra deps. They pin down the parts
of EmberDrift that are pure math:

    * band mapping     a 100 Hz tone lights the BASS band, 8 kHz → TREBLE
    * onset detection  a sudden loud burst fires the beat detector
    * genome lerp      endpoints exact → no possibility of a "shuffle" pop
    * uniform packing  shapes + a valid, monotone selection CDF
    * validation       KNOWN_GOOD passes pre-flight; a divergent genome fails
    * mapper           demo-mode params stay finite and in range
    * config           JSON round-trip with override + typo warning path

Run either way:
    python -m tests.test_core        (plain asserts, no test framework)
    pytest tests/                    (same functions, auto-discovered)
"""

from __future__ import annotations

import math
import sys

import numpy as np

from emberdrift.audio.analysis import (AudioAnalyzer, BASS, NUM_BANDS,
                                       TREBLE)
from emberdrift.config import AnalysisCfg, Config, EvolveCfg, MapCfg, RenderCfg
from emberdrift.genome.evolve import Evolver
from emberdrift.genome.genome import (KNOWN_GOOD, MAX_XFORMS, NUM_VARIATIONS,
                                      Genome, XForm, cpu_iterate, lerp_genome,
                                      pack_uniforms, random_genome)
from emberdrift.mapping import Mapper

SR = 48000


def _settle(analyzer: AudioAnalyzer, window: np.ndarray, frames: int = 40):
    """Feed the same window repeatedly so AGC/envelopes converge."""
    f = None
    for _ in range(frames):
        f = analyzer.process(window, dt=1 / 60)
    return f


# --------------------------------------------------------------------------- #
def test_band_mapping():
    an = AudioAnalyzer(AnalysisCfg(), SR)
    t = np.arange(an.n_big) / SR

    f = _settle(an, (0.5 * np.sin(2 * math.pi * 100.0 * t)).astype(np.float32))
    assert int(np.argmax(f.bands)) == BASS, f"100 Hz → {f.bands}"

    an2 = AudioAnalyzer(AnalysisCfg(), SR)
    f = _settle(an2, (0.5 * np.sin(2 * math.pi * 8000.0 * t)).astype(np.float32))
    assert int(np.argmax(f.bands)) == TREBLE, f"8 kHz → {f.bands}"
    assert len(f.bands) == NUM_BANDS


# --------------------------------------------------------------------------- #
def test_onset_fires_on_step():
    an = AudioAnalyzer(AnalysisCfg(), SR)
    rng = np.random.default_rng(0)
    n = SR * 2
    sig = (0.005 * rng.standard_normal(n)).astype(np.float32)   # near-silence
    t = np.arange(n) / SR
    kick = 0.8 * np.sin(2 * math.pi * 80.0 * t)
    sig[SR:] += kick[SR:].astype(np.float32)                    # step at 1.0 s

    hop = SR // 60
    fired = False
    pos = an.n_big
    while pos <= n:
        f = an.process(sig[pos - an.n_big:pos], dt=1 / 60)
        # The detector fires the moment the step edge enters the small
        # window (that's the point of spectral flux) — count any onset
        # from the first window containing post-step samples onward.
        if f.onset and pos > SR:
            fired = True
        pos += hop
    assert fired, "onset detector never fired on a silence→kick step"


# --------------------------------------------------------------------------- #
def test_genome_lerp_endpoints():
    rng = np.random.default_rng(3)
    a, b = random_genome(rng), random_genome(rng)
    g0, g1 = lerp_genome(a, b, 0.0), lerp_genome(a, b, 1.0)
    for ga, gx in ((a, g0), (b, g1)):
        for xa, xx in zip(ga.xforms, gx.xforms):
            assert np.allclose(xa.affine, xx.affine)
            assert np.allclose(xa.var_w, xx.var_w)
            assert abs(xa.weight - xx.weight) < 1e-12
    assert np.allclose(g0.palette, a.palette)
    assert np.allclose(g1.palette, b.palette)


# --------------------------------------------------------------------------- #
def test_pack_uniforms_layout():
    u = pack_uniforms(KNOWN_GOOD)
    assert u["aff_x"].shape == (MAX_XFORMS, 3)
    assert u["aff_y"].shape == (MAX_XFORMS, 3)
    assert u["var"].shape == (MAX_XFORMS * NUM_VARIATIONS,)
    assert u["cdf"].shape == (MAX_XFORMS,)
    cdf = u["cdf"]
    assert np.all(np.diff(cdf) >= -1e-7), "CDF must be non-decreasing"
    assert cdf[-1] >= 1.0, "last CDF entry must guarantee selection"


# --------------------------------------------------------------------------- #
def test_validation_accepts_known_good_rejects_divergent():
    ev = Evolver(EvolveCfg(rng_seed=7))
    assert ev._validate(KNOWN_GOOD), "library genome must pass pre-flight"

    # Pure linear xform with scale 5: |p| quintuples every iteration →
    # cycles of blow-up + respawn. Median radius lands far outside the
    # accepted (0.02, 20) window, so pre-flight must reject it.
    bad = Genome()
    vw = np.zeros(NUM_VARIATIONS)
    vw[0] = 1.0
    bad.xforms = [XForm(1.0, 0.5,
                        np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]), vw)]
    while len(bad.xforms) < MAX_XFORMS:
        bad.xforms.append(XForm(0.0, 0.5,
                                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                                vw.copy()))
    bad.palette = KNOWN_GOOD.palette.copy()
    assert not ev._validate(bad), "divergent genome slipped through pre-flight"

    # Sanity on the underlying simulation: bounded genome stays bounded.
    pts, esc = cpu_iterate(KNOWN_GOOD, 300, 50, np.random.default_rng(1))
    assert esc < 0.05
    assert float(np.median(np.linalg.norm(pts, axis=1))) < 20.0


# --------------------------------------------------------------------------- #
def test_mapper_demo_mode_stays_finite():
    m = Mapper(MapCfg(), RenderCfg(), demo_mode=True)
    from emberdrift.audio.analysis import Features
    for i in range(400):
        p = m.update(Features(), dt=1 / 60)        # demo mode ignores input
        vals = [p.zoom, p.rot, p.exposure, p.decay, p.palette_phase,
                p.point_gain, p.evo_speed_mult, p.wobble_mult]
        assert all(np.isfinite(v) for v in vals), f"non-finite at frame {i}"
        assert 0.15 <= p.zoom <= 1.6
        assert 0.0 < p.decay <= 0.985


# --------------------------------------------------------------------------- #
def test_config_roundtrip(tmp_path=None):
    import json
    import os
    import tempfile
    d = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(d), "cfg.json")
    with open(path, "w") as fh:
        json.dump({"render": {"points": 123456},
                   "evolve": {"crossfade_s": 99.0},
                   "nonsense_section": {"x": 1}}, fh)
    from emberdrift.config import load_config
    cfg = load_config(path)                        # warns on nonsense_section
    assert cfg.render.points == 123456
    assert cfg.evolve.crossfade_s == 99.0
    assert cfg.render.scale == RenderCfg().scale   # untouched default


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    mod = sys.modules[__name__]
    names = [n for n in dir(mod) if n.startswith("test_")]
    for name in names:
        getattr(mod, name)()
        print(f"  PASS  {name}")
    print(f"\n{len(names)} tests passed.")
