"""
genome/genome.py — The fractal flame "genome": data model + reference math.

BACKGROUND
----------
A fractal flame (Draves & Reckase, "The Fractal Flame Algorithm") is an
Iterated Function System: a small set of *xforms*, each an affine map
followed by a weighted blend of nonlinear *variations*. Points are chased
through randomly-chosen xforms forever; their visit density, log-mapped,
is the image. Electric Sheep animates these by interpolating genomes —
exactly the continuity EmberDrift reproduces in real time.

THIS MODULE OWNS
----------------
* The variation registry (names + CPU reference implementations).
* XForm / Genome dataclasses, random generation, mutation, interpolation.
* GPU uniform packing (genome → flat float32 arrays for iterate.vert).
* Cosine palettes (Inigo Quilez formulation) → 256×1 RGB texture data.
* JSON (de)serialization for saving genomes you like (G key).

⚠ CPU/GPU PARITY CONTRACT
-------------------------
`VARIATION_FUNCS` below and the `var_*` branches in
`render/glsl/iterate.vert` implement the SAME formulas with the SAME
numbering and the SAME angle convention:
        theta = atan2(x, y)        phi = atan2(y, x)        (flam3 paper)
If you add/edit a variation, change BOTH files and extend NUM_VARIATIONS.
tests/test_core.py exercises the CPU side; the GPU side is visually
identical by construction of the shared formulas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MAX_XFORMS = 6
NUM_VARIATIONS = 14
VARIATION_NAMES = [
    "linear", "sinusoidal", "spherical", "swirl", "horseshoe",
    "polar", "handkerchief", "heart", "disc", "spiral",
    "hyperbolic", "diamond", "julia", "bubble",
]
_EPS = 1e-9


# --------------------------------------------------------------------------- #
# CPU reference variations (vectorized over an (N,2) point array).
# Each takes precomputed helpers and returns an (N,2) array.
# --------------------------------------------------------------------------- #
def _v_linear(x, y, r2, r, th, rng):    return np.stack([x, y], 1)
def _v_sinusoidal(x, y, r2, r, th, rng): return np.stack([np.sin(x), np.sin(y)], 1)
def _v_spherical(x, y, r2, r, th, rng):
    s = 1.0 / (r2 + _EPS); return np.stack([x * s, y * s], 1)
def _v_swirl(x, y, r2, r, th, rng):
    s, c = np.sin(r2), np.cos(r2)
    return np.stack([x * s - y * c, x * c + y * s], 1)
def _v_horseshoe(x, y, r2, r, th, rng):
    inv = 1.0 / (r + _EPS)
    return np.stack([inv * (x - y) * (x + y), inv * 2.0 * x * y], 1)
def _v_polar(x, y, r2, r, th, rng):     return np.stack([th / math.pi, r - 1.0], 1)
def _v_handkerchief(x, y, r2, r, th, rng):
    return np.stack([r * np.sin(th + r), r * np.cos(th - r)], 1)
def _v_heart(x, y, r2, r, th, rng):
    return np.stack([r * np.sin(th * r), -r * np.cos(th * r)], 1)
def _v_disc(x, y, r2, r, th, rng):
    k = th / math.pi
    return np.stack([k * np.sin(math.pi * r), k * np.cos(math.pi * r)], 1)
def _v_spiral(x, y, r2, r, th, rng):
    inv = 1.0 / (r + _EPS)
    return np.stack([inv * (np.cos(th) + np.sin(r)),
                     inv * (np.sin(th) - np.cos(r))], 1)
def _v_hyperbolic(x, y, r2, r, th, rng):
    return np.stack([np.sin(th) / (r + _EPS), (r) * np.cos(th)], 1)
def _v_diamond(x, y, r2, r, th, rng):
    return np.stack([np.sin(th) * np.cos(r), np.cos(th) * np.sin(r)], 1)
def _v_julia(x, y, r2, r, th, rng):
    omega = rng.integers(0, 2, size=x.shape[0]) * math.pi  # random branch
    sq = np.sqrt(r)
    return np.stack([sq * np.cos(th / 2.0 + omega),
                     sq * np.sin(th / 2.0 + omega)], 1)
def _v_bubble(x, y, r2, r, th, rng):
    s = 4.0 / (r2 + 4.0); return np.stack([x * s, y * s], 1)

VARIATION_FUNCS = [
    _v_linear, _v_sinusoidal, _v_spherical, _v_swirl, _v_horseshoe,
    _v_polar, _v_handkerchief, _v_heart, _v_disc, _v_spiral,
    _v_hyperbolic, _v_diamond, _v_julia, _v_bubble,
]
assert len(VARIATION_FUNCS) == NUM_VARIATIONS == len(VARIATION_NAMES)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class XForm:
    weight: float                       # selection probability (relative)
    color: float                        # palette coordinate this xform pulls toward
    affine: np.ndarray                  # shape (2,3): x' = a·x+b·y+c, y' = d·x+e·y+f
    var_w: np.ndarray                   # shape (NUM_VARIATIONS,): variation blend

    def copy(self) -> "XForm":
        return XForm(self.weight, self.color,
                     self.affine.copy(), self.var_w.copy())


@dataclass
class Genome:
    """Always carries exactly MAX_XFORMS xforms (inactive ones weight 0) so
    that interpolation between any two genomes is plain element-wise lerp."""
    xforms: list = field(default_factory=list)
    palette: np.ndarray = field(                      # (4,3) cosine coeffs a,b,c,d
        default_factory=lambda: np.zeros((4, 3), np.float64))

    def copy(self) -> "Genome":
        return Genome([xf.copy() for xf in self.xforms], self.palette.copy())


def identity_xform(weight: float = 0.0) -> XForm:
    aff = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float64)
    vw = np.zeros(NUM_VARIATIONS, np.float64)
    vw[0] = 1.0                                       # pure linear
    return XForm(weight, 0.5, aff, vw)


def _pad(g: Genome) -> None:
    while len(g.xforms) < MAX_XFORMS:
        g.xforms.append(identity_xform(0.0))


# --------------------------------------------------------------------------- #
# Generation & mutation
# --------------------------------------------------------------------------- #
def _random_affine(rng: np.random.Generator) -> np.ndarray:
    """A = R(α)·diag(s1,s2)·R(β) + t  — controlled, contraction-biased."""
    a, b = rng.uniform(0, 2 * math.pi, 2)
    s1, s2 = rng.uniform(0.35, 0.85, 2)               # |s|<1 keeps attractors tame
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    m = np.array([[ca, -sa], [sa, ca]]) @ np.diag([s1, s2]) @ np.array([[cb, -sb], [sb, cb]])
    t = rng.uniform(-0.9, 0.9, 2)
    return np.array([[m[0, 0], m[0, 1], t[0]],
                     [m[1, 0], m[1, 1], t[1]]], np.float64)


# Sampling weights: which variations the generator favors. Heavier weight on
# the ones that read "psychedelic" at a distance. Tune freely.
_VAR_SAMPLING_W = np.array(
    [1.5, 2.0, 2.0, 1.8, 0.8, 0.8, 1.0, 1.0, 1.2, 0.9, 1.0, 1.0, 1.6, 1.4])


def random_genome(rng: np.random.Generator) -> Genome:
    g = Genome()
    n_active = int(rng.integers(3, 6))                # 3..5 xforms
    for _ in range(n_active):
        vw = np.zeros(NUM_VARIATIONS, np.float64)
        k = int(rng.integers(1, 4))                   # 1..3 variations blended
        picks = rng.choice(NUM_VARIATIONS, size=k, replace=False,
                           p=_VAR_SAMPLING_W / _VAR_SAMPLING_W.sum())
        w = rng.dirichlet(np.ones(k) * 1.2)
        vw[picks] = w
        g.xforms.append(XForm(
            weight=float(rng.uniform(0.3, 1.0)),
            color=float(rng.uniform(0.0, 1.0)),
            affine=_random_affine(rng),
            var_w=vw,
        ))
    _pad(g)
    g.palette = random_palette(rng)
    return g


def mutate_genome(g: Genome, rng: np.random.Generator, amount: float) -> Genome:
    """Continuity-preserving jitter of an existing genome (see EvolveCfg)."""
    out = g.copy()
    for xf in out.xforms:
        if xf.weight <= 1e-6 and rng.random() < 0.15 * amount:
            # occasionally awaken a dormant slot with a fresh xform
            fresh = random_genome(rng).xforms[0]
            fresh.weight = float(rng.uniform(0.1, 0.5))
            xf.weight, xf.color = fresh.weight, fresh.color
            xf.affine, xf.var_w = fresh.affine, fresh.var_w
            continue
        xf.affine[:, :2] += rng.normal(0, 0.10 * amount, (2, 2))
        xf.affine[:, 2] += rng.normal(0, 0.20 * amount, 2)
        xf.var_w = np.maximum(xf.var_w + rng.normal(0, 0.12 * amount,
                                                    NUM_VARIATIONS), 0.0)
        s = xf.var_w.sum()
        xf.var_w = xf.var_w / s if s > 1e-9 else identity_xform().var_w
        xf.weight = float(np.clip(xf.weight + rng.normal(0, 0.12 * amount),
                                  0.0, 1.2))
        xf.color = float(np.clip(xf.color + rng.normal(0, 0.10 * amount), 0, 1))
    out.palette = out.palette.copy()
    out.palette[3] += rng.normal(0, 0.15 * amount, 3)  # drift phases
    return out


KNOWN_GOOD = Genome(
    xforms=[
        XForm(1.0, 0.15,
              np.array([[0.5, 0.0, -0.55], [0.0, 0.5, 0.0]]),
              np.eye(NUM_VARIATIONS)[1]),                       # sinusoidal
        XForm(1.0, 0.55,
              np.array([[0.5, 0.0, 0.55], [0.0, 0.5, 0.0]]),
              0.8 * np.eye(NUM_VARIATIONS)[2] + 0.2 * np.eye(NUM_VARIATIONS)[0]),
        XForm(0.7, 0.85,
              np.array([[0.5 * math.cos(2.0), -0.5 * math.sin(2.0), 0.0],
                        [0.5 * math.sin(2.0), 0.5 * math.cos(2.0), 0.6]]),
              0.6 * np.eye(NUM_VARIATIONS)[3] + 0.4 * np.eye(NUM_VARIATIONS)[0]),
    ],
)
_pad(KNOWN_GOOD)
KNOWN_GOOD.palette = np.array([[0.55, 0.45, 0.50],
                               [0.45, 0.40, 0.45],
                               [1.00, 0.70, 0.40],
                               [0.00, 0.15, 0.20]], np.float64)


# --------------------------------------------------------------------------- #
# Interpolation & GPU packing
# --------------------------------------------------------------------------- #
def lerp_genome(a: Genome, b: Genome, t: float) -> Genome:
    """Element-wise blend — every frame's visible genome comes from here,
    which is precisely why EmberDrift can never 'shuffle' like MilkDrop."""
    t = float(np.clip(t, 0.0, 1.0))
    out = Genome()
    for xa, xb in zip(a.xforms, b.xforms):
        out.xforms.append(XForm(
            weight=(1 - t) * xa.weight + t * xb.weight,
            color=(1 - t) * xa.color + t * xb.color,
            affine=(1 - t) * xa.affine + t * xb.affine,
            var_w=(1 - t) * xa.var_w + t * xb.var_w,
        ))
    out.palette = (1 - t) * a.palette + t * b.palette
    return out


def pack_uniforms(g: Genome) -> dict:
    """Genome → flat float32 arrays matching iterate.vert's uniform layout."""
    aff_x = np.zeros((MAX_XFORMS, 3), np.float32)
    aff_y = np.zeros((MAX_XFORMS, 3), np.float32)
    col = np.zeros(MAX_XFORMS, np.float32)
    var = np.zeros(MAX_XFORMS * NUM_VARIATIONS, np.float32)
    w = np.zeros(MAX_XFORMS, np.float64)
    for i, xf in enumerate(g.xforms[:MAX_XFORMS]):
        aff_x[i] = xf.affine[0]
        aff_y[i] = xf.affine[1]
        col[i] = xf.color
        var[i * NUM_VARIATIONS:(i + 1) * NUM_VARIATIONS] = xf.var_w
        w[i] = max(xf.weight, 0.0)
    total = w.sum()
    w = (w / total) if total > 1e-9 else np.full(MAX_XFORMS, 1 / MAX_XFORMS)
    cdf = np.cumsum(w).astype(np.float32)
    cdf[-1] = 1.0 + 1e-6                              # guarantee selection
    return {"aff_x": aff_x, "aff_y": aff_y, "cdf": cdf, "xcol": col, "var": var}


# --------------------------------------------------------------------------- #
# CPU iteration (genome validation + tests). Mirrors the GPU loop.
# --------------------------------------------------------------------------- #
def cpu_iterate(g: Genome, n_points: int, n_iters: int,
                rng: np.random.Generator):
    """
    Returns (points (N,2), escape_fraction). A point 'escapes' when it goes
    non-finite or |p| > 1e4; escapers are respawned exactly like the GPU
    guard, and counted — high escape fraction ⇒ degenerate genome.
    """
    u = pack_uniforms(g)
    cdf = u["cdf"].astype(np.float64)
    pts = rng.uniform(-1, 1, (n_points, 2))
    escapes = 0
    total = 0
    active_vars = [np.nonzero(
        u["var"][i * NUM_VARIATIONS:(i + 1) * NUM_VARIATIONS] > 0)[0]
        for i in range(MAX_XFORMS)]
    for _ in range(n_iters):
        sel = np.searchsorted(cdf, rng.random(n_points), side="left")
        sel = np.clip(sel, 0, MAX_XFORMS - 1)
        new = np.empty_like(pts)
        for i in range(MAX_XFORMS):
            m = sel == i
            if not m.any():
                continue
            p = pts[m]
            ax, ay = u["aff_x"][i].astype(np.float64), u["aff_y"][i].astype(np.float64)
            tx = ax[0] * p[:, 0] + ax[1] * p[:, 1] + ax[2]
            ty = ay[0] * p[:, 0] + ay[1] * p[:, 1] + ay[2]
            r2 = tx * tx + ty * ty
            r = np.sqrt(r2)
            th = np.arctan2(tx, ty)                   # flam3 convention!
            acc = np.zeros((m.sum(), 2))
            base = i * NUM_VARIATIONS
            for v in active_vars[i]:
                acc += u["var"][base + v] * VARIATION_FUNCS[v](tx, ty, r2, r, th, rng)
            new[m] = acc
        bad = ~np.isfinite(new).all(axis=1) | (np.abs(new).max(axis=1) > 1e4)
        nbad = int(bad.sum())
        if nbad:
            new[bad] = rng.uniform(-1, 1, (nbad, 2))
        escapes += nbad
        total += n_points
        pts = new
    return pts, escapes / max(total, 1)


# --------------------------------------------------------------------------- #
# Palettes — IQ cosine palettes: rgb(t) = a + b·cos(2π(c·t + d))
# Smoothly interpolable coefficients ⇒ colors evolve, never snap.
# --------------------------------------------------------------------------- #
def random_palette(rng: np.random.Generator) -> np.ndarray:
    a = rng.uniform(0.35, 0.65, 3)
    b = rng.uniform(0.25, 0.50, 3)
    c = rng.uniform(0.6, 1.6, 3)
    d = rng.uniform(0.0, 1.0, 3)
    return np.stack([a, b, c, d])


def palette_texture(coeffs: np.ndarray, n: int = 256,
                    phase: float = 0.0) -> np.ndarray:
    """(n,3) uint8 RGB strip for the GPU palette sampler."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    a, b, c, d = coeffs
    rgb = a + b * np.cos(2 * math.pi * (c * t + d + phase))
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Serialization (G key saves; --genome loads)
# --------------------------------------------------------------------------- #
def genome_to_dict(g: Genome) -> dict:
    return {
        "format": "emberdrift-genome-v1",
        "palette": g.palette.tolist(),
        "xforms": [{
            "weight": xf.weight, "color": xf.color,
            "affine": xf.affine.tolist(), "var_w": xf.var_w.tolist(),
        } for xf in g.xforms],
    }


def genome_from_dict(d: dict) -> Genome:
    g = Genome(palette=np.array(d["palette"], np.float64))
    for xd in d["xforms"]:
        g.xforms.append(XForm(
            float(xd["weight"]), float(xd["color"]),
            np.array(xd["affine"], np.float64),
            np.array(xd["var_w"], np.float64)))
    _pad(g)
    return g
