"""
render/spectro.py — GPU-side state for the polar spectrograph ring.

A single R32F texture holds the rolling spectral history:
    width  = history columns (one written per frame, ≈9 s at 60 fps)
    height = log-spaced frequency bins (analysis.AnalysisCfg.spectro_bins)
Each frame, `push()` writes ONE column at the head index (a 1×bins
texture sub-upload — a few hundred bytes, negligible) and advances the
head. spectro.frag maps screen angle → history column and radius → bin.

`repeat_x = True` matters: the shader wraps `fract(head - angle)` across
the texture seam, so linear filtering must wrap too or a visible seam line
appears at the oldest/newest boundary.
"""

from __future__ import annotations

import numpy as np

try:                                  # soft import: headless tests skip GL
    import moderngl
except ImportError:                   # pragma: no cover
    moderngl = None


class SpectroRing:
    def __init__(self, ctx, history: int, bins: int):
        self.history = int(history)
        self.bins = int(bins)
        self.head = 0
        self.tex = ctx.texture((self.history, self.bins), components=1,
                               dtype="f4")
        self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex.repeat_x = True      # angle wraps → history must wrap
        self.tex.repeat_y = False
        # Start silent.
        self.tex.write(np.zeros((self.bins, self.history), np.float32).tobytes())

    # ------------------------------------------------------------------ #
    def push(self, column: np.ndarray) -> None:
        """Write one AGC-normalized spectrum column (float32, 0..1)."""
        col = np.ascontiguousarray(column, dtype=np.float32)
        if col.shape[0] != self.bins:             # defensive resample
            x_old = np.linspace(0, 1, col.shape[0])
            x_new = np.linspace(0, 1, self.bins)
            col = np.interp(x_new, x_old, col).astype(np.float32)
        # viewport=(x, y, width, height): a 1-column, bins-tall region.
        self.tex.write(col.tobytes(), viewport=(self.head, 0, 1, self.bins))
        self.head = (self.head + 1) % self.history

    # ------------------------------------------------------------------ #
    @property
    def head_frac(self) -> float:
        """Head as a texture-u fraction, centered on the NEWEST column.
        (head points at the next slot to overwrite = oldest data; the
        freshest column is head-1, hence the -0.5 texel centering.)"""
        return ((self.head - 0.5) % self.history) / self.history
