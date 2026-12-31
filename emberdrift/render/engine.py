"""
render/engine.py — The GPU pipeline. Owns every moderngl object.

FRAME GRAPH (executed top-to-bottom in `frame()`)
-------------------------------------------------
  ┌─ palette upload (256×1 strip, phase-shifted cosine palette)
  │
  │   ACCUMULATION FBO (RGBA16F, render-scale resolution)
  ├─► 1. DECAY pass      fullscreen quad, blend = dst×src → trails fade
  ├─► 2. ×N per frame:
  │        a. ITERATE    transform feedback: points VBO A ──IFS──► VBO B
  │        b. SPLAT      VBO B rendered as GL_POINTS, blend ONE,ONE
  │                      (rgb += palette color, alpha += 1 hit)
  ├─► 3. spectro ring    1-column texture upload (CPU spectrum data)
  │
  │   DEFAULT FRAMEBUFFER (the projector)
  ├─► 4. TONEMAP pass    log-density develop → screen (blending off)
  └─► 5. SPECTRO pass    polar ring overlay, additive (optional)

WHY TRANSFORM FEEDBACK (not compute shaders)
--------------------------------------------
Transform feedback is core OpenGL 3.0; compute needs 4.3. Every Windows GPU
of the last 15 years runs this path, and moderngl's `vao.transform()` makes
it a one-liner. The iterate program has NO fragment stage — moderngl
enables RASTERIZER_DISCARD during transform automatically.

DENSITY NORMALIZATION
---------------------
Perceived brightness depends on hits-per-pixel, which scales with
points × iters ÷ pixels. `frame()` rescales exposure by that ratio against
a 1080p/1M-point/4-iter baseline so --points/--iters/--scale/4K changes
don't silently re-expose the image.

AUDIT NOTES
-----------
* `_set`/`_write` swallow KeyError: GLSL compilers legally optimize out
  unused uniforms; hard-failing on that would make shader edits brittle.
* All GL state this engine relies on is set explicitly every frame
  (blend func, blend enable, point size) — no hidden state dependencies.
"""

from __future__ import annotations

import os

import numpy as np

try:                                  # soft import: headless tests skip GL
    import moderngl
except ImportError:                   # pragma: no cover
    moderngl = None

from ..config import AnalysisCfg, RenderCfg
from ..genome.genome import palette_texture
from ..mapping import RenderParams
from .spectro import SpectroRing

_GLSL_DIR = os.path.join(os.path.dirname(__file__), "glsl")

# Brightness baseline: 1M points × 4 iters at 1920×1080 (see header).
_BASE_DENSITY = (1_000_000 * 4) / (1920 * 1080)


def _load(name: str) -> str:
    with open(os.path.join(_GLSL_DIR, name), "r", encoding="utf-8") as fh:
        return fh.read()


class RenderEngine:
    def __init__(self, ctx, out_size: tuple, rcfg: RenderCfg,
                 acfg: AnalysisCfg):
        self.ctx = ctx
        self.cfg = rcfg
        self.out_size = tuple(out_size)
        self.render_size = self._scaled(out_size)
        ctx.disable(moderngl.DEPTH_TEST)

        # --- Programs --------------------------------------------------- #
        fsv = _load("fullscreen.vert")
        # iterate: vertex-only + captured varyings (transform feedback).
        self.prog_iter = ctx.program(vertex_shader=_load("iterate.vert"),
                                     varyings=["out_pos", "out_col"])
        self.prog_splat = ctx.program(vertex_shader=_load("splat.vert"),
                                      fragment_shader=_load("splat.frag"))
        self.prog_decay = ctx.program(vertex_shader=fsv,
                                      fragment_shader=_load("decay.frag"))
        self.prog_tone = ctx.program(vertex_shader=fsv,
                                     fragment_shader=_load("tonemap.frag"))
        self.prog_spec = ctx.program(vertex_shader=fsv,
                                     fragment_shader=_load("spectro.frag"))

        # --- Point buffers (ping-pong) ----------------------------------- #
        self.n_points = int(rcfg.points)
        rng = np.random.default_rng(42)
        init = np.empty((self.n_points, 3), np.float32)   # x, y, color
        init[:, 0:2] = rng.uniform(-1.0, 1.0, (self.n_points, 2))
        init[:, 2] = rng.uniform(0.0, 1.0, self.n_points)
        self.buf = [ctx.buffer(init.tobytes()),
                    ctx.buffer(reserve=init.nbytes)]
        self.vao_iter = [ctx.vertex_array(
            self.prog_iter, [(b, "2f 1f", "in_pos", "in_col")]) for b in self.buf]
        self.vao_splat = [ctx.vertex_array(
            self.prog_splat, [(b, "2f 1f", "in_pos", "in_col")]) for b in self.buf]
        self.cur = 0                                       # index of live buffer

        # --- Fullscreen pass VAOs (bufferless big-triangle) --------------- #
        self.vao_decay = ctx.vertex_array(self.prog_decay, [])
        self.vao_tone = ctx.vertex_array(self.prog_tone, [])
        self.vao_spec = ctx.vertex_array(self.prog_spec, [])

        # --- Accumulation target ------------------------------------------ #
        self.accum_tex = None
        self.accum_fbo = None
        self._make_accum()

        # --- Palette strip -------------------------------------------------#
        self.pal_tex = ctx.texture((256, 1), components=3)  # u8 normalized
        self.pal_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.pal_tex.repeat_x = True

        # --- Spectrograph ring --------------------------------------------- #
        self.ring = SpectroRing(ctx, acfg.spectro_history, acfg.spectro_bins)

        self.frame_no = 0
        self.ctx.screen.viewport = (0, 0, *self.out_size)

    # ------------------------------------------------------------------ #
    def _scaled(self, out_size) -> tuple:
        s = max(self.cfg.scale, 0.1)
        return (max(8, int(out_size[0] * s)), max(8, int(out_size[1] * s)))

    def _make_accum(self) -> None:
        if self.accum_fbo is not None:
            self.accum_fbo.release()
            self.accum_tex.release()
        self.accum_tex = self.ctx.texture(self.render_size, components=4,
                                          dtype=self.cfg.accum_dtype)
        self.accum_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.accum_fbo = self.ctx.framebuffer(
            color_attachments=[self.accum_tex])
        self.accum_fbo.clear(0.0, 0.0, 0.0, 0.0)

    def resize(self, out_size: tuple) -> None:
        """Window/monitor size changed: rebuild the accumulation target."""
        self.out_size = tuple(out_size)
        self.render_size = self._scaled(out_size)
        self._make_accum()
        self.ctx.screen.viewport = (0, 0, *self.out_size)

    # ------------------------------------------------------------------ #
    # Uniform helpers — tolerate uniforms the compiler optimized away.
    # ------------------------------------------------------------------ #
    def _set(self, prog, name: str, value) -> None:
        try:
            prog[name].value = value
        except KeyError:
            pass

    def _write(self, prog, name: str, arr: np.ndarray) -> None:
        try:
            prog[name].write(np.ascontiguousarray(arr, np.float32).tobytes())
        except KeyError:
            pass

    # ------------------------------------------------------------------ #
    def frame(self, packed: dict, palette_coeffs: np.ndarray,
              params: RenderParams, spectro_col: np.ndarray,
              spectro_on: bool) -> None:
        """Render one frame. `packed` comes from genome.pack_uniforms()."""
        ctx = self.ctx
        rw, rh = self.render_size
        ow, oh = self.out_size

        # 0. Palette (cheap: 256×3 bytes; phase shift animates color travel).
        self.pal_tex.write(
            palette_texture(palette_coeffs, 256, params.palette_phase).tobytes())

        # 1. DECAY — multiplicative fade of the accumulator (trails).
        self.accum_fbo.use()
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ZERO, moderngl.SRC_COLOR,
                          moderngl.ZERO, moderngl.SRC_ALPHA)
        self._set(self.prog_decay, "u_decay", float(params.decay))
        self.vao_decay.render(moderngl.TRIANGLES, vertices=3)

        # 2. ITERATE + SPLAT ×N.
        self._write(self.prog_iter, "u_aff_x", packed["aff_x"])
        self._write(self.prog_iter, "u_aff_y", packed["aff_y"])
        self._write(self.prog_iter, "u_cdf", packed["cdf"])
        self._write(self.prog_iter, "u_xcol", packed["xcol"])
        self._write(self.prog_iter, "u_var", packed["var"])

        self._set(self.prog_splat, "u_zoom", float(params.zoom))
        self._set(self.prog_splat, "u_rot", float(params.rot))
        self._set(self.prog_splat, "u_aspect", rw / max(rh, 1))
        self.pal_tex.use(location=0)
        self._set(self.prog_splat, "u_pal", 0)
        self._set(self.prog_splat, "u_gain", float(params.point_gain))
        ctx.point_size = max(float(params.point_px), 1.0)

        ctx.blend_func = (moderngl.ONE, moderngl.ONE)      # additive splats
        iters = max(1, int(self.cfg.iters_per_frame))
        for _ in range(iters):
            self.frame_no += 1
            self._set(self.prog_iter, "u_frame", self.frame_no)
            src, dst = self.cur, 1 - self.cur
            self.vao_iter[src].transform(self.buf[dst],
                                         mode=moderngl.POINTS,
                                         vertices=self.n_points)
            self.vao_splat[dst].render(moderngl.POINTS,
                                       vertices=self.n_points)
            self.cur = dst

        # 3. Spectro ring history column.
        self.ring.push(spectro_col)

        # 4. TONEMAP → screen. Exposure normalized for density (see header).
        density = (self.n_points * iters) / max(rw * rh, 1)
        exposure_eff = params.exposure * (_BASE_DENSITY / max(density, 1e-6))
        ctx.screen.use()
        ctx.disable(moderngl.BLEND)
        self.accum_tex.use(location=0)
        self._set(self.prog_tone, "u_acc", 0)
        self._set(self.prog_tone, "u_exposure", float(exposure_eff))
        self._set(self.prog_tone, "u_gamma", float(self.cfg.gamma))
        self._set(self.prog_tone, "u_sat", float(self.cfg.saturation))
        self._set(self.prog_tone, "u_vig", float(self.cfg.vignette))
        self._set(self.prog_tone, "u_time", self.frame_no * 0.0137)
        self.vao_tone.render(moderngl.TRIANGLES, vertices=3)

        # 5. SPECTRO overlay (additive over the developed flame).
        if spectro_on:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self.ring.tex.use(location=0)
            self.pal_tex.use(location=1)
            self._set(self.prog_spec, "u_ring", 0)
            self._set(self.prog_spec, "u_pal", 1)
            self._set(self.prog_spec, "u_head", self.ring.head_frac)
            self._set(self.prog_spec, "u_r0", float(params.spectro_r0))
            self._set(self.prog_spec, "u_r1", float(params.spectro_r1))
            self._set(self.prog_spec, "u_gain", float(params.spectro_gain))
            self._set(self.prog_spec, "u_aspect", ow / max(oh, 1))
            self.vao_spec.render(moderngl.TRIANGLES, vertices=3)

    # ------------------------------------------------------------------ #
    def screenshot(self, path: str) -> str | None:
        """Save the current screen to PNG. Needs Pillow; returns path or
        None (with a console note) if Pillow isn't installed."""
        try:
            from PIL import Image
        except ImportError:
            print("[screenshot] Pillow not installed — pip install Pillow")
            return None
        w, h = self.out_size
        raw = self.ctx.screen.read(components=3)
        img = Image.frombytes("RGB", (w, h), raw).transpose(
            Image.FLIP_TOP_BOTTOM)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        img.save(path)
        return path
