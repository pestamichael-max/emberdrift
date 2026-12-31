"""
main.py — EmberDrift entry point: CLI → wiring → main loop.

RUN EXAMPLES
------------
    python main.py --list-monitors
    python main.py --list-audio
    python main.py --monitor 1                  # fullscreen on projector
    python main.py --no-audio --windowed        # GL smoke test, demo LFOs
    python main.py --monitor 1 --scale 0.75 --points 1500000   # 4K tuning
    python main.py --genome genomes/genome_20260610_0101.json

MAIN LOOP (one iteration ≈ one displayed frame)
-----------------------------------------------
    poll input ─► snapshot audio ring ─► analyze (FFT/features)
    ─► map features→params ─► advance evolution ─► blend genome
    ─► engine.frame(...) ─► swap ─► (1 Hz console stats)

FAILURE PHILOSOPHY — a live tool must come up *showing something*:
if audio capture fails at startup we print a loud warning and fall back to
demo-LFO visuals rather than exiting; fix routing, restart when ready.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from emberdrift.audio.analysis import AudioAnalyzer
from emberdrift.audio.capture import AudioCapture
from emberdrift.config import Config, dump_default_config, load_config
from emberdrift.genome.evolve import Evolver, save_genome
from emberdrift.genome.genome import genome_from_dict, pack_uniforms
from emberdrift.mapping import Mapper


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="emberdrift",
        description="EmberDrift — offline audio-reactive fractal-flame "
                    "visualizer for live DJ sets.")
    p.add_argument("--list-audio", action="store_true",
                   help="list WASAPI loopback devices and exit")
    p.add_argument("--list-monitors", action="store_true",
                   help="list displays and exit")
    p.add_argument("--monitor", type=int, default=None,
                   help="fullscreen on monitor index (see --list-monitors)")
    p.add_argument("--windowed", action="store_true",
                   help="force windowed mode (default if no --monitor)")
    p.add_argument("--width", type=int, default=1280,
                   help="windowed-mode width")
    p.add_argument("--height", type=int, default=720,
                   help="windowed-mode height")
    p.add_argument("--scale", type=float, default=None,
                   help="internal render scale (e.g. 0.75 for 4K relief)")
    p.add_argument("--points", type=int, default=None,
                   help="IFS point count (default 1,000,000)")
    p.add_argument("--iters", type=int, default=None,
                   help="IFS iterations per frame (default 4)")
    p.add_argument("--audio-device", type=str, default=None, metavar="SUBSTR",
                   help="loopback device name substring (see --list-audio)")
    p.add_argument("--no-audio", action="store_true",
                   help="demo mode: synthetic LFO features, no capture")
    p.add_argument("--config", type=str, default=None,
                   help="JSON config overrides (see --dump-config)")
    p.add_argument("--dump-config", type=str, default=None, metavar="PATH",
                   help="write full default config JSON and exit")
    p.add_argument("--genome", type=str, default=None,
                   help="start from a saved genome JSON (G key saves)")
    p.add_argument("--seed", type=int, default=None,
                   help="RNG seed for reproducible evolution")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config) if args.config else Config()
    # CLI flags override file/defaults (most-specific wins).
    if args.scale is not None:
        cfg.render.scale = args.scale
    if args.points is not None:
        cfg.render.points = args.points
    if args.iters is not None:
        cfg.render.iters_per_frame = args.iters
    if args.audio_device is not None:
        cfg.audio.device_substring = args.audio_device
    if args.no_audio:
        cfg.audio.no_audio = True
    if args.seed is not None:
        cfg.evolve.rng_seed = args.seed
    return cfg


def main() -> int:
    args = parse_args()

    # --- list/dump early-exits (no GL/audio context needed) ------------- #
    if args.dump_config:
        dump_default_config(args.dump_config)
        print(f"Wrote default config → {args.dump_config}")
        return 0
    if args.list_audio:
        print(AudioCapture.list_devices())
        return 0
    if args.list_monitors:
        from emberdrift.ui.window import Window
        print(Window.list_monitors())
        return 0

    cfg = build_config(args)

    # --- GL window + engine (imported late: needs display/driver) ------- #
    import moderngl
    from emberdrift.render.engine import RenderEngine
    from emberdrift.ui.window import Window

    monitor = None if args.windowed else args.monitor
    window = Window(monitor=monitor, size=(args.width, args.height))
    ctx = moderngl.create_context()
    engine = RenderEngine(ctx, window.framebuffer_size, cfg.render,
                          cfg.analysis)
    print(f"[gl] {ctx.info.get('GL_RENDERER', '?')} | "
          f"output {engine.out_size[0]}×{engine.out_size[1]} | "
          f"render {engine.render_size[0]}×{engine.render_size[1]} | "
          f"{engine.n_points:,} pts × {cfg.render.iters_per_frame} iters")

    # --- Audio (fall back to demo mode on failure — keep the show up) --- #
    cap = AudioCapture(cfg.audio)
    demo = cfg.audio.no_audio
    try:
        cap.start()
    except RuntimeError as exc:
        print("\n[audio] *** CAPTURE FAILED — running in DEMO mode ***",
              file=sys.stderr)
        print(f"[audio] {exc}", file=sys.stderr)
        print("[audio] See README 'Audio routing' (ASIO/exclusive-mode "
              "note), then restart.\n", file=sys.stderr)
        demo = True
    print(f"[audio] source: {cap.device_name} @ {cap.sample_rate} Hz"
          + ("  (DEMO features)" if demo else ""))

    analyzer = AudioAnalyzer(cfg.analysis, cap.sample_rate)
    print(f"[dsp] big FFT {analyzer.n_big} "
          f"({cap.sample_rate / analyzer.n_big:.2f} Hz/bin), "
          f"small FFT {analyzer.n_small}; analysis ceiling "
          f"{0.95 * cap.sample_rate / 2:.0f} Hz")

    mapper = Mapper(cfg.map, cfg.render, demo_mode=demo)

    start_genome = None
    if args.genome:
        with open(args.genome, "r", encoding="utf-8") as fh:
            start_genome = genome_from_dict(json.load(fh))
        print(f"[genome] loaded {args.genome}")
    evolver = Evolver(cfg.evolve, start=start_genome)

    # --- Runtime user trims (hotkeys) ----------------------------------- #
    spectro_on = cfg.render.spectro_enabled
    user_exposure = 1.0
    user_evo = 1.0

    # --- Main loop -------------------------------------------------------#
    last = time.perf_counter()
    stat_t = last
    frames = 0
    onsets = 0
    feats = None
    try:
        while not window.should_close():
            window.poll()
            c = window.controls
            if c.quit:
                window.request_close()
            if c.fullscreen_toggle:
                window.toggle_fullscreen()
            if window.resized:
                window.resized = False
                engine.resize(window.framebuffer_size)
            if c.freeze:
                print(f"[evolve] {'FROZEN' if evolver.toggle_freeze() else 'resumed'}")
            if c.next_genome:
                evolver.request_skip()
                print("[evolve] fast-forwarding to next genome "
                      f"(~{cfg.evolve.skip_s:.0f} s fade)")
            if c.spectro_toggle:
                spectro_on = not spectro_on
                print(f"[spectro] {'on' if spectro_on else 'off'}")
            if c.exposure_delta:
                user_exposure *= 1.12 ** c.exposure_delta
                print(f"[render] exposure ×{user_exposure:.2f}")
            if c.evo_delta:
                user_evo *= 1.25 ** c.evo_delta
                print(f"[evolve] speed ×{user_evo:.2f}")
            if c.save_genome:
                path = save_genome(evolver.current(time.perf_counter(), 0.0))
                print(f"[genome] saved → {path}")
            if c.screenshot:
                out = engine.screenshot(
                    time.strftime("screenshots/ember_%Y%m%d_%H%M%S.png"))
                if out:
                    print(f"[shot] saved → {out}")
            if c.debug and feats is not None:
                print(f"[debug] {evolver.status()} | bands "
                      + " ".join(f"{b:.2f}" for b in feats.bands)
                      + f" | rms {feats.rms:.2f} flux {feats.flux:.2f}")
            c.reset()

            now = time.perf_counter()
            dt = min(now - last, 0.05)        # clamp stalls (drag, vsync hiccup)
            last = now

            samples = cap.ring.snapshot(analyzer.n_big)
            feats = analyzer.process(samples, dt)
            params = mapper.update(feats, dt)
            params.exposure *= user_exposure

            evolver.update(dt, params.evo_speed_mult * user_evo)
            genome = evolver.current(now, params.wobble_mult)

            engine.frame(pack_uniforms(genome), genome.palette, params,
                         feats.spectro_col, spectro_on)
            window.swap()

            frames += 1
            onsets += int(feats.onset)
            if cfg.render.fps_cap > 0:
                budget = 1.0 / cfg.render.fps_cap - (time.perf_counter() - now)
                if budget > 0:
                    time.sleep(budget)
            if now - stat_t >= 1.0:
                fps = frames / (now - stat_t)
                print(f"[{fps:5.1f} fps] {evolver.status():<12} "
                      f"beats/s {onsets:>2}  rms {feats.rms:.2f}  "
                      f"bands " + "".join(
                          f"{min(int(b * 10), 9)}" for b in feats.bands))
                stat_t, frames, onsets = now, 0, 0
    except KeyboardInterrupt:
        pass
    finally:
        cap.stop()
        window.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
