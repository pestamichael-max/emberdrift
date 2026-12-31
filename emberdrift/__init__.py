"""
EmberDrift — offline, audio-reactive fractal-flame visualizer for live sets.

Package map (each module's header docstring is its documentation):
    config.py          every tunable, JSON overrides
    audio/capture.py   WASAPI loopback → ring buffer (realtime thread)
    audio/analysis.py  dual-FFT features: bands, RMS, centroid, flux, onsets
    mapping.py         THE PATCHBAY: features → render parameters
    genome/genome.py   flame genome model + CPU reference math + palettes
    genome/evolve.py   continuous A→B crossfade evolution (no shuffles)
    render/engine.py   moderngl frame graph (iterate/splat/decay/tonemap)
    render/spectro.py  polar spectrograph ring history texture
    ui/window.py       GLFW window, monitors, hotkeys
Entry point: main.py (repo root).
"""

__version__ = "0.1.0"
