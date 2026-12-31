"""
audio/analysis.py — Turns raw samples into musically meaningful features.

PIPELINE (runs once per rendered frame, on the render thread)
-------------------------------------------------------------
ring.snapshot(N_big) ──► Hann window ──► rFFT (big)  ──► band energies ─► AGC ─► envelopes
                    └──► tail slice  ──► rFFT (small)──► spectral flux ─► onset detector
                                                     └─► RMS loudness
big spectrum ──► log-frequency column ──► spectrograph ring texture data

WHY TWO FFT SIZES
-----------------
Frequency resolution and time resolution trade off (Δf ≈ sr / N):
* The BIG FFT (auto-sized so Δf ≤ ~3 Hz) resolves the 16–60 Hz subsonic
  band into multiple bins — mandatory for the sub material this app targets.
  At 192 kHz capture it grows to 65536 points automatically.
* The SMALL FFT (~43 ms) reacts fast enough for beat/onset detection.
Both run every frame; on modern CPUs the pair costs well under 1 ms (numpy).

ULTRASONIC HONESTY
------------------
Analysis extends to 0.95 × Nyquist of the *capture* stream. WASAPI loopback
delivers the device mix format, so if Windows runs the device at 48 kHz the
ceiling is ~22.8 kHz regardless of song content. Set the output device to
96/192 kHz (Sound settings → device → Advanced) to analyze true ultrasonics.

AUDIT NOTES
-----------
* Pure numpy + stdlib. No GL, no audio I/O → unit-testable headless
  (see tests/test_core.py).
* All smoothing is dt-based (frame-rate independent):
      alpha = 1 - exp(-dt / tau)
* AGC uses a per-feature running reference with exponential decay so both
  whisper-quiet and slammed sets occupy the full visual range.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..config import AnalysisCfg

# Band indices — keep in sync with AnalysisCfg.band_edges_hz documentation.
SUB, BASS, LOWMID, MID, HIMID, TREBLE, AIR = range(7)
NUM_BANDS = 7


@dataclass
class Features:
    """Per-frame feature bundle handed to mapping.py. All values smoothed."""
    bands: np.ndarray = field(default_factory=lambda: np.zeros(NUM_BANDS, np.float32))
    rms: float = 0.0              # overall loudness envelope, ~0..1
    centroid: float = 0.5         # spectral brightness, 0..1 over log-f axis
    flux: float = 0.0             # full-spectrum change rate, ~0..1
    onset: bool = False           # beat detected this frame
    onset_strength: float = 0.0   # how far above threshold (z-score-ish)
    spectro_col: np.ndarray = field(
        default_factory=lambda: np.zeros(1, np.float32))
    time: float = 0.0


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(1, n)))))


class AudioAnalyzer:
    def __init__(self, cfg: AnalysisCfg, sample_rate: int):
        self.cfg = cfg
        self.sr = int(sample_rate)
        nyq = self.sr / 2.0

        # --- FFT sizing -------------------------------------------------- #
        # Grow the big FFT until bin width ≤ 3 Hz (cap 65536 ≈ 0.34 s @192k).
        want = _next_pow2(int(self.sr / 3.0))
        self.n_big = int(min(65536, max(cfg.fft_big, want)))
        self.n_small = int(cfg.fft_small)
        self.win_big = np.hanning(self.n_big).astype(np.float32)
        self.win_small = np.hanning(self.n_small).astype(np.float32)
        self.freqs_big = np.fft.rfftfreq(self.n_big, 1.0 / self.sr)
        self.freqs_small = np.fft.rfftfreq(self.n_small, 1.0 / self.sr)

        # --- Band bin ranges --------------------------------------------- #
        edges = list(cfg.band_edges_hz)
        top = 0.95 * nyq
        edges = [min(e, top) for e in edges]
        edges[-1] = top                      # "air" always reaches toward Nyquist
        self.band_slices: list[slice] = []
        for i in range(NUM_BANDS):
            lo, hi = edges[i], edges[i + 1]
            idx = np.where((self.freqs_big >= lo) & (self.freqs_big < hi))[0]
            if len(idx) == 0:                # degenerate at very low sample rates
                idx = np.array([min(len(self.freqs_big) - 1, 1)])
            self.band_slices.append(slice(int(idx[0]), int(idx[-1]) + 1))

        # Onset band bins on the SMALL fft.
        lo, hi = cfg.onset_band_hz
        m = np.where((self.freqs_small >= lo) & (self.freqs_small < min(hi, top)))[0]
        self.onset_slice = slice(int(m[0]), int(m[-1]) + 1) if len(m) else slice(1, 8)
        # Full-flux range (small fft): 30 Hz .. min(8 kHz, top) — "change" sense.
        f = np.where((self.freqs_small >= 30.0) & (self.freqs_small < min(8000.0, top)))[0]
        self.flux_slice = slice(int(f[0]), int(f[-1]) + 1) if len(f) else slice(1, None)

        # --- Spectrograph column mapping (log-spaced) --------------------- #
        col_edges = np.geomspace(cfg.spectro_fmin_hz, top, cfg.spectro_bins + 1)
        self.col_bins = np.searchsorted(self.freqs_big, col_edges).astype(np.int64)
        self.col_bins = np.clip(self.col_bins, 1, len(self.freqs_big) - 1)

        # --- Mutable state ------------------------------------------------ #
        self._band_ref = np.full(NUM_BANDS, cfg.agc_floor, np.float64)  # AGC refs
        self._band_env = np.zeros(NUM_BANDS, np.float64)
        self._rms_ref = cfg.agc_floor
        self._rms_env = 0.0
        self._flux_ref = cfg.agc_floor
        self._flux_env = 0.0
        self._col_ref = cfg.agc_floor
        self._prev_mag_small: np.ndarray | None = None
        self._centroid = 0.5
        self._onset_hist: deque[tuple[float, float]] = deque()
        self._last_onset_t = -1e9
        self._time = 0.0

    # ---------------------------------------------------------------- #
    def process(self, samples: np.ndarray, dt: float) -> Features:
        """
        samples : trailing mono float32 buffer, length ≥ n_big
                  (capture.RingBuffer.snapshot(analyzer.n_big))
        dt      : seconds since last call (clamped internally)
        """
        cfg = self.cfg
        dt = float(np.clip(dt, 1e-4, 0.05))
        self._time += dt

        big = samples[-self.n_big:]
        small = samples[-self.n_small:]

        # --- Spectra ------------------------------------------------- #
        spec_big = np.abs(np.fft.rfft(big * self.win_big))
        pow_big = spec_big * spec_big
        mag_small = np.abs(np.fft.rfft(small * self.win_small))

        # --- Band energies → AGC (linear!) → perceptual shape → envelope #
        # Order matters: AGC must happen in the LINEAR energy domain, where
        # the cross-band link floor (AnalysisCfg.agc_band_link) can use the
        # real ~90 dB separation between signal and FFT leakage. Log-shaping
        # afterwards restores a perceptual response curve. (Doing log first
        # collapsed that separation and pinned idle bands at 1.0 — caught by
        # tests/test_core.py::test_band_mapping.)
        energies = np.array(
            [pow_big[s].mean() for s in self.band_slices], dtype=np.float64)
        self._agc_vec(self._band_ref, energies, dt)
        norm = energies / self._band_ref
        lvl = np.log1p(norm * 30.0) / math.log1p(30.0)   # 0..1, soft knee
        self._band_env = self._env_vec(self._band_env, lvl, dt)

        # --- RMS loudness --------------------------------------------- #
        rms = float(np.sqrt(np.mean(small * small) + 1e-12))
        self._rms_ref = self._agc_scalar(self._rms_ref, rms, dt)
        self._rms_env = self._env_scalar(self._rms_env, rms / self._rms_ref, dt)

        # --- Spectral centroid (brightness), log-frequency axis -------- #
        sel = slice(self.band_slices[SUB].start, None)
        p = pow_big[sel]
        tot = p.sum()
        if tot > 1e-9:
            logf = np.log2(np.maximum(self.freqs_big[sel], 1.0))
            c = float((p * logf).sum() / tot)
            lo = math.log2(30.0)
            hi = math.log2(max(60.0, 0.95 * self.sr / 2.0))
            target = float(np.clip((c - lo) / (hi - lo), 0.0, 1.0))
            a = 1.0 - math.exp(-dt / 0.15)
            self._centroid += (target - self._centroid) * a

        # --- Spectral flux (small FFT, frame-to-frame positive change) -- #
        onset_fired = False
        onset_strength = 0.0
        if self._prev_mag_small is not None:
            d = mag_small - self._prev_mag_small
            np.maximum(d, 0.0, out=d)
            flux_full = float(d[self.flux_slice].sum())
            flux_bass = float(d[self.onset_slice].sum())

            self._flux_ref = self._agc_scalar(self._flux_ref, flux_full, dt)
            self._flux_env = self._env_scalar(
                self._flux_env, flux_full / self._flux_ref, dt)

            # Adaptive-threshold onset detector on bass flux.
            t = self._time
            self._onset_hist.append((t, flux_bass))
            horizon = t - cfg.onset_history_s
            while self._onset_hist and self._onset_hist[0][0] < horizon:
                self._onset_hist.popleft()
            vals = np.fromiter((v for _, v in self._onset_hist), dtype=np.float64)
            if len(vals) >= 8:
                mu, sd = float(vals.mean()), float(vals.std()) + 1e-9
                z = (flux_bass - mu) / sd
                if (z > cfg.onset_threshold_k
                        and flux_bass > 1e-6
                        and (t - self._last_onset_t) > cfg.onset_refractory_s):
                    onset_fired = True
                    onset_strength = float(min(z / cfg.onset_threshold_k, 4.0))
                    self._last_onset_t = t
        self._prev_mag_small = mag_small

        # --- Spectrograph column (log-f, AGC-normalized 0..1) ----------- #
        cs = np.concatenate(([0.0], np.cumsum(pow_big)))
        sums = cs[self.col_bins[1:]] - cs[self.col_bins[:-1]]
        cnts = np.maximum(self.col_bins[1:] - self.col_bins[:-1], 1)
        col = sums / cnts                                   # linear energies
        self._col_ref = self._agc_scalar(self._col_ref, float(col.max()), dt)
        col = np.log1p((col / self._col_ref) * 30.0) / math.log1p(30.0)
        col = np.clip(col, 0.0, 1.0).astype(np.float32)

        return Features(
            bands=self._band_env.astype(np.float32).copy(),
            rms=float(np.clip(self._rms_env, 0.0, 1.5)),
            centroid=float(self._centroid),
            flux=float(np.clip(self._flux_env, 0.0, 1.5)),
            onset=onset_fired,
            onset_strength=onset_strength,
            spectro_col=col,
            time=self._time,
        )

    # ---------------- smoothing / AGC helpers (dt-correct) ------------ #
    def _agc_vec(self, ref: np.ndarray, x: np.ndarray, dt: float) -> None:
        decay = 0.5 ** (dt / self.cfg.agc_halflife_s)   # half-life decay
        np.maximum(ref * decay, x, out=ref)
        np.maximum(ref, self.cfg.agc_floor, out=ref)
        # Cross-band contrast floor (see AnalysisCfg.agc_band_link): a band
        # may adapt, but never so far that leakage noise reads as "loud".
        np.maximum(ref, self.cfg.agc_band_link * ref.max(), out=ref)

    def _agc_scalar(self, ref: float, x: float, dt: float) -> float:
        decay = 0.5 ** (dt / self.cfg.agc_halflife_s)
        return max(ref * decay, x, self.cfg.agc_floor)

    def _env_vec(self, env: np.ndarray, x: np.ndarray, dt: float) -> np.ndarray:
        a_up = 1.0 - math.exp(-dt / self.cfg.env_attack_s)
        a_dn = 1.0 - math.exp(-dt / self.cfg.env_release_s)
        a = np.where(x > env, a_up, a_dn)
        return env + (x - env) * a

    def _env_scalar(self, env: float, x: float, dt: float) -> float:
        tau = self.cfg.env_attack_s if x > env else self.cfg.env_release_s
        return env + (x - env) * (1.0 - math.exp(-dt / tau))
