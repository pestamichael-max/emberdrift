"""
audio/capture.py — Windows system-audio capture via WASAPI loopback.

WHAT THIS DOES
--------------
Opens a *loopback* input stream on a Windows output device, i.e. it records
whatever Windows is mixing to that device (your DJ software's master/booth
signal) without any virtual cable, drivers, or network — fully offline.

Library: `pyaudiowpatch` — a maintained PyAudio fork whose entire purpose is
exposing WASAPI loopback devices through the standard PyAudio API.
Docs: https://github.com/s0d3s/PyAudioWPatch

IMPORTANT REAL-WORLD CAVEAT (read README "Audio routing"):
WASAPI loopback only hears audio that passes through the *Windows shared
mixer*. If your DJ application outputs through **ASIO** or **WASAPI
exclusive mode** (common for Serato/Traktor/rekordbox main outs), the
Windows mixer never sees that signal and loopback records silence. Fixes:
route a booth/monitor output to a normal Windows device, use your
interface's hardware loopback channel, or output via shared-mode WASAPI.

THREADING MODEL
---------------
PortAudio invokes `_callback` on its own realtime thread. The callback does
the minimum possible work: convert to float32 mono and append to a ring
buffer under a short lock. All analysis happens on the render thread via
`snapshot()`, which copies the trailing N samples. One lock, two touchers,
no other shared state.

AUDIT NOTES
-----------
* `pyaudiowpatch` is imported lazily inside `start()` so the rest of the
  package (tests, --no-audio mode) runs on machines without it.
* Format negotiation: we request float32 first and fall back to int16
  (converted to float32 in the callback). Sample rate always follows the
  device's mix format — WASAPI loopback does not resample for you.
* Channel handling: arbitrary channel counts are downmixed by mean.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from ..config import AudioCfg


class RingBuffer:
    """Fixed-size float32 mono ring buffer. Thread-safe for 1 writer + N readers."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write = 0           # index of next write position
        self._total = 0           # total samples ever written (for staleness checks)
        self._lock = threading.Lock()

    def write(self, samples: np.ndarray) -> None:
        n = len(samples)
        if n == 0:
            return
        if n >= self.capacity:           # pathological huge chunk: keep the tail
            samples = samples[-self.capacity:]
            n = len(samples)
        with self._lock:
            end = self._write + n
            if end <= self.capacity:
                self._buf[self._write:end] = samples
            else:                        # wrap-around split copy
                k = self.capacity - self._write
                self._buf[self._write:] = samples[:k]
                self._buf[: n - k] = samples[k:]
            self._write = end % self.capacity
            self._total += n

    def snapshot(self, n: int) -> np.ndarray:
        """Copy of the most recent `n` samples (zero-padded if underfilled)."""
        n = min(int(n), self.capacity)
        out = np.empty(n, dtype=np.float32)
        with self._lock:
            start = (self._write - n) % self.capacity
            end = start + n
            if end <= self.capacity:
                out[:] = self._buf[start:end]
            else:
                k = self.capacity - start
                out[:k] = self._buf[start:]
                out[k:] = self._buf[: end - self.capacity]
            if self._total < n:          # not enough real data yet → zero the head
                out[: n - self._total] = 0.0
        return out

    @property
    def total_written(self) -> int:
        with self._lock:
            return self._total


class AudioCapture:
    """
    Owns the loopback stream and the ring buffer.

    Usage:
        cap = AudioCapture(cfg.audio)
        cap.start()                       # raises RuntimeError with guidance on failure
        ...
        window = cap.ring.snapshot(16384) # on the render thread
        cap.stop()
    """

    def __init__(self, cfg: AudioCfg):
        self.cfg = cfg
        self.sample_rate: int = 48000     # replaced by device rate in start()
        self.channels: int = 2
        self.device_name: str = "(none)"
        self.ring: RingBuffer = RingBuffer(int(48000 * cfg.ring_seconds))
        self._pa = None
        self._stream = None
        self._int16 = False
        self._started = False
        self._pa_continue = 0          # pyaudio.paContinue, cached in start()

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self.cfg.no_audio:
            # Synthetic-silence mode: keep sample_rate default; the analysis
            # stage produces all-zero features and mapping.py's demo LFOs
            # (enabled automatically when no_audio) keep visuals moving.
            self.device_name = "(no-audio demo mode)"
            self._started = True
            return

        try:
            import pyaudiowpatch as pyaudio  # lazy: Windows-only dependency
        except ImportError as exc:
            raise RuntimeError(
                "pyaudiowpatch is not installed. Run: pip install pyaudiowpatch\n"
                "(or use --no-audio to test visuals without capture)"
            ) from exc

        self._pa = pyaudio.PyAudio()
        self._pa_continue = pyaudio.paContinue   # cached for the RT callback
        dev = self._find_loopback_device(pyaudio)
        self.device_name = dev["name"]
        self.sample_rate = int(dev["defaultSampleRate"])
        self.channels = max(1, int(dev["maxInputChannels"]))
        self.ring = RingBuffer(int(self.sample_rate * self.cfg.ring_seconds))

        # Try float32 (the WASAPI shared-mode native format), fall back int16.
        for fmt, is_int16 in ((pyaudio.paFloat32, False), (pyaudio.paInt16, True)):
            try:
                self._stream = self._pa.open(
                    format=fmt,
                    channels=self.channels,
                    rate=self.sample_rate,
                    frames_per_buffer=self.cfg.chunk_frames,
                    input=True,
                    input_device_index=dev["index"],
                    stream_callback=self._callback,
                )
                self._int16 = is_int16
                break
            except Exception:
                self._stream = None
        if self._stream is None:
            raise RuntimeError(
                f"Could not open loopback stream on '{self.device_name}'. "
                "See README 'Audio routing' (exclusive-mode/ASIO note)."
            )
        self._stream.start_stream()
        self._started = True

    # ------------------------------------------------------------------ #
    def _find_loopback_device(self, pyaudio) -> dict:
        """
        Resolve the capture device:
          * with --audio-device SUBSTR: first loopback whose name contains it
          * otherwise: the loopback twin of the current default output device
        """
        want = self.cfg.device_substring.lower().strip()
        loopbacks = list(self._pa.get_loopback_device_info_generator())
        if not loopbacks:
            raise RuntimeError(
                "No WASAPI loopback devices found. Is this Windows? "
                "Try --list-audio to inspect devices."
            )
        if want:
            for d in loopbacks:
                if want in d["name"].lower():
                    return d
            names = "\n  ".join(d["name"] for d in loopbacks)
            raise RuntimeError(
                f"No loopback device matching '{self.cfg.device_substring}'. "
                f"Available:\n  {names}"
            )
        wasapi = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_out = self._pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if default_out.get("isLoopbackDevice"):
            return default_out
        for d in loopbacks:
            if default_out["name"] in d["name"]:
                return d
        return loopbacks[0]  # last resort: first loopback available

    # ------------------------------------------------------------------ #
    def _callback(self, in_data, frame_count, time_info, status):
        """PortAudio realtime thread — keep this tiny and allocation-light."""
        if self._int16:
            x = np.frombuffer(in_data, dtype=np.int16).astype(np.float32)
            x *= 1.0 / 32768.0
        else:
            x = np.frombuffer(in_data, dtype=np.float32).copy()
        if self.channels > 1:
            x = x.reshape(-1, self.channels).mean(axis=1)  # downmix → mono
        self.ring.write(x)
        return (None, self._pa_continue)

    # ------------------------------------------------------------------ #
    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            finally:
                self._stream = None
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None
        self._started = False

    # ------------------------------------------------------------------ #
    @staticmethod
    def list_devices() -> str:
        """Human-readable loopback device list for --list-audio."""
        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            return "pyaudiowpatch not installed — pip install pyaudiowpatch"
        pa = pyaudio.PyAudio()
        lines = ["WASAPI loopback devices (use --audio-device \"substring\"):"]
        try:
            for d in pa.get_loopback_device_info_generator():
                lines.append(
                    f"  [{d['index']:>3}] {d['name']}  "
                    f"({int(d['defaultSampleRate'])} Hz, {d['maxInputChannels']} ch)"
                )
        finally:
            pa.terminate()
        return "\n".join(lines)


def wait_for_audio(cap: AudioCapture, timeout_s: float = 2.0) -> bool:
    """Block briefly until first samples arrive (or timeout). Diagnostic aid."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if cap.ring.total_written > 0:
            return True
        time.sleep(0.02)
    return False
