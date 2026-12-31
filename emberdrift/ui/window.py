"""
ui/window.py — GLFW window, monitor selection, and the hotkey surface.

LIVE-SHOW DESIGN NOTES
----------------------
* `--monitor N` opens true fullscreen on that display (your projector) at
  its native mode — this is the show path. Default is a 1280×720 window
  for safe first runs and soundchecks.
* F11 toggles fullscreen on the fly (remembers windowed position/size).
* VSync is ON by default: tearing on a projector is worse than a frame of
  latency. Disable with vsync=False if you ever chase latency instead.

HOTKEYS (handled here, acted on in main.py — single source of truth):
    ESC     quit                      SPACE   freeze/unfreeze evolution
    N       next genome (smooth!)     S       spectrograph ring on/off
    - / =   exposure down/up          [ / ]   evolution speed down/up
    G       save current genome JSON  P       screenshot (needs Pillow)
    D       print debug stats now     F11     fullscreen toggle

THREADING — GLFW callbacks fire on the thread that calls poll(), which is
the render thread. `Controls` is therefore plain attributes, no locks.
"""

from __future__ import annotations

try:                                  # soft import: headless tests skip GLFW
    import glfw
except ImportError:                   # pragma: no cover
    glfw = None


class Controls:
    """One-shot event flags + accumulating deltas, drained by main loop."""

    def __init__(self):
        self.quit = False
        self.next_genome = False
        self.freeze = False
        self.spectro_toggle = False
        self.save_genome = False
        self.screenshot = False
        self.debug = False
        self.fullscreen_toggle = False
        self.exposure_delta = 0        # ± presses of  - / =
        self.evo_delta = 0             # ± presses of  [ / ]

    def reset(self) -> None:
        self.__init__()


class Window:
    def __init__(self, title: str = "EmberDrift",
                 monitor: int | None = None,
                 size: tuple = (1280, 720),
                 vsync: bool = True):
        if glfw is None:
            raise RuntimeError("glfw not installed — pip install glfw")
        if not glfw.init():
            raise RuntimeError("GLFW failed to initialize")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)  # future macOS

        self._windowed_size = tuple(size)
        self._windowed_pos = (80, 80)

        if monitor is not None:
            mons = glfw.get_monitors()
            if not (0 <= monitor < len(mons)):
                glfw.terminate()
                raise RuntimeError(
                    f"--monitor {monitor} out of range; run --list-monitors")
            mon = mons[monitor]
            mode = glfw.get_video_mode(mon)
            self.win = glfw.create_window(mode.size.width, mode.size.height,
                                          title, mon, None)
        else:
            self.win = glfw.create_window(size[0], size[1], title, None, None)

        if not self.win:
            glfw.terminate()
            raise RuntimeError(
                "Window creation failed — an OpenGL 3.3 capable GPU/driver "
                "is required.")

        glfw.make_context_current(self.win)
        glfw.swap_interval(1 if vsync else 0)

        self.controls = Controls()
        self.resized = False
        glfw.set_key_callback(self.win, self._on_key)
        glfw.set_framebuffer_size_callback(self.win, self._on_fb)

    # ------------------------------------------------------------------ #
    def _on_fb(self, _win, _w, _h) -> None:
        self.resized = True            # main loop calls engine.resize()

    def _on_key(self, _win, key, _scan, action, _mods) -> None:
        if action != glfw.PRESS:
            return
        c = self.controls
        if key == glfw.KEY_ESCAPE:
            c.quit = True
        elif key == glfw.KEY_SPACE:
            c.freeze = True
        elif key == glfw.KEY_N:
            c.next_genome = True
        elif key == glfw.KEY_S:
            c.spectro_toggle = True
        elif key == glfw.KEY_G:
            c.save_genome = True
        elif key == glfw.KEY_P:
            c.screenshot = True
        elif key == glfw.KEY_D:
            c.debug = True
        elif key == glfw.KEY_F11:
            c.fullscreen_toggle = True
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            c.exposure_delta -= 1
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            c.exposure_delta += 1
        elif key == glfw.KEY_LEFT_BRACKET:
            c.evo_delta -= 1
        elif key == glfw.KEY_RIGHT_BRACKET:
            c.evo_delta += 1

    # ------------------------------------------------------------------ #
    def toggle_fullscreen(self) -> None:
        """F11: windowed ↔ fullscreen on the primary monitor."""
        if glfw.get_window_monitor(self.win):           # currently fullscreen
            glfw.set_window_monitor(self.win, None,
                                    self._windowed_pos[0],
                                    self._windowed_pos[1],
                                    self._windowed_size[0],
                                    self._windowed_size[1], 0)
        else:
            self._windowed_pos = glfw.get_window_pos(self.win)
            self._windowed_size = glfw.get_window_size(self.win)
            mon = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(mon)
            glfw.set_window_monitor(self.win, mon, 0, 0,
                                    mode.size.width, mode.size.height,
                                    mode.refresh_rate)
        self.resized = True

    # ------------------------------------------------------------------ #
    @property
    def framebuffer_size(self) -> tuple:
        return glfw.get_framebuffer_size(self.win)

    def should_close(self) -> bool:
        return bool(glfw.window_should_close(self.win))

    def request_close(self) -> None:
        glfw.set_window_should_close(self.win, True)

    def poll(self) -> None:
        glfw.poll_events()

    def swap(self) -> None:
        glfw.swap_buffers(self.win)

    def close(self) -> None:
        glfw.destroy_window(self.win)
        glfw.terminate()

    # ------------------------------------------------------------------ #
    @staticmethod
    def list_monitors() -> str:
        """For --list-monitors (standalone call; init/terminate locally)."""
        if glfw is None:
            return "glfw not installed — pip install glfw"
        if not glfw.init():
            return "GLFW failed to initialize"
        try:
            lines = ["Monitors (use --monitor N for fullscreen output):"]
            for i, mon in enumerate(glfw.get_monitors()):
                mode = glfw.get_video_mode(mon)
                name = glfw.get_monitor_name(mon)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", "replace")
                lines.append(f"  [{i}] {name}  "
                             f"{mode.size.width}×{mode.size.height} "
                             f"@ {mode.refresh_rate} Hz")
            return "\n".join(lines)
        finally:
            glfw.terminate()
