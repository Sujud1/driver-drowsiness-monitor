"""Audible alert: a plain beep tone, rate-limited, played off the main thread.

On Windows ``winsound.Beep`` plays a pure tone at the configured frequency.
Elsewhere the terminal bell is used (no extra audio dependency). Pass your
own ``player`` callable to change how the tone is produced.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable

from .config import AlertCfg
from .state import DriverState


def default_player(frequency: int, duration_ms: int) -> None:
    if sys.platform == "win32":
        import winsound

        winsound.Beep(int(frequency), int(duration_ms))
    else:
        sys.stdout.write("\a")
        sys.stdout.flush()


class Beeper:
    """Beeps while the driver is DROWSY or DISTRACTED, at most once per ``cooldown`` seconds."""

    def __init__(self, cfg: AlertCfg | None = None, player: Callable[[int, int], None] | None = None,
                 threaded: bool = True):
        self.cfg = cfg or AlertCfg()
        self.player = player or default_player
        self.threaded = threaded
        self._last: float | None = None
        self.count = 0

    def update(self, t: float, state: DriverState) -> bool:
        """Call once per frame; returns True if a beep was started."""
        if not self.cfg.enabled or state == DriverState.ALERT:
            return False
        if self._last is not None and t - self._last < self.cfg.cooldown:
            return False
        self._last = t
        self.count += 1
        args = (self.cfg.frequency, self.cfg.duration_ms)
        if self.threaded:
            threading.Thread(target=self._safe_play, args=args, daemon=True).start()
        else:
            self._safe_play(*args)
        return True

    def _safe_play(self, frequency: int, duration_ms: int) -> None:
        try:
            self.player(frequency, duration_ms)
        except Exception:  # audio must never crash the monitor
            pass
