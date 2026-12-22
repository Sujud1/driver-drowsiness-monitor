"""Driver state machine: combines the per-frame signals into ALERT / DROWSY / DISTRACTED.

Priority is DROWSY > DISTRACTED > ALERT. A more severe state is entered as
soon as its condition holds (the conditions already include their own minimum
durations, e.g. "eyes closed for 1.5 s"). Going back to a calmer state needs
the calmer target to persist for ``recover_seconds``, so the display and the
alarm do not flicker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .config import HeadPoseCfg, PerclosCfg, StateCfg


class DriverState(str, Enum):
    ALERT = "ALERT"
    DISTRACTED = "DISTRACTED"
    DROWSY = "DROWSY"

    @property
    def severity(self) -> int:
        return {"ALERT": 0, "DISTRACTED": 1, "DROWSY": 2}[self.value]


@dataclass
class Signals:
    """Everything the state machine needs for one frame."""

    t: float
    face: bool
    eyes_closed_for: float = 0.0
    perclos: float = 0.0
    perclos_observed: float = 0.0
    recent_yawns: int = 0
    looking_away_for: float = 0.0
    no_face_for: float = 0.0


@dataclass
class Decision:
    state: DriverState
    target: DriverState
    reasons: list[str] = field(default_factory=list)


class DriverStateMachine:
    def __init__(self, state_cfg: StateCfg | None = None, perclos_cfg: PerclosCfg | None = None):
        self.cfg = state_cfg or StateCfg()
        self.pcfg = perclos_cfg or PerclosCfg()
        self.state = DriverState.ALERT
        self._pending: DriverState | None = None
        self._pending_since = 0.0
        self.transitions: list[tuple[float, DriverState]] = [(0.0, DriverState.ALERT)]

    def evaluate(self, s: Signals) -> tuple[DriverState, list[str]]:
        """The state the signals call for right now, with human-readable reasons."""
        c, drowsy, distracted = self.cfg, [], []
        if s.eyes_closed_for >= c.eyes_closed_seconds:
            drowsy.append(f"eyes closed {s.eyes_closed_for:.1f}s")
        if s.perclos_observed >= self.pcfg.min_observed and s.perclos >= self.pcfg.threshold:
            drowsy.append(f"PERCLOS {s.perclos:.0%}")
        if s.recent_yawns >= c.yawn_count:
            drowsy.append(f"{s.recent_yawns} yawns / {c.yawn_window / 60:.0f} min")
        if drowsy:
            return DriverState.DROWSY, drowsy
        if not s.face and s.no_face_for >= c.no_face_seconds:
            distracted.append(f"no face {s.no_face_for:.1f}s")
        if s.looking_away_for >= c.look_away_seconds:
            distracted.append(f"looking away {s.looking_away_for:.1f}s")
        if distracted:
            return DriverState.DISTRACTED, distracted
        return DriverState.ALERT, []

    def update(self, s: Signals) -> Decision:
        target, reasons = self.evaluate(s)
        if target == self.state:
            self._pending = None
        elif target.severity > self.state.severity:
            self._set(s.t, target)
        else:  # calmer target: wait for it to persist
            if self._pending != target:
                self._pending, self._pending_since = target, s.t
            elif s.t - self._pending_since >= self.cfg.recover_seconds:
                self._set(s.t, target)
        return Decision(self.state, target, reasons)

    def _set(self, t: float, st: DriverState) -> None:
        self.state, self._pending = st, None
        self.transitions.append((t, st))
