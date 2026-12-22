import pytest

from ddm.config import PerclosCfg, StateCfg
from ddm.state import DriverState, DriverStateMachine, Signals

A, D, X = DriverState.ALERT, DriverState.DROWSY, DriverState.DISTRACTED


def test_alert_by_default():
    sm = DriverStateMachine()
    assert sm.update(Signals(t=0.0, face=True)).state == A


@pytest.mark.parametrize("sig,expected,reason", [
    (dict(eyes_closed_for=1.6), D, "eyes closed"),
    (dict(perclos=0.2, perclos_observed=30), D, "PERCLOS 20%"),
    (dict(recent_yawns=3), D, "3 yawns"),
    (dict(looking_away_for=2.5), X, "looking away"),
    (dict(face=False, no_face_for=3.0), X, "no face"),
    (dict(eyes_closed_for=1.0), A, None),
    (dict(perclos=0.5, perclos_observed=5), A, None),  # not enough PERCLOS history yet
    (dict(looking_away_for=1.0), A, None),
])
def test_conditions(sig, expected, reason):
    sm = DriverStateMachine()
    kw = {"t": 1.0, "face": True, **sig}
    d = sm.update(Signals(**kw))
    assert d.state == expected
    if reason:
        assert any(reason in r for r in d.reasons)
    else:
        assert d.reasons == []


def test_drowsy_has_priority_over_distracted():
    d = DriverStateMachine().update(Signals(t=1, face=True, eyes_closed_for=2, looking_away_for=3))
    assert d.state == D


def test_escalates_immediately_recovers_after_delay():
    sm = DriverStateMachine(StateCfg(recover_seconds=1.0))
    assert sm.update(Signals(t=0.0, face=True, looking_away_for=2.0)).state == X
    # escalation DISTRACTED -> DROWSY is immediate
    assert sm.update(Signals(t=0.1, face=True, eyes_closed_for=2.0)).state == D
    # calm signals: stays DROWSY until recover_seconds elapsed
    states = [sm.update(Signals(t=0.2 + i * 0.1, face=True)).state for i in range(15)]
    assert states[:10] == [D] * 10
    assert states[-1] == A
    assert [s for _, s in sm.transitions] == [A, X, D, A]


def test_flicker_resets_recovery_timer():
    sm = DriverStateMachine(StateCfg(recover_seconds=1.0))
    sm.update(Signals(t=0.0, face=True, looking_away_for=3))
    for i in range(30):  # alternating condition: never calm for a full second
        t = 0.1 + i * 0.1
        look = 3.0 if i % 5 == 0 else 0.0
        st = sm.update(Signals(t=t, face=True, looking_away_for=look)).state
    assert st == X


def test_custom_perclos_cfg():
    sm = DriverStateMachine(perclos_cfg=PerclosCfg(threshold=0.5, min_observed=0))
    assert sm.update(Signals(t=0, face=True, perclos=0.4, perclos_observed=1)).state == A
    assert sm.update(Signals(t=0, face=True, perclos=0.6, perclos_observed=1)).state == D


def test_state_str_value():
    assert D.value == "DROWSY" and D.severity > X.severity > A.severity
