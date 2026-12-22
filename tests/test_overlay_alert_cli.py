import numpy as np
import pytest

from ddm.alert import Beeper
from ddm.cli import main
from ddm.config import AlertCfg
from ddm.overlay import draw_overlay, metric_lines
from ddm.pipeline import FrameResult
from ddm.state import DriverState

from .synth import face68


def test_overlay_draws_banner_in_state_colour():
    img = np.zeros((480, 640, 3), np.uint8)
    r = FrameResult(t=1.0, face=True, box=(200, 100, 200, 240), landmarks=face68(), ear=0.3, mar=0.1,
                    yaw=5, pitch=-3, state=DriverState.DROWSY, reasons=["eyes closed 2.0s"], calibrated=True)
    out = draw_overlay(img, r, fps=24.0)
    assert out is img
    b, g, rr = img[5, 600]
    assert rr > 200 and b < 80  # red banner (BGR)
    assert img[300:400, 250:350].any()  # landmarks drawn


def test_overlay_no_face():
    img = np.full((240, 320, 3), 50, np.uint8)
    draw_overlay(img, FrameResult(t=0.0, face=False))
    assert tuple(img[3, 300]) == (80, 175, 76)  # green ALERT banner


def test_metric_lines():
    r = FrameResult(t=0, face=True, ear=0.31, perclos=0.12, calibrated=False)
    lines = metric_lines(r, fps=15)
    assert any("0.310" in l for l in lines) and any("12.0%" in l for l in lines)
    assert any("FPS" in l for l in lines) and any("calibrating" in l for l in lines)
    assert any("--" in l for l in metric_lines(FrameResult(t=0, face=False)))


def test_beeper_cooldown_and_states():
    played = []
    b = Beeper(AlertCfg(cooldown=2.0), player=lambda f, d: played.append((f, d)), threaded=False)
    assert not b.update(0.0, DriverState.ALERT)
    assert b.update(1.0, DriverState.DROWSY)
    assert not b.update(2.0, DriverState.DROWSY)
    assert b.update(3.1, DriverState.DISTRACTED)
    assert played == [(880, 300), (880, 300)] and b.count == 2


def test_beeper_disabled_and_player_errors_swallowed():
    assert not Beeper(AlertCfg(enabled=False), player=lambda f, d: None, threaded=False).update(0, DriverState.DROWSY)

    def boom(f, d):
        raise RuntimeError("no audio device")

    assert Beeper(player=boom, threaded=False).update(0, DriverState.DROWSY)


def test_beeper_threaded():
    import threading

    done = threading.Event()
    Beeper(player=lambda f, d: done.set()).update(0, DriverState.DROWSY)
    assert done.wait(2.0)


def test_cli_config(capsys):
    assert main(["config"]) == 0
    assert "[state]" in capsys.readouterr().out


def test_cli_requires_command():
    with pytest.raises(SystemExit):
        main([])


def test_cli_live_bad_camera(capsys):
    assert main(["live", "--camera", "97", "--no-beep"]) == 2
    assert "cannot open camera" in capsys.readouterr().err
