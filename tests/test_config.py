from dataclasses import asdict

import pytest

from ddm.config import Config, default_toml, from_dict, load_config


def test_packaged_defaults_match_dataclass_defaults():
    # default.toml and the dataclass defaults must not drift apart
    assert asdict(load_config()) == asdict(Config())


def test_default_toml_is_documented():
    text = default_toml()
    for section in ["detector", "eyes", "perclos", "mouth", "headpose", "state", "alert"]:
        assert f"[{section}]" in text


def test_user_override(tmp_path):
    p = tmp_path / "my.toml"
    p.write_text("[state]\neyes_closed_seconds = 2.5\n[alert]\nenabled = false\n")
    cfg = load_config(p)
    assert cfg.state.eyes_closed_seconds == 2.5
    assert cfg.alert.enabled is False
    assert cfg.perclos.window == 60.0  # untouched keys keep defaults


def test_int_to_float_coercion():
    assert from_dict({"headpose": {"yaw_limit": 35}}).headpose.yaw_limit == 35.0


@pytest.mark.parametrize("data,msg", [
    ({"nope": {}}, "unknown config key"),
    ({"eyes": {"bogus": 1}}, "unknown config key 'eyes.bogus'"),
    ({"eyes": 3}, "must be a table"),
    ({"alert": {"enabled": 1}}, "wrong type"),
    ({"eyes": {"close_ratio": "x"}}, "wrong type"),
    ({"landmarks": {"backend": 1}}, "wrong type"),
])
def test_invalid(data, msg):
    with pytest.raises(ValueError, match=msg):
        from_dict(data)


def test_string_option():
    assert from_dict({"landmarks": {"backend": "lbf"}}).landmarks.backend == "lbf"
