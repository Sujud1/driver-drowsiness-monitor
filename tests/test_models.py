import hashlib

import pytest

from ddm import models
from ddm.models import ModelSpec, ensure_model


@pytest.fixture
def fake_spec(tmp_path, monkeypatch):
    payload = b"fake-model-bytes"
    spec = ModelSpec("fake.onnx", "https://example.invalid/fake.onnx", hashlib.sha256(payload).hexdigest())
    monkeypatch.setitem(models.MODELS, "fake", spec)
    monkeypatch.setenv("DDM_CACHE", str(tmp_path / "cache"))
    return spec, payload


def test_cache_dir_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DDM_CACHE", str(tmp_path))
    assert models.cache_dir() == tmp_path


def test_download_once_then_cached(fake_spec):
    spec, payload = fake_spec
    calls = []

    def dl(url):
        calls.append(url)
        return payload

    p1 = ensure_model("fake", downloader=dl)
    p2 = ensure_model("fake", downloader=dl)
    assert p1 == p2 and p1.read_bytes() == payload
    assert calls == [spec.url]
    assert not p1.with_suffix(".onnx.part").exists()


def test_bad_hash_rejected(fake_spec):
    with pytest.raises(RuntimeError, match="SHA-256"):
        ensure_model("fake", downloader=lambda url: b"tampered")


def test_corrupt_cache_redownloaded(fake_spec):
    spec, payload = fake_spec
    p = models.cache_dir() / spec.file
    p.parent.mkdir(parents=True)
    p.write_bytes(b"corrupt")
    assert ensure_model("fake", downloader=lambda url: payload).read_bytes() == payload


def test_explicit_path(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"x")
    assert ensure_model("yunet", f) == f
    with pytest.raises(FileNotFoundError):
        ensure_model("yunet", tmp_path / "missing.onnx")


def test_unknown_model():
    with pytest.raises(KeyError):
        ensure_model("nope", downloader=lambda url: b"")


def test_pinned_hashes_look_valid():
    for spec in models.MODELS.values():
        assert len(spec.sha256) == 64 and int(spec.sha256, 16) >= 0
