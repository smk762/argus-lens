"""Tests for WD14 v3 tag parsing and preprocessing (#23).

These exercise tag filtering and image preprocessing with a fake ONNX
session, so they do not require the real model download. ``numpy`` is an
optional (``wd14``) extra, so the tests skip when it is unavailable.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from argus_lens.backends import wd14 as wd14_mod
from argus_lens.backends.wd14 import WD14Backend


class _FakeInput:
    """Fake ONNX input descriptor exposing a fixed shape and name."""

    shape = [None, 4, 4, 3]
    name = "input"


class _FakeSession:
    """Minimal stand-in for an ONNX InferenceSession."""

    def __init__(self, probs: list[float]) -> None:
        """Store the probabilities to return from run()."""
        import numpy as np

        self._probs = np.asarray([probs], dtype=np.float32)

    def get_inputs(self) -> list[_FakeInput]:
        """Return the single fake input descriptor."""
        return [_FakeInput()]

    def run(self, outputs: Any, feed: Any) -> list[Any]:
        """Return the canned probability array, ignoring the feed."""
        return [self._probs]


class _FakeRegistry:
    """Yields a prebuilt payload, ignoring the loader."""

    def __init__(self, payload: Any) -> None:
        """Store the payload to yield from acquire()."""
        self._payload = payload

    @contextlib.contextmanager
    def acquire(self, key: str, loader: Any):  # noqa: ANN201
        """Yield the prebuilt payload without invoking the loader."""
        yield self._payload


def test_excludes_rating_tags_and_applies_threshold():
    """Drops category-9 rating tags and tags scoring below the threshold from the caption."""
    pytest.importorskip("numpy")
    tags = [
        ("general", 9),
        ("explicit", 9),
        ("1girl", 0),
        ("solo", 0),
        ("cat", 4),
        ("blurry", 0),
    ]
    probs = [0.99, 0.95, 0.9, 0.5, 0.8, 0.1]
    backend = WD14Backend(registry=_FakeRegistry((_FakeSession(probs), tags, "input")), threshold=0.35)

    out = backend.caption_image(Image.new("RGB", (8, 8), (255, 0, 0)))

    # category 9 (ratings) excluded; "blurry" below threshold excluded.
    assert out == "1girl, solo, cat"


def test_preprocess_is_bgr_float32_square():
    """_preprocess yields a float32 NHWC batch with channels flipped RGB to BGR."""
    np = pytest.importorskip("numpy")
    arr = WD14Backend._preprocess(Image.new("RGB", (8, 8), (255, 0, 0)), 8)
    assert arr.shape == (1, 8, 8, 3)
    assert arr.dtype == np.float32
    # red (R=255,G=0,B=0) -> BGR -> [0,0,255]
    assert list(arr[0, 4, 4]) == [0.0, 0.0, 255.0]


def test_preprocess_pads_non_square_with_white():
    """_preprocess pads non-square images to a white square before resizing."""
    pytest.importorskip("numpy")
    # 8x2 wide image -> padded to 8x8 square; top rows become white.
    arr = WD14Backend._preprocess(Image.new("RGB", (8, 2), (255, 0, 0)), 8)
    assert list(arr[0, 0, 4]) == [255.0, 255.0, 255.0]  # white pad (BGR)
    assert list(arr[0, 3, 4]) == [0.0, 0.0, 255.0]  # red content (BGR)


def test_transparency_is_flattened_onto_white():
    """Transparent pixels reach the tagger white (as WD-v3 does), not as the black RGB stored under them."""
    rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))  # fully transparent, black underneath
    rgba.putpixel((4, 4), (255, 0, 0, 255))  # one opaque red pixel
    rgb = WD14Backend._to_rgb(rgba)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    assert rgb.getpixel((4, 4)) == (255, 0, 0)  # opaque content kept

    assert WD14Backend._to_rgb(Image.new("LA", (8, 8), (0, 0))).getpixel((2, 2)) == (255, 255, 255)

    pal = Image.new("P", (8, 8), 0)
    pal.putpalette([0, 0, 0] * 256)
    pal.info["transparency"] = 0
    assert WD14Backend._to_rgb(pal).getpixel((2, 2)) == (255, 255, 255)

    # Opaque images are unchanged.
    assert WD14Backend._to_rgb(Image.new("RGB", (2, 2), (1, 2, 3))).getpixel((0, 0)) == (1, 2, 3)


def test_cache_key_includes_model_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Backends pointing at different model dirs must never share a cached session."""
    monkeypatch.delenv("WD14_MODEL_DIR", raising=False)
    a = WD14Backend(model_dir="/models/base")
    b = WD14Backend(model_dir="/models/finetuned")
    default = WD14Backend()
    assert a._cache_key("cpu") != b._cache_key("cpu")
    assert a._cache_key("cpu") != default._cache_key("cpu")
    assert default._cache_key("cpu") == "wd14:cpu:default"
    monkeypatch.setenv("WD14_MODEL_DIR", "/env/dir")
    assert WD14Backend()._cache_key("cpu") == "wd14:cpu:/env/dir"


def _fake_download_into(calls: list) -> Any:
    """Return a stand-in for _download_model with its skip-if-exists behaviour, no network."""
    from argus_lens.backends import wd14 as wd14_mod

    def _fake_download(dest_dir: Any, repo: str = wd14_mod._HF_REPO) -> None:
        """Write the repo's model + CSV into *dest_dir* unless already present."""
        calls.append((dest_dir, repo))
        dest_dir.mkdir(parents=True, exist_ok=True)
        for name in (wd14_mod._model_filename(repo), wd14_mod._TAGS_FILENAME):
            dest = dest_dir / name
            if not dest.exists():
                dest.write_text(f"fresh:{repo}")

    return _fake_download


def test_ensure_model_refreshes_stale_tags_csv(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """In the default cache, a leftover CSV from a prior model is re-downloaded with the missing model."""
    from argus_lens.backends import wd14 as wd14_mod

    monkeypatch.setattr(wd14_mod, "_download_model", _fake_download_into([]))
    # Keep the search inside tmp_path: a model already in WD14_MODEL_DIR or the
    # real ~/.cache/wd14_tagger would short-circuit _ensure_model before the stale-CSV path.
    monkeypatch.delenv("WD14_MODEL_DIR", raising=False)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(wd14_mod, "_DEFAULT_CACHE_DIR", cache)
    stale_csv = cache / wd14_mod._TAGS_FILENAME
    stale_csv.write_text("v2-stale")

    model_path = WD14Backend()._ensure_model()

    assert model_path == cache / wd14_mod._MODEL_FILENAME
    assert stale_csv.read_text() == f"fresh:{wd14_mod._HF_REPO}"  # stale pair was replaced, not kept


def test_ensure_model_never_touches_files_in_caller_model_dir(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A download into a caller-supplied dir lands in a per-repo subdir; the existing pair is left intact."""
    from argus_lens.backends import wd14 as wd14_mod

    calls: list = []
    monkeypatch.setattr(wd14_mod, "_download_model", _fake_download_into(calls))
    monkeypatch.delenv("WD14_MODEL_DIR", raising=False)
    monkeypatch.setattr(wd14_mod, "_DEFAULT_CACHE_DIR", tmp_path / "cache")
    (tmp_path / wd14_mod._MODEL_FILENAME).write_text("vit-model")
    (tmp_path / wd14_mod._TAGS_FILENAME).write_text("vit-tags")

    repo = "SmilingWolf/wd-eva02-large-tagger-v3"
    backend = WD14Backend(model_dir=tmp_path, model_repo=repo)
    model_path = backend._ensure_model()

    subdir = tmp_path / "wd-eva02-large-tagger-v3"
    assert model_path == subdir / "wd-eva02-large-tagger-v3.onnx"
    assert (subdir / wd14_mod._TAGS_FILENAME).read_text() == f"fresh:{repo}"
    assert (tmp_path / wd14_mod._TAGS_FILENAME).read_text() == "vit-tags"  # the other model's CSV survives
    assert (tmp_path / wd14_mod._MODEL_FILENAME).read_text() == "vit-model"  # ...and so does its model
    # the default model in the same dir still resolves to its own flat pair
    assert WD14Backend(model_dir=tmp_path)._ensure_model() == tmp_path / wd14_mod._MODEL_FILENAME
    assert len(calls) == 1  # resolving the existing flat pair downloads nothing
    assert (tmp_path / wd14_mod._MODEL_FILENAME).read_text() == "vit-model"
    # a second run finds the subdir copy without downloading again
    assert backend._ensure_model() == model_path
    assert len(calls) == 1


@pytest.mark.parametrize("repo", wd14_mod.WD14_V3_REPOS)
def test_every_known_repo_downloads_a_pinned_commit_with_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo: str
) -> None:
    """Each bundled repo is fetched from a fixed commit (never main), and each file carries its SHA-256."""
    from argus_lens.backends import _download

    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        _download, "stream_download", lambda url, dest, *, event, sha256=None, **_: calls.append((url, sha256))
    )
    wd14_mod._download_model(tmp_path, repo)
    assert len(calls) == 2
    for url, sha256 in calls:
        revision = url.split("/resolve/", 1)[1].split("/", 1)[0]
        assert len(revision) == 40 and revision != "main"
        assert sha256 is not None and len(sha256) == 64


def test_an_unknown_repo_downloads_from_main_unverified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A WD14_MODEL_REPO override has no pin: it is still fetched (from main), without a digest."""
    from argus_lens.backends import _download

    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        _download, "stream_download", lambda url, dest, *, event, sha256=None, **_: calls.append((url, sha256))
    )
    wd14_mod._download_model(tmp_path, "someone/custom-tagger")
    assert [(url.split("/resolve/")[1].split("/")[0], sha) for url, sha in calls] == [("main", None), ("main", None)]
