"""Tests for WD14 v3 tag parsing and preprocessing (#23).

These exercise tag filtering and image preprocessing with a fake ONNX
session, so they do not require the real model download. ``numpy`` is an
optional (``wd14``) extra, so the tests skip when it is unavailable.
"""

from __future__ import annotations

import contextlib
import itertools
import os
from pathlib import Path
from types import SimpleNamespace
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
    # The fake files carry no real digest.
    monkeypatch.setattr(wd14_mod, "_check_digest", lambda path, sha256: None, raising=False)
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


def test_an_unknown_repo_without_digests_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A WD14_MODEL_REPO override with no pin and no digests downloads nothing: main is never run unverified."""
    from argus_lens.backends import _download

    monkeypatch.delenv("WD14_MODEL_SHA256", raising=False)
    monkeypatch.setenv("WD14_TAGS_SHA256", "a" * 64)  # one digest alone is not enough
    calls: list[str] = []
    monkeypatch.setattr(_download, "stream_download", lambda url, dest, **_: calls.append(url))
    with pytest.raises(RuntimeError, match="WD14_MODEL_SHA256"):  # UnpinnedRepo
        wd14_mod._download_model(tmp_path, "someone/custom-tagger")
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_an_unknown_repo_with_digests_downloads_from_main_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With WD14_MODEL_SHA256 and WD14_TAGS_SHA256 set, an unpinned repo is fetched from main against them."""
    from argus_lens.backends import _download

    monkeypatch.setenv("WD14_MODEL_SHA256", "A" * 64)
    monkeypatch.setenv("WD14_TAGS_SHA256", "b" * 64)
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        _download, "stream_download", lambda url, dest, *, event, sha256=None, **_: calls.append((url, sha256))
    )
    wd14_mod._download_model(tmp_path, "someone/custom-tagger")
    assert [(url.split("/resolve/")[1], sha) for url, sha in calls] == [
        ("main/model.onnx", "a" * 64),
        ("main/selected_tags.csv", "b" * 64),
    ]


def _pin_default_repo_to(monkeypatch: pytest.MonkeyPatch, model: bytes, tags: bytes) -> None:
    """Pin the default repo to the digests of *model* and *tags*."""
    import hashlib

    commit = wd14_mod._PINNED[wd14_mod._HF_REPO][0]
    monkeypatch.setitem(wd14_mod._PINNED, wd14_mod._HF_REPO, (commit, hashlib.sha256(model).hexdigest()))
    monkeypatch.setattr(wd14_mod, "_PINNED_TAGS_SHA256", hashlib.sha256(tags).hexdigest())
    monkeypatch.setattr(wd14_mod, "_VERIFIED", {}, raising=False)


@pytest.mark.parametrize("bad", ["model", "tags"])
def test_a_cached_file_that_is_not_the_pinned_one_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    """A truncated or replaced model or CSV already on disk is refused, not served from the cache."""
    from argus_lens.backends import _download

    _pin_default_repo_to(monkeypatch, b"the-model", b"the-tags")
    (tmp_path / wd14_mod._MODEL_FILENAME).write_bytes(b"the-mod" if bad == "model" else b"the-model")
    (tmp_path / wd14_mod._TAGS_FILENAME).write_bytes(b"other-tags" if bad == "tags" else b"the-tags")
    with pytest.raises(_download.DigestMismatch, match="delete it"):
        WD14Backend(model_dir=tmp_path)._ensure_model()
    with pytest.raises(_download.DigestMismatch):
        wd14_mod._download_model(tmp_path)


def test_a_cached_pinned_file_is_hashed_once_per_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached file matching its pin is used, and later loads in the same process don't hash it again."""
    import hashlib

    _pin_default_repo_to(monkeypatch, b"the-model", b"the-tags")
    model = tmp_path / wd14_mod._MODEL_FILENAME
    model.write_bytes(b"the-model")
    (tmp_path / wd14_mod._TAGS_FILENAME).write_bytes(b"the-tags")
    hashed: list[int] = []
    real_sha256 = hashlib.sha256

    def _counting_sha256(*a: Any) -> Any:
        """Count each hash started, then hash for real."""
        hashed.append(1)
        return real_sha256(*a)

    monkeypatch.setattr(hashlib, "sha256", _counting_sha256)
    backend = WD14Backend(model_dir=tmp_path)
    assert backend._ensure_model() == model
    assert backend._ensure_model() == model
    assert len(hashed) == 2  # the model and the CSV, once each


def test_a_verified_file_replaced_with_its_mtime_put_back_is_hashed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same-size bytes written over a verified file, with os.utime restoring its mtime, are refused: the ctime
    moved, so the cache doesn't vouch for them (pack e2dd55653b)."""
    import time

    from argus_lens.backends import _download

    _pin_default_repo_to(monkeypatch, b"the-model", b"the-tags")
    model = tmp_path / wd14_mod._MODEL_FILENAME
    model.write_bytes(b"the-model")
    (tmp_path / wd14_mod._TAGS_FILENAME).write_bytes(b"the-tags")
    WD14Backend(model_dir=tmp_path)._ensure_model()
    st = model.stat()
    time.sleep(0.01)  # so the rewrite's ctime differs from the first one's
    model.write_bytes(b"bad-model")
    os.utime(model, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert (model.stat().st_size, model.stat().st_mtime_ns) == (st.st_size, st.st_mtime_ns)
    with pytest.raises(_download.DigestMismatch):
        WD14Backend(model_dir=tmp_path)._ensure_model()


def test_a_file_verified_against_one_pin_is_checked_again_against_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache vouches for a file only against the digest it was checked with: the same unchanged file asked
    about under a different pin is hashed and refused (pack 0f562cd1fe)."""
    import hashlib

    from argus_lens.backends import _download

    monkeypatch.setattr(wd14_mod, "_VERIFIED", {}, raising=False)
    model = tmp_path / wd14_mod._MODEL_FILENAME
    model.write_bytes(b"the-model")
    wd14_mod._check_digest(model, hashlib.sha256(b"the-model").hexdigest().upper())
    with pytest.raises(_download.DigestMismatch):
        wd14_mod._check_digest(model, hashlib.sha256(b"another-model").hexdigest())
    wd14_mod._check_digest(model, hashlib.sha256(b"the-model").hexdigest())  # the pin itself, in either case


def test_a_file_changed_while_it_is_hashed_is_not_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache key comes from the hashed handle and must hold after reading; a file that changed mid-hash is
    checked but never cached, so the next load hashes it again (pack 371ec1c272)."""
    _pin_default_repo_to(monkeypatch, b"the-model", b"the-tags")
    model = tmp_path / wd14_mod._MODEL_FILENAME
    model.write_bytes(b"the-model")
    ctimes = itertools.count()
    real_fstat = os.fstat

    def _moving_fstat(fd: int) -> SimpleNamespace:
        """The real stat, with a ctime that moves on every call, as if the file were being written."""
        st = real_fstat(fd)
        return SimpleNamespace(st_dev=st.st_dev, st_ino=st.st_ino, st_size=st.st_size,
                               st_mtime_ns=st.st_mtime_ns, st_ctime_ns=next(ctimes))  # fmt: skip

    monkeypatch.setattr(wd14_mod.os, "fstat", _moving_fstat)
    wd14_mod._check_digest(model, wd14_mod._PINNED[wd14_mod._HF_REPO][1])
    assert not wd14_mod._VERIFIED


def test_verified_digest_cache_is_bounded_and_evicts_stale_path_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replacing a file drops its stale cache entry, and verifying many files never exceeds _MAX_VERIFIED."""
    import hashlib

    monkeypatch.setattr(wd14_mod, "_VERIFIED", {}, raising=False)
    same = tmp_path / "model.onnx"
    for i in range(5):
        data = f"content-{i}".encode()
        same.write_bytes(data)
        wd14_mod._check_digest(same, hashlib.sha256(data).hexdigest())
    assert len(wd14_mod._VERIFIED) == 1

    for i in range(wd14_mod._MAX_VERIFIED + 10):
        f = tmp_path / f"file-{i}.bin"
        data = f"payload-{i}".encode()
        f.write_bytes(data)
        wd14_mod._check_digest(f, hashlib.sha256(data).hexdigest())
    assert len(wd14_mod._VERIFIED) <= wd14_mod._MAX_VERIFIED


@pytest.mark.parametrize("layout", ["default-cache", "repo-subdir"])
def test_a_cached_model_without_its_tags_csv_gets_the_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """A model whose CSV is missing (a download cut short, a deleted file) is repaired where the dir holds that
    repo alone: the CSV is fetched and the model is kept, not downloaded again (pack 43f0555e07)."""
    from argus_lens.backends import _download

    _pin_default_repo_to(monkeypatch, b"the-model", b"the-tags")
    monkeypatch.delenv("WD14_MODEL_DIR", raising=False)
    monkeypatch.setattr(wd14_mod, "_DEFAULT_CACHE_DIR", tmp_path / "cache")
    if layout == "default-cache":
        backend, model_dir = WD14Backend(), tmp_path / "cache"
    else:
        backend, model_dir = WD14Backend(model_dir=tmp_path / "mine"), tmp_path / "mine" / "wd-vit-tagger-v3"
    model_dir.mkdir(parents=True)
    (model_dir / wd14_mod._MODEL_FILENAME).write_bytes(b"the-model")
    fetched: list[str] = []

    def fake_stream_download(url: str, dest: Path, **_: object) -> None:
        fetched.append(url.rsplit("/", 1)[1])
        dest.write_bytes(b"the-tags")

    monkeypatch.setattr(_download, "stream_download", fake_stream_download)

    assert backend._ensure_model() == model_dir / wd14_mod._MODEL_FILENAME
    assert fetched == ["selected_tags.csv"]
    assert (model_dir / wd14_mod._TAGS_FILENAME).read_bytes() == b"the-tags"
    assert (model_dir / wd14_mod._MODEL_FILENAME).read_bytes() == b"the-model"
    assert backend._ensure_model() == model_dir / wd14_mod._MODEL_FILENAME  # complete now: nothing more to fetch
    assert fetched == ["selected_tags.csv"]


def test_a_model_without_its_tags_csv_in_a_callers_flat_dir_is_refused_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller's flat dir is never written to: the missing CSV is named when the model is resolved, and nothing
    is downloaded (pack 43f0555e07)."""
    from argus_lens.backends import _download

    _pin_default_repo_to(monkeypatch, b"the-model", b"the-tags")
    monkeypatch.delenv("WD14_MODEL_DIR", raising=False)
    monkeypatch.setattr(wd14_mod, "_DEFAULT_CACHE_DIR", tmp_path / "cache")
    (tmp_path / wd14_mod._MODEL_FILENAME).write_bytes(b"the-model")
    fetched: list[str] = []
    monkeypatch.setattr(_download, "stream_download", lambda url, dest, **_: fetched.append(url))

    with pytest.raises(RuntimeError, match="tags CSV not found at .*selected_tags.csv"):
        WD14Backend(model_dir=tmp_path)._ensure_model()
    assert fetched == []
    assert sorted(p.name for p in tmp_path.iterdir()) == [wd14_mod._MODEL_FILENAME]


@pytest.mark.parametrize("via", ["model_dir", "env", "under_default_cache"])
def test_missing_csv_in_a_caller_dir_named_like_the_repo_is_not_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, via: str
) -> None:
    """A caller flat dir named like the repo is still read-only. A missing CSV must not be fetched there just
    because the directory name matches, including when that dir sits under the default cache (so its parent is
    a search root) — that write can replace the verified ONNX (pack pack-argus-lens-33cf1667fa)."""
    from argus_lens.backends import _download

    _pin_default_repo_to(monkeypatch, b"the-model", b"the-tags")
    monkeypatch.delenv("WD14_MODEL_DIR", raising=False)
    monkeypatch.delenv("ARGUS_LENS_WD14_MODEL_DIR", raising=False)
    cache = tmp_path / "cache"
    monkeypatch.setattr(wd14_mod, "_DEFAULT_CACHE_DIR", cache)
    # under_default_cache: the flat dir's parent is the default cache, itself a search root, so a name-only
    # check (or parent.parent in the search dirs alone) would still write into the caller's directory.
    flat = (cache if via == "under_default_cache" else tmp_path) / "wd-vit-tagger-v3"
    flat.mkdir(parents=True)
    model = flat / wd14_mod._MODEL_FILENAME
    model.write_bytes(b"the-model")
    (flat / "notes.txt").write_text("keep")
    fetched: list[str] = []
    monkeypatch.setattr(_download, "stream_download", lambda url, dest, **_: fetched.append(url))

    if via == "env":
        monkeypatch.setenv("ARGUS_LENS_WD14_MODEL_DIR", str(flat))
        monkeypatch.setenv("WD14_MODEL_DIR", str(flat))
        backend = WD14Backend()
    else:
        backend = WD14Backend(model_dir=flat)

    with pytest.raises(RuntimeError, match="tags CSV not found at .*selected_tags.csv"):
        backend._ensure_model()
    assert fetched == []
    assert model.read_bytes() == b"the-model"
    assert (flat / "notes.txt").read_text() == "keep"
    assert not (flat / wd14_mod._TAGS_FILENAME).exists()


@pytest.mark.parametrize("bad", ["model", "tags"])
def test_missing_csv_recovery_rechecks_both_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    """After a missing-CSV fetch into a private cache, both files are checked again. A download that replaces
    the verified model or writes a bad CSV is refused, not served (pack pack-argus-lens-33cf1667fa)."""
    from argus_lens.backends import _download

    _pin_default_repo_to(monkeypatch, b"the-model", b"the-tags")
    monkeypatch.delenv("WD14_MODEL_DIR", raising=False)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(wd14_mod, "_DEFAULT_CACHE_DIR", cache)
    (cache / wd14_mod._MODEL_FILENAME).write_bytes(b"the-model")

    def _corrupt(dest_dir: Path, repo: str = wd14_mod._HF_REPO) -> None:
        """Stand in for a fetch that replaces a file the first digest check already accepted."""
        if bad == "model":
            (dest_dir / wd14_mod._model_filename(repo)).write_bytes(b"replaced-model")
        (dest_dir / wd14_mod._TAGS_FILENAME).write_bytes(b"bad-tags" if bad == "tags" else b"the-tags")

    monkeypatch.setattr(wd14_mod, "_download_model", _corrupt)
    with pytest.raises(_download.DigestMismatch):
        WD14Backend()._ensure_model()


def test_download_refuses_a_filename_that_leaves_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repo-derived filename that climbs out of the cache is refused before anything is downloaded."""
    from argus_cortex.fs import PathRefused

    monkeypatch.setattr(wd14_mod, "_model_filename", lambda repo: "../outside.onnx")
    monkeypatch.setattr(wd14_mod, "_digests", lambda repo: ("main", "ab" * 32, "cd" * 32))
    calls: list[Path] = []

    def _download(url, dest, **_):
        calls.append(dest)
        raise AssertionError(f"downloaded to {dest}")

    monkeypatch.setattr("argus_lens.backends._download.stream_download", _download)
    with pytest.raises(PathRefused):
        wd14_mod._download_model(tmp_path, "org/model")
    assert calls == []
    assert not (tmp_path.parent / "outside.onnx").exists()


class _FakeOrt:
    """Stands in for onnxruntime: which providers the build lists, and which the session ends up with."""

    def __init__(self, listed: tuple[str, ...], actual: tuple[str, ...] | None = None) -> None:
        """*actual* is what a session reports; ONNX Runtime falls back to the CPU without raising."""
        self.listed = list(listed)
        self.actual = list(actual or listed)
        self.calls: list[str] = []
        self.providers: list[Any] = []

    def get_available_providers(self) -> list[str]:
        """The providers the build was compiled with, whether or not the host has a GPU."""
        return self.listed

    def preload_dlls(self) -> None:
        """Record that the CUDA libraries were loaded."""
        self.calls.append("preload")

    def InferenceSession(self, path: str, providers: list[Any]) -> Any:  # noqa: N802 - onnxruntime's name
        """Record the providers asked for."""
        self.calls.append("session")
        self.providers = providers
        return SimpleNamespace(get_providers=lambda: self.actual)


_CUDA = ("CUDAExecutionProvider", "CPUExecutionProvider")
_CPU = ("CPUExecutionProvider",)


def _fake_host(monkeypatch: pytest.MonkeyPatch, ort: _FakeOrt, *, has_gpu: bool | None) -> None:
    """Install *ort*, and a torch that sees a card or not; ``None`` means torch is not installed."""
    import sys

    torch = None if has_gpu is None else SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: has_gpu))
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.mark.parametrize(
    ("listed", "has_gpu", "device", "expected"),
    [
        (_CUDA, True, "auto", True),
        (_CUDA, None, "auto", True),  # [wd14-gpu]: onnxruntime-gpu without torch
        (_CUDA, False, "auto", False),  # the GPU image on a host with no card
        (_CUDA, True, "cpu", False),
        (_CPU, True, "auto", False),  # CPU onnxruntime beside a GPU: no lease for CPU work
    ],
)
def test_wd14_needs_the_gpu_only_when_it_would_run_on_cuda(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...], has_gpu: bool | None, device: str, expected: bool
) -> None:
    """``requires_gpu`` is what the engine leases by, so it follows the provider the session would get."""
    _fake_host(monkeypatch, _FakeOrt(listed), has_gpu=has_gpu)
    backend = WD14Backend(registry=_FakeRegistry(None))
    backend.load(device)

    assert backend.requires_gpu is expected


def test_wd14_leaves_the_choice_to_ort_when_torch_fails_to_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """A torch with a broken CUDA library raises ``OSError`` on import, which must not fail a WD14 caption."""
    import builtins
    import sys

    _fake_host(monkeypatch, _FakeOrt(_CUDA), has_gpu=None)
    monkeypatch.delitem(sys.modules, "torch")
    real_import = builtins.__import__

    def _import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch":
            raise OSError("libcudart.so: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _import)

    assert WD14Backend._select_providers("auto") == list(_CUDA)


def test_wd14_keeps_a_session_per_card() -> None:
    """A session is pinned to its card, so an engine on another card must not be handed the first one's."""
    backend = WD14Backend(registry=_FakeRegistry(None))

    assert backend._cache_key("cuda") == backend._cache_key("cuda:0") == backend._cache_key("auto")
    assert backend._cache_key("cuda:1") != backend._cache_key("cuda")


def test_wd14_without_torch_reports_the_model_on_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """``[wd14-gpu]`` has no torch to ask: /health must not call a leased CUDA model a CPU one."""
    from argus_lens.engine import ArgusLens

    _fake_host(monkeypatch, _FakeOrt(_CUDA), has_gpu=None)
    engine = ArgusLens(backend=WD14Backend(registry=_FakeRegistry(None)))

    assert engine._resolved_state() == "gpu"


def test_wd14_takes_a_lease_through_a_hybrid(monkeypatch: pytest.MonkeyPatch) -> None:
    """``hybrid:wd14+openai-compat`` runs WD14 on the GPU, so the pipeline needs it too, read after ``load``."""
    from argus_lens.backends.hybrid import HybridPipeline

    _fake_host(monkeypatch, _FakeOrt(_CUDA), has_gpu=True)
    remote = SimpleNamespace(requires_gpu=False, load=lambda device: None)
    hybrid = HybridPipeline(WD14Backend(registry=_FakeRegistry(None)), remote)

    assert hybrid.requires_gpu
    hybrid.load("cpu")
    assert not hybrid.requires_gpu


@pytest.mark.parametrize("through_hybrid", [False, True])
@pytest.mark.parametrize(("device", "has_gpu", "leases"), [("cpu", True, 0), ("cuda", False, 1)])
def test_the_first_caption_leases_for_the_engines_device(
    monkeypatch: pytest.MonkeyPatch, device: str, has_gpu: bool, leases: int, through_hybrid: bool
) -> None:
    """The lease is decided before ``load`` sets the device: a first caption judged as ``auto`` leased a GPU for a
    CPU engine, and ran an explicit ``cuda`` one unleased when torch saw no card."""
    import contextlib

    from argus_lens.backends.hybrid import HybridPipeline
    from argus_lens.engine import ArgusLens
    from tests.test_eval import _StubProse

    _fake_host(monkeypatch, _FakeOrt(_CUDA), has_gpu=has_gpu)
    monkeypatch.setattr(WD14Backend, "prefetch", lambda self: None)
    monkeypatch.setattr(WD14Backend, "_scored_tags", lambda self, image: [("1girl", 0.9)])
    taken: list[str] = []

    class _Coordinator:
        name = "lease"

        @contextlib.contextmanager
        def lease(self, *, caller: str, **_: Any) -> Any:
            taken.append(caller)
            yield

    backend: Any = WD14Backend(registry=_FakeRegistry(None))
    if through_hybrid:
        backend = HybridPipeline(backend, _StubProse("A woman."))
    ArgusLens(backend=backend, device=device, coordinator=_Coordinator())._infer(Image.new("RGB", (8, 8)))

    assert len(taken) == leases


def test_a_session_that_landed_on_the_cpu_takes_no_more_leases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the load that tried CUDA is leased: later captions run on the CPU and must not hold the card. An evicted
    session is loaded again, which tries CUDA again, so that caption leases again."""
    pytest.importorskip("numpy")
    import contextlib

    from argus_lens.engine import ArgusLens
    from argus_lens.registry import ModelRegistry

    _fake_host(monkeypatch, _FakeOrt(_CUDA), has_gpu=True)
    monkeypatch.setattr(WD14Backend, "prefetch", lambda self: None)

    class _CpuSession(_FakeSession):
        def get_providers(self) -> list[str]:
            return list(_CPU)

    loaded = (_CpuSession([0.9]), [("1girl", 0)], "input")
    monkeypatch.setattr(WD14Backend, "_loader", lambda self, device: loaded)
    taken: list[int] = []

    class _Coordinator:
        name = "lease"

        @contextlib.contextmanager
        def lease(self, *, min_vram_mb: int, **_: Any) -> Any:
            taken.append(min_vram_mb)
            yield

    registry = ModelRegistry()
    engine = ArgusLens(backend=WD14Backend(registry=registry), coordinator=_Coordinator())
    image = Image.new("RGB", (8, 8))
    engine._infer(image)
    engine._infer(image)
    assert taken == [1500]
    registry.clear()
    engine._infer(image)
    assert taken == [1500, 1500]


def test_wd14_loads_the_cuda_libraries_before_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the preload the CUDA provider fails to load and the session is silently a CPU one."""
    ort = _FakeOrt(_CUDA)
    _fake_host(monkeypatch, ort, has_gpu=True)

    WD14Backend(registry=_FakeRegistry(None))._session(Path("model.onnx"), "cuda:1")

    assert ort.calls == ["preload", "session"]
    assert ort.providers[0] == (
        "CUDAExecutionProvider",
        {"arena_extend_strategy": "kSameAsRequested", "device_id": 1},
    )


@pytest.mark.parametrize(("actual", "warned"), [(_CPU, True), (_CUDA, False)])
def test_wd14_warns_when_a_cuda_session_lands_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch, actual: tuple[str, ...], warned: bool
) -> None:
    """A CPU fallback costs 50x per image and raises nothing, so it is logged."""
    from structlog.testing import capture_logs

    _fake_host(monkeypatch, _FakeOrt(_CUDA, actual), has_gpu=True)

    with capture_logs() as logs:
        WD14Backend(registry=_FakeRegistry(None))._session(Path("model.onnx"), "auto")

    assert any(entry["event"] == "wd14_cuda_unavailable" for entry in logs) is warned
