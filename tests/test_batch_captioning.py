"""caption_batch decodes lazily; /caption/batch keeps uploads that share a filename apart."""

from __future__ import annotations

import io

import pytest
from PIL import Image

import argus_lens.engine as engine_mod
from argus_lens.backends.base import CaptionBackend
from argus_lens.engine import ArgusLens


class _StubBackend(CaptionBackend):
    """CPU-only stub backend that returns a fixed caption without loading a model."""

    name = "stub"
    requires_gpu = False

    def load(self, device: str = "auto") -> None:
        """No-op."""

    def caption_image(self, image: Image.Image) -> str:
        """Return a fixed caption."""
        return "a person, plain studio background, soft lighting"

    def unload(self) -> None:
        """No-op."""


def _png(color: tuple[int, int, int] = (120, 120, 120)) -> bytes:
    """Return PNG bytes for a small solid-colour image."""
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


def test_caption_batch_decodes_one_image_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each image is decoded just before it is captioned, not the whole batch up front."""
    loads: list[int] = []
    real_load = engine_mod._load_image

    def _counting_load(source):
        """Record each decode, then decode as normal."""
        loads.append(1)
        return real_load(source)

    monkeypatch.setattr(engine_mod, "_load_image", _counting_load)
    seen: list[int] = []
    engine = ArgusLens(backend=_StubBackend())
    engine.caption_batch(
        [_png((1, 1, 1)), _png((2, 2, 2)), _png((3, 3, 3))],
        progress=lambda done, total, name, result: seen.append(len(loads)),
    )
    assert seen == [1, 2, 3]


def test_caption_batch_keeps_a_result_for_each_image_that_shares_a_name(tmp_path) -> None:
    """Without ``names``, ``a/x.png`` and ``b/x.png`` are both ``x.png``, and every PIL image is ``image``: each
    still gets its own result (pack 0c84c85a34)."""
    paths = [tmp_path / "a" / "x.png", tmp_path / "b" / "x.png", tmp_path / "y.png"]
    for i, path in enumerate(paths):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(_png((i, i, i)))
    engine = ArgusLens(backend=_StubBackend())
    seen: list[str] = []
    results = engine.caption_batch(paths, progress=lambda done, total, name, result: seen.append(name))
    assert list(results) == seen == ["x.png", "x.png#2", "y.png"]
    assert list(engine.caption_batch([Image.new("RGB", (8, 8)), _png(), _png()])) == ["image", "bytes", "bytes#2"]
    assert list(engine.caption_batch([_png(), _png()], names=["a", "a"])) == ["a", "a#2"]


class _FailsOn(_StubBackend):
    """Raises on its *n*-th image, as a backend that runs out of memory or a Ctrl-C does."""

    def __init__(self, n: int, error: type[BaseException] = RuntimeError) -> None:
        self.left, self.error = n, error

    def caption_image(self, image: Image.Image) -> str:
        """Caption until the *n*-th call."""
        self.left -= 1
        if self.left == 0:
            raise self.error("third image")
        return super().caption_image(image)


def _folder(root) -> None:
    for i in range(4):
        (root / f"{i}.png").write_bytes(_png((i, i, i)))


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_failing_directory_run_keeps_the_captions_it_made(tmp_path, error) -> None:
    """The error still ends the run, after the finished captions are written, so the next run resumes
    (pack 05a1d4bf01)."""
    _folder(tmp_path)
    seen: list[str] = []
    with pytest.raises(error, match="third image"):
        ArgusLens(backend=_FailsOn(3, error)).caption_directory(
            tmp_path, progress=lambda done, total, name, result: seen.append(name)
        )
    assert seen == ["0.png", "1.png"]
    assert sorted(p.name for p in tmp_path.glob("*.txt")) == ["0.txt", "1.txt"]
    assert (tmp_path / "0.txt").read_text(encoding="utf-8")
    assert list(ArgusLens(backend=_StubBackend()).caption_directory(tmp_path)) == ["2.png", "3.png"]


def test_an_unreadable_image_does_not_discard_the_captions_before_it(tmp_path) -> None:
    """A file that isn't an image raises while it is decoded; the captions before it are on disk."""
    _folder(tmp_path)
    (tmp_path / "2.png").write_bytes(b"not an image")
    with pytest.raises(OSError):
        ArgusLens(backend=_StubBackend()).caption_directory(tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.txt")) == ["0.txt", "1.txt"]


@pytest.mark.parametrize("fmt", ["json", "jsonl", "csv"])
def test_a_failing_directory_run_leaves_the_last_complete_export_alone(tmp_path, fmt) -> None:
    """One file holds the whole run, so a partial one goes beside it, never over a complete one."""
    _folder(tmp_path)
    complete = tmp_path / f"captions.{fmt}"
    complete.write_text("complete", encoding="utf-8")
    with pytest.raises(RuntimeError, match="third image"):
        ArgusLens(backend=_FailsOn(3)).caption_directory(tmp_path, output_format=fmt)
    assert complete.read_text(encoding="utf-8") == "complete"
    partial = (tmp_path / f"captions.partial.{fmt}").read_text(encoding="utf-8")
    assert "0.png" in partial and "1.png" in partial and "2.png" not in partial


def test_a_failed_partial_export_does_not_hide_the_error_that_ended_the_run(tmp_path, monkeypatch) -> None:
    """The caller sees the backend's error, not the disk's."""
    import argus_lens.exporters as exporters

    def _full(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(exporters, "export_results", _full)
    _folder(tmp_path)
    with pytest.raises(RuntimeError, match="third image"):
        ArgusLens(backend=_FailsOn(3)).caption_directory(tmp_path)


def test_unique_names_suffixes_repeats() -> None:
    """Repeats get #N suffixes that never clash with a literal name in the input."""
    pytest.importorskip("fastapi")
    from argus_lens.server import _unique_names

    assert _unique_names(["a", "b", "a", "a"]) == ["a", "b", "a#2", "a#3"]
    assert _unique_names(["a", "a", "a#2"]) == ["a", "a#3", "a#2"]


def test_batch_endpoint_keeps_same_named_uploads_apart() -> None:
    """Two uploads with one filename (or none) come back as two results, not one."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from argus_lens.server import create_app

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend()))
    resp = client.post(
        "/caption/batch",
        files=[
            ("files", ("cat.png", _png((1, 1, 1)), "image/png")),
            ("files", ("cat.png", _png((2, 2, 2)), "image/png")),
        ],
    )
    assert resp.status_code == 200, resp.text
    assert sorted(resp.json()["results"]) == ["cat.png", "cat.png#2"]
