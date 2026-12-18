"""docs/immich.md must not send a person's descriptions through ``overwrite`` on the way up from 0.18.

A description lens 0.18 or earlier wrote carries no ``argus-lens`` tag, so lens can't tell it from a person's. The
upgrade note once said to run ``overwrite`` over such an album, which replaces both (pack c186ed9dbf).
"""

from __future__ import annotations

from pathlib import Path

from argus_lens.connectors.immich import LENS_TAG

_ROOT = Path(__file__).resolve().parents[1]


def _upgrade_note(path: str, marker: str) -> str:
    """The text of *path* from *marker* to the end of its paragraph or list item, on one line."""
    text = (_ROOT / path).read_text(encoding="utf-8")
    start = text.index(marker)
    ends = [i for i in (text.find("\n\n", start), text.find("\n- ", start)) if i != -1]
    return " ".join(text[start : min(ends)].split())


def test_the_0_18_upgrade_note_keeps_a_persons_descriptions() -> None:
    """Both upgrade notes limit ``overwrite`` to an all-lens album and give the tag-then-``refresh`` route."""
    for path, marker in (
        ("docs/immich.md", "Descriptions written by lens 0.18 or earlier"),
        ("CHANGELOG.md", "**Upgrading:** descriptions written by"),
    ):
        note = _upgrade_note(path, marker)
        assert "`overwrite` replaces" in note, path
        assert "only over an album where lens wrote every description" in note, path
        assert f"add the `{LENS_TAG}` tag in Immich" in note, path
        assert "`refresh`" in note
    changelog = (_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    headline = changelog.split("**Upgrading:**", 1)[0]
    assert "hand edit" in headline
    assert "refresh" in headline, path


def test_the_python_example_keeps_a_persons_description(monkeypatch) -> None:
    """The example loop, run against a fake Immich, leaves a person's description alone (pack 04c744fa26).

    It writes an asset with no description and one lens wrote, each with the ``argus-lens`` marker tag, and never
    touches one a person wrote: the server's default ``refresh`` mode.
    """
    import argus_lens
    import argus_lens.connectors as connectors
    from argus_lens.connectors.base import AssetRef

    text = (_ROOT / "docs/immich.md").read_text(encoding="utf-8")
    start = text.index("```python\n") + len("```python\n")
    example = text[start : text.index("```", start)]

    states = {
        "empty": {"description": "", "tags": []},
        "lens": {"description": "an old lens caption", "tags": [LENS_TAG]},
        "person": {"description": "Grandma's 80th, by the lake", "tags": ["family"]},
    }
    written: dict[str, tuple[list[str], str]] = {}

    class Source:
        def __init__(self, *_a: object) -> None: ...
        def list_assets(self, since: str | None = None):
            return iter(AssetRef(id=asset_id) for asset_id in states)

        def asset_state(self, ref: AssetRef) -> dict:
            return states[ref.id]

        def fetch_image(self, ref: AssetRef) -> str:
            return ref.id

    class Sink:
        def __init__(self, *_a: object) -> None: ...
        def write(self, ref: AssetRef, *, keywords: list[str], description: str = "") -> None:
            written[ref.id] = (keywords, description)

    class Result:
        raw_tags = "lake, cake"
        caption_variants = {"training_prose": "A woman blows out candles by a lake."}

    class Engine:
        def __init__(self, **_kw: object) -> None: ...
        def caption(self, _image: object) -> Result:
            return Result()

    monkeypatch.setattr(connectors, "ImmichSource", Source)
    monkeypatch.setattr(connectors, "ImmichSink", Sink)
    monkeypatch.setattr(argus_lens, "ArgusLens", Engine)
    import os
    import runpy
    import tempfile

    fd, script = tempfile.mkstemp(suffix=".py", prefix="immich_doc_")
    try:
        os.write(fd, example.encode())
        os.close(fd)
        runpy.run_path(script, run_name="immich_doc_example")
    finally:
        os.unlink(script)

    assert "person" not in written, "the example replaced a description a person wrote"
    for asset_id in ("empty", "lens"):
        keywords, description = written[asset_id]
        assert description == Result.caption_variants["training_prose"], asset_id
        assert LENS_TAG in keywords, f"{asset_id}: the description lens wrote carries no {LENS_TAG} tag"
