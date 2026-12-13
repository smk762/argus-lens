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
        assert "`refresh`" in note, path
