"""Property tests for the source-root fence (ADR 0009): a path from a request or a manifest stays under its root.

The example tests pin one path each. These build every short path through a small tree of folders and links, and
ask the operating system where the path a check handed back really leads.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from PIL import Image

from argus_lens.connectors.base import AssetRef
from argus_lens.connectors.filesystem import FilesystemSource
from argus_lens.engine import _find_images
from argus_lens.exporters.text import _sidecar_path

SEGMENTS = st.sampled_from(["a", "in", "out", "loop", "..", ".", "x.png", "secret.png", "new"])
rel_paths = st.lists(SEGMENTS, max_size=5).map("/".join)
tmp_ok = settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    """Build (once per test) a root with an image and three links, and a folder beside it with another image."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    if not root.exists():
        (root / "a").mkdir(parents=True)
        outside.mkdir()
        Image.new("RGB", (2, 2), "red").save(root / "a" / "x.png")
        Image.new("RGB", (2, 2), "blue").save(outside / "secret.png")
        (root / "loop").symlink_to("loop")
        (root / "out").symlink_to(outside, target_is_directory=True)
        (root / "in").symlink_to(root / "a", target_is_directory=True)
    return root, outside


def _leads_inside(path: Path, root: Path, _hops: int = 0) -> bool:
    """Whether the operating system, following every link, takes *path* to somewhere under *root*.

    ``realpath(strict=True)`` asks the OS and raises where it can't finish (a loop, a missing part). A path that
    doesn't exist yet is judged by its nearest existing parent: nothing can be read through it, and what would be
    written lands there. A dangling link on the way is followed, not skipped: a write through it creates its target,
    so the rest of the path is judged from there.
    """
    if _hops > 40:  # the OS gives up on a chain of links this long as well
        return True
    real_root = os.path.realpath(root, strict=True)
    probe = path
    while True:
        try:
            real = os.path.realpath(probe, strict=True)
        except FileNotFoundError:
            if probe.is_symlink():
                target = probe.parent / os.readlink(probe)  # an absolute target replaces the parent
                return _leads_inside(target / path.relative_to(probe), root, _hops + 1)
            if probe.parent == probe:
                return False
            probe = probe.parent
            continue
        except OSError:
            return True  # a loop: the OS refuses the path as well, so it leads nowhere
        return real == real_root or real.startswith(real_root + os.sep)


def test_the_oracle_follows_a_dangling_link_to_where_a_write_would_land(tmp_path: Path) -> None:
    """A link whose target doesn't exist yet leads where its target is, not to the folder it sits in (pack 04a7b42b26)."""
    root, outside = _tree(tmp_path)
    (root / "gone").symlink_to(outside / "new" / "made.txt")
    (root / "near").symlink_to("a/new.txt")
    assert not _leads_inside(root / "gone", root)
    assert not _leads_inside(root / "gone" / "deeper", root)
    assert _leads_inside(root / "near", root)
    assert _leads_inside(root / "near" / "deeper", root)


@tmp_ok
@given(rel=rel_paths, absolute=st.booleans())
# Pinned, so every run rechecks them.
@example(rel="loop/../out", absolute=False)
@example(rel="loop/../out", absolute=True)
@example(rel="a/../loop/../out/secret.png", absolute=False)
@example(rel="loop", absolute=False)
def test_a_folder_the_server_accepts_is_under_the_source_root(tmp_path: Path, rel: str, absolute: bool) -> None:
    """``/caption/folder``, ``/folders`` and a manifest's export root: accepted means under the root, else a 400."""
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from argus_lens.server import _confine_folder

    root, _ = _tree(tmp_path)
    try:
        got = _confine_folder(str(root), str(root / rel) if absolute else rel or ".")
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    assert _leads_inside(got, root), f"{rel!r} was accepted as {got}"
    assert got == Path(os.path.realpath(got)), "the path handed back is the one that was checked, links followed"


@tmp_ok
@given(rel=rel_paths, absolute=st.booleans())
@example(rel="out/secret.png", absolute=True)
@example(rel="in/x.png", absolute=False)
@example(rel="loop/../out/secret.png", absolute=True)
@example(rel="loop/../out/secret.png", absolute=False)
@example(rel="loop/x.png", absolute=True)
def test_a_manifest_row_is_captioned_only_from_under_the_source_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel: str, absolute: bool
) -> None:
    """A manifest row (``abs_path``, or ``exported_path`` under the export root) outside the root is a row error."""
    pytest.importorskip("fastapi")
    from argus_lens import server

    root, _ = _tree(tmp_path)
    captioned: list[str] = []
    monkeypatch.setattr(
        server, "_caption_and_write", lambda _engine, image_path, *_a, **_kw: captioned.append(image_path)
    )
    row = {"abs_path": str(root / rel)} if absolute else {"exported_path": rel or "."}
    outcome = server._caption_manifest_row(
        None,
        row,
        trigger_word="",
        write_sidecar=False,
        write_xmp=False,
        xmp_overwrite=False,
        prose_enrichment=False,
        written=set(),
        source_root=root,
        export_root=None if absolute else root,
    )
    if captioned:
        assert _leads_inside(Path(captioned[0]), root), f"{rel!r} was captioned from {captioned[0]}"
    else:
        assert "error" in outcome


@tmp_ok
@given(rel=rel_paths)
@example(rel="out/secret.png")
@example(rel="in/x.png")
@example(rel="loop/../out/secret.png")
@example(rel="loop/x.png")
def test_the_filesystem_source_reads_no_image_from_outside_its_root(tmp_path: Path, rel: str) -> None:
    """``FilesystemSource.fetch_image`` returns an image only from under its root; anything else is refused."""
    root, _ = _tree(tmp_path)
    path = root / rel
    try:
        image = FilesystemSource(root).fetch_image(AssetRef(id=rel, path=str(path)))
    except (ValueError, OSError):
        return
    assert _leads_inside(path, root)
    assert image.getpixel((0, 0)) == (255, 0, 0), "the only image under the root is the red one"


@tmp_ok
@given(name=rel_paths)
@example(name="loop/x.png")
@example(name="out/secret.png")
def test_a_sidecar_path_is_under_the_output_directory(tmp_path: Path, name: str) -> None:
    """``export_txt`` writes a sidecar only under its output directory; any other name is a ``ValueError``."""
    root, _ = _tree(tmp_path)
    try:
        got = _sidecar_path(root, name)
    except ValueError:
        return
    assert _leads_inside(got, root), f"{name!r} would be written at {got}"


@tmp_ok
@given(
    pattern=st.lists(st.sampled_from(["a", "in", "out", "loop", "*", "**", "*.png", "x.png", "secret.png", "png"]),
                     min_size=1, max_size=3).map("/".join),
    recursive=st.booleans(),
)  # fmt: skip
@example(pattern="out/*.png", recursive=False)
@example(pattern="loop/*", recursive=True)
def test_a_glob_finds_no_image_outside_its_directory(tmp_path: Path, pattern: str, recursive: bool) -> None:
    """``caption_directory``'s glob names files under the directory and nothing a link leads out to."""
    root, _ = _tree(tmp_path)
    for found in _find_images(root, pattern, recursive=recursive):
        assert _leads_inside(found, root), f"{pattern!r} found {found}"


def test_the_tree_these_properties_use_can_fail_them(tmp_path: Path) -> None:
    """The oracle itself: it tells a path that stays under the root from one that does not."""
    root, outside = _tree(tmp_path)
    assert _leads_inside(root / "in" / "x.png", root)
    assert _leads_inside(root / "a" / "new", root)
    assert not _leads_inside(root / "out" / "secret.png", root)
    assert not _leads_inside(root / "out" / "new", root)
    assert not _leads_inside(outside, root)
