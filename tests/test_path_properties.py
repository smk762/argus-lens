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
_MAX_LINK_HOPS = 40  # Linux gives up on a path after 40 links (ELOOP)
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


def _leads_inside(path: Path, root: Path) -> bool:
    """Whether the operating system, following every link, takes *path* to somewhere under *root*.

    ``realpath(strict=True)`` asks the OS and raises where it can't finish (a loop, a missing part). A path that
    doesn't exist yet, or can't (a file where a folder would be), is judged by where a write through it would land: a dangling link by its target, anything else
    by its nearest existing parent. Only a path the OS resolved under *root* is inside: any other error (a loop, a
    folder it may not enter, a name too long) is not.
    """
    real_root = os.path.realpath(root, strict=True)
    # ``abspath`` runs ``normpath``, which drops ``..`` before a symlink is followed.
    # ``root/out/../x`` then looks like ``root/x`` while the OS lands beside the link's target.
    pending = Path(path)
    if not pending.is_absolute():
        pending = Path.cwd() / pending
    try:
        landed = os.path.realpath(pending, strict=True)
    except (FileNotFoundError, NotADirectoryError):
        try:
            landed = _landed(pending)
        except OSError:
            return False
    except OSError:
        return False  # the OS never confirmed the path is under the root
    return landed == real_root or landed.startswith(os.path.join(real_root, ""))


def test_leads_inside_handles_filesystem_root(tmp_path: Path) -> None:
    """When root is '/', os.path.join avoids '//' so paths under '/' still count as inside."""
    fs_root = Path(os.sep)
    assert _leads_inside(tmp_path, fs_root) is True
    assert _leads_inside(fs_root, fs_root) is True


def _landed(path: Path) -> str:
    """Where a write through *path* would land, following each link before any later ``..``.

    The path is made absolute without ``normpath``. Each component is applied to the
    path resolved so far, so ``..`` climbs from the link target, not from the link's name.
    A missing component stays in the result: creating it and continuing is where the write lands.
    """
    hops = 0

    def resolve(path: Path, seen: set[str] | None = None) -> str:
        nonlocal hops
        pending = Path(path)
        if not pending.is_absolute():
            pending = Path.cwd() / pending
        parts = pending.parts
        current = Path(parts[0])
        rest = list(parts[1:])
        while rest:
            part = rest.pop(0)
            if part in ("", "."):
                continue
            if part == "..":
                current = current.parent
                continue
            candidate = current / part
            # Links already being followed stay visible across a ``..`` target. This component's
            # own follows are not kept for later components, so naming a finished link again is not a loop.
            chain = set(seen) if seen is not None else set()
            while candidate.is_symlink():
                key = str(candidate)
                if key in chain:
                    raise OSError("symlink loop")
                chain.add(key)
                hops += 1
                if hops > _MAX_LINK_HOPS:
                    raise OSError("too many links")
                target = Path(os.readlink(candidate))
                candidate = target if target.is_absolute() else candidate.parent / target
                # Always walk the target component by component, so a link in the middle of it is
                # followed before any later ``..``. Same hop count and in-progress links: a cycle is a loop.
                candidate = Path(resolve(candidate, chain))
            current = candidate
        return os.path.normpath(current)

    return resolve(path)


def test_a_link_in_the_middle_of_a_link_target_is_followed(tmp_path: Path) -> None:
    """``root/link -> root/dirlink/x`` with ``dirlink -> outside`` lands in ``outside/x``, not ``root/dirlink/x``."""
    root, outside = _tree(tmp_path)
    (root / "dirlink").symlink_to(outside)
    (root / "link").symlink_to(root / "dirlink" / "x")
    assert _landed(root / "link") == os.path.normpath(os.path.realpath(outside) + "/x")
    assert not _leads_inside(root / "link", root)


def test_a_dangling_link_is_judged_by_its_target(tmp_path: Path) -> None:
    """A write through ``root/new -> outside/new`` creates ``outside/new``: that leads outside (pack 3aae5015de)."""
    root, outside = _tree(tmp_path)
    (root / "dangling").symlink_to(outside / "new")
    (root / "dangling-in").symlink_to(root / "a" / "new")
    (root / "dangling-rel").symlink_to(Path("..") / "outside" / "new")
    assert not _leads_inside(root / "dangling", root)
    assert not _leads_inside(root / "dangling-rel", root)
    assert not _leads_inside(root / "dangling" / "child", root)
    assert _leads_inside(root / "dangling-in", root)
    assert _leads_inside(root / "new", root)


def test_an_error_other_than_a_missing_part_is_not_inside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A loop, or a folder the process may not enter, is never approved as under the root (pack 71fd986702)."""
    root, _ = _tree(tmp_path)
    assert not _leads_inside(root / "loop", root)
    real_realpath = os.path.realpath

    def refuse(path: object, *, strict: bool = False) -> str:
        if Path(path) == root / "a" / "x.png":
            raise PermissionError(13, "Permission denied", str(path))
        return real_realpath(path, strict=strict)

    monkeypatch.setattr(os.path, "realpath", refuse)
    assert not _leads_inside(root / "a" / "x.png", root)


def test_a_symlink_loop_through_dotdot_is_an_oserror(tmp_path: Path) -> None:
    """A link ``x/l -> ../x/l`` is ``OSError('symlink loop')``, not a ``RecursionError``.

    Following a target that contains ``..`` recurses. That walk must keep the hop count and the
    links already seen, or the same link is re-entered until Python's stack overflows (pack 813cf8dac0).
    """
    nest = tmp_path / "x"
    nest.mkdir()
    link = nest / "l"
    link.symlink_to(Path("..") / "x" / "l")
    with pytest.raises(OSError, match="symlink loop"):
        _landed(link)
    # realpath stops at the missing component; the oracle then has to follow the loop itself.
    assert not _leads_inside(nest / "missing" / ".." / "l", nest)


def test_ordinary_components_are_not_counted_as_link_hops(tmp_path: Path) -> None:
    """A deep path, or a ``..`` link that re-walks it, is not ``too many links``.

    ELOOP counts symlink follows only. Counting every component raised that error for a
    legitimate path once the prefix was deep, or a relative link was followed and the
    absolute prefix walked again (pack 4fa253b693).
    """
    root = tmp_path / "root"
    deep = root
    for i in range(_MAX_LINK_HOPS + 1):
        deep = deep / f"d{i}"
    deep.mkdir(parents=True)
    missing = deep / "new.png"
    assert Path(_landed(missing)) == Path(os.path.realpath(deep)) / "new.png"
    assert _leads_inside(missing, root)

    # One relative link: resolving ``..`` re-walks the absolute prefix component by component.
    nest = root / "nest"
    for i in range(_MAX_LINK_HOPS // 2 + 2):
        nest = nest / f"n{i}"
    nest.mkdir(parents=True)
    (nest / "via").symlink_to(Path("..") / "landed.txt")
    assert Path(_landed(nest / "via")) == Path(os.path.realpath(nest.parent)) / "landed.txt"
    assert _leads_inside(nest / "via", root)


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


def test_a_dotdot_after_a_symlink_is_judged_where_the_os_lands(tmp_path: Path) -> None:
    """``root/out/../a/x.png`` follows ``out`` first, so ``..`` leaves the root (pack 9e59099962).

    ``abspath`` would collapse that to ``root/a/x.png`` and call the escape inside.
    """
    root, _ = _tree(tmp_path)
    escaped = root / "out" / ".." / "a" / "x.png"
    assert os.path.realpath(escaped) != os.path.abspath(escaped)
    assert not _leads_inside(escaped, root)
    assert _leads_inside(root / "in" / ".." / "a" / "x.png", root)


def test_a_missing_directory_does_not_hide_a_climb_out(tmp_path: Path) -> None:
    """``root/missing/../../outside`` is outside: creating the missing directory and then climbing lands there."""
    root, outside = _tree(tmp_path)
    climbed = root / "missing" / ".." / ".." / outside.name / "secret.png"
    assert not _leads_inside(climbed, root)
    assert _leads_inside(root / "missing" / ".." / "a" / "x.png", root)


def test_the_tree_these_properties_use_can_fail_them(tmp_path: Path) -> None:
    """The oracle itself: it tells a path that stays under the root from one that does not."""
    root, outside = _tree(tmp_path)
    assert _leads_inside(root / "in" / "x.png", root)
    assert _leads_inside(root / "a" / "new", root)
    assert not _leads_inside(root / "out" / "secret.png", root)
    assert not _leads_inside(root / "out" / "new", root)
    assert not _leads_inside(outside, root)
