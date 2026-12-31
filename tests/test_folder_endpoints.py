"""Tests for POST /caption/folder and GET /folders (local-folder captioning)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from argus_cortex.xmp import read_xmp  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from argus_lens.backends.base import CaptionBackend  # noqa: E402
from argus_lens.server import create_app  # noqa: E402

_LR_SIDECAR = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4">'
    '<dc:subject xmlns:dc="http://purl.org/dc/elements/1.1/"><rdf:Bag><rdf:li>old</rdf:li></rdf:Bag></dc:subject>'
    "</rdf:Description></rdf:RDF></x:xmpmeta>"
)


class _StubBackend(CaptionBackend):
    """CPU-only stub backend that returns a fixed caption without loading a model."""

    name = "stub"
    requires_gpu = False

    def load(self, device: str = "auto") -> None:
        """No-op."""
        pass

    def caption_image(self, image: Image.Image) -> str:
        """Return a fixed caption."""
        return "a person, plain studio background, soft lighting"

    def unload(self) -> None:
        """No-op."""
        pass


def _png(path: Path, size: int = 64) -> None:
    """Write a small grey PNG at the path, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), (120, 120, 120)).save(path)


def test_caption_folder_non_recursive_writes_sidecars(tmp_path: Path) -> None:
    """Non-recursive captioning writes .txt sidecars for top-level images and skips subfolders."""
    _png(tmp_path / "01.jpg")
    _png(tmp_path / "02.png")
    _png(tmp_path / "sub" / "03.jpg")  # ignored when non-recursive

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post("/caption/folder", json={"folder": str(tmp_path)})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 2
    assert body["captioned"] == 2
    assert (tmp_path / "01.txt").read_text().strip()
    assert not (tmp_path / "sub" / "03.txt").exists()


@pytest.mark.parametrize("variant", ["training", "training_prose", "zeroshot"])
def test_caption_folder_sidecar_holds_the_requested_composite_variant(tmp_path: Path, variant: str) -> None:
    """``target_category`` selects a composite variant for the ``.txt`` sidecar, not always identity (#136)."""
    _png(tmp_path / "01.jpg")
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post(
        "/caption/folder", json={"folder": str(tmp_path), "trigger_word": "sks", "target_category": variant}
    )
    assert resp.status_code == 200, resp.text
    sidecar = (tmp_path / "01.txt").read_text(encoding="utf-8")
    assert resp.json()["results"][0]["final_caption"] == sidecar

    with (tmp_path / "01.jpg").open("rb") as fh:
        single = client.post(
            "/caption",
            files={"file": ("01.jpg", fh, "image/jpeg")},
            data={"trigger_word": "sks", "target_category": variant},
        ).json()
    assert single["selected_category"] == variant
    if variant == "training":
        # The training variant randomly drops/shuffles fragments (augmentation), so two calls differ;
        # it does strip identity traits, which the old identity-only sidecar kept.
        assert "a person" in single["caption_variants"]["identity"]
        assert "a person" not in sidecar
    else:
        assert sidecar == single["caption_variants"][variant]


def test_caption_folder_recursive(tmp_path: Path) -> None:
    """Recursive captioning includes subfolder images; write_sidecar=False skips sidecar files."""
    _png(tmp_path / "01.jpg")
    _png(tmp_path / "sub" / "03.jpg")

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post(
        "/caption/folder",
        json={"folder": str(tmp_path), "recursive": True, "write_sidecar": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    rels = {r["rel_path"] for r in body["results"]}
    assert rels == {"01.jpg", str(Path("sub") / "03.jpg")}
    assert not (tmp_path / "01.txt").exists()  # sidecars disabled


def test_caption_folder_accepts_relative_path(tmp_path: Path) -> None:
    """A folder relative to the source root resolves inside it."""
    _png(tmp_path / "sub" / "01.jpg")
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post("/caption/folder", json={"folder": "sub"})
    assert resp.status_code == 200
    assert resp.json()["captioned"] == 1


def test_caption_folder_rejects_missing_dir(tmp_path: Path) -> None:
    """POST /caption/folder returns 400 for a nonexistent folder under the root."""
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post("/caption/folder", json={"folder": str(tmp_path / "nope")})
    assert resp.status_code == 400
    assert "not a directory" in resp.json()["detail"]


def test_caption_folder_requires_source_root(tmp_path: Path) -> None:
    """POST /caption/folder returns 400 when no source root is configured."""
    _png(tmp_path / "01.jpg")
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend()))
    resp = client.post("/caption/folder", json={"folder": str(tmp_path)})
    assert resp.status_code == 400
    assert "source root" in resp.json()["detail"]


def test_caption_folder_rejects_path_outside_root(tmp_path: Path) -> None:
    """Absolute or traversal paths outside the source root are rejected with 400."""
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    _png(root / "01.jpg")
    _png(outside / "02.jpg")
    assert outside.is_dir()
    assert (root / "../outside").resolve() == outside.resolve()

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(root)))
    resp_abs = client.post("/caption/folder", json={"folder": str(outside)})
    assert resp_abs.status_code == 400
    assert "outside the configured source root" in resp_abs.json()["detail"]

    resp_rel = client.post("/caption/folder", json={"folder": "../outside"})
    assert resp_rel.status_code == 400
    assert "escapes the source root" in resp_rel.json()["detail"]

    assert not (outside / "02.txt").exists()


def test_caption_folder_skips_an_image_symlinked_out_of_the_root(tmp_path: Path) -> None:
    """An image file symlinked to a target outside the source root is not read or captioned; one inside it is."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    _png(root / "01.jpg")
    _png(outside / "secret.jpg")
    (root / "leak.jpg").symlink_to(outside / "secret.jpg")
    (root / "alias.jpg").symlink_to(root / "01.jpg")

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(root)))
    resp = client.post("/caption/folder", json={"folder": "."})
    assert resp.status_code == 200, resp.text
    assert {r["rel_path"] for r in resp.json()["results"]} == {"01.jpg", "alias.jpg"}
    # Positive control: sidecars are written for in-root images, so the absence checks below are meaningful.
    assert (root / "01.txt").read_text().strip()
    assert (root / "alias.txt").read_text().strip()
    # The skipped symlink's sidecar (stem + .txt) and nothing written beside the outside target.
    assert not (root / "leak.txt").exists()
    assert sorted(p.name for p in outside.iterdir()) == ["secret.jpg"]


def test_caption_folder_reports_sidecar_stem_collision(tmp_path: Path) -> None:
    """Same-stem images (cat.jpg + cat.png) don't silently overwrite one sidecar."""
    _png(tmp_path / "cat.jpg")
    _png(tmp_path / "cat.png")

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post("/caption/folder", json={"folder": str(tmp_path)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["captioned"] == 1
    assert body["failed"] == 1
    assert body["captioned"] + body["failed"] == body["total"] == 2
    assert "collision" in body["errors"][0]["error"]
    assert (tmp_path / "cat.txt").read_text().strip()


def test_caption_folder_write_xmp_writes_xmp_sidecars(tmp_path: Path) -> None:
    """write_xmp=true writes an <image>.xmp sidecar per image, independent of write_sidecar."""
    _png(tmp_path / "01.jpg")
    _png(tmp_path / "02.png")

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post(
        "/caption/folder",
        json={"folder": str(tmp_path), "write_sidecar": False, "write_xmp": True},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["captioned"] == 2
    assert body["xmp_written"] == 2
    assert {r["xmp_path"] for r in body["results"]} == {
        str(tmp_path / "01.jpg.xmp"),
        str(tmp_path / "02.png.xmp"),
    }
    doc = (tmp_path / "01.jpg.xmp").read_text(encoding="utf-8")
    assert "dc:description" in doc
    assert body["results"][0]["final_caption"] in doc
    assert not (tmp_path / "01.txt").exists()  # write_sidecar was off


def test_caption_folder_write_xmp_off_by_default(tmp_path: Path) -> None:
    """Without write_xmp, only the .txt sidecar is written and xmp_written is 0."""
    _png(tmp_path / "01.jpg")
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post("/caption/folder", json={"folder": str(tmp_path)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["xmp_written"] == 0
    assert "xmp_path" not in body["results"][0]
    assert not (tmp_path / "01.jpg.xmp").exists()
    assert (tmp_path / "01.txt").exists()


def test_caption_folder_write_xmp_merges_existing_sidecar(tmp_path: Path) -> None:
    """By default a pre-existing .xmp is merged: lens's properties replaced, foreign ones (rating) kept."""
    _png(tmp_path / "01.jpg")
    existing = tmp_path / "01.jpg.xmp"
    existing.write_text(_LR_SIDECAR, encoding="utf-8")

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post("/caption/folder", json={"folder": str(tmp_path), "write_sidecar": False, "write_xmp": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["failed"] == 0
    assert body["xmp_written"] == 1
    data = read_xmp(tmp_path / "01.jpg")
    assert data.rating == 4  # the third-party property survived
    assert data.description == body["results"][0]["final_caption"]
    assert data.keywords == ["old"]  # the stub emits no tags, so lens leaves keywords alone


def test_caption_folder_xmp_overwrite_replaces_existing_sidecar(tmp_path: Path) -> None:
    """xmp_overwrite=true discards a pre-existing .xmp, matching the .txt sidecar overwrite semantics."""
    _png(tmp_path / "01.jpg")
    stale_xmp = tmp_path / "01.jpg.xmp"
    stale_xmp.write_text("<stale/>", encoding="utf-8")
    stale_txt = tmp_path / "01.txt"
    stale_txt.write_text("stale caption", encoding="utf-8")

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post("/caption/folder", json={"folder": str(tmp_path), "write_xmp": True, "xmp_overwrite": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["captioned"] == 1
    assert body["failed"] == 0
    assert body["xmp_written"] == 1
    # both sidecars were replaced with the fresh caption
    assert "stale" not in stale_xmp.read_text(encoding="utf-8")
    assert body["results"][0]["final_caption"] in stale_xmp.read_text(encoding="utf-8")
    assert stale_txt.read_text(encoding="utf-8") == body["results"][0]["final_caption"]


def test_caption_folder_unreadable_xmp_is_an_error_not_clobbered(tmp_path: Path) -> None:
    """A pre-existing .xmp that isn't valid XMP is a per-image error and is left untouched."""
    _png(tmp_path / "01.jpg")
    existing = tmp_path / "01.jpg.xmp"
    existing.write_text("<precious digikam metadata", encoding="utf-8")

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.post(
        "/caption/folder",
        json={"folder": str(tmp_path), "write_sidecar": False, "write_xmp": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["failed"] == 1
    assert body["xmp_written"] == 0
    assert "unreadable" in body["errors"][0]["error"]
    # the third-party sidecar is untouched
    assert existing.read_text(encoding="utf-8") == "<precious digikam metadata"


def test_folders_browse(tmp_path: Path) -> None:
    """GET /folders lists subfolders with image counts and rejects path traversal with 400."""
    _png(tmp_path / "personA" / "01.jpg")
    _png(tmp_path / "personA" / "02.jpg")
    _png(tmp_path / "personB" / "01.jpg")

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    root = client.get("/folders").json()
    assert root["parent"] is None
    assert {f["name"] for f in root["folders"]} == {"personA", "personB"}
    person_a = next(f for f in root["folders"] if f["name"] == "personA")
    assert person_a["image_count"] == 2

    sub = client.get("/folders", params={"path": "personA"}).json()
    assert sub["parent"] == ""
    assert sub["direct_image_count"] == 2
    assert client.get("/folders", params={"path": "../../etc"}).status_code == 400


def test_folders_browse_answers_with_the_confined_relative_path(tmp_path: Path) -> None:
    """The path in the answer is the directory under the root, not the raw query (``..`` included)."""
    _png(tmp_path / "personA" / "01.jpg")
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    body = client.get("/folders", params={"path": "personA/../personA"}).json()
    assert body["path"] == "personA"
    assert body["parent"] == ""
    assert client.get("/folders", params={"path": "../../etc"}).status_code == 400


def test_folders_browse_discloses_no_absolute_server_path(tmp_path: Path) -> None:
    """GET /folders answers with root-relative paths only: neither the root nor any folder's absolute path."""
    _png(tmp_path / "personA" / "sub" / "01.jpg")
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    for params in ({}, {"path": "personA"}):
        resp = client.get("/folders", params=params)
        assert resp.status_code == 200
        assert str(tmp_path.resolve()) not in resp.text and str(tmp_path) not in resp.text
        body = resp.json()
        assert "root" not in body and "abs_path" not in body
        assert all("abs_path" not in folder for folder in body["folders"])
    assert client.get("/folders", params={"path": "personA"}).json()["folders"][0]["rel_path"] == "personA/sub"


def test_folders_browse_hides_a_symlink_out_of_the_root(tmp_path: Path) -> None:
    """A child symlinked outside the root is not listed: no resolved target, no count of a foreign tree."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    _png(root / "inside" / "01.jpg")
    _png(outside / "secret" / "01.jpg")
    (root / "escape").symlink_to(outside, target_is_directory=True)
    (root / "alias").symlink_to(root / "inside", target_is_directory=True)

    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(root)))
    body = client.get("/folders").json()
    assert {f["name"] for f in body["folders"]} == {"alias", "inside"}  # an in-root link is still listed
    assert str(outside) not in json.dumps(body)


def test_folders_requires_source_root() -> None:
    """GET /folders returns 400 when the app was created without a source root."""
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend()))
    assert client.get("/folders").status_code == 400


def test_folders_missing_root_does_not_disclose_absolute_path(tmp_path: Path) -> None:
    """Unauthenticated GET /folders returns only the root folder label, not the full path, when missing."""
    missing = tmp_path / "private_mount" / "unmounted_photos"
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(missing)))
    resp = client.get("/folders")
    assert resp.status_code == 400
    assert str(tmp_path) not in resp.text
    assert "private_mount" not in resp.text
    assert "unmounted_photos" in resp.json()["detail"]


def test_folders_browse_skips_unreadable_subfolder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One subfolder that can't be listed is left out; its readable siblings are still returned."""
    _png(tmp_path / "ok" / "01.jpg")
    (tmp_path / "locked").mkdir()
    real_iterdir = Path.iterdir

    def _iterdir(self: Path):
        """Raise PermissionError for the 'locked' folder, like a root-owned dir would."""
        if self.name == "locked":
            raise PermissionError(13, "Permission denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", _iterdir)
    client = TestClient(create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)))
    resp = client.get("/folders")
    assert resp.status_code == 200, resp.text
    assert [f["name"] for f in resp.json()["folders"]] == ["ok"]


def test_resolved_inside_does_not_return_a_path_the_check_did_not_see(tmp_path: Path, monkeypatch) -> None:
    """A second resolve that lands outside the root is not returned: the checked path is the one used."""
    from argus_lens import server

    root = tmp_path / "root"
    root.mkdir()
    inside = root / "photo.jpg"
    inside.write_bytes(b"y")
    outside = tmp_path / "secret"
    outside.write_bytes(b"n")
    if hasattr(server, "is_within"):
        # The old check trusts is_within, then resolves again. Force that second path outside.
        monkeypatch.setattr(server, "is_within", lambda *_args, **_kwargs: True)
    real_resolve = Path.resolve

    def resolve(self: Path, *args, **kwargs):
        if self == inside:
            return outside
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    assert server._resolved_inside(root, inside) is None
