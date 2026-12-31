"""Tests for the /immich/* endpoints (album listing, pull, caption stream)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from argus_lens.backends.base import CaptionBackend  # noqa: E402
from argus_lens.backends.replay import ReplayBackend  # noqa: E402
from argus_lens.connectors.immich import ImmichSink, ImmichSource  # noqa: E402
from argus_lens.server import create_app  # noqa: E402
from argus_lens.types import CaptionResult  # noqa: E402

NOT_CONFIGURED = "Immich is not configured: set IMMICH_URL and IMMICH_API_KEY"


class _StubBackend(CaptionBackend):
    """Caption backend stub that returns a fixed caption without any model."""

    name = "stub"
    requires_gpu = False

    def load(self, device: str = "auto") -> None:
        """No-op load."""
        pass

    def caption_image(self, image: Image.Image) -> str:
        """Return a fixed caption for any image."""
        return "a person, plain studio background, soft lighting"

    def unload(self) -> None:
        """No-op unload."""
        pass


def _png_bytes(size=(8, 8), color=(120, 120, 120)) -> bytes:
    """Return PNG-encoded bytes for a solid-color test image."""
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _client(source_root: Path | None = None) -> TestClient:
    """FastAPI test client wired to the stub caption backend."""
    return TestClient(
        create_app(
            open_without_token=True,
            default_backend=_StubBackend(),
            source_root=str(source_root) if source_root else None,
        )
    )


def _events(resp) -> list[dict]:
    """Parse an NDJSON response body into a list of event dicts."""
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]


@pytest.fixture
def immich_env(monkeypatch) -> None:
    """Point the Immich endpoints at a fake server via env vars."""
    monkeypatch.setenv("IMMICH_URL", "http://immich.local")
    monkeypatch.setenv("IMMICH_API_KEY", "key")


@pytest.fixture
def album_assets(monkeypatch) -> list[dict]:
    """Stub ImmichSource.list_album_assets with a two-image album."""
    assets = [{"id": "a1", "name": "01.jpg"}, {"id": "a2", "name": "02.jpg"}]
    monkeypatch.setattr(ImmichSource, "list_album_assets", lambda self, album_id: list(assets))
    return assets


@pytest.fixture(autouse=True)
def asset_states(monkeypatch) -> dict[str, dict]:
    """What Immich holds per asset id before a write-back; an asset not listed has no description and no tags."""
    states: dict[str, dict] = {}
    monkeypatch.setattr(
        ImmichSource, "asset_state", lambda self, ref: states.get(ref.id, {"description": "", "tags": []})
    )
    return states


# --- configuration guard ---


def test_immich_endpoints_return_503_when_unconfigured(monkeypatch, tmp_path: Path) -> None:
    """All /immich endpoints return 503 with a fixed detail until env vars are set."""
    monkeypatch.delenv("IMMICH_URL", raising=False)
    monkeypatch.delenv("IMMICH_API_KEY", raising=False)
    client = _client(tmp_path)

    pull_body = {"album_id": "al1", "dest_folder": "x"}
    caption_body = {"album_id": "al1"}
    for resp in (
        client.get("/immich/albums"),
        client.post("/immich/pull", json=pull_body),
        client.post("/immich/caption/stream", json=caption_body),
    ):
        assert resp.status_code == 503
        assert resp.json()["detail"] == NOT_CONFIGURED


def test_immich_requires_both_env_vars(monkeypatch) -> None:
    """A URL without an API key (or vice versa) is still unconfigured."""
    monkeypatch.setenv("IMMICH_URL", "http://immich.local")
    monkeypatch.delenv("IMMICH_API_KEY", raising=False)
    assert _client().get("/immich/albums").status_code == 503


# --- GET /immich/albums ---


def test_immich_albums_lists_albums(immich_env, monkeypatch) -> None:
    """Returns the connector's album list under an `albums` key."""
    albums = [{"id": "al1", "name": "Trip", "asset_count": 2}]
    monkeypatch.setattr(ImmichSource, "list_albums", lambda self: list(albums))
    resp = _client().get("/immich/albums")
    assert resp.status_code == 200
    assert resp.json() == {"albums": albums}


def test_immich_albums_maps_http_errors_to_502(immich_env, monkeypatch) -> None:
    """An unreachable Immich server surfaces as 502, not a 500 crash."""

    def _boom(self):
        """Simulate a connection failure to Immich."""
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(ImmichSource, "list_albums", _boom)
    resp = _client().get("/immich/albums")
    assert resp.status_code == 502
    assert "Immich request failed" in resp.json()["detail"]


def test_immich_502_does_not_leak_the_upstream_url_or_body(immich_env, monkeypatch) -> None:
    """The 502 detail names the failure class only: no internal URL, no fragment of the upstream body."""

    def _boom(self):
        """A transport error whose text carries the internal URL."""
        raise httpx.ConnectError("connect failed: http://10.9.8.7:2283/api/albums?key=s3cret")

    monkeypatch.setattr(ImmichSource, "list_albums", _boom)
    resp = _client().get("/immich/albums")
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert "ConnectError" in detail and "10.9.8.7" not in detail and "s3cret" not in detail


def test_immich_albums_maps_garbled_payload_to_502(immich_env, monkeypatch) -> None:
    """A 200 response that isn't the expected JSON (e.g. an HTML login page) is a 502, not a 500."""

    def _bad(self):
        """Simulate resp.json() choking on a non-JSON body."""
        raise json.JSONDecodeError("Expecting value", "<html>", 0)

    monkeypatch.setattr(ImmichSource, "list_albums", _bad)
    resp = _client().get("/immich/albums")
    assert resp.status_code == 502
    assert "Immich request failed" in resp.json()["detail"]


# --- POST /immich/pull ---


def test_immich_pull_downloads_and_skips_existing(immich_env, album_assets, monkeypatch, tmp_path: Path) -> None:
    """Downloads album originals into the dest folder, skipping same-name files."""
    dest = tmp_path / "trip"
    dest.mkdir()
    (dest / "01.jpg").write_bytes(b"already here")  # pre-existing: skipped, not clobbered
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())

    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/x-ndjson")

    events = _events(resp)
    progress = [e for e in events if e["type"] == "progress"]
    assert [e["done"] for e in progress] == [1, 2]
    assert all(e["total"] == 2 for e in progress)
    assert [e["name"] for e in progress] == ["01.jpg", "02.jpg"]
    assert events[-1] == {"type": "complete", "folder": "trip", "downloaded": 1, "skipped": 1, "failed": 0}
    assert (dest / "01.jpg").read_bytes() == b"already here"
    assert (dest / "02.jpg").read_bytes() == _png_bytes()


def test_immich_pull_filters_to_requested_asset_ids(immich_env, album_assets, monkeypatch, tmp_path: Path) -> None:
    """When asset_ids is given, only those album assets are pulled."""
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "asset_ids": ["a2"], "dest_folder": "trip"})
    assert resp.status_code == 200
    events = _events(resp)
    assert [e["name"] for e in events if e["type"] == "progress"] == ["02.jpg"]
    assert events[-1]["downloaded"] == 1
    assert not (tmp_path / "trip" / "01.jpg").exists()


def test_immich_pull_reports_per_asset_failures(immich_env, album_assets, monkeypatch, tmp_path: Path) -> None:
    """A failing download is reported on its progress line and counted, without aborting."""

    def _fetch(self, ref):
        """Fail for the first asset only."""
        if ref.id == "a1":
            raise httpx.ConnectError("boom")
        return _png_bytes()

    monkeypatch.setattr(ImmichSource, "fetch_original", _fetch)
    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    events = _events(resp)
    progress = [e for e in events if e["type"] == "progress"]
    assert "error" in progress[0]
    assert "error" not in progress[1]
    assert events[-1] == {"type": "complete", "folder": "trip", "downloaded": 1, "skipped": 0, "failed": 1}


def test_immich_pull_planning_error_cancels_the_downloads_it_started(
    immich_env, album_assets, monkeypatch, tmp_path: Path
) -> None:
    """A filesystem error while planning the second asset must cancel the first asset's download, not orphan it.

    The first asset's download task is created before the second asset is planned, so "started" here means
    scheduled. Planning fails before that task first runs, so a cancelled task never reaches the worker thread
    (``ran`` stays empty) and its file never lands. An orphan would still run on the loop after the stream failed:
    whether it writes into dest depends on whether the response has closed the clients yet, and its error is never
    retrieved. An orphan is caught on reaching the worker, before it could write.
    """
    from argus_lens import server

    ran: list[str] = []
    real_exists, real_run = Path.exists, server._SharedClients.run

    def _exists(self: Path, *args, **kwargs) -> bool:
        """Fail for the second asset's target, as a broken mount would."""
        if self.name == "02.jpg" and self.parent.name == "trip":
            raise OSError("stale file handle")
        return real_exists(self, *args, **kwargs)

    async def _run(self, fn, *args):
        """Record each download that got as far as the worker thread."""
        paths = [a for a in args if isinstance(a, Path)]
        assert paths, f"expected a destination Path in {args!r}"
        ran.append(paths[0].name)
        return await real_run(self, fn, *args)

    monkeypatch.setattr(Path, "exists", _exists)
    monkeypatch.setattr(server._SharedClients, "run", _run)
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    with TestClient(
        create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path))
    ) as client:
        created: list = []
        real_create = __import__("asyncio").create_task

        def _create(coro, *args, **kwargs):
            task = real_create(coro, *args, **kwargs)
            created.append(task)
            return task

        monkeypatch.setattr("asyncio.create_task", _create)
        with contextlib.suppress(OSError):
            client.post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    assert created, "the first asset's download was scheduled"
    assert all(task.done() for task in created)
    assert ran == []  # the cancelled download never ran
    assert not (tmp_path / "trip" / "01.jpg").exists()


def test_immich_pull_duplicate_basename_in_request_is_a_failure(immich_env, monkeypatch, tmp_path: Path) -> None:
    """Two assets sharing a basename in one request: the second is a collision error, not a skip."""
    assets = [{"id": "a1", "name": "same.jpg"}, {"id": "a2", "name": "sub/same.jpg"}]
    monkeypatch.setattr(ImmichSource, "list_album_assets", lambda self, album_id: list(assets))
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())

    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    events = _events(resp)
    progress = [e for e in events if e["type"] == "progress"]
    assert "error" not in progress[0]
    assert "collision" in progress[1]["error"]
    assert events[-1] == {"type": "complete", "folder": "trip", "downloaded": 1, "skipped": 0, "failed": 1}


def test_immich_pull_requires_source_root(immich_env) -> None:
    """Returns 400 when the app has no configured source root."""
    resp = _client().post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    assert resp.status_code == 400
    assert "source root" in resp.json()["detail"]


def test_immich_pull_refuses_a_dotdot_filename(immich_env, monkeypatch, tmp_path: Path) -> None:
    """``Path("..").name`` is ``..``, and ``dest / ".."`` is the folder above the pull destination.

    A download that got through would write where ``dest / ".."`` points: ``root`` itself, or a temp file beside
    it. So the whole tree is compared, dot files included, not one path nothing would write to.
    """
    root = tmp_path / "root"
    root.mkdir()
    fetched: list[str] = []

    def _fetch(self, ref):
        fetched.append(ref.id)
        return _png_bytes()

    monkeypatch.setattr(ImmichSource, "list_album_assets", lambda self, album_id: [{"id": "a1", "name": ".."}])
    monkeypatch.setattr(ImmichSource, "fetch_original", _fetch)

    resp = _client(root).post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    events = _events(resp)
    assert events[0]["error"].startswith("filename refused")
    assert events[-1]["failed"] == 1 and events[-1]["downloaded"] == 0
    assert fetched == []  # refused before anything was downloaded
    # Only the (empty) destination folder was made: nothing in it, in root above it, or beside root.
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == ["root", "root/trip"]
    assert (root / "trip").is_dir()


def test_immich_pull_rejects_path_traversal(immich_env, tmp_path: Path) -> None:
    """A dest_folder escaping the source root is rejected with 400."""
    root = tmp_path / "root"
    root.mkdir()
    resp = _client(root).post("/immich/pull", json={"album_id": "al1", "dest_folder": "../outside"})
    assert resp.status_code == 400
    assert not (tmp_path / "outside").exists()


def test_immich_pull_rejects_file_dest_folder(immich_env, album_assets, tmp_path: Path) -> None:
    """A dest_folder that is an existing regular file is a 400, not a 500."""
    (tmp_path / "cat.jpg").write_bytes(b"file")
    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "dest_folder": "cat.jpg"})
    assert resp.status_code == 400
    assert "not a directory" in resp.json()["detail"]


def test_immich_pull_closes_the_client_when_the_folder_cannot_be_made(
    immich_env, album_assets, monkeypatch, tmp_path: Path
) -> None:
    """A PermissionError (or ENOSPC) making dest_folder is a clear 500, and the Immich client is closed, not
    leaked with its pooled connections (audit pack-argus-lens-80fee66f06)."""
    closed: list[bool] = []
    monkeypatch.setattr(ImmichSource, "close", lambda self: closed.append(True))

    def _denied(self, *a, **kw):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "mkdir", _denied)
    client = TestClient(
        create_app(open_without_token=True, default_backend=_StubBackend(), source_root=str(tmp_path)),
        raise_server_exceptions=False,
    )
    resp = client.post("/immich/pull", json={"album_id": "al1", "dest_folder": "new"})
    assert resp.status_code == 500
    assert "cannot create dest_folder" in resp.json()["detail"]
    assert closed == [True]


def test_immich_pull_empty_asset_ids_pulls_nothing(immich_env, album_assets, monkeypatch, tmp_path: Path) -> None:
    """asset_ids=[] is an explicit empty selection, not 'the whole album'."""

    def _fail(self, ref):
        """Nothing may be fetched for an empty selection."""
        raise AssertionError("nothing should be fetched for an empty selection")

    monkeypatch.setattr(ImmichSource, "fetch_original", _fail)
    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "asset_ids": [], "dest_folder": "trip"})
    assert resp.status_code == 200
    assert _events(resp) == [{"type": "complete", "folder": "trip", "downloaded": 0, "skipped": 0, "failed": 0}]


def test_immich_pull_unknown_asset_ids_is_404(immich_env, album_assets, tmp_path: Path) -> None:
    """Requesting ids that are not in the album is a 404, not a silent zero-work success."""
    resp = _client(tmp_path).post(
        "/immich/pull", json={"album_id": "al1", "asset_ids": ["a2", "ghost"], "dest_folder": "trip"}
    )
    assert resp.status_code == 404
    assert "ghost" in resp.json()["detail"]


def test_immich_pull_failed_download_leaves_no_file_behind(
    immich_env, album_assets, monkeypatch, tmp_path: Path
) -> None:
    """A failed download leaves neither the target nor a .part temp file, so re-pulling retries it."""

    def _fetch(self, ref):
        """Fail for the first asset only."""
        if ref.id == "a1":
            raise httpx.ConnectError("boom")
        return _png_bytes()

    monkeypatch.setattr(ImmichSource, "fetch_original", _fetch)
    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    assert _events(resp)[-1]["failed"] == 1
    dest = tmp_path / "trip"
    assert not (dest / "01.jpg").exists()
    assert (dest / "02.jpg").exists()
    assert not list(dest.glob("*.part"))


def test_immich_pull_temp_file_never_clobbers_a_part_named_file(
    immich_env, album_assets, monkeypatch, tmp_path: Path
) -> None:
    """The download temp name is unique: an existing ``<name>.part`` file is neither overwritten nor deleted."""
    dest = tmp_path / "trip"
    dest.mkdir()
    (dest / "01.jpg.part").write_bytes(b"someone else's file")
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    assert _events(resp)[-1]["downloaded"] == 2
    assert (dest / "01.jpg").read_bytes() == _png_bytes()
    assert (dest / "01.jpg.part").read_bytes() == b"someone else's file"
    assert sorted(p.name for p in dest.iterdir()) == ["01.jpg", "01.jpg.part", "02.jpg"]


def test_immich_pull_warns_on_uncaptionable_extension(immich_env, monkeypatch, tmp_path: Path) -> None:
    """Pulled originals /caption/folder cannot walk (e.g. HEIC) carry a warning on their progress line."""
    assets = [{"id": "a1", "name": "IMG_0001.HEIC"}, {"id": "a2", "name": "02.jpg"}]
    monkeypatch.setattr(ImmichSource, "list_album_assets", lambda self, album_id: list(assets))
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())

    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    progress = [e for e in _events(resp) if e["type"] == "progress"]
    assert "not captionable" in progress[0]["warning"]
    assert ".heic" in progress[0]["warning"]
    assert "warning" not in progress[1]


def test_immich_pull_handles_long_and_overlong_filenames(immich_env, monkeypatch, tmp_path: Path) -> None:
    """A valid 240-byte name succeeds (temp name doesn't overflow NAME_MAX); >255-byte multibyte fails per-asset."""
    long_valid = "a" * 236 + ".jpg"  # 240 bytes: valid on disk, but .<name>.<32-hex>.part would exceed 255
    overlong_multibyte = "\u00e9" * 130 + ".jpg"  # 134 chars (passes safe_name char limit), 264 UTF-8 bytes
    assets = [
        {"id": "a1", "name": long_valid},
        {"id": "a2", "name": overlong_multibyte},
        {"id": "a3", "name": "ok.jpg"},
    ]
    monkeypatch.setattr(ImmichSource, "list_album_assets", lambda self, album_id: list(assets))
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())

    resp = _client(tmp_path).post("/immich/pull", json={"album_id": "al1", "dest_folder": "trip"})
    assert resp.status_code == 200, resp.text
    events = _events(resp)
    progress = [e for e in events if e["type"] == "progress"]
    assert "error" not in progress[0]
    assert "255 bytes" in progress[1]["error"]
    assert "error" not in progress[2]
    assert events[-1] == {"type": "complete", "folder": "trip", "downloaded": 2, "skipped": 0, "failed": 1}
    dest = tmp_path / "trip"
    assert (dest / long_valid).read_bytes() == _png_bytes()
    assert (dest / "ok.jpg").read_bytes() == _png_bytes()


# --- POST /immich/caption/stream ---


def test_immich_caption_stream_progress_then_complete(immich_env, album_assets, monkeypatch) -> None:
    """Streams a captioned progress line per asset, then a completion summary."""
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1", "trigger_word": "sks_person"})
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/x-ndjson")

    events = _events(resp)
    progress = [e for e in events if e["type"] == "progress"]
    assert [e["done"] for e in progress] == [1, 2]
    assert all(e["total"] == 2 for e in progress)
    assert [e["asset_id"] for e in progress] == ["a1", "a2"]
    assert [e["name"] for e in progress] == ["01.jpg", "02.jpg"]
    assert all(e["final_caption"] for e in progress)
    assert events[-1] == {"type": "complete", "total": 2, "captioned": 2, "failed": 0, "skipped": 0}


def test_immich_caption_stream_writes_back_when_asked(immich_env, album_assets, monkeypatch) -> None:
    """write_back=true pushes each final caption to Immich via ImmichSink.write."""
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    written: list[tuple[str, list[str], str]] = []

    def _record(self, ref, *, keywords, description=""):
        """Record write-back calls instead of hitting the network."""
        written.append((ref.id, keywords, description))

    monkeypatch.setattr(ImmichSink, "write", _record)

    resp = _client().post("/immich/caption/stream", json={"album_id": "al1", "write_back": True})
    events = _events(resp)
    assert events[-1]["captioned"] == 2
    assert [w[0] for w in written] == ["a1", "a2"]
    # the stub backend emits prose only, so the only keyword is the tag that marks the description as lens's
    assert all(w[1] == ["argus-lens"] for w in written)
    progress = [e for e in events if e["type"] == "progress"]
    assert [w[2] for w in written] == [e["final_caption"] for e in progress]


def test_immich_description_defaults_to_training_prose(immich_env, album_assets, monkeypatch) -> None:
    """The Immich description is the training_prose variant unless the request names another (#287, ADR 0024)."""
    from argus_lens.engine import ArgusLens

    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    asked: list[str] = []
    real_caption = ArgusLens.caption

    def _spy(self, *args, **kwargs):
        """Record the variant the stream asked for, then caption as usual."""
        asked.append(kwargs["target_category"])
        return real_caption(self, *args, **kwargs)

    monkeypatch.setattr(ArgusLens, "caption", _spy)
    client = _client()
    client.post("/immich/caption/stream", json={"album_id": "al1"})
    client.post("/immich/caption/stream", json={"album_id": "al1", "target_category": "identity"})
    assert asked == ["training_prose", "training_prose", "identity", "identity"]


def test_immich_description_without_prose_is_identity_not_the_shuffled_list(
    immich_env, album_assets, monkeypatch
) -> None:
    """training_prose with no prose would be the random training list; the description takes identity (ADR 0024)."""
    from argus_lens.engine import ArgusLens

    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    no_prose = CaptionResult(
        final_caption="tree, dog",
        caption_variants={"identity": "dog, tree", "training": "tree, dog", "training_prose": "tree, dog"},
        selected_category="training_prose",
        raw_tags="dog, tree",
    )
    monkeypatch.setattr(ArgusLens, "caption", lambda self, *args, **kwargs: no_prose)
    written: list[str] = []
    monkeypatch.setattr(ImmichSink, "write", lambda self, ref, *, keywords, description="": written.append(description))
    events = _events(_client().post("/immich/caption/stream", json={"album_id": "al1", "write_back": True}))
    assert written == ["dog, tree", "dog, tree"]
    assert [e["final_caption"] for e in events if e["type"] == "progress"] == written


def test_immich_caption_stream_no_write_back_by_default(immich_env, album_assets, monkeypatch) -> None:
    """Without write_back, ImmichSink.write is never called."""
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())

    def _fail(self, ref, *, keywords, description=""):
        """Fail loudly if write-back happens when not requested."""
        raise AssertionError("write_back should not be called")

    monkeypatch.setattr(ImmichSink, "write", _fail)
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1"})
    assert _events(resp)[-1]["captioned"] == 2


def test_immich_caption_stream_reports_per_asset_errors(immich_env, album_assets, monkeypatch) -> None:
    """A failing fetch is an error progress line and a failed count, not an aborted stream."""

    def _fetch(self, ref):
        """Fail for the first asset only."""
        if ref.id == "a1":
            raise httpx.ConnectError("boom")
        return _png_bytes()

    monkeypatch.setattr(ImmichSource, "fetch_original", _fetch)
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1"})
    events = _events(resp)
    progress = [e for e in events if e["type"] == "progress"]
    assert "error" in progress[0] and "final_caption" not in progress[0]
    assert progress[1]["final_caption"]
    assert events[-1] == {"type": "complete", "total": 2, "captioned": 1, "failed": 1, "skipped": 0}


def test_immich_caption_stream_rejects_write_xmp(immich_env, album_assets, monkeypatch) -> None:
    """write_xmp is a 400: Immich assets are in-memory and have no local path for a sidecar."""
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1", "write_xmp": True})
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "write_xmp" in detail
    assert "/immich/pull" in detail  # points at the supported route to XMP sidecars


def test_immich_caption_stream_filters_to_requested_asset_ids(immich_env, album_assets, monkeypatch) -> None:
    """When asset_ids is given, only those album assets are captioned."""
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1", "asset_ids": ["a2"]})
    events = _events(resp)
    assert [e["asset_id"] for e in events if e["type"] == "progress"] == ["a2"]
    assert events[-1]["total"] == 1


def test_immich_caption_stream_empty_asset_ids_captions_nothing(immich_env, album_assets, monkeypatch) -> None:
    """asset_ids=[] captions nothing rather than the whole album (or mass write-back)."""

    def _fail(self, ref):
        """Nothing may be fetched for an empty selection."""
        raise AssertionError("nothing should be fetched for an empty selection")

    monkeypatch.setattr(ImmichSource, "fetch_original", _fail)
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1", "asset_ids": [], "write_back": True})
    assert _events(resp) == [{"type": "complete", "total": 0, "captioned": 0, "failed": 0, "skipped": 0}]


def test_immich_caption_stream_unknown_asset_ids_is_404(immich_env, album_assets) -> None:
    """Requesting ids that are not in the album is a 404, not a silent zero-work success."""
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1", "asset_ids": ["ghost"]})
    assert resp.status_code == 404
    assert "ghost" in resp.json()["detail"]


@pytest.mark.parametrize("album", [{"id": "al1"}, {"id": "al1", "assetCount": None}], ids=["missing", "null"])
def test_immich_caption_stream_missing_asset_count_is_not_an_empty_success(immich_env, monkeypatch, album) -> None:
    """A caption run must fail when Immich lists the album without an assetCount.

    The failing input is ``GET /api/albums/{id}`` (no ``assets``, missing or null ``assetCount``).
    ``list_album_assets`` used to coerce that to 0 and return [], so ``POST /immich/caption/stream`` completed
    with nothing captioned and reported success.
    """

    class _Resp:
        """Canned album JSON from the fake Immich client."""

        status_code = 200
        is_redirect = False

        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def json(self) -> dict:
            return self._payload

        def raise_for_status(self) -> None:
            return None

    class _Client:
        """Immich HTTP client that answers the album GET and must not be searched."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        def get(self, url: str, headers: dict | None = None, **kwargs: object) -> _Resp:
            return _Resp(album)

        def post(self, *args: object, **kwargs: object) -> _Resp:
            raise AssertionError("search must not run without an assetCount")

        def close(self) -> None:
            return None

    monkeypatch.setattr("argus_lens.connectors.immich.httpx.Client", _Client)
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1"})
    assert resp.status_code == 502
    assert "KeyError" in resp.json()["detail"]
    assert "complete" not in resp.text


def test_immich_caption_stream_closes_the_clients_when_listing_fails_unexpectedly(immich_env, monkeypatch) -> None:
    """An album listing that fails with something outside _IMMICH_UPSTREAM_ERRORS (a TypeError on a payload of the
    wrong shape) still closes the source and the sink, not only an HTTPException (audit pack-argus-lens-b0c3091447)."""
    closed: list[str] = []
    monkeypatch.setattr(ImmichSource, "close", lambda self: closed.append("source"))
    monkeypatch.setattr(ImmichSink, "close", lambda self: closed.append("sink"))

    def _malformed(self, album_id):
        raise TypeError("string indices must be integers")

    monkeypatch.setattr(ImmichSource, "list_album_assets", _malformed)
    client = TestClient(
        create_app(open_without_token=True, default_backend=_StubBackend()), raise_server_exceptions=False
    )
    resp = client.post("/immich/caption/stream", json={"album_id": "al1", "write_back": True})
    assert resp.status_code == 500
    assert closed == ["source", "sink"]


def test_immich_caption_stream_write_back_failure_keeps_caption(immich_env, album_assets, monkeypatch) -> None:
    """A failed write-back still reports the computed caption on the progress line (and counts as failed)."""
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())

    def _boom(self, ref, *, keywords, description=""):
        """Simulate Immich rejecting the write-back."""
        raise httpx.ConnectError("tags rejected")

    monkeypatch.setattr(ImmichSink, "write", _boom)
    resp = _client().post("/immich/caption/stream", json={"album_id": "al1", "write_back": True})
    events = _events(resp)
    progress = [e for e in events if e["type"] == "progress"]
    assert len(progress) == 2  # all() over an empty list would pass vacuously
    assert all("write_back failed" in e["error"] for e in progress)
    assert all(e["final_caption"] for e in progress)
    assert events[-1] == {"type": "complete", "total": 2, "captioned": 0, "failed": 2, "skipped": 0}


# --- write-back modes: a person's description is never replaced unless asked (ADR 0021, #256) ---


def _record_writes(monkeypatch) -> tuple[list[str], list[str]]:
    """Stub the fetch and the sink; return the lists the written and the fetched asset ids are appended to."""
    fetched: list[str] = []
    written: list[str] = []

    def _fetch(self, ref):
        fetched.append(ref.id)
        return _png_bytes()

    monkeypatch.setattr(ImmichSource, "fetch_original", _fetch)
    monkeypatch.setattr(ImmichSink, "write", lambda self, ref, *, keywords, description="": written.append(ref.id))
    return written, fetched


@pytest.mark.parametrize(
    ("mode", "written", "skipped"),
    [
        (None, ["a1", "a3"], {"a2": "has a description lens did not write"}),
        ("missing", ["a1"], {"a2": "has a description lens did not write", "a3": "has a description lens wrote"}),
        ("refresh", ["a1", "a3"], {"a2": "has a description lens did not write"}),
        ("overwrite", ["a1", "a2", "a3"], {}),
    ],
)
def test_immich_write_back_keeps_a_description_unless_the_mode_allows_it(
    immich_env, asset_states, monkeypatch, mode: str | None, written: list[str], skipped: dict[str, str]
) -> None:
    """By default (``refresh``) a write-back touches an asset with no description and replaces a description lens
    wrote (the asset carries the ``argus-lens`` tag). ``missing`` leaves lens's alone too, and only ``overwrite``
    replaces a person's. A kept
    asset is a ``skipped`` line and is never fetched or captioned."""
    assets = [{"id": "a1", "name": "1.jpg"}, {"id": "a2", "name": "2.jpg"}, {"id": "a3", "name": "3.jpg"}]
    monkeypatch.setattr(ImmichSource, "list_album_assets", lambda self, album_id: list(assets))
    asset_states["a2"] = {"description": "Grandma's 80th, taken by Sam", "tags": ["family"]}
    asset_states["a3"] = {"description": "a robin on a branch", "tags": ["bird", "argus-lens"]}
    wrote, fetched = _record_writes(monkeypatch)

    body = {"album_id": "al1", "write_back": True} | ({"write_back_mode": mode} if mode else {})
    events = _events(_client().post("/immich/caption/stream", json=body))

    assert wrote == written
    assert fetched == written  # a kept asset costs no download and no caption
    progress = {e["asset_id"]: e for e in events if e["type"] == "progress"}
    assert {aid: e["skipped"] for aid, e in progress.items() if "skipped" in e} == skipped
    assert all("final_caption" not in progress[aid] for aid in skipped)
    assert events[-1] == {
        "type": "complete",
        "total": 3,
        "captioned": len(written),
        "failed": 0,
        "skipped": len(skipped),
    }


def test_immich_write_back_rechecks_the_description_after_captioning(immich_env, monkeypatch) -> None:
    """A description that appears, or a lens tag that is removed, while the caption runs is not overwritten."""
    assets = [{"id": "a1", "name": "1.jpg"}, {"id": "a2", "name": "2.jpg"}]
    monkeypatch.setattr(ImmichSource, "list_album_assets", lambda self, album_id: list(assets))
    seen = {"a1": 0, "a2": 0}

    def _state(self, ref):
        seen[ref.id] += 1
        if ref.id == "a1":
            if seen[ref.id] == 1:
                return {"description": "", "tags": []}
            return {"description": "typed while it ran", "tags": []}
        if seen[ref.id] == 1:
            return {"description": "a robin on a branch", "tags": ["argus-lens"]}
        return {"description": "a person's correction", "tags": ["bird"]}

    monkeypatch.setattr(ImmichSource, "asset_state", _state)
    wrote, fetched = _record_writes(monkeypatch)
    events = _events(
        _client().post(
            "/immich/caption/stream", json={"album_id": "al1", "write_back": True, "write_back_mode": "refresh"}
        )
    )
    assert fetched == ["a1", "a2"]
    assert wrote == []
    progress = {e["asset_id"]: e for e in events if e["type"] == "progress"}
    assert progress["a1"]["skipped"] == "has a description lens did not write"
    assert progress["a2"]["skipped"] == "has a description lens did not write"
    assert events[-1] == {"type": "complete", "total": 2, "captioned": 0, "failed": 0, "skipped": 2}


def test_immich_write_back_never_writes_when_the_description_cannot_be_read(
    immich_env, album_assets, monkeypatch
) -> None:
    """An asset whose current description can't be read is an error line, and nothing is captioned or written:
    "no description" has to be Immich's answer, not a failed read."""

    def _unreadable(self, ref):
        raise KeyError("exifInfo")

    monkeypatch.setattr(ImmichSource, "asset_state", _unreadable)
    wrote, fetched = _record_writes(monkeypatch)
    events = _events(_client().post("/immich/caption/stream", json={"album_id": "al1", "write_back": True}))
    assert wrote == [] and fetched == []
    progress = [e for e in events if e["type"] == "progress"]
    assert len(progress) == 2
    assert all("nothing was written" in e["error"] for e in progress)
    assert events[-1] == {"type": "complete", "total": 2, "captioned": 0, "failed": 2, "skipped": 0}


def test_immich_overwrite_asks_immich_nothing_first(immich_env, album_assets, monkeypatch) -> None:
    """``overwrite`` writes without reading the asset, as write-back did before the modes."""

    def _fail(self, ref):
        raise AssertionError("overwrite must not read the asset's state")

    monkeypatch.setattr(ImmichSource, "asset_state", _fail)
    wrote, fetched = _record_writes(monkeypatch)
    body = {"album_id": "al1", "write_back": True, "write_back_mode": "overwrite"}
    assert _events(_client().post("/immich/caption/stream", json=body))[-1]["captioned"] == 2
    assert wrote == ["a1", "a2"]


def test_immich_caption_without_write_back_captions_described_assets_too(
    immich_env, album_assets, asset_states, monkeypatch
) -> None:
    """The modes govern what is written. With write-back off nothing is, so every asset is captioned and Immich
    is not asked about descriptions."""
    asset_states["a1"] = {"description": "a person's words", "tags": []}
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: _png_bytes())
    events = _events(_client().post("/immich/caption/stream", json={"album_id": "al1"}))
    assert events[-1] == {"type": "complete", "total": 2, "captioned": 2, "failed": 0, "skipped": 0}


def test_immich_write_back_mode_must_be_a_known_one(immich_env, album_assets) -> None:
    """An unknown mode is refused, not read as the most permissive one."""
    body = {"album_id": "al1", "write_back": True, "write_back_mode": "clobber"}
    assert _client().post("/immich/caption/stream", json=body).status_code == 422


# --- a library run: every image, or those updated since a time (#256) ---


def test_immich_library_run_captions_what_the_library_lists_since(immich_env, asset_states, monkeypatch) -> None:
    """``library: true`` captions the library's images in place of an album's, passing ``since`` to the listing,
    and ``write_back_mode: missing`` leaves the already-described ones alone: a scheduled run costs only the
    new uploads."""
    seen: list[str | None] = []

    def _library(self, since=None):
        seen.append(since)
        return [{"id": "new", "name": "new.jpg"}, {"id": "old", "name": "old.jpg"}]

    monkeypatch.setattr(ImmichSource, "list_library_assets", _library)
    monkeypatch.setattr(
        ImmichSource, "list_album_assets", lambda self, album_id: pytest.fail("a library run lists no album")
    )
    asset_states["old"] = {"description": "captioned last night", "tags": ["argus-lens"]}
    wrote, fetched = _record_writes(monkeypatch)

    body = {"library": True, "since": "2026-12-01T00:00:00Z", "write_back": True, "write_back_mode": "missing"}
    events = _events(_client().post("/immich/caption/stream", json=body))
    assert seen == ["2026-12-01T00:00:00Z"]
    assert wrote == ["new"]
    assert events[-1] == {"type": "complete", "total": 2, "captioned": 1, "failed": 0, "skipped": 1}


@pytest.mark.parametrize(
    "body",
    [
        {},  # neither an album nor the library
        {"album_id": ""},
        {"album_id": "al1", "library": True},  # both
        {"album_id": "al1", "since": "2026-12-01T00:00:00Z"},  # since without library
        {"library": True, "asset_ids": ["a1"]},  # asset_ids select from an album
        {"library": True, "since": "yesterday"},  # not a timestamp: refused here, never sent to Immich
        {"library": True, "since": ""},
        {"library": True, "since": "2026-12-01"},  # a date alone names no instant
    ],
)
def test_immich_caption_scope_must_be_one_album_or_the_library(immich_env, album_assets, monkeypatch, body) -> None:
    """The scope is named outright: an empty or missing album is never read as "the whole library". A ``since``
    that is not a timestamp is the caller's error (a 400), not an Immich failure a scheduler would retry."""
    monkeypatch.setattr(ImmichSource, "list_library_assets", lambda self, since=None: pytest.fail("must not list"))
    resp = _client().post("/immich/caption/stream", json=body)
    assert resp.status_code == 400, resp.text


# --- POST /immich/caption/stream under the replay backend (#47) ---


class _RecordingReplayBackend(ReplayBackend):
    """Replay backend that records the sha256/uri each lookup was keyed on.

    Lets a test assert that the immich stream delivers the *original bytes'*
    sha256 to the lookup (not a lost PIL identity), without a real Postgres.
    """

    def __init__(self, recorded: dict[str, CaptionResult]) -> None:
        """Store the ``{sha256: CaptionResult}`` tape; use no real connection."""
        super().__init__(connection=object())
        self._recorded = recorded
        self.looked_up: list[tuple[str | None, str | None]] = []

    def load(self, device: str = "auto") -> None:
        """No-op: there is no real connection to open."""

    def lookup(self, *, sha256: str | None = None, uri: str | None = None) -> CaptionResult | None:
        """Record the key and return the recorded caption for *sha256*, or None."""
        self.looked_up.append((sha256, uri))
        return self._recorded.get(sha256)


def test_immich_caption_stream_replays_by_original_bytes_sha256(immich_env, album_assets, monkeypatch) -> None:
    """The immich stream keys the replay lookup on the original bytes' sha256 (#47).

    Regression: the endpoint handed the engine a pre-decoded PIL, dropping the
    sha256, so every recorded asset came back a ReplayMiss and replay was
    unreachable for Immich albums.
    """
    original = _png_bytes(color=(5, 90, 210))
    sha = hashlib.sha256(original).hexdigest()
    monkeypatch.setattr(ImmichSource, "fetch_original", lambda self, ref: original)

    recorded = CaptionResult(final_caption="a recorded caption", backend_name="hybrid")
    backend = _RecordingReplayBackend({sha: recorded})
    resp = TestClient(create_app(open_without_token=True, default_backend=backend)).post(
        "/immich/caption/stream", json={"album_id": "al1", "asset_ids": ["a1"]}
    )

    assert resp.status_code == 200, resp.text
    progress = [e for e in _events(resp) if e["type"] == "progress"]
    assert len(progress) == 1
    assert "error" not in progress[0]
    assert progress[0]["final_caption"] == "a recorded caption"
    # Keyed by the original-bytes sha256, not a dropped PIL identity (None, None).
    assert backend.looked_up == [(sha, None)]


def test_stream_clients_stay_open_until_a_cancelled_worker_thread_returns() -> None:
    """A disconnect cancels the stream's to_thread task but not its thread: the Immich clients close only when that
    thread returns, so a download or write-back is never cut off mid-way (audit pack-argus-lens-41418bfda5)."""
    import asyncio
    import threading

    from argus_lens.server import _SharedClients

    class _Client:
        closed = False

        def close(self) -> None:
            self.closed = True

    source, sink = _Client(), _Client()
    started, finish = threading.Event(), threading.Event()

    def _write_back() -> str:
        started.set()
        assert finish.wait(5)
        assert not source.closed and not sink.closed  # still usable for the rest of the write
        return "done"

    async def _scenario() -> None:
        clients = _SharedClients(source, None, sink)
        task = asyncio.ensure_future(clients.run(_write_back))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()  # the client disconnected
        await asyncio.gather(task, return_exceptions=True)
        clients.release()  # the stream's finally
        assert not source.closed and not sink.closed  # the thread is still writing
        finish.set()
        # The worker thread closes the clients one after the other: wait for both, or this could wake between the
        # two close() calls and find only the first closed.
        for _ in range(500):
            if source.closed and sink.closed:
                break
            await asyncio.sleep(0.01)
        assert source.closed and sink.closed
        with pytest.raises(RuntimeError, match="closed"):
            await clients.run(lambda: None)  # nothing new touches a closed client

    asyncio.run(_scenario())


def test_stream_clients_close_when_the_body_never_starts() -> None:
    """A client gone before the first chunk never starts the NDJSON generator, so its ``finally`` never runs: the
    response itself must release the Immich clients (audit pack-argus-lens-5d5a93c1c5)."""
    import asyncio

    from argus_lens.server import _ReleasingStreamingResponse, _SharedClients

    class _Client:
        closed = False

        def close(self) -> None:
            self.closed = True

    source, sink = _Client(), _Client()
    clients = _SharedClients(source, sink)
    body_started = False

    async def _ndjson():
        nonlocal body_started
        body_started = True
        try:
            yield "{}\n"
        finally:
            clients.release()

    async def _gone(message: dict) -> None:
        raise OSError("client disconnected")  # fails on http.response.start, before any body chunk

    async def _receive() -> dict:
        await asyncio.sleep(10)
        return {"type": "http.disconnect"}

    response = _ReleasingStreamingResponse(_ndjson(), on_close=clients.release, media_type="application/x-ndjson")
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "method": "POST", "headers": []}
    from starlette.requests import ClientDisconnect

    with pytest.raises((OSError, ClientDisconnect)):
        asyncio.run(response(scope, _receive, _gone))
    assert not body_started
    assert source.closed and sink.closed


def test_stream_release_is_idempotent_and_keeps_a_running_threads_hold() -> None:
    """The generator and the response both release: the second call must not drop a running thread's hold."""
    import asyncio
    import threading

    from argus_lens.server import _SharedClients

    class _Client:
        closed = False

        def close(self) -> None:
            self.closed = True

    client = _Client()
    started, finish = threading.Event(), threading.Event()

    def _work() -> None:
        started.set()
        assert finish.wait(5)
        assert not client.closed

    async def _scenario() -> None:
        clients = _SharedClients(client)
        task = asyncio.ensure_future(clients.run(_work))
        assert await asyncio.to_thread(started.wait, 5)
        clients.release()  # the generator's finally
        clients.release()  # the response's on_close
        assert not client.closed  # the thread still holds the clients
        finish.set()
        await task
        assert client.closed

    asyncio.run(_scenario())
