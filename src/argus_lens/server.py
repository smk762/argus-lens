"""Optional FastAPI micro-server for Argus Lens."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import re
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

try:
    from argus_cortex.auth import bearer
    from argus_cortex.limits import BadInput, TooLarge, read_upload
    from argus_cortex.server import HostGuard, WriteGuard, api_token, api_token_required, cross_site_refuse, env_flag
    from argus_cortex.service import install_health
    from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import JSONResponse, StreamingResponse
    from pydantic import BaseModel
except ImportError as exc:
    raise ImportError("Server requires: pip install argus-lens[server]") from exc

import httpx
import structlog
from argus_cortex.fs import PathRefused, safe_join, safe_name
from argus_cortex.gpu import aregistered
from argus_cortex.net import FetchFailed, UrlRefused
from argus_cortex.xmp import XmpError
from PIL import Image

from argus_lens._pkg_version import __version__
from argus_lens.assembly.profiles import available_profiles
from argus_lens.backends.replay import ReplayMiss
from argus_lens.connectors.base import AssetRef
from argus_lens.connectors.filesystem import IMAGE_SUFFIXES
from argus_lens.connectors.immich import LENS_TAG, ImmichSink, ImmichSource
from argus_lens.connectors.xmp import XmpSink
from argus_lens.declared import (
    ALLOWED_BACKENDS,
    API_TOKEN,
    CORS_ORIGINS,
    IDLE_UNLOAD_S,
    IMMICH_API_KEY,
    IMMICH_URL,
    MAX_UPLOAD_MB,
    READ_ONLY,
    SOURCE_PATH,
    TRUSTED_HOSTS,
)
from argus_lens.engine import LEASE_KIND_BATCH, ArgusLens, _resolve_backend, _unique_names
from argus_lens.openai_compat import _EnginePool, create_openai_router
from argus_lens.remote_gpu import GrantHostUnresolvable
from argus_lens.types import (
    BACKEND_TOKEN_BUDGETS,
    CAPTION_TARGET_STYLES,
    DEFAULT_HYBRID_PRESET,
    HYBRID_PRESETS,
    CaptionResult,
    get_category_names,
)

logger = structlog.get_logger()

# One source of truth for what counts as an image, shared with the connector layer.
SUPPORTED_EXTS = IMAGE_SUFFIXES
_XMP_SINK = XmpSink()  # stateless; shared by every endpoint that writes XMP sidecars
_COUNT_CAP = 5000  # per-folder recursive image-count ceiling (keeps browsing snappy)
_PULL_CONCURRENCY = 4  # parallel Immich downloads per /immich/pull request
# One filename segment. ``Path.name`` leaves ``..`` unchanged, and ``dest / ".."`` is dest's parent.
_PULL_NAME = re.compile(r"[^/\\]+")
# The dev frontend (argus-studio) that bare --cors trusts, matching argus-curator.
_LOCALHOST_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
# Per-file cap on uploaded images and manifests, in MB (ARGUS_LENS_MAX_UPLOAD_MB).
DEFAULT_MAX_UPLOAD_MB = 50.0
# /admin/unload takes Authorization: Bearer $ARGUS_ADMIN_TOKEN. With the variable unset it is closed (503), whatever
# the bind address: no request tells a caller behind a same-host proxy from a local one (ADR 0019).
_ADMIN_TOKEN_VAR = "ARGUS_ADMIN_TOKEN"
_ADMIN_UNLOAD_PATH = "/admin/unload"
# Every other route that isn't a read takes Authorization: Bearer $ARGUS_LENS_API_TOKEN, cortex's server.api_token
# (cortex ADR-0012, lens ADR 0020). With it unset those routes are closed (503) on every bind address;
# create_app(open_without_token=True) is for tests and an embedder with its own auth. LENS_API_TOKEN, the name lens used first, is still read.


class CaptionURLRequest(BaseModel):
    """Caption a single image fetched from a URL."""

    image_url: str
    trigger_word: str = ""
    target_style: str = "photo"
    target_category: str = "identity"
    target_backend: str = "sdxl"
    backend: str | None = None
    hybrid_preset: str | None = None
    prose_bias: float | None = None
    prose_enrichment: bool = True


class CaptionFolderRequest(BaseModel):
    """Batch-caption every image under a server-side folder path."""

    folder: str
    recursive: bool = False
    write_sidecar: bool = True
    write_xmp: bool = False
    xmp_overwrite: bool = False
    trigger_word: str = ""
    target_style: str = "photo"
    target_category: str = "identity"
    target_backend: str = "sdxl"
    backend: str | None = None
    checkpoint: str | None = None
    hybrid_preset: str | None = None
    prose_bias: float | None = None
    prose_enrichment: bool = True
    include_buckets: bool = False


class ImmichPullRequest(BaseModel):
    """Pull an Immich album's assets into a folder under the source root."""

    album_id: str
    asset_ids: list[str] | None = None
    dest_folder: str


class ImmichCaptionRequest(BaseModel):
    """Caption an Immich album's assets (or the whole library's) in memory, optionally writing back.

    Name an ``album_id``, or set ``library`` to caption every image in the
    library; ``since`` (ISO 8601) then keeps only assets updated after it.
    ``write_back_mode`` says which assets a write-back may touch: ``missing``
    (only assets with no description), ``refresh`` (the default: those, and
    assets whose description lens wrote) or ``overwrite`` (every asset).

    ``target_category`` defaults to ``training_prose``, not ``identity`` as on
    the sidecar endpoints: the caption becomes the description a person reads
    in Immich, so it is sentences, not a tag list (#287, ADR 0024).
    """

    album_id: str | None = None
    library: bool = False
    since: str | None = None
    asset_ids: list[str] | None = None
    write_back_mode: Literal["missing", "refresh", "overwrite"] = "refresh"
    trigger_word: str = ""
    target_style: str = "photo"
    target_category: str = "training_prose"
    target_backend: str = "sdxl"
    backend: str | None = None
    checkpoint: str | None = None
    hybrid_preset: str | None = None
    prose_bias: float | None = None
    prose_enrichment: bool = True
    write_back: bool = False
    write_xmp: bool = False


def _is_iso_timestamp(value: str) -> bool:
    """Whether *value* is an ISO 8601 date-time with a date and a time (``2026-12-01T00:00:00Z``)."""
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return "T" in value.upper()


def _immich_config() -> tuple[str, str]:
    """Read Immich connection settings from the environment at request time.

    Returns ``(url, api_key)`` or raises HTTP 503 when either is unset, so the
    server can start (and serve every other endpoint) without Immich.
    """
    url = IMMICH_URL.get()
    api_key = IMMICH_API_KEY.get()
    if not url or not api_key:
        raise HTTPException(
            status_code=503,
            detail="Immich is not configured: set IMMICH_URL and IMMICH_API_KEY",
        )
    return url, api_key


# Failures talking to Immich that must surface as 502, not a 500 traceback:
# transport errors, a malformed IMMICH_URL, and 200-but-garbled bodies —
# json.JSONDecodeError is a ValueError (e.g. a reverse proxy answering with an
# HTML login page) and KeyError covers responses missing expected fields.
_IMMICH_UPSTREAM_ERRORS = (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError)


def _immich_502(exc: Exception) -> HTTPException:
    """502 for a failed or garbled Immich exchange.

    The client gets the exception class and any upstream status, never the exception text: that can carry the
    internal Immich URL or a fragment of the upstream body. The full error is logged here instead.
    """
    logger.warning("immich_request_failed", error=repr(exc))
    detail = f"Immich request failed ({type(exc).__name__}"
    if isinstance(exc, httpx.HTTPStatusError):
        detail += f", upstream status {exc.response.status_code}"
    return HTTPException(status_code=502, detail=detail + ")")


def _immich_album_assets(
    source: ImmichSource,
    album_id: str,
    asset_ids: list[str] | None,
) -> list[dict[str, Any]]:
    """Resolve an album's ``{"id", "name"}`` assets, filtered to *asset_ids* when given.

    ``asset_ids=None`` means the whole album; an explicit list selects exactly
    those assets (``[]`` selects none — a UI posting an emptied selection must
    not operate on the full album). Ids missing from the album raise 404
    instead of being silently dropped as a zero-work success.
    """
    assets = source.list_album_assets(album_id)
    if asset_ids is not None:
        wanted = set(asset_ids)
        assets = [a for a in assets if a["id"] in wanted]
        missing = wanted - {a["id"] for a in assets}
        if missing:
            raise HTTPException(
                status_code=404,
                detail=f"asset ids not found in album {album_id!r}: {sorted(missing)}",
            )
    return assets


class _SharedClients:
    """Immich clients a stream shares with its worker threads, closed once the stream and the last thread are done.

    Cancelling an ``asyncio.to_thread`` task doesn't stop its thread. A stream that closed its clients in its
    ``finally`` (a client disconnect) would close the pool under a download or write-back still running, which could
    leave half an Immich update. The stream holds one reference until :meth:`release`; each :meth:`run` call holds
    another while its thread runs. A thread that starts after everything was released refuses to run.
    """

    def __init__(self, *clients: Any) -> None:
        self._clients = [c for c in clients if c is not None]
        self._lock = threading.Lock()
        self._users = 1  # the stream's own hold, given up by release()
        self._released = False
        self._closed = False

    async def run(self, fn: Any, *args: Any) -> Any:
        """Run ``fn(*args)`` in a worker thread that keeps the clients open until it returns."""

        def _call() -> Any:
            """Take a hold before touching the clients, refusing if they are already closed."""
            with self._lock:
                if self._closed:
                    raise RuntimeError("the stream has ended; its Immich clients are closed")
                self._users += 1
            try:
                return fn(*args)
            finally:
                self._release()

        return await asyncio.to_thread(_call)

    def release(self) -> None:
        """Give up the stream's hold: the clients close now, or when the last running thread returns.

        Idempotent: the stream's generator and its response both call it, and only the first call counts, so
        a second never takes away a running thread's hold.
        """
        with self._lock:
            if self._released:
                return
            self._released = True
        self._release()

    def _release(self) -> None:
        """Drop one hold; the last one out closes every client."""
        with self._lock:
            self._users -= 1
            if self._users or self._closed:
                return
            self._closed = True
        for client in self._clients:
            client.close()


class _ReleasingStreamingResponse(StreamingResponse):
    """A ``StreamingResponse`` that runs *on_close* once the response is over, whether or not its body ever started.

    A generator's ``finally`` runs only once the generator has started: a client that disconnects before the first
    chunk would leave whatever that ``finally`` frees (the Immich connection pools) open. Starlette always calls the
    response, so releasing here as well ties the clean-up to the response's lifetime.
    """

    def __init__(self, content: Any, *, on_close: Callable[[], None], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Send the response, then run *on_close*, even when sending failed or was cancelled."""
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


def _result_to_dict(result: CaptionResult) -> dict[str, Any]:
    """Convert a ``CaptionResult`` dataclass into a JSON-serialisable dict."""
    return asdict(result)


def _parse_keywords(raw_tags: str) -> list[str]:
    """Split a comma-separated raw-tags string into trimmed, non-empty keywords."""
    return [t.strip() for t in raw_tags.split(",") if t.strip()]


def _immich_description(result: CaptionResult) -> str:
    """The caption an Immich asset's description gets: ``final_caption``, made stable from run to run.

    ``training_prose`` with no prose (a tagger-only backend, or prose that was all identity clauses) falls
    back to the ``training`` list, which drops and shuffles tags at random. A ``refresh`` run would then
    rewrite every description with a new shuffle, so the description takes ``identity`` instead (ADR 0024).
    """
    variants = result.caption_variants
    if result.selected_category == "training_prose" and variants.get("training_prose") == variants.get("training"):
        return variants.get("identity", "")
    return result.final_caption


def _root_label(source_root: str | None) -> str | None:
    """The source root's folder name for an unauthenticated read, ``/`` for the filesystem root, ``None`` for none."""
    if not source_root:
        return None
    return Path(source_root).resolve().name or "/"


def _resolved_inside(root: Path, path: Path) -> Path | None:
    """*path* with every symlink followed when that is *root* or under it, else ``None``.

    Confinement goes through :func:`argus_cortex.fs.safe_join`, which returns the resolved path it
    checked. Resolving again after the check would hand back a path the check never saw, if a
    symlink under *root* were retargeted between the two calls.
    """
    raw = str(path)
    if not raw:
        return None
    try:
        return safe_join(root, raw, allow_root=True, allow_absolute=True, label="path")
    except PathRefused:
        return None


def _resolve_within(root: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``root`` and refuse path traversal escapes."""
    try:
        return safe_join(root, rel or ".", allow_root=True, allow_absolute=True, label="path")
    except PathRefused:
        raise HTTPException(status_code=400, detail="path escapes the source root") from None


def _confine_folder(source_root: str | None, folder: str) -> Path:
    """Resolve a requested caption folder inside the configured source root.

    ``folder`` may be relative to the root or an absolute path within it;
    anything else is rejected so the endpoint cannot be used to walk (or write
    sidecars into) arbitrary server-side directories.
    """
    if not source_root:
        raise HTTPException(
            status_code=400,
            detail="no source root configured (set --source-root or ARGUS_LENS_SOURCE_PATH)",
        )
    root = Path(source_root)
    requested = Path(folder)
    if requested.is_absolute():
        candidate = _resolved_inside(root, requested)
        if candidate is None:
            raise HTTPException(status_code=400, detail="folder is outside the configured source root")
        return candidate
    return _resolve_within(root, folder)


# Curator manifest majors this server understands: 1.x rows locate images via
# abs_path; 2.x rows add exported_path (relative to the export root). A future
# major must fail loudly instead of being misread through 1.x assumptions.
_SUPPORTED_MANIFEST_MAJORS = ("1", "2")


def _parse_manifest(raw: bytes) -> list[dict[str, Any]]:
    """Decode and validate an uploaded JSONL manifest into row dicts.

    Raises HTTP 400 for non-UTF-8 bytes, invalid JSON, lines that are valid
    JSON but not objects (e.g. a bare ``null``), or rows declaring a
    ``manifest_version`` outside the supported 1.x/2.x majors — naming the
    offending line. Rows without ``manifest_version`` are pre-2.0 manifests
    and are accepted as 1.x.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"manifest not UTF-8: {exc}") from exc

    rows: list[dict[str, Any]] = []
    # Split on "\n" only: JSONL's row separator. str.splitlines() would also
    # split inside rows on U+2028/U+2029/U+0085, which JSON strings may contain raw.
    for i, line in enumerate(text.split("\n")):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"invalid JSON on line {i + 1}: {exc}") from exc
        if not isinstance(row, dict):
            raise HTTPException(status_code=400, detail=f"line {i + 1} is not a JSON object")
        version = row.get("manifest_version")
        if version is not None and str(version).partition(".")[0] not in _SUPPORTED_MANIFEST_MAJORS:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported manifest_version {version!r} on line {i + 1} (supported majors: 1, 2)",
            )
        rows.append(row)
    return rows


def _manifest_export_root(source_root: str | None, export_root: str) -> Path | None:
    """Validate the optional ``export_root`` form field into a directory path.

    An empty string (the field's default) means "not supplied" and returns
    ``None``; anything else must be an existing directory inside the source
    root (confined like ``/caption/folder``), otherwise every row would fail
    with an unhelpful per-image read error instead of one clear 400.
    """
    if not export_root:
        return None
    root = _confine_folder(source_root, export_root)
    if not root.is_dir():
        raise HTTPException(status_code=400, detail=f"export_root is not a directory: {export_root}")
    return root


def _caption_and_write(
    engine: ArgusLens,
    image_path: str,
    rel_path: str,
    *,
    trigger_word: str,
    target_style: str,
    target_category: str,
    target_backend: str,
    checkpoint: str | None,
    prose_enrichment: bool,
    write_sidecar: bool,
    write_xmp: bool,
    xmp_overwrite: bool,
    written: set[Path],
    hybrid_preset: str | None = None,
    prose_bias: float | None = None,
    include_buckets: bool = False,
) -> dict[str, Any]:
    """Caption one image and (optionally) write its ``.txt``/``.xmp`` sidecars.

    Returns ``{"rel_path", "final_caption"}`` on success (plus ``xmp_path``
    when an XMP sidecar was written) or ``{"rel_path", "error"}`` on failure —
    never both, so batch counts stay consistent (an XMP failure after the
    ``.txt`` sidecar landed says so in the error text, since that file is
    already on disk). ``written`` tracks sidecar paths already written in this
    batch, resolved so two spellings of one target still collide: same-stem
    images (``cat.jpg`` + ``cat.png``) map to the same ``cat.txt``, and the
    collision is reported as an error instead of silently overwriting the
    first caption. An existing ``.xmp`` on disk is merged by default (lens's
    keywords/description replace those properties; Lightroom/digiKam/curator
    metadata is kept); ``xmp_overwrite`` discards it and writes a fresh one. An
    unparseable existing ``.xmp`` is a per-image error, never clobbered.
    ``include_buckets`` adds ``metadata.buckets`` (the tag/prose category
    buckets) to a successful row for faceted filtering (#79).
    """
    try:
        result = engine.caption(
            image_path,
            lease_kind=LEASE_KIND_BATCH,
            trigger_word=trigger_word,
            target_style=target_style,
            target_category=target_category,
            target_backend=target_backend,
            checkpoint=checkpoint,
            hybrid_preset=hybrid_preset,
            prose_bias=prose_bias,
            prose_enrichment=prose_enrichment,
        )
    except Exception as exc:  # noqa: BLE001 - report per-image, keep going
        return {"rel_path": rel_path, "error": str(exc)}
    if write_sidecar:
        sidecar = Path(image_path).with_suffix(".txt")
        # Collision keys are resolved: '..' segments or symlinked spellings of
        # the same target must not sneak past the duplicate check.
        sidecar_key = sidecar.resolve()
        if sidecar_key in written:
            return {
                "rel_path": rel_path,
                "error": f"sidecar collision: {sidecar.name} was already written for another image in this batch",
            }
        try:
            sidecar.write_text(result.final_caption, encoding="utf-8")
        except OSError as exc:
            return {"rel_path": rel_path, "error": f"sidecar write failed: {exc}"}
        written.add(sidecar_key)
    outcome: dict[str, Any] = {"rel_path": rel_path, "final_caption": result.final_caption}
    if include_buckets:
        outcome["metadata"] = {"buckets": result.metadata.get("buckets", {})}
    if write_xmp:
        ref = AssetRef(id=rel_path, path=image_path)
        xmp_path = XmpSink.sidecar_path(ref)
        xmp_key = xmp_path.resolve()
        # If the .txt sidecar landed above, that is on-disk state the XMP error
        # rows below must not hide from the caller.
        txt_note = " (the .txt sidecar for this image was already written)" if write_sidecar else ""
        if xmp_key in written:
            return {
                "rel_path": rel_path,
                "error": (
                    f"xmp sidecar collision: {xmp_path.name} was already written "
                    f"for another image in this batch{txt_note}"
                ),
            }
        keywords = _parse_keywords(result.raw_tags)
        try:
            # Merge by default so metadata other tools stored survives;
            # xmp_overwrite=True discards the existing sidecar instead.
            _XMP_SINK.write(ref, keywords=keywords, description=result.final_caption, overwrite=xmp_overwrite)
        except XmpError as exc:
            return {
                "rel_path": rel_path,
                "error": f"xmp sidecar unreadable, left untouched: {xmp_path.name} ({exc}){txt_note}",
            }
        except OSError as exc:
            return {"rel_path": rel_path, "error": f"xmp write failed: {exc}{txt_note}"}
        written.add(xmp_key)
        outcome["xmp_path"] = str(xmp_path)
    return outcome


def _caption_manifest_row(
    engine: ArgusLens,
    row: dict[str, Any],
    *,
    trigger_word: str,
    write_sidecar: bool,
    write_xmp: bool,
    xmp_overwrite: bool,
    prose_enrichment: bool,
    written: set[Path],
    source_root: Path,
    export_root: Path | None = None,
    include_buckets: bool = False,
) -> dict[str, Any]:
    """Caption one manifest row via its resolved image path and ``target_profile``.

    Every image path is resolved and must sit inside *source_root* (as
    ``/caption/folder`` requires); a row pointing anywhere else is a per-row
    error, so a crafted manifest can neither read an arbitrary image back
    through its caption nor write sidecars outside the dataset root.

    Manifest 2.0 rows carry ``exported_path`` — the path actually written
    under the export root (the normative locator; ``mode=move`` exports leave
    ``abs_path`` pointing at the moved-away source). When *export_root* is
    known and the row has ``exported_path``, the image is read from
    ``export_root / exported_path`` (confined under the root — an absolute or
    ``..``-laden ``exported_path`` is a per-row error, never an escape);
    otherwise ``abs_path`` is used, which assumes a volume shared with the
    curator (fine for copy/symlink exports).
    """
    abs_path = row.get("abs_path")
    exported_path = row.get("exported_path")
    rel_path = row.get("rel_path") or exported_path or abs_path or "<unknown>"
    # Manifest 2.0 locator: when export_root is known and the row carries a
    # usable exported_path, read from export_root / exported_path — confined
    # under the root via _resolve_within (the same guard /caption/folder uses)
    # so an absolute or ``..``-laden exported_path can neither silently discard
    # the root (``root / "/abs"`` == ``/abs`` in pathlib) nor escape it. A
    # missing or non-string exported_path falls back to abs_path rather than
    # failing an otherwise-valid row.
    if export_root is not None and isinstance(exported_path, str) and exported_path:
        try:
            image_path = str(_resolve_within(export_root, exported_path))
        except HTTPException:
            return {"rel_path": rel_path, "error": f"exported_path escapes the export root: {exported_path!r}"}
    elif abs_path:
        image_path = abs_path
    elif exported_path:
        return {
            "rel_path": rel_path,
            "error": "row has exported_path but no usable image path (supply export_root, or an abs_path; exported_path must be a string)",
        }
    else:
        return {"rel_path": rel_path, "error": "row missing abs_path"}
    if not isinstance(image_path, str):
        return {"rel_path": rel_path, "error": "abs_path must be a string"}
    resolved = _resolved_inside(source_root, Path(image_path))
    if resolved is None:
        return {"rel_path": rel_path, "error": "image path is outside the configured source root"}
    # Caption (and place sidecars next to) the resolved path, the one checked.
    image_path = str(resolved)
    profile = row.get("target_profile") or {}
    if not isinstance(profile, dict):
        return {"rel_path": rel_path, "error": "target_profile must be a JSON object"}
    return _caption_and_write(
        engine,
        image_path,
        rel_path,
        trigger_word=trigger_word,
        target_style=profile.get("target_style", "photo"),
        target_category=profile.get("target_category", "identity"),
        target_backend=profile.get("target_backend", "sdxl"),
        checkpoint=profile.get("checkpoint"),
        prose_enrichment=prose_enrichment,
        write_sidecar=write_sidecar,
        write_xmp=write_xmp,
        xmp_overwrite=xmp_overwrite,
        written=written,
        include_buckets=include_buckets,
    )


def _count_images(directory: Path, cap: int = _COUNT_CAP) -> int:
    """Recursive count of supported images under *directory* (capped)."""
    n = 0
    try:
        for p in directory.rglob("*"):
            if p.suffix.lower() in SUPPORTED_EXTS and p.is_file():
                n += 1
                if n >= cap:
                    break
    except OSError:
        pass
    return n


def _browse_folders(root: Path, rel: str) -> dict[str, Any]:
    """List sub-directories (with recursive image counts) under root/rel, by paths relative to *root* only."""
    base = _resolve_within(root, rel)
    try:
        shown = base.relative_to(root.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="path escapes the source root") from None
    # The answer names the confined directory, never the raw query: ``personA/../personA`` comes back as ``personA``.
    shown_s = "" if shown == Path(".") else shown.as_posix()
    if not base.is_dir():
        raise HTTPException(status_code=404, detail=f"not a directory: {shown_s or '.'}")

    folders: list[dict[str, Any]] = []
    direct_images = 0
    root_resolved = root.resolve()
    try:
        for entry in sorted(base.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_dir() and not entry.name.startswith("."):
                sub_rel = str(Path(shown_s) / entry.name) if shown_s else entry.name
                try:
                    resolved = entry.resolve()
                    if not resolved.is_relative_to(root_resolved):
                        # A symlink out of the root: listing it would disclose its target and walk a foreign tree.
                        logger.info("browse_folder_outside_root", path=str(entry))
                        continue
                    subfolders = sum(1 for c in entry.iterdir() if c.is_dir() and not c.name.startswith("."))
                except OSError as exc:
                    # One unreadable/vanished child (permissions, stale mount,
                    # deleted mid-scan) must not hide its readable siblings.
                    logger.info("browse_folder_skipped", path=str(entry), error=str(exc))
                    continue
                folders.append(
                    {
                        "name": entry.name,
                        "rel_path": sub_rel,
                        "image_count": _count_images(entry),
                        "subfolder_count": subfolders,
                    }
                )
            elif entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTS:
                direct_images += 1
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"cannot read directory: {exc}") from exc

    parent = None
    if shown_s:
        parent_path = str(Path(shown_s).parent)
        parent = "" if parent_path == "." else parent_path

    # Paths are relative to the source root only: the client never needs (or gets) the server's layout.
    return {
        "path": shown_s,
        "parent": parent,
        "direct_image_count": direct_images,
        "folders": folders,
    }


def _max_upload_bytes() -> int:
    """The per-file upload cap from ``ARGUS_LENS_MAX_UPLOAD_MB`` (default 50), in bytes.

    A value that isn't a positive, finite number fails loudly at startup.
    """
    raw = MAX_UPLOAD_MB.get() or ""
    mb = float(raw) if raw else DEFAULT_MAX_UPLOAD_MB
    if not (mb > 0 and math.isfinite(mb)):
        raise ValueError(f"ARGUS_LENS_MAX_UPLOAD_MB must be a positive number, got {raw!r}")
    return int(mb * 1024 * 1024)


async def _read_upload(upload: UploadFile, max_bytes: int, what: str = "upload") -> bytes:
    """Read *upload* up to *max_bytes*: over the cap is a 413, a malformed upload a 400."""
    try:
        return await read_upload(upload, max_bytes, what=what)
    except TooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except BadInput as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _decode_error(data: bytes) -> Exception | None:
    """Fully decode *data* as an image: None if it decodes, else the error. Blocking, so callers run it in a thread."""
    try:
        Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        return exc
    return None


def _decodable(payloads: list[bytes]) -> list[bool]:
    """Whether each of *payloads* decodes as an image (blocking: one worker-thread call checks the whole request)."""
    return [_decode_error(data) is None for data in payloads]


@dataclass(frozen=True)
class _CaptionUploadOptions:
    """Caption-profile form fields shared by the upload routes."""

    trigger_word: str
    target_style: str
    target_category: str
    target_backend: str
    backend: str | None
    hybrid_preset: str | None
    prose_bias: float | None


@dataclass(frozen=True)
class _ManifestUploadOptions:
    """Form fields shared by ``/caption/manifest`` and ``/caption/manifest/stream``."""

    trigger_word: str
    write_sidecar: bool
    write_xmp: bool
    xmp_overwrite: bool
    prose_enrichment: bool
    export_root: str
    include_buckets: bool
    backend: str | None


def _caption_upload_options(
    trigger_word: str = Form(""),
    target_style: str = Form("photo"),
    target_category: str = Form("identity"),
    target_backend: str = Form("sdxl"),
    backend: str | None = Form(None),
    hybrid_preset: str | None = Form(None),
    prose_bias: float | None = Form(None),
) -> _CaptionUploadOptions:
    """The caption-profile form fields shared by ``/caption``, ``/caption/batch`` and ``/caption/stream``."""
    return _CaptionUploadOptions(
        trigger_word=trigger_word,
        target_style=target_style,
        target_category=target_category,
        target_backend=target_backend,
        backend=backend,
        hybrid_preset=hybrid_preset,
        prose_bias=prose_bias,
    )


def _manifest_upload_options(
    trigger_word: str = Form(""),
    write_sidecar: bool = Form(True),
    write_xmp: bool = Form(False),
    xmp_overwrite: bool = Form(False),
    prose_enrichment: bool = Form(True),
    export_root: str = Form(""),
    include_buckets: bool = Form(False),
    backend: str | None = Form(None),
) -> _ManifestUploadOptions:
    """The form fields shared by ``/caption/manifest`` and its streaming variant."""
    return _ManifestUploadOptions(
        trigger_word=trigger_word,
        write_sidecar=write_sidecar,
        write_xmp=write_xmp,
        xmp_overwrite=xmp_overwrite,
        prose_enrichment=prose_enrichment,
        export_root=export_root,
        include_buckets=include_buckets,
        backend=backend,
    )


async def _kept_image_uploads(files: list[UploadFile], max_upload: int) -> tuple[list[bytes], list[str]]:
    """Read *files*, drop those that do not decode, and give remaining uploads unique names."""
    uploads = [(await _read_upload(f, max_upload, f"upload {f.filename or 'image'!r}"), f) for f in files]
    # Undecodable files are skipped; the decode check runs off the event loop (a full decode per file).
    ok = await asyncio.to_thread(_decodable, [data for data, _ in uploads])
    kept = [(data, f) for (data, f), good in zip(uploads, ok, strict=True) if good]
    payloads = [data for data, _ in kept]
    names = [f.filename or "image" for _, f in kept]
    # Results/errors are keyed by name: two uploads sharing a filename (or
    # both sent without one) must not collapse into a single entry.
    return payloads, _unique_names(names)


# The names the suite's own containers reach lens by: its ``argus.peer`` label and its compose service or container
# name. No public DNS record can hold a single-label name, so a rebound page can't carry one. Trusted for the Host
# check only: a page served from one of them still can't write unless ARGUS_LENS_TRUSTED_HOSTS lists it.
OWN_HOSTS = ("lens", "argus-lens")


def create_app(
    default_backend: str = "hybrid",
    cors: bool = False,
    cors_origins: list[str] | None = None,
    source_root: str | None = None,
    cors_allow_any: bool = False,
    read_only: bool | None = None,
    allowed_backends: list[str] | None = None,
    trusted_hosts: list[str] | None = None,
    open_without_token: bool = False,
    **kwargs: Any,
) -> FastAPI:
    """Create a FastAPI application for image captioning.

    *cors* allows the localhost dev frontend (:3000); *cors_origins* (or
    ``ARGUS_LENS_CORS_ORIGINS``, comma-separated) allow-lists other origins, and
    *cors_allow_any* is a credential-less wildcard. Whatever CORS allows, a
    cross-site write (POST from a browser page on another origin) is refused
    unless that origin is named: the caption endpoints write sidecars, and a
    browser sends a cross-site form post without asking. A browser page served from this server's own host:port may write
    when that host is an IP literal or ``localhost``; a server reached by a DNS
    name (``http://morpheus:8100``) must name it in *trusted_hosts* (or
    ``ARGUS_LENS_TRUSTED_HOSTS``, comma-separated host names, no port), because a
    bare hostname match is what DNS rebinding forges.

    The same list decides who gets an answer at all (ADR 0026): every request,
    reads included, whose ``Host`` is not an IP literal, ``localhost``, ``lens``,
    ``argus-lens`` or a trusted host is a 403 ``untrusted Host``.

    ``/admin/unload`` requires ``Authorization: Bearer $ARGUS_ADMIN_TOKEN``. With
    the variable unset it answers 503 on every server, loopback-bound ones
    included, so no unconfigured server unloads models for anyone (ADR 0019).

    Every other route that is not a read (each ``POST``: the caption, folder,
    manifest, URL, Immich and ``/v1/chat/completions`` endpoints) requires
    ``Authorization: Bearer $ARGUS_LENS_API_TOKEN`` (``LENS_API_TOKEN`` is
    still read), checked by cortex's ``server.api_token``. With it unset those
    routes answer 503 on every server, loopback-bound ones included, so no
    unconfigured server captions or writes sidecars for anyone (ADR 0020).
    *open_without_token* is for an embedder that does its own authentication
    in front of the app, and for tests; ``argus-lens serve`` never sets it. With
    the variable set the token is required whatever *open_without_token* says.
    ``/health`` reports which holds as ``api_token_required``.

    *read_only* (or ``ARGUS_LENS_READ_ONLY=1``) refuses every request that would
    write: ``.txt``/``.xmp`` sidecars, Immich pulls to disk and Immich
    write-back are a 403, while captions returned in the response still work.
    ``/health`` advertises it so a UI can disable those controls up front.

    *default_backend* captions every request that names no ``backend``. A
    caption request may pick another one (``backend`` field, #107); it is
    built lazily and kept. *allowed_backends* (or ``ARGUS_LENS_ALLOWED_BACKENDS``,
    comma-separated) pins the names a request may pick (the default is always
    allowed), so a shared/public deployment can stop clients loading a
    second model onto its GPU; unset means any registered backend.
    """

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Keep lens registered with the argus-iris GPU broker while it serves.

        Registration at startup, not at the first lease, lets the broker see the ``lens-captioner`` resident
        (``gpu-tenant.yaml``) as soon as the model could load, and the broker learns lens's admin token for
        ``/admin/unload``. A no-op unless ``ARGUS_GPU_BROKER_URL`` selects the broker; it never blocks startup.
        """
        from argus_lens.remote_gpu import check_remote_models

        # A self-hosted remote model iris doesn't manage is a warning (#200); off the loop, never blocking startup.
        future = asyncio.get_running_loop().run_in_executor(None, check_remote_models, engine)

        def _log_remote_check_error(done: asyncio.Future[Any]) -> None:
            if not done.cancelled() and (exc := done.exception()) is not None:
                logger.warning("remote_model_check_failed", error=str(exc))

        future.add_done_callback(_log_remote_check_error)
        async with aregistered(engine.coordinator):
            try:
                yield
            finally:
                await asyncio.to_thread(_shutdown_engines)

    app = FastAPI(
        title="Argus Lens",
        description="Structured image captioning API",
        version="0.1.0",
        lifespan=lifespan,
        # On every route, present and future: only reads and /admin/unload (its own token) pass without it.
        dependencies=[
            Depends(api_token(API_TOKEN, open_without_token=open_without_token, exempt_paths=(_ADMIN_UNLOAD_PATH,)))
        ],
    )

    if cors_origins is None and (env_origins := CORS_ORIGINS.get()):
        cors_origins = [o.strip() for o in env_origins.split(",") if o.strip()]
    if trusted_hosts is None:
        trusted_hosts = [h.strip() for h in (TRUSTED_HOSTS.get() or "").split(",") if h.strip()]

    # A "*" in the allow-list means --cors-any: anonymous reads from anywhere,
    # never credentials (with credentials Starlette reflects any Origin back,
    # silently granting every site credentialed access).
    wildcard = cors_allow_any or bool(cors_origins and "*" in cors_origins)
    # Origins the operator named are the only ones trusted to write cross-site;
    # the wildcard grants reads, not writes. A "*" co-listed with a real origin
    # still lets that origin write.
    named = [o for o in (cors_origins or []) if o != "*"]
    trusted_origins = named or ([] if wildcard else (_LOCALHOST_ORIGINS if cors else []))

    # CORS is not a write boundary: a multipart POST needs no preflight, so any
    # page a user visits could drive /caption/folder into the source root. The
    # guard refuses unsafe methods from an untrusted Origin; same-host (a UI
    # proxied onto this host) and Origin-less (curl, curator, Frigate) callers
    # pass; a same-host Origin by DNS name only when it is in trusted_hosts
    # (DNS rebinding). Added before CORS so CORS is the outer layer and
    # annotates a 403.
    app.add_middleware(WriteGuard, refuse=cross_site_refuse(trusted_origins, trusted_hosts))
    # Reads too: a page on a DNS name rebound to this machine could otherwise list folders and Immich albums.
    # After WriteGuard, so it decides first; before CORS, so a refusal still carries the CORS headers.
    app.add_middleware(HostGuard, trusted_hosts=(*trusted_hosts, *OWN_HOSTS))

    if cors or cors_origins or cors_allow_any:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"] if wildcard else (cors_origins or _LOCALHOST_ORIGINS),
            allow_credentials=not wildcard,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    if "refiner" not in kwargs:
        from argus_lens.refine import refiner_from_env

        kwargs["refiner"] = refiner_from_env()  # on by default; ARGUS_LENS_REFINE=off disables
    max_upload = _max_upload_bytes()
    idle = IDLE_UNLOAD_S.get() or ""
    if idle and "idle_unload_s" not in kwargs:
        # Free VRAM after this many idle seconds (e.g. when sharing a GPU with ComfyUI).
        kwargs["idle_unload_s"] = float(idle)
    # Only the captioning engine records lineage, not the /v1 router's engines:
    # Frigate's camera snapshots don't belong in the training tape.
    recorder = kwargs.pop("recorder", None)
    if recorder is None:
        from argus_lens.lineage import recorder_from_env

        recorder = recorder_from_env()  # off unless ARGUS_LENS_RECORD_LINEAGE=1 (+ CORTEX_PG_URL)
    engine = ArgusLens(backend=default_backend, recorder=recorder, **kwargs)
    # The name clients use for the default: the configured string, or the
    # instance's own name when an embedder passed a backend object.
    default_name = default_backend if isinstance(default_backend, str) else engine.backend.name
    if allowed_backends is None and (env_allowed := ALLOWED_BACKENDS.get()):
        allowed_backends = [b.strip() for b in env_allowed.split(",") if b.strip()]
    # None = any registered backend may be requested; a list pins the set (the
    # default is always usable, listed or not).
    allowed: set[str] | None = {*allowed_backends, default_name} if allowed_backends is not None else None
    # Per-request backends (#107): one engine per name, built on first request
    # and kept (each gets the idle-unload reaper, so a one-off switch frees its
    # VRAM again). Same recorder, so a switched-to backend's captions still
    # land on the lineage tape.
    engines: dict[str, ArgusLens] = {default_name: engine}
    engines_lock = threading.Lock()
    # Set under engines_lock when shutdown starts: no engine is built once the pool has been snapshotted for closing.
    shutting_down = threading.Event()

    def _engine_for_sync(backend: str | None) -> ArgusLens:
        """Return the engine for a requested *backend* (``None``/empty = the default).

        A name that is unknown, not allowed on this server, or whose backend
        reports itself unavailable is a 400 carrying the reason — never a
        silent fall-back to another backend.
        """
        name = (backend or "").strip()
        if not name or name == default_name:
            return engine
        if allowed is not None and name not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"backend {name!r} is not allowed on this server (allowed: {', '.join(sorted(allowed))})",
            )
        with engines_lock:
            if name in engines:
                return engines[name]
            if shutting_down.is_set():
                # Shutdown closes the engines it found. One built now would never be closed or unloaded, and
                # would record to the lineage recorder shutdown has already closed.
                raise HTTPException(status_code=503, detail="server is shutting down")
            try:
                resolved = _resolve_backend(name, **kwargs)
            except Exception as exc:  # unknown name, bad hybrid spec, constructor failure
                raise HTTPException(status_code=400, detail=f"backend {name!r} is unusable: {exc}") from exc
            if not resolved.is_available():
                reason = resolved.availability_reason() or "backend reports itself unavailable"
                raise HTTPException(status_code=400, detail=f"backend {name!r} is not available: {reason}")
            engines[name] = ArgusLens(backend=resolved, recorder=recorder, **kwargs)
            logger.info("backend_engine_created", backend=name)
            return engines[name]

    async def _engine_for(backend: str | None) -> ArgusLens:
        """Async :func:`_engine_for_sync`: a first-use backend import / availability probe runs off the event loop."""
        name = (backend or "").strip()
        if not name or name == default_name:
            return engine
        return await asyncio.to_thread(_engine_for_sync, name)

    def _all_engines() -> list[tuple[str, ArgusLens]]:
        """Every engine this server holds: the caption pool's and the /v1 router's (``v1:<model>``)."""
        # A snapshot without engines_lock, which a first-use backend build holds for seconds: /health runs on the loop.
        return list(engines.items()) + [(f"v1:{model}", eng) for model, eng in v1_pool.engines().items()]

    def _shutdown_engines() -> None:
        """At shutdown: let running captions finish, unload every model, then close the shared lineage recorder.

        The engines drain side by side, so the wait is one drain timeout, not one per engine; the recorder is
        closed once, after all of them, as they share it. A backend switch still building its engine finishes
        first and is closed with the rest; a switch that arrives later is refused with a ``503``.
        """
        with engines_lock:
            shutting_down.set()
        pool = [eng for _, eng in _all_engines()]
        if pool:
            from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

            with ThreadPoolExecutor(max_workers=len(pool), thread_name_prefix="lens-close") as closer:
                for future in [closer.submit(eng.close, close_recorder=False) for eng in pool]:
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001 - one engine's failure must not leave the rest loaded
                        logger.warning("engine_close_failed", error=str(exc))
        if recorder is not None:
            recorder.close()

    # Root for GET /folders browsing + relative folder captioning (UI folder picker).
    default_source = source_root or SOURCE_PATH.get()
    if read_only is None:
        read_only = env_flag(READ_ONLY)  # a mistyped value raises: the server does not start

    def _refuse_if_read_only(writes: bool, what: str) -> None:
        """Raise 403 when *writes* is requested on a read-only server."""
        if read_only and writes:
            raise HTTPException(
                status_code=403,
                detail=f"server is read-only (ARGUS_LENS_READ_ONLY): {what} are disabled; retry with writes off",
            )

    # OpenAI-compatible /v1 endpoints (Frigate GenAI provider).
    # Always mounted — Frigate's genai block uses POST /v1/chat/completions.
    # Engine kwargs are forwarded so model_dir / florence_model_id are honoured.
    v1_pool = _EnginePool(**kwargs)
    app.include_router(create_openai_router(allowed_backends=allowed, pool=v1_pool, **kwargs), prefix="/v1")

    _STATE_RANK = {"unloaded": 0, "cpu": 1, "gpu": 2}

    def _resident_health() -> dict[str, Any]:
        """cortex's ``ResidentHealth`` fields over every pooled engine, which argus-iris reads: the furthest-loaded
        engine's ``model_state``, ``busy`` while any caption runs, and the most recent use as ``idle_s``. The /v1
        router's engines count too: a Frigate caption holds VRAM like any other."""
        pool = [eng for _, eng in _all_engines()]
        idles = [i for i in (eng.idle_s for eng in pool) if i is not None]
        return {
            "model_state": max((eng.model_state for eng in pool), key=_STATE_RANK.__getitem__),
            "busy": any(eng.active for eng in pool),
            "idle_s": min(idles) if idles else None,
        }

    def _immich_configured() -> bool:
        """Whether both Immich variables are set (read per request, as the Immich endpoints do)."""
        return bool(IMMICH_URL.get() and IMMICH_API_KEY.get())

    async def _health_fields() -> dict[str, Any]:
        """Lens's own ``/health`` fields, beside cortex's ``ServiceHealth`` ones.

        Includes GPU residency + free VRAM so an external scheduler can
        attribute and reclaim this backend's memory (#37). The VRAM probe runs
        off the event loop (its first CUDA call can trigger context init).

        Write capabilities are advertised as booleans (#78) so a UI can gate
        controls before a refused write: ``read_only`` (sidecar/XMP writes,
        Immich pulls and write-back are refused; a ``ServiceHealth`` field),
        ``immich`` (``IMMICH_URL`` and ``IMMICH_API_KEY`` are set) and
        ``immich_write_back`` (Immich is configured and the server is not
        read-only).

        ``backend`` names the default caption backend (what a request without
        ``backend`` uses) and ``allowed_backends`` the names a request may pick
        (``null`` = any registered backend). ``gpu`` describes the default
        engine; ``gpu.resident`` lists every backend whose model is loaded,
        including ones a request switched to (#107).

        ``source_root`` is the source root's own folder name (``null`` = none
        configured), never its absolute path: this route needs no token.

        ``api_token_required`` tells a client whether its POSTs need
        ``Authorization: Bearer $ARGUS_LENS_API_TOKEN`` (ADR 0020).
        """
        immich = _immich_configured()
        gpu = await asyncio.to_thread(engine.vram_status)
        gpu["resident"] = sorted(name for name, eng in _all_engines() if eng.loaded)
        return {
            **_resident_health(),
            "backend": default_name,
            "allowed_backends": sorted(allowed) if allowed is not None else None,
            "source_root": _root_label(default_source),
            "api_token_required": api_token_required(API_TOKEN, open_without_token),
            "immich": immich,
            "immich_write_back": immich and not read_only,
            "gpu": gpu,
        }

    def _capabilities() -> dict[str, bool]:
        """What this server can do now, as ``ServiceHealth.capabilities``: the same facts as the booleans above."""
        immich = _immich_configured()
        return {"caption": True, "immich": immich, "immich_write_back": immich and not read_only}

    # GET /health is cortex's ServiceHealth (service, version, status, started_at, read_only, capabilities) with
    # lens's own fields and the resident contract's model_state / busy / idle_s / gpu beside it, all top-level.
    # No readiness and no checks: the model loads lazily, so an unloaded model is a normal state, and argus-iris
    # reads this route and treats a non-200 as a failure. It always answers 200, as it did before the contract.
    install_health(
        app,
        service="argus-lens",
        version=__version__,
        capabilities=_capabilities,
        read_only=bool(read_only),
        extra=_health_fields,
    )

    # A reverse proxy or tunnel on this host makes every caller arrive from loopback, with or without a forwarding
    # header, so neither the bind address nor the request can earn an exemption: no token, no unload (ADR 0019).
    require_admin = bearer(_ADMIN_TOKEN_VAR)

    @app.post(_ADMIN_UNLOAD_PATH, dependencies=[Depends(require_admin)])
    async def admin_unload() -> dict[str, Any]:
        """Unload the model to free VRAM for a co-resident GPU tenant (#37).

        The model reloads lazily on the next caption. Needs ``Authorization: Bearer $ARGUS_ADMIN_TOKEN``; with
        the variable unset it is a 503, on every server (ADR 0019).
        Every engine is unloaded, including backends a request switched to and the /v1 router's;
        ``unloaded`` is true when any of them freed a model. The reply is cortex's ``ResidentActionReply``
        (``model_state`` after the call); while a caption runs it is 409 with a ``ResidentBusyReply`` and nothing
        is unloaded.
        """
        active = sum(eng.active for _, eng in _all_engines())
        if active:
            return JSONResponse(status_code=409, content={"status": "busy", "active": active})

        def _unload_all() -> bool:
            """Unload each pooled engine; True if any was resident."""
            return any([eng.unload() for _, eng in _all_engines()])

        unloaded = await asyncio.to_thread(_unload_all)
        return {
            "status": "ok",
            "model_state": _resident_health()["model_state"],
            "unloaded": unloaded,
            "gpu": await asyncio.to_thread(engine.vram_status),
        }

    @app.get("/profiles")
    async def profiles() -> dict[str, Any]:
        """Expose the caption taxonomy so UIs don't have to hardcode it.

        Values are derived from the real sources of truth: the assembly-profile
        registry, ``CAPTION_TARGET_STYLES``, ``DEFAULT_CATEGORY_CONFIGS``, and
        ``BACKEND_TOKEN_BUDGETS``.
        """
        return {
            "assembly_profiles": list(available_profiles()),
            "target_styles": list(CAPTION_TARGET_STYLES),
            "target_categories": list(get_category_names()),
            "target_backends": list(BACKEND_TOKEN_BUDGETS),
            "token_budgets": dict(BACKEND_TOKEN_BUDGETS),
            "hybrid_presets": dict(HYBRID_PRESETS),
            "default_hybrid_preset": DEFAULT_HYBRID_PRESET,
        }

    @app.get("/backends")
    async def list_backends() -> dict[str, Any]:
        """List the registered captioning backends with availability status.

        ``default`` names the backend a caption request without ``backend``
        uses; each entry's ``allowed`` says whether a request may pick it on
        this server (``ARGUS_LENS_ALLOWED_BACKENDS``), and ``allowed`` at the top is
        that list (``null`` = no pin). A request for a backend that is not
        ``available`` or not ``allowed`` is refused with 400 (#107).
        """
        backends = await asyncio.to_thread(engine.available_backends)
        if default_name not in backends:
            # A shorthand (hybrid:ram+florence2) or an injected instance: list
            # the default too, so a picker can always show what is active.
            b = engine.backend
            available, reason = await asyncio.to_thread(lambda: (b.is_available(), b.availability_reason()))
            backends[default_name] = {
                "name": default_name,
                "kind": getattr(getattr(b, "kind", None), "value", "composite"),
                "style": getattr(b, "style", None),
                "requires_gpu": getattr(b, "requires_gpu", False),
                "available": available,
                "reason": reason,
            }
        for name, info in backends.items():
            info["allowed"] = allowed is None or name in allowed
        return {
            "default": default_name,
            "allowed": sorted(allowed) if allowed is not None else None,
            "backends": backends,
        }

    @app.post("/caption")
    async def caption_image(
        file: UploadFile = File(...),
        opts: _CaptionUploadOptions = Depends(_caption_upload_options),
    ) -> dict[str, Any]:
        """Caption a single uploaded image and return the structured result.

        ``backend`` picks the caption backend for this request (default: the
        server's); an unknown/unavailable/disallowed one is a 400.
        """
        eng = await _engine_for(opts.backend)
        data = await _read_upload(file, max_upload, f"upload {file.filename or 'image'!r}")
        # A full decode of a large upload takes seconds: off the event loop, like the caption call.
        error = await asyncio.to_thread(_decode_error, data)
        if error is not None:
            raise HTTPException(status_code=400, detail=f"Invalid image: {error}") from error

        # Pass the original bytes (not a decoded PIL) so the engine can key a
        # replay lookup on the file's sha256 — the content id cortex records.
        try:
            result = await asyncio.to_thread(
                eng.caption,
                data,
                trigger_word=opts.trigger_word,
                target_style=opts.target_style,
                target_category=opts.target_category,
                target_backend=opts.target_backend,
                hybrid_preset=opts.hybrid_preset,
                prose_bias=opts.prose_bias,
            )
        except ReplayMiss as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _result_to_dict(result)

    @app.post("/caption/url")
    async def caption_url(req: CaptionURLRequest) -> dict[str, Any]:
        """Caption an image from a URL (JSON body, no file upload needed).

        Only ``http(s)://`` URLs are accepted (anything else would be read as a
        server-side path). Non-public hosts are refused unless
        ``ARGUS_LENS_URL_ALLOWED_HOSTS`` names them (#110).
        """
        if not req.image_url.lower().startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="image_url must be an http(s):// URL")
        eng = await _engine_for(req.backend)
        try:
            result = await asyncio.to_thread(
                eng.caption,
                req.image_url,
                trigger_word=req.trigger_word,
                target_style=req.target_style,
                target_category=req.target_category,
                target_backend=req.target_backend,
                hybrid_preset=req.hybrid_preset,
                prose_bias=req.prose_bias,
                prose_enrichment=req.prose_enrichment,
            )
        except ReplayMiss as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except UrlRefused as exc:
            # argus_cortex.net's refusals name the host, never a resolved address: returned as-is.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FetchFailed as exc:
            raise HTTPException(status_code=400, detail=f"image_url returned HTTP {exc.status}") from exc
        except (Image.UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise HTTPException(status_code=400, detail="image_url did not return a decodable image") from exc
        except GrantHostUnresolvable as exc:
            # A ConnectionError, so it would read as a failed image fetch below. It is the server's misconfiguration
            # (iris registered an Ollama lens can't resolve), already logged as remote_lease_grant_unresolvable;
            # its message names an internal host, so the client gets a generic one.
            raise HTTPException(status_code=503, detail="a remote model's GPU grant could not be used") from exc
        except (httpx.HTTPError, OSError) as exc:
            # Raw transport/OS errors can name internal hosts, ports and
            # addresses; log them, return a generic message (no probing oracle).
            logger.warning("caption_url_fetch_failed", error=repr(exc))
            raise HTTPException(status_code=400, detail="could not fetch image_url") from exc
        except Exception as exc:
            logger.exception("caption_url_failed")
            raise HTTPException(status_code=500, detail="captioning failed (see server log)") from exc
        return _result_to_dict(result)

    @app.post("/caption/batch")
    async def caption_batch(
        files: list[UploadFile] = File(...),
        opts: _CaptionUploadOptions = Depends(_caption_upload_options),
    ) -> dict[str, Any]:
        """Caption multiple uploaded images in one request; unreadable files are skipped.

        A replay image with no recorded caption is reported under ``errors``
        (``{name: reason}``) rather than failing the whole request, so one
        un-recorded image doesn't discard the captions that did resolve (#48).
        """
        eng = await _engine_for(opts.backend)
        payloads, names = await _kept_image_uploads(files, max_upload)

        errors: dict[str, str] = {}

        def _record_miss(name: str, exc: ReplayMiss) -> None:
            """Collect a replay miss as a per-image error instead of aborting the batch."""
            errors[name] = str(exc)

        # Original bytes (not decoded PILs) so replay can key on each file's
        # sha256; explicit names keep results from collapsing under one key.
        results = await asyncio.to_thread(
            eng.caption_batch,
            payloads,
            names=names,
            on_miss=_record_miss,
            trigger_word=opts.trigger_word,
            target_style=opts.target_style,
            target_category=opts.target_category,
            target_backend=opts.target_backend,
            hybrid_preset=opts.hybrid_preset,
            prose_bias=opts.prose_bias,
        )
        return {
            "results": {k: _result_to_dict(v) for k, v in results.items()},
            "errors": errors,
        }

    @app.post("/caption/stream")
    async def caption_stream(
        files: list[UploadFile] = File(...),
        opts: _CaptionUploadOptions = Depends(_caption_upload_options),
    ) -> StreamingResponse:
        """Caption uploaded images, streaming one NDJSON result line per image."""
        eng = await _engine_for(opts.backend)  # before streaming starts, so a bad name is a 400
        payloads, names = await _kept_image_uploads(files, max_upload)

        async def _ndjson():
            """Yield one JSON line per captioned image, running inference off the event loop."""
            # Original bytes so replay can key on each file's sha256.
            stream = eng.caption_stream(
                payloads,
                names=names,
                trigger_word=opts.trigger_word,
                target_style=opts.target_style,
                target_category=opts.target_category,
                target_backend=opts.target_backend,
                hybrid_preset=opts.hybrid_preset,
                prose_bias=opts.prose_bias,
            )
            sentinel = object()
            while True:
                # caption_stream is a sync generator doing blocking CPU/GPU work
                # (including OOM-retry sleeps) — pull each item in a worker
                # thread so the event loop stays responsive.
                item = await asyncio.to_thread(next, stream, sentinel)
                if item is sentinel:
                    break
                name, result = item
                if isinstance(result, ReplayMiss):
                    # A replay miss is a per-line error; keep streaming the rest.
                    yield json.dumps({"name": name, "error": str(result)}) + "\n"
                else:
                    yield json.dumps({"name": name, **_result_to_dict(result)}) + "\n"

        return StreamingResponse(_ndjson(), media_type="application/x-ndjson")

    @app.post("/caption/manifest")
    async def caption_manifest(
        manifest: UploadFile = File(...),
        opts: _ManifestUploadOptions = Depends(_manifest_upload_options),
    ) -> dict[str, Any]:
        """Batch-caption an argus-curator JSONL manifest.

        Each line carries the shared ``target_profile``; images are captioned
        with that profile (no category remapping) and, by default, a ``.txt``
        sidecar is written next to each image. ``write_xmp`` also writes an
        ``<image>.xmp`` sidecar (dc:subject keywords + dc:description caption)
        that Lightroom/digiKam/Immich ingest natively; it is independent of
        ``write_sidecar``. A pre-existing ``.xmp`` (e.g. one Lightroom or
        curator populated) is merged — only those two properties are replaced —
        unless ``xmp_overwrite: true``, which discards it.

        Image locations: manifest 2.0 rows carry ``exported_path`` (relative
        to the curator's export root — the manifest itself sits at
        ``<export_root>/manifest.jsonl``); pass that root as ``export_root``
        and images are read from ``export_root / exported_path``, which stays
        valid for ``mode=move`` exports. Without ``export_root`` (or on rows
        that carry no ``exported_path``) images are read from ``abs_path``,
        which assumes a volume shared with the curator. Rows declaring a
        ``manifest_version`` outside the 1.x/2.x majors are rejected with 400.

        Like ``/caption/folder``, this needs a configured source root (400
        otherwise): ``export_root`` must lie inside it, and a row whose image
        resolves outside it is a per-row error, never read or written.
        """
        _refuse_if_read_only(opts.write_sidecar or opts.write_xmp, "sidecar writes")
        eng = await _engine_for(opts.backend)
        source = _confine_folder(default_source, ".")  # 400 when no source root is configured
        rows = _parse_manifest(await _read_upload(manifest, max_upload, "manifest"))
        root = _manifest_export_root(default_source, opts.export_root)

        def _run() -> dict[str, Any]:
            """Caption every manifest row sequentially, collecting results and per-row errors."""
            written: set[Path] = set()
            results: list[dict[str, Any]] = []
            errors: list[dict[str, Any]] = []
            for row in rows:
                outcome = _caption_manifest_row(
                    eng,
                    row,
                    trigger_word=opts.trigger_word,
                    write_sidecar=opts.write_sidecar,
                    write_xmp=opts.write_xmp,
                    xmp_overwrite=opts.xmp_overwrite,
                    prose_enrichment=opts.prose_enrichment,
                    written=written,
                    source_root=source,
                    export_root=root,
                    include_buckets=opts.include_buckets,
                )
                (errors if "error" in outcome else results).append(outcome)
            return {
                "total": len(rows),
                "captioned": len(results),
                "failed": len(errors),
                "xmp_written": sum(1 for r in results if "xmp_path" in r),
                "results": results,
                "errors": errors,
            }

        return await asyncio.to_thread(_run)

    @app.post("/caption/manifest/stream")
    async def caption_manifest_stream(
        manifest: UploadFile = File(...),
        opts: _ManifestUploadOptions = Depends(_manifest_upload_options),
    ) -> StreamingResponse:
        """Streaming variant of /caption/manifest for live progress.

        Yields one NDJSON object per image as it is captioned
        (``{type:"progress", done, total, rel_path, final_caption|error}``,
        plus ``xmp_path`` when ``write_xmp`` wrote a sidecar), then a final
        ``{type:"complete", total, captioned, failed, xmp_written}`` line. As
        with /caption/manifest, images are read from ``export_root /
        exported_path`` when ``export_root`` is supplied and the row carries
        ``exported_path`` (manifest 2.0), falling back to ``abs_path`` (shared
        volume with the curator) otherwise; a ``.txt`` sidecar is written next
        to each by default.
        """
        _refuse_if_read_only(opts.write_sidecar or opts.write_xmp, "sidecar writes")
        eng = await _engine_for(opts.backend)
        source = _confine_folder(default_source, ".")  # 400 when no source root is configured
        rows = _parse_manifest(await _read_upload(manifest, max_upload, "manifest"))
        root = _manifest_export_root(default_source, opts.export_root)
        total = len(rows)
        written: set[Path] = set()

        async def _ndjson() -> Any:
            """Yield a progress line per row, then a final completion summary line."""
            captioned = 0
            failed = 0
            xmp_written = 0
            for i, row in enumerate(rows):
                # Caption is blocking CPU/GPU work — run off the event loop so the
                # stream flushes each line promptly.
                outcome = await asyncio.to_thread(
                    _caption_manifest_row,
                    eng,
                    row,
                    trigger_word=opts.trigger_word,
                    write_sidecar=opts.write_sidecar,
                    write_xmp=opts.write_xmp,
                    xmp_overwrite=opts.xmp_overwrite,
                    prose_enrichment=opts.prose_enrichment,
                    written=written,
                    source_root=source,
                    export_root=root,
                    include_buckets=opts.include_buckets,
                )
                if "error" in outcome:
                    failed += 1
                else:
                    captioned += 1
                    if "xmp_path" in outcome:
                        xmp_written += 1
                yield json.dumps({"type": "progress", "done": i + 1, "total": total, **outcome}) + "\n"
            yield (
                json.dumps(
                    {
                        "type": "complete",
                        "total": total,
                        "captioned": captioned,
                        "failed": failed,
                        "xmp_written": xmp_written,
                    }
                )
                + "\n"
            )

        return StreamingResponse(
            _ndjson(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/folders")
    async def folders(path: str = "") -> dict[str, Any]:
        """Browse mounted folders under the configured source root (UI picker)."""
        if not default_source:
            raise HTTPException(status_code=400, detail="no source root configured (set ARGUS_LENS_SOURCE_PATH)")
        root = Path(default_source)
        if not root.is_dir():
            logger.warning("source_root_not_a_directory", source_root=default_source)
            raise HTTPException(
                status_code=400, detail=f"source root is not a directory: {_root_label(default_source)}"
            )
        return await asyncio.to_thread(_browse_folders, root, path)

    @app.post("/caption/folder")
    async def caption_folder(req: CaptionFolderRequest) -> dict[str, Any]:
        """Batch-caption every image in a folder under the source root.

        ``folder`` may be relative to the configured source root or an absolute
        path inside it; anything outside the root is rejected. Walks the folder
        (optionally recursively), captions each image with the given target
        profile, and — by default — writes a ``.txt`` sidecar next to each
        image. ``write_xmp`` additionally (and independently) writes an
        ``<image>.xmp`` sidecar for Lightroom/digiKam/Immich ingestion;
        a pre-existing ``.xmp`` is merged unless ``xmp_overwrite: true``,
        which discards it. Returns the same shape as
        ``/caption/manifest``.
        """
        _refuse_if_read_only(req.write_sidecar or req.write_xmp, "sidecar writes")
        eng = await _engine_for(req.backend)
        root = _confine_folder(default_source, req.folder)
        if not root.is_dir():
            raise HTTPException(status_code=400, detail=f"not a directory: {req.folder}")

        def _run() -> dict[str, Any]:
            """Walk and caption off the event loop, collecting results and per-image errors."""
            # Walking the folder *is* this route: it captions every image found, so the walk is
            # dwarfed by one model call per image, and a cached index would miss images the user
            # just dropped in. It runs in a worker thread (_run), never on the event loop.
            walker = root.rglob("*") if req.recursive else root.iterdir()  # nosemgrep: handler-scans-all
            # A symlinked file is followed only while it stays under the source root: one pointing out of it
            # would have lens read, and caption back, a file outside the fence (ADR 0009).
            source_resolved = Path(default_source).resolve()
            images = sorted(
                p
                for p in walker
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and p.resolve().is_relative_to(source_resolved)
            )
            written: set[Path] = set()
            results: list[dict[str, Any]] = []
            errors: list[dict[str, Any]] = []
            for p in images:
                outcome = _caption_and_write(
                    eng,
                    str(p),
                    str(p.relative_to(root)),
                    trigger_word=req.trigger_word,
                    target_style=req.target_style,
                    target_category=req.target_category,
                    target_backend=req.target_backend,
                    checkpoint=req.checkpoint,
                    hybrid_preset=req.hybrid_preset,
                    prose_bias=req.prose_bias,
                    prose_enrichment=req.prose_enrichment,
                    write_sidecar=req.write_sidecar,
                    write_xmp=req.write_xmp,
                    xmp_overwrite=req.xmp_overwrite,
                    written=written,
                    include_buckets=req.include_buckets,
                )
                (errors if "error" in outcome else results).append(outcome)
            return {
                "total": len(images),
                "captioned": len(results),
                "failed": len(errors),
                "xmp_written": sum(1 for r in results if "xmp_path" in r),
                "results": results,
                "errors": errors,
            }

        return await asyncio.to_thread(_run)

    @app.get("/immich/albums")
    async def immich_albums() -> dict[str, Any]:
        """List Immich albums with asset counts (requires IMMICH_URL/IMMICH_API_KEY)."""
        url, api_key = _immich_config()
        source = ImmichSource(url, api_key)
        try:
            albums = await asyncio.to_thread(source.list_albums)
        except _IMMICH_UPSTREAM_ERRORS as exc:
            raise _immich_502(exc) from exc
        finally:
            source.close()
        return {"albums": albums}

    @app.post("/immich/pull")
    async def immich_pull(req: ImmichPullRequest) -> StreamingResponse:
        """Download Immich album assets into a folder under the source root.

        Streams NDJSON: one ``{type:"progress", done, total, name}`` line per
        asset (with an ``error`` field on per-asset failure, and a ``warning``
        when the pulled file's extension is one ``/caption/folder`` will not
        pick up, e.g. HEIC/DNG originals), then a final ``{type:"complete",
        folder, downloaded, skipped, failed}`` line. Downloads run a few at a
        time and land via a temp file + atomic rename, so an interrupted write
        never leaves a truncated image behind. Files that already exist with
        the same name are skipped; when two assets in the same request share a
        basename, the second is reported as a failure instead of being
        silently dropped. ``dest_folder`` must resolve inside the configured
        source root.
        """
        _refuse_if_read_only(True, "pulling Immich assets to disk")
        url, api_key = _immich_config()
        dest = _confine_folder(default_source, req.dest_folder)
        source = ImmichSource(url, api_key)
        try:
            try:
                assets = await asyncio.to_thread(_immich_album_assets, source, req.album_id, req.asset_ids)
            except _IMMICH_UPSTREAM_ERRORS as exc:
                raise _immich_502(exc) from exc
            try:
                dest.mkdir(parents=True, exist_ok=True)
            except (FileExistsError, NotADirectoryError) as exc:
                raise HTTPException(
                    status_code=400, detail=f"dest_folder is not a directory: {req.dest_folder}"
                ) from exc
            except OSError as exc:  # PermissionError on a read-only volume, ENOSPC, ...
                raise HTTPException(
                    status_code=500, detail=f"cannot create dest_folder {req.dest_folder}: {exc.strerror or exc}"
                ) from exc
        except BaseException:  # the stream has not taken the client yet: close it on any way out
            source.close()
            raise
        total = len(assets)
        root_resolved = Path(default_source).resolve()  # default_source is set: _confine_folder passed
        folder_rel = str(dest.relative_to(root_resolved))
        logger.info("immich_pull_start", album_id=req.album_id, total=total, folder=folder_rel)

        def _download(asset: dict[str, Any], target: Path) -> None:
            """Fetch one asset's original bytes and write them via temp file + atomic rename.

            A direct write would leave a truncated file on ENOSPC/kill, which
            the exists()-skip below would then treat as complete on every
            later pull. The temp name is unique per call, so concurrent pulls
            into the same folder, or an asset that is itself named
            ``<other>.part``, never share or clobber each other's temp file.
            """
            data = source.fetch_original(AssetRef(id=asset["id"]))
            # uuid rather than mkstemp: mkstemp's 0600 mode would survive the
            # rename, while a plain create keeps the umask-derived permissions.
            # Omit target.name so valid long filenames (up to 255 bytes) never
            # overflow the filesystem's NAME_MAX with the .<uuid>.part suffix.
            tmp = target.with_name(f".{uuid.uuid4().hex}.part")
            try:
                with tmp.open("xb") as fh:
                    fh.write(data)
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)

        clients = _SharedClients(source)

        async def _ndjson() -> Any:
            """Yield a progress line per asset, then a final completion summary line."""
            downloaded = skipped = failed = 0
            sem = asyncio.Semaphore(_PULL_CONCURRENCY)

            async def _fetch(asset: dict[str, Any], target: Path) -> None:
                """Download one asset under the concurrency cap, off the event loop."""
                async with sem:
                    await clients.run(_download, asset, target)

            # Plan every asset first (duplicate/skip decisions are order-
            # dependent), then let downloads overlap under the semaphore while
            # progress lines still stream in album order.
            plans: list[tuple[str, str, Any]] = []
            seen_names: set[str] = set()
            # Inside the try: a planning error (a filesystem fault on exists()) must still cancel what started.
            try:
                for asset in assets:
                    # basename only: an Immich filename can never climb out of dest.
                    # ``Path("..").name`` is ``..``, which ``safe_name`` refuses.
                    raw_name = Path(asset["name"]).name
                    try:
                        name = safe_name(raw_name, pattern=_PULL_NAME, max_len=255, label="filename")
                    except PathRefused:
                        plans.append((raw_name or "filename", "refused", None))
                        continue
                    if len(os.fsencode(name)) > 255:
                        plans.append((name, "too_long", None))
                        continue
                    if name in seen_names:
                        # Two assets in this request share a basename: skipping would
                        # silently drop the second one, so report it as a failure
                        # (mirrors the sidecar collision handling in _caption_and_write).
                        plans.append((name, "collision", None))
                        continue
                    seen_names.add(name)
                    target = dest / name
                    if target.exists():
                        plans.append((name, "skip", None))
                    else:
                        plans.append((name, "fetch", asyncio.create_task(_fetch(asset, target))))
                for i, (name, action, task) in enumerate(plans):
                    line: dict[str, Any] = {"type": "progress", "done": i + 1, "total": total, "name": name}
                    if action == "collision":
                        failed += 1
                        line["error"] = (
                            f"filename collision: {name} was already written for another asset in this request"
                        )
                    elif action == "refused":
                        failed += 1
                        line["error"] = f"filename refused: {name} is not a single safe name"
                    elif action == "too_long":
                        failed += 1
                        line["error"] = f"filename too long: {name} exceeds 255 bytes"
                    elif action == "skip":
                        skipped += 1
                    else:
                        try:
                            await task
                            downloaded += 1
                        except Exception as exc:  # noqa: BLE001 - report per-asset, keep going
                            failed += 1
                            line["error"] = str(exc)
                    suffix = Path(name).suffix.lower()
                    if "error" not in line and suffix not in SUPPORTED_EXTS:
                        # The pull succeeds, but /caption/folder only walks
                        # SUPPORTED_EXTS — say so instead of letting the
                        # pull-then-caption workflow dead-end silently.
                        line["warning"] = (
                            f"not captionable: {suffix!r} is not a supported image type"
                            if suffix
                            else "not captionable: file has no extension"
                        )
                    yield json.dumps(line) + "\n"
                logger.info("immich_pull_done", downloaded=downloaded, skipped=skipped, failed=failed)
                yield (
                    json.dumps(
                        {
                            "type": "complete",
                            "folder": folder_rel,
                            "downloaded": downloaded,
                            "skipped": skipped,
                            "failed": failed,
                        }
                    )
                    + "\n"
                )
            finally:
                pending = [t for _, _, t in plans if t is not None]
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                clients.release()  # a download still running in its thread keeps the client open until it ends

        return _ReleasingStreamingResponse(
            _ndjson(),
            on_close=clients.release,
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/immich/caption/stream")
    async def immich_caption_stream(req: ImmichCaptionRequest) -> StreamingResponse:
        """Caption Immich album assets in memory, streaming NDJSON progress.

        Each asset is fetched via the Immich API (no disk writes) and captioned
        with the requested target profile. Streams one ``{type:"progress",
        done, total, asset_id, name, final_caption|error|skipped}`` line per asset,
        then a final ``{type:"complete", total, captioned, failed, skipped}``
        line. ``album_id`` names the album; ``library: true`` takes every image
        in the library instead, and ``since`` only those updated after it.

        When ``write_back`` is true, the caption is pushed back to Immich as
        the asset description, with the raw tags (when available) as keywords
        and the ``argus-lens`` tag that marks the description as lens's. A
        description a person wrote is never replaced unless asked (ADR 0021):
        ``write_back_mode`` is ``missing`` (only an asset with no description
        is captioned and written), ``refresh`` (the default: also one whose
        description lens wrote) or ``overwrite`` (every asset). An asset left
        alone is a ``{..., skipped: <why>}`` progress line, decided before any
        captioning. If only the write-back step fails, the progress line keeps
        ``final_caption`` alongside ``error`` (and counts as failed).

        ``write_xmp`` is rejected here (400): assets are fetched via the Immich
        API and never touch local disk, so there is no image path to place a
        sidecar next to. To get XMP sidecars for Immich assets, pull them to a
        folder first (``POST /immich/pull``) and caption that folder with
        ``POST /caption/folder`` and ``write_xmp: true``.
        """
        if req.write_xmp:
            raise HTTPException(
                status_code=400,
                detail=(
                    "write_xmp is not supported on /immich/caption/stream: Immich assets are "
                    "captioned in memory and have no local path for a sidecar. Pull the album "
                    "into a folder with POST /immich/pull, then caption it via POST /caption/folder "
                    "with write_xmp=true (or use write_back to store captions in Immich itself)."
                ),
            )
        if req.library == bool(req.album_id):
            raise HTTPException(
                status_code=400, detail="name an album_id, or set library to true for the whole library; not both"
            )
        if not req.library and req.since is not None:
            raise HTTPException(status_code=400, detail="since applies to a library run: set library to true")
        if req.library and req.asset_ids is not None:
            raise HTTPException(status_code=400, detail="asset_ids select from an album: name an album_id")
        if req.since is not None and not _is_iso_timestamp(req.since):
            # Checked here: Immich's refusal of it would come back as a 502, which a scheduler retries.
            raise HTTPException(
                status_code=400, detail="since must be an ISO 8601 timestamp, e.g. 2026-12-01T00:00:00Z"
            )
        _refuse_if_read_only(req.write_back, "Immich write-back")
        eng = await _engine_for(req.backend)
        url, api_key = _immich_config()
        source = ImmichSource(url, api_key)
        sink = ImmichSink(url, api_key) if req.write_back else None

        def _close() -> None:
            """Release the pooled Immich connections."""
            source.close()
            if sink is not None:
                sink.close()

        try:
            try:
                if req.library:
                    assets = await asyncio.to_thread(source.list_library_assets, req.since)
                else:
                    assets = await asyncio.to_thread(_immich_album_assets, source, req.album_id, req.asset_ids)
            except _IMMICH_UPSTREAM_ERRORS as exc:
                raise _immich_502(exc) from exc
        except BaseException:  # the stream has not taken the clients yet: close them on any way out
            _close()
            raise
        total = len(assets)
        logger.info(
            "immich_caption_start",
            album_id=req.album_id,
            library=req.library,
            total=total,
            write_back=req.write_back,
            write_back_mode=req.write_back_mode if req.write_back else None,
        )

        def _kept_description(ref: AssetRef) -> str | None:
            """Why a write-back must leave *ref* alone, or None when it may write (ADR 0021).

            Asked before the caption is computed, so an asset that is kept costs one read and no GPU work.
            ``overwrite`` asks Immich nothing.
            """
            if req.write_back_mode == "overwrite":
                return None
            state = source.asset_state(ref)
            if not state["description"]:
                return None
            if LENS_TAG in state["tags"]:
                return None if req.write_back_mode == "refresh" else "has a description lens wrote"
            return "has a description lens did not write"

        def _caption_one(asset: dict[str, Any]) -> dict[str, Any]:
            """Fetch, caption, and optionally write back one asset.

            Returns ``{"asset_id", "name", "final_caption"}`` on success or
            ``{"asset_id", "name", "error"}`` when fetching or captioning
            fails. A write-back failure keeps ``final_caption`` and adds
            ``error``: the caption was computed (don't discard GPU work), and
            Immich may already hold part of the write (the tags are attached
            before the description is set), so the line must not read as a no-op.
            """
            ref = AssetRef(id=asset["id"])
            if sink is not None:
                try:
                    kept = _kept_description(ref)
                except Exception as exc:  # noqa: BLE001 - never write to an asset whose description is unknown
                    return {
                        "asset_id": asset["id"],
                        "name": asset["name"],
                        "error": f"could not read the asset's description, so nothing was written: {exc}",
                    }
                if kept is not None:
                    return {"asset_id": asset["id"], "name": asset["name"], "skipped": kept}
            try:
                # Pass the original bytes (not a decoded PIL) so the engine can
                # key a replay lookup on the file's sha256 — the content id
                # cortex records on source_asset. fetch_image() is just
                # fetch_original() + a decode, so this is identical for every
                # other backend but keeps the replay backend reachable here (#47).
                data = source.fetch_original(ref)
                result = eng.caption(
                    data,
                    lease_kind=LEASE_KIND_BATCH,
                    trigger_word=req.trigger_word,
                    target_style=req.target_style,
                    target_category=req.target_category,
                    target_backend=req.target_backend,
                    checkpoint=req.checkpoint,
                    hybrid_preset=req.hybrid_preset,
                    prose_bias=req.prose_bias,
                    prose_enrichment=req.prose_enrichment,
                )
            except Exception as exc:  # noqa: BLE001 - report per-asset, keep going
                return {"asset_id": asset["id"], "name": asset["name"], "error": str(exc)}
            caption = _immich_description(result)
            outcome = {"asset_id": asset["id"], "name": asset["name"], "final_caption": caption}
            if sink is not None:
                # The read before the caption can be stale: a person can write a description while the
                # GPU run is in flight. Apply the same rule to the state immediately before the PUT.
                # ``overwrite`` still reads nothing. A failed re-read writes nothing.
                if req.write_back_mode != "overwrite":
                    try:
                        kept = _kept_description(ref)
                    except Exception as exc:  # noqa: BLE001 - never write when the fresh state is unknown
                        outcome["error"] = f"could not read the asset's description, so nothing was written: {exc}"
                        return outcome
                    if kept is not None:
                        outcome["skipped"] = kept
                        return outcome
                try:
                    # The marker tag goes on only with a description: it says "lens wrote this description".
                    marker = [LENS_TAG] if caption else []
                    sink.write(ref, keywords=[*_parse_keywords(result.raw_tags), *marker], description=caption)
                except Exception as exc:  # noqa: BLE001 - report per-asset, keep going
                    outcome["error"] = f"write_back failed (caption computed; tags may already be attached): {exc}"
            return outcome

        clients = _SharedClients(source, sink)

        async def _ndjson() -> Any:
            """Yield a progress line per asset, then a final completion summary line."""
            captioned = 0
            failed = 0
            skipped = 0
            try:
                for i, asset in enumerate(assets):
                    # Fetch + caption + write-back is blocking network/GPU work —
                    # run off the event loop so the stream flushes each line promptly.
                    outcome = await clients.run(_caption_one, asset)
                    if "error" in outcome:
                        failed += 1
                    elif "skipped" in outcome:
                        skipped += 1
                    else:
                        captioned += 1
                    yield json.dumps({"type": "progress", "done": i + 1, "total": total, **outcome}) + "\n"
                logger.info("immich_caption_done", captioned=captioned, failed=failed, skipped=skipped)
                summary = {"total": total, "captioned": captioned, "failed": failed, "skipped": skipped}
                yield json.dumps({"type": "complete", **summary}) + "\n"
            finally:
                clients.release()  # a caption still in its thread finishes its write-back before the clients close

        return _ReleasingStreamingResponse(
            _ndjson(),
            on_close=clients.release,
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
