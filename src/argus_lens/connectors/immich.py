"""Immich connector (issues #7, #29).

Immich is strong at CLIP search + faces but weak at descriptive keywords /
captions -- the gap Argus Lens fills. Immich has no in-process ML plugin hook,
so this runs as a companion service: pull assets via the API, tag them, and
push keywords/description back (or fall back to ``XmpSink``).
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import httpx
import structlog
from argus_cortex.net import PLAIN_HTTP_KEY_HOSTS_VAR, plaintext_credential_host
from PIL import Image

from argus_lens.connectors.base import AssetRef
from argus_lens.declared import IMMICH_MAX_ORIGINAL_BYTES

logger = structlog.get_logger(__name__)

DEFAULT_TIMEOUT = 30.0
DEFAULT_PAGE_SIZE = 250  # Immich's server-side default for /api/search/metadata
MAX_REDIRECTS = 5
# A batch run holds one original per in-flight fetch. This bounds that buffer (same order as the upload and
# URL-fetch caps). Override with IMMICH_MAX_ORIGINAL_BYTES for larger legitimate originals.
DEFAULT_MAX_ORIGINAL_BYTES = 50 * 1024 * 1024
_READ_CHUNK = 64 * 1024
# The Immich tag lens attaches to every asset it writes a description to. It is how a later run tells its own
# caption from one a person wrote, and how a person filters lens's captions in Immich.
LENS_TAG = "argus-lens"


class AlbumListingMismatch(ValueError):
    """Immich answered an album's asset listing with more assets than the album holds."""


class OriginalTooLarge(ValueError):
    """An Immich original is larger than the configured download cap."""


def _max_original_bytes() -> int:
    """The original-download cap: ``IMMICH_MAX_ORIGINAL_BYTES``, else :data:`DEFAULT_MAX_ORIGINAL_BYTES`."""
    raw = IMMICH_MAX_ORIGINAL_BYTES.get() or ""
    if not raw:
        return DEFAULT_MAX_ORIGINAL_BYTES
    try:
        limit = int(raw)
    except ValueError as exc:
        raise ValueError(f"IMMICH_MAX_ORIGINAL_BYTES must be a positive integer, got {raw!r}") from exc
    if limit <= 0:
        raise ValueError(f"IMMICH_MAX_ORIGINAL_BYTES must be a positive integer, got {raw!r}")
    return limit


def _read_capped(resp: httpx.Response, limit: int, asset_id: str) -> bytes:
    """Stream *resp*'s body and stop once it exceeds *limit* bytes.

    A declared ``Content-Length`` over the cap is refused before any body bytes
    are kept. A missing or understated length is still enforced while reading,
    so a chunked or lying body cannot grow without bound. The read size is at
    most one chunk past the cap; the overflow is not retained.
    """
    raw_length = resp.headers.get("content-length")
    if raw_length is not None and raw_length.strip():
        try:
            announced = int(raw_length)
        except ValueError:
            announced = None
        if announced is not None and announced > limit:
            raise OriginalTooLarge(f"asset {asset_id!r} original is {announced} bytes, over the {limit} byte limit")
    parts: list[bytes] = []
    total = 0
    # Chunk no larger than the cap, so a small limit still stops before the next transport read fills a big buffer.
    for chunk in resp.iter_bytes(chunk_size=min(_READ_CHUNK, limit)):
        if total + len(chunk) > limit:
            raise OriginalTooLarge(f"asset {asset_id!r} original exceeds the {limit} byte limit")
        parts.append(chunk)
        total += len(chunk)
    return b"".join(parts)


class _ImmichClient:
    """Shared base: holds connection details, auth header, and a pooled HTTP client."""

    def __init__(self, base_url: str, api_key: str, *, timeout: float = DEFAULT_TIMEOUT) -> None:
        """Store server URL (trailing slash stripped), API key, and request timeout."""
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._client: httpx.Client | None = None

    @property
    def _http(self) -> httpx.Client:
        """Lazily-created pooled client shared by every request this instance makes.

        One-shot ``httpx.get``/``httpx.put`` calls open a fresh TCP+TLS
        connection each time; the per-asset loops (album pulls, batch
        write-back) would pay that handshake once per asset.
        """
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

    def close(self) -> None:
        """Close the pooled HTTP connection (safe to call repeatedly or when unused)."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def _headers(self, *, accept: str = "application/json") -> dict[str, str]:
        """Auth headers. *accept* is overridable since binary endpoints (e.g.
        ``/original``) should not request a JSON response."""
        headers: dict[str, str] = {"Accept": accept}
        if self._api_key:
            if plaintext := plaintext_credential_host(self._base_url):
                logger.warning(
                    "immich_api_key_refused_plaintext_http",
                    host=plaintext,
                    allow_var=PLAIN_HTTP_KEY_HOSTS_VAR,
                )
            else:
                headers["x-api-key"] = self._api_key
        return headers

    def _url(self, path: str) -> str:
        """Join *path* onto the server base URL."""
        return f"{self._base_url}/{path.lstrip('/')}"

    def _asset_path(self, asset_id: str, suffix: str = "") -> str:
        """Build an ``/api/assets/<id>`` path with the id percent-encoded."""
        return f"/api/assets/{quote(asset_id, safe='')}{suffix}"


class ImmichSource(_ImmichClient):
    """Lists and fetches assets from an Immich server."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> None:
        """Store connection details plus the page size used by :meth:`list_assets`."""
        super().__init__(base_url, api_key, timeout=timeout)
        self._page_size = page_size

    def list_assets(self, since: str | None = None) -> Iterator[AssetRef]:
        """Yield every image asset, paging through ``POST /api/search/metadata``.

        Args:
            since: ISO 8601 timestamp; when given, only assets updated after it
                are listed (maps to Immich's ``updatedAfter``), which makes
                repeated runs an incremental change feed.
        """
        page: int | None = 1
        while page is not None:
            payload: dict[str, Any] = {"page": page, "size": self._page_size, "type": "IMAGE"}
            if since is not None:
                payload["updatedAfter"] = since
            resp = self._http.post(
                self._url("/api/search/metadata"),
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            assets = resp.json()["assets"]
            for item in assets["items"]:
                # `originalPath` is a path on the *Immich server*, not this
                # machine, so it goes in `uri` context via the API URL instead
                # of `path` (which sinks like XmpSink treat as local).
                yield AssetRef(id=item["id"], uri=self._url(self._asset_path(item["id"], "/original")))
            next_page = assets.get("nextPage")
            page = int(next_page) if next_page else None

    def list_albums(self) -> list[dict[str, Any]]:
        """List albums via ``GET /api/albums``.

        Returns one ``{"id", "name", "asset_count"}`` dict per album, mapping
        Immich's ``albumName``/``assetCount`` fields to snake_case.
        """
        resp = self._http.get(self._url("/api/albums"), headers=self._headers())
        resp.raise_for_status()
        return [
            {
                "id": album["id"],
                "name": album.get("albumName", ""),
                "asset_count": int(album.get("assetCount") or 0),
            }
            for album in resp.json()
        ]

    def list_album_assets(self, album_id: str) -> list[dict[str, Any]]:
        """List an album's image assets.

        Returns one ``{"id", "name"}`` dict per image asset (``name`` is
        Immich's ``originalFileName``); non-image assets (videos) are skipped.

        Immich 2 lists them in ``GET /api/albums/{id}``. Immich 3 dropped
        ``assets`` from that answer, so there they are read by searching for
        the album (:meth:`_search_album_assets`). That search is bounded by
        ``assetCount``; a missing or null count raises ``KeyError`` rather
        than being read as an empty album.
        """
        resp = self._http.get(
            self._url(f"/api/albums/{quote(album_id, safe='')}"),
            headers=self._headers(),
        )
        resp.raise_for_status()
        album = resp.json()
        assets = album.get("assets")
        if assets is None:
            # Coercing a missing count to 0 skips the search and returns [], so a caption run processes nothing
            # and reports success, and the bound that refuses an unbounded search never runs.
            if album.get("assetCount") is None:
                raise KeyError(
                    f"album {album_id!r} has no assetCount; refusing to treat a missing count as an empty album"
                )
            assets = self._search_album_assets(album_id, int(album["assetCount"]))
        return [
            {"id": asset["id"], "name": asset.get("originalFileName") or asset["id"]}
            for asset in assets
            if asset.get("type", "IMAGE") == "IMAGE"
        ]

    def _search_album_assets(self, album_id: str, asset_count: int) -> list[dict[str, Any]]:
        """Every asset of *album_id* through ``POST /api/search/metadata`` with ``albumIds``, all pages.

        Immich ignores a search field it doesn't know, so a server that
        dropped or renamed ``albumIds`` would answer with the whole library,
        and a caption run would then write to every asset in it. More assets
        than the album's own *asset_count* is therefore refused
        (:class:`AlbumListingMismatch`), never returned.
        """
        assets: list[dict[str, Any]] = []
        page: int | None = 1
        while page is not None and asset_count:
            resp = self._http.post(
                self._url("/api/search/metadata"),
                headers=self._headers(),
                json={"albumIds": [album_id], "page": page, "size": self._page_size},
            )
            resp.raise_for_status()
            found = resp.json()["assets"]
            assets.extend(found["items"])
            if len(assets) > asset_count:
                raise AlbumListingMismatch(
                    f"Immich returned more than the {asset_count} assets album {album_id!r} holds: "
                    "the search is not limited to the album"
                )
            next_page = found.get("nextPage")
            page = int(next_page) if next_page else None
        return assets

    def list_library_assets(self, since: str | None = None) -> list[dict[str, Any]]:
        """Every image asset of the library as ``{"id", "name"}``, through ``POST /api/search/metadata``.

        *since* (ISO 8601) keeps only assets updated after it (Immich's
        ``updatedAfter``), so a scheduled run lists what arrived since the last
        one.
        """
        assets: list[dict[str, Any]] = []
        page: int | None = 1
        while page is not None:
            payload: dict[str, Any] = {"page": page, "size": self._page_size, "type": "IMAGE"}
            if since is not None:
                payload["updatedAfter"] = since
            resp = self._http.post(self._url("/api/search/metadata"), headers=self._headers(), json=payload)
            resp.raise_for_status()
            found = resp.json()["assets"]
            assets.extend(
                {"id": item["id"], "name": item.get("originalFileName") or item["id"]}
                for item in found["items"]
                if item.get("type", "IMAGE") == "IMAGE"
            )
            next_page = found.get("nextPage")
            page = int(next_page) if next_page else None
        return assets

    def asset_state(self, ref: AssetRef) -> dict[str, Any]:
        """What Immich holds for *ref* now: ``{"description": str, "tags": [str, ...]}``, via ``GET /api/assets/{id}``.

        ``tags`` are the tags' full values (``parent/child`` for a nested
        one). An answer without ``exifInfo`` raises ``KeyError``: "no
        description" must be something Immich said, never a field that went
        missing, because a write-back overwrites on that answer.
        """
        resp = self._http.get(self._url(self._asset_path(ref.id)), headers=self._headers())
        resp.raise_for_status()
        asset = resp.json()
        description = asset["exifInfo"].get("description") or ""
        tags = [tag.get("value") or tag.get("name") or "" for tag in asset.get("tags") or []]
        return {"description": description.strip(), "tags": tags}

    def fetch_original(self, ref: AssetRef) -> bytes:
        """Download the asset's original file bytes from Immich (no decoding).

        Redirects (e.g. to object storage behind a proxy) are followed by hand:
        httpx strips only ``Authorization`` on a cross-origin hop and would
        forward the custom ``x-api-key`` header, so the key is sent only while
        the target keeps the base URL's scheme, host and port.

        The body is streamed and refused (:class:`OriginalTooLarge`) once it
        exceeds the configured maximum (:func:`_max_original_bytes`), so one
        huge original — or a misbehaving redirect target — cannot exhaust
        memory in a batch run.
        """
        base = httpx.URL(self._base_url)
        url = httpx.URL(self._url(self._asset_path(ref.id, "/original")))
        headers = self._headers(accept="*/*")
        limit = _max_original_bytes()
        for _ in range(MAX_REDIRECTS + 1):
            with self._http.stream("GET", url, headers=headers, follow_redirects=False) as resp:
                if resp.is_redirect:
                    url = url.join(resp.headers["location"])
                    if (url.scheme, url.host, url.port) != (base.scheme, base.host, base.port):
                        headers = {"Accept": "*/*"}
                    continue
                resp.raise_for_status()
                return _read_capped(resp, limit, ref.id)
        raise httpx.TooManyRedirects(f"more than {MAX_REDIRECTS} redirects fetching asset {ref.id!r}")

    def fetch_image(self, ref: AssetRef) -> Image.Image:
        """Download the asset's original file from Immich and decode it as RGB."""
        data = self.fetch_original(ref)
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("RGB")


class ImmichSink(_ImmichClient):
    """Writes keywords/description back to Immich."""

    def write(self, ref: AssetRef, *, keywords: list[str], description: str = "") -> None:
        """Push *keywords* and *description* to the Immich asset *ref*.

        Keywords are upserted via ``PUT /api/tags`` (idempotent; existing tags
        are reused) and attached with ``PUT /api/tags/assets``. The description
        is set via ``PUT /api/assets/{id}``.

        The tag is attached before the description. A failed tag write then leaves
        the old description in place: a description written first, with no
        ``argus-lens`` tag, would be treated as a person's on the next ``refresh``
        and never replaced. A description is never written without that marker:
        when *keywords* is empty the marker is still upserted and attached first.

        Empty values are skipped rather than written, so an empty *description*
        never clobbers one already set in Immich.
        """
        tags = list(keywords)
        if description and LENS_TAG not in tags:
            tags.append(LENS_TAG)
        if tags:
            resp = self._http.put(
                self._url("/api/tags"),
                headers=self._headers(),
                json={"tags": tags},
            )
            resp.raise_for_status()
            tag_ids = [tag["id"] for tag in resp.json()]

            resp = self._http.put(
                self._url("/api/tags/assets"),
                headers=self._headers(),
                json={"tagIds": tag_ids, "assetIds": [ref.id]},
            )
            resp.raise_for_status()

        if description:
            resp = self._http.put(
                self._url(self._asset_path(ref.id)),
                headers=self._headers(),
                json={"description": description},
            )
            resp.raise_for_status()
