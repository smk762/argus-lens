"""Thumbnails in Supabase Storage, for the dataset's ``asset.thumbnail_key`` column (#161).

A thumbnail is stored under the sha256 of its own bytes, the same content key ``argus_cortex.store.blob`` uses.
That makes an object immutable (a different image is a different key) and an upload safe to repeat: sending
bytes that are already there is answered with a 409, which :meth:`SupabaseThumbnailStore.put` treats as success.
Nothing is ever overwritten, so a replayed upload cannot change what a row points at.

Upload first, then write the row::

    key = store.put(thumbnail_bytes, "image/webp")
    exporter.write(result_to_rows(dataclasses.replace(asset, thumbnail_key=key), result))

so a row never names an object that is not there. An upload whose row is never written leaves an unreferenced
object, which is harmless.

The bucket is private. Only the secret (service-role) key reads or writes it; hand a browser a signed URL.

There are two classes with the same methods: :class:`SupabaseThumbnailStore` for a ``supabase.Client`` and
:class:`AsyncSupabaseThumbnailStore` for a ``supabase.AsyncClient``. Needs the ``supabase`` extra.
"""

from __future__ import annotations

import asyncio
import io
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from argus_cortex.hashing import sha256_hex
from PIL import Image, ImageOps

from argus_lens.exporters.supabase import _delay

try:
    import httpx
    from storage3.exceptions import StorageApiError
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("The Supabase thumbnail store requires: pip install argus-lens[supabase]") from exc

DEFAULT_BUCKET = "lens-thumbnails"

#: Content types the bucket accepts. The API refuses anything else with a 415.
THUMBNAIL_TYPES: tuple[str, ...] = ("image/webp", "image/jpeg", "image/png")

#: The bucket's per-object size limit. A thumbnail is far smaller; this stops a full image being stored by mistake.
MAX_THUMBNAIL_BYTES = 5 * 1024 * 1024

_KEY = re.compile(r"[0-9a-f]{64}")


def thumbnail_key(data: bytes) -> str:
    """The storage key for *data*: the sha256 hex digest of the bytes."""
    return sha256_hex(data)


_FORMAT = {"image/webp": "WEBP", "image/jpeg": "JPEG", "image/png": "PNG"}


def without_metadata(data: bytes, content_type: str) -> bytes:
    """*data* re-encoded with no EXIF, XMP, comment or other metadata, or *data* unchanged if it is not an image.

    An EXIF orientation is applied to the pixels first, so dropping the tag does not turn the thumbnail on its
    side. The colour profile and transparency are kept: they say how to draw the image, not where it was taken.

    The dataset drops location from the row. A thumbnail stored as the caller sent it can still carry the
    GPS tags of the source photo, so :meth:`SupabaseThumbnailStore.put` stores these bytes and keys them.
    Bytes Pillow cannot open are left alone: the bucket tests use a short stand-in. An image it opens but
    cannot decode (a truncated file, say) is refused with :class:`ValueError`, because its header can still
    hold the GPS tags.

    A *content_type* with no format mapping is refused with :class:`ValueError` before the bytes are
    opened. Looking it up only after a decode would raise :class:`KeyError`, which this function does
    not catch, and would still spend the decode.

    An image Pillow refuses as a decompression bomb is rejected, not stored as sent.
    :class:`~PIL.Image.DecompressionBombError` is not an :class:`OSError`, so the guard below catches
    it on its own: decoding the image would exhaust memory, and leaving the bytes unchanged would keep
    the source photo's GPS.
    """
    fmt = _FORMAT.get(content_type)
    if fmt is None:
        raise ValueError(f"Unsupported thumbnail type: {content_type!r}. Choose from: {', '.join(THUMBNAIL_TYPES)}")
    try:
        opened = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError as exc:
        raise ValueError(
            "thumbnail exceeds Pillow's pixel limit (possible decompression bomb) and was refused"
        ) from exc
    except OSError:
        return data
    try:
        with opened:
            opened.load()
            image = ImageOps.exif_transpose(opened)
            if fmt == "JPEG" and image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            # Pillow's writers copy some of ``info`` into the file (the JPEG comment, for one).
            image.info = {k: v for k, v in image.info.items() if k in ("icc_profile", "transparency")}
            out = io.BytesIO()
            image.save(out, format=fmt)
            return out.getvalue()
    except (OSError, SyntaxError) as exc:
        raise ValueError("thumbnail could not be decoded, so its metadata cannot be stripped") from exc


def _checked_key(key: str) -> str:
    """*key* if it is a sha256 hex digest; a store only ever reads the objects it could have written."""
    if not _KEY.fullmatch(key):
        raise ValueError(f"Not a thumbnail key (a sha256 hex digest): {key!r}")
    return key


def _checked_type(content_type: str) -> str:
    """*content_type* if the bucket accepts it. Checked here so a wrong type costs no request."""
    if content_type not in THUMBNAIL_TYPES:
        raise ValueError(f"Unsupported thumbnail type: {content_type!r}. Choose from: {', '.join(THUMBNAIL_TYPES)}")
    return content_type


def _already_there(error: StorageApiError) -> bool:
    """Whether *error* is the API's 409 for a bucket or object that already exists."""
    return str(error.status) == "409"


def _bucket_options() -> dict[str, Any]:
    """The settings a new thumbnail bucket is created with."""
    return {"public": False, "file_size_limit": MAX_THUMBNAIL_BYTES, "allowed_mime_types": list(THUMBNAIL_TYPES)}


class SupabaseThumbnailStore:
    """Store and fetch thumbnails by content key through a synchronous ``supabase.Client``.

    *client* must hold the secret (service-role) key. A request that fails in transport is sent again, up to
    *attempts* times in all, waiting *base_delay* seconds doubled each time. An error the API returns (a refused
    type, an object too large) is never retried.
    """

    def __init__(
        self,
        client: Any,
        *,
        bucket: str = DEFAULT_BUCKET,
        attempts: int = 3,
        base_delay: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be >= 1")
        self._client = client
        self.bucket = bucket
        self._attempts = attempts
        self._base_delay = base_delay
        self._sleep = sleep

    def _send(self, call: Callable[[], Any]) -> Any:
        """Run *call*, replaying it after a transport failure."""
        for attempt in range(self._attempts):
            try:
                return call()
            except httpx.TransportError:
                if attempt == self._attempts - 1:
                    raise
                self._sleep(_delay(attempt, self._base_delay))
        raise AssertionError("unreachable")  # pragma: no cover

    def ensure_bucket(self) -> None:
        """Create the private bucket if it is missing. An existing bucket is left as it is, settings included."""
        try:
            self._send(lambda: self._client.storage.create_bucket(self.bucket, options=_bucket_options()))
        except StorageApiError as error:
            if not _already_there(error):
                raise

    def put(self, data: bytes, content_type: str = "image/webp") -> str:
        """Store *data* and return its key. Bytes that are already stored are left alone.

        The stored bytes are re-encoded without metadata, and the key is the sha256 of those bytes.
        """
        content_type = _checked_type(content_type)
        data = without_metadata(data, content_type)
        key = thumbnail_key(data)
        files = self._client.storage.from_(self.bucket)
        try:
            self._send(lambda: files.upload(key, data, {"content-type": content_type}))
        except StorageApiError as error:
            if not _already_there(error):
                raise
        return key

    def get(self, key: str) -> bytes:
        """The bytes stored under *key*. A missing object raises the client's ``StorageApiError`` (status 404)."""
        files = self._client.storage.from_(self.bucket)
        return self._send(lambda: files.download(_checked_key(key)))

    def exists(self, key: str) -> bool:
        """Whether an object is stored under *key*."""
        files = self._client.storage.from_(self.bucket)
        return self._send(lambda: files.exists(_checked_key(key)))


class AsyncSupabaseThumbnailStore:
    """:class:`SupabaseThumbnailStore` for a ``supabase.AsyncClient``: the same requests, awaited."""

    def __init__(
        self,
        client: Any,
        *,
        bucket: str = DEFAULT_BUCKET,
        attempts: int = 3,
        base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be >= 1")
        self._client = client
        self.bucket = bucket
        self._attempts = attempts
        self._base_delay = base_delay
        self._sleep = sleep

    async def _send(self, call: Callable[[], Awaitable[Any]]) -> Any:
        """Await *call*, replaying it after a transport failure."""
        for attempt in range(self._attempts):
            try:
                return await call()
            except httpx.TransportError:
                if attempt == self._attempts - 1:
                    raise
                await self._sleep(_delay(attempt, self._base_delay))
        raise AssertionError("unreachable")  # pragma: no cover

    async def ensure_bucket(self) -> None:
        """Create the private bucket if it is missing. An existing bucket is left as it is, settings included."""
        try:
            await self._send(lambda: self._client.storage.create_bucket(self.bucket, options=_bucket_options()))
        except StorageApiError as error:
            if not _already_there(error):
                raise

    async def put(self, data: bytes, content_type: str = "image/webp") -> str:
        """Store *data* and return its key. Bytes that are already stored are left alone.

        The stored bytes are re-encoded without metadata, and the key is the sha256 of those bytes.
        """
        content_type = _checked_type(content_type)
        data = without_metadata(data, content_type)
        key = thumbnail_key(data)
        files = self._client.storage.from_(self.bucket)
        try:
            await self._send(lambda: files.upload(key, data, {"content-type": content_type}))
        except StorageApiError as error:
            if not _already_there(error):
                raise
        return key

    async def get(self, key: str) -> bytes:
        """The bytes stored under *key*. A missing object raises the client's ``StorageApiError`` (status 404)."""
        files = self._client.storage.from_(self.bucket)
        return await self._send(lambda: files.download(_checked_key(key)))

    async def exists(self, key: str) -> bool:
        """Whether an object is stored under *key*."""
        files = self._client.storage.from_(self.bucket)
        return await self._send(lambda: files.exists(_checked_key(key)))
