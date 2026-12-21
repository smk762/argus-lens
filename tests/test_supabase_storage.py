"""The Supabase thumbnail store, sync and async (#161).

Keys, argument checks and the retry logic are tested everywhere, against a fake client. The rest needs the local
Supabase stack (``make supabase-start``) and skips without it; see ``test_supabase_export`` for the variables.
One more is optional:

    LENS_TEST_LIGHTBOX_DATA   a baked argus-lightbox fixture directory (``index.json`` and its thumbnails)

The stack tests use their own bucket and delete it afterwards, with the asset rows that point into it; other rows on
the stack are left alone.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import pytest

from argus_lens.exporters.dataset import ExportAsset, result_to_rows
from argus_lens.types import CaptionResult
from tests.test_dataset_export import _dataset

pytest.importorskip("supabase", reason="the supabase extra is not installed")
import httpx  # noqa: E402
from storage3.exceptions import StorageApiError  # noqa: E402

from argus_lens.exporters.supabase_storage import (  # noqa: E402
    MAX_THUMBNAIL_BYTES,
    AsyncSupabaseThumbnailStore,
    SupabaseThumbnailStore,
    thumbnail_key,
    without_metadata,
)
from tests.test_supabase_export import (  # noqa: E402
    ANON_KEY,
    FLAVOURS,
    URL,
    _DropFirstResponse,
    _Exporter,
    _make,
    _no_sleep_async,
    needs_stack,
)

BUCKET = "lens-thumbnails-test"
THUMB = b"RIFF\x00\x00\x00\x00WEBPVP8 " + bytes(range(256))
OTHER = b"\x89PNG\r\n\x1a\n" + bytes(range(255, -1, -1))


class _Store:
    """One interface over both stores: async calls run to completion on the exporter's loop."""

    def __init__(self, exporter: _Exporter, client: Any, **kwargs: Any) -> None:
        self.exporter, self.client = exporter, client
        if exporter.flavour == "async":
            kwargs.setdefault("sleep", _no_sleep_async)
            self._store: Any = AsyncSupabaseThumbnailStore(client, **kwargs)
        else:
            kwargs.setdefault("sleep", lambda _s: None)
            self._store = SupabaseThumbnailStore(client, **kwargs)

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._store, name)
        return lambda *args, **kwargs: self.exporter.run(method(*args, **kwargs))


# --- everywhere ---


def test_put_drops_gps_from_a_geotagged_thumbnail() -> None:
    """A JPEG thumbnail can carry the source photo's GPS. The store re-encodes it before the key and the upload."""
    from PIL import Image
    from PIL.ExifTags import GPS

    raw = io.BytesIO()
    image = Image.new("RGB", (8, 8), "red")
    exif = image.getexif()
    exif[0x8825] = {GPS.GPSLatitude: (51, 30, 0), GPS.GPSLatitudeRef: "N"}
    image.save(raw, format="JPEG", exif=exif)
    tagged = raw.getvalue()
    assert b"GPS" in tagged or Image.open(io.BytesIO(tagged)).getexif().get(0x8825)

    store, storage = _fake("sync")
    key = store.put(tagged, "image/jpeg")
    assert key == thumbnail_key(storage.uploaded)
    assert not Image.open(io.BytesIO(storage.uploaded)).getexif().get(0x8825)
    assert storage.uploaded != tagged


def test_a_decompression_bomb_is_refused_before_upload() -> None:
    """Pillow's bomb error is not an OSError. An oversized thumbnail is refused, not stored with its GPS."""
    from PIL import Image
    from PIL.ExifTags import GPS

    raw = io.BytesIO()
    image = Image.new("RGB", (8, 8), "red")
    exif = image.getexif()
    exif[0x8825] = {GPS.GPSLatitude: (51, 30, 0), GPS.GPSLatitudeRef: "N"}
    image.save(raw, format="JPEG", exif=exif)
    tagged = raw.getvalue()

    store, storage = _fake("sync")
    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = 1
    try:
        with pytest.raises(ValueError, match="decompression bomb"):
            store.put(tagged, "image/jpeg")
    finally:
        Image.MAX_IMAGE_PIXELS = previous
    assert storage.sent == []
    assert storage.uploaded == b""


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_stripped_thumbnail_is_upright_and_carries_no_metadata(fmt: str) -> None:
    """The orientation tag is applied to the pixels before it is dropped, and a comment does not survive."""
    from PIL import Image

    raw = io.BytesIO()
    image = Image.new("RGB", (40, 20), "red")
    exif = image.getexif()
    exif[0x0112] = 6  # rotate 90 degrees to view
    image.save(raw, format=fmt, exif=exif, comment=b"home address")
    stored = without_metadata(raw.getvalue(), f"image/{fmt.lower()}")
    with Image.open(io.BytesIO(stored)) as out:
        assert out.size == (20, 40)
        assert not out.getexif()
        assert "comment" not in out.info


def test_a_truncated_thumbnail_is_refused_not_stored_with_its_tags() -> None:
    """An image Pillow identifies but cannot decode may still hold GPS tags in its header."""
    from PIL import Image

    raw = io.BytesIO()
    Image.effect_noise((200, 200), 90).save(raw, format="JPEG")
    with pytest.raises(ValueError, match="could not be decoded"):
        without_metadata(raw.getvalue()[: len(raw.getvalue()) // 2], "image/jpeg")


def test_unmapped_content_type_is_refused_before_decode() -> None:
    """A content type missing from the format map is a ValueError, not a KeyError after the image is decoded."""
    from PIL import Image

    raw = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(raw, format="PNG")
    data = raw.getvalue()
    opened = Image.open

    def _opened(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("decoded an unsupported thumbnail type")

    Image.open = _opened  # type: ignore[method-assign]
    try:
        for content_type in ("image/gif", "image/tiff", "image/PNG"):
            with pytest.raises(ValueError, match="Unsupported thumbnail type"):
                without_metadata(data, content_type)
    finally:
        Image.open = opened  # type: ignore[method-assign]


def test_key_is_the_sha256_of_the_bytes() -> None:
    """The key is the content hash, as in cortex's blob store, so equal bytes share one object."""
    assert thumbnail_key(THUMB) == hashlib.sha256(THUMB).hexdigest()
    assert thumbnail_key(THUMB) != thumbnail_key(OTHER)


class _FakeFiles:
    """Stands in for a bucket's file API: fails in transport, then answers with *error* or succeeds."""

    def __init__(self, storage: _FakeStorage) -> None:
        self.storage = storage

    def _call(self, name: str, *args: Any) -> Any:
        self.storage.sent.append((name, *args[:1]))
        if name == "upload" and len(args) > 1:
            self.storage.uploaded = args[1]
        if len(self.storage.sent) <= self.storage.fail:
            raise httpx.ReadTimeout("the response never arrived")
        if self.storage.error:
            raise self.storage.error
        return b"bytes" if name == "download" else True

    def __getattr__(self, name: str) -> Any:
        if not self.storage.is_async:
            return lambda *args, **kwargs: self._call(name, *args)

        async def _send(*args: Any, **kwargs: Any) -> Any:
            return self._call(name, *args)

        return _send


class _FakeStorage:
    """Stands in for ``client.storage``; ``client.storage`` on the fake client is this object."""

    def __init__(self, *, is_async: bool, fail: int = 0, error: Exception | None = None) -> None:
        self.is_async, self.fail, self.error = is_async, fail, error
        self.sent: list[tuple[Any, ...]] = []
        self.uploaded = b""
        self.storage = self

    def from_(self, bucket: str) -> _FakeFiles:
        """The file API of *bucket*."""
        assert bucket == BUCKET
        return _FakeFiles(self)

    def create_bucket(self, bucket: str, options: dict[str, Any]) -> Any:
        """Record a bucket creation."""
        assert options["public"] is False and options["file_size_limit"] == MAX_THUMBNAIL_BYTES
        return _FakeFiles(self).create_bucket(bucket)


def _fake(flavour: str, **kwargs: Any) -> tuple[_Store, _FakeStorage]:
    """A store of *flavour* over a fake client."""
    storage = _FakeStorage(is_async=flavour == "async", **kwargs)
    return _Store(_Exporter(flavour, None), storage, bucket=BUCKET, attempts=3), storage


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_a_transport_failure_is_replayed_and_then_gives_up(flavour: str) -> None:
    """An upload is sent again after a transport failure, up to ``attempts`` sends; then the error surfaces."""
    store, storage = _fake(flavour, fail=2)
    assert store.put(THUMB) == thumbnail_key(THUMB)
    assert storage.sent == [("upload", thumbnail_key(THUMB))] * 3

    store, storage = _fake(flavour, fail=3)
    with pytest.raises(httpx.ReadTimeout):
        store.put(THUMB)
    assert len(storage.sent) == 3


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_already_stored_is_success_and_any_other_api_error_is_final(flavour: str) -> None:
    """A 409 means the bytes (or the bucket) are there. Anything else the API says is raised, not retried."""
    store, storage = _fake(flavour, error=StorageApiError("The resource already exists", "Duplicate", 409))
    assert store.put(THUMB) == thumbnail_key(THUMB)
    store.ensure_bucket()
    assert [call[0] for call in storage.sent] == ["upload", "create_bucket"]

    for call in (lambda s: s.put(THUMB), lambda s: s.ensure_bucket(), lambda s: s.get(thumbnail_key(THUMB))):
        store, storage = _fake(flavour, error=StorageApiError("Payload too large", "Payload too large", "413"))
        with pytest.raises(StorageApiError):
            call(store)
        assert len(storage.sent) == 1


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_a_bad_type_or_key_never_reaches_the_api(flavour: str) -> None:
    """A type the bucket refuses, or a key that is not a content hash, is a mistake caught before any request."""
    store, storage = _fake(flavour)
    with pytest.raises(ValueError, match="Unsupported thumbnail type"):
        store.put(THUMB, "text/plain")
    for key in ("", "../other-bucket/secret", thumbnail_key(THUMB).upper(), thumbnail_key(THUMB) + "/x"):
        with pytest.raises(ValueError, match="Not a thumbnail key"):
            store.get(key)
        with pytest.raises(ValueError, match="Not a thumbnail key"):
            store.exists(key)
    assert storage.sent == []
    with pytest.raises(ValueError, match="attempts"):
        SupabaseThumbnailStore(object(), attempts=0)
    with pytest.raises(ValueError, match="attempts"):
        AsyncSupabaseThumbnailStore(object(), attempts=0)


# --- the local stack ---


def _open(flavour: str, transport: Any = None) -> _Store:
    """A store of *flavour* on the local stack's test bucket, optionally through a custom transport."""
    exporter = _make(flavour, transport)
    return _Store(exporter, exporter._exporter._client, bucket=BUCKET)


def _remove_bucket(store: _Store) -> list[str]:
    """Delete the test bucket and everything in it, if it exists; return the top-level keys it held.

    The listing is paged (one ``list()`` returns a page, 100 entries by default), and ``empty_bucket`` removes every
    object, nested ones included, before the bucket is deleted: a bucket left non-empty can't be deleted, and the
    next run would start on stale objects.
    """
    storage = store.client.storage
    names: list[str] = []
    try:
        offset, page_size = 0, 1000
        while True:
            page = store.exporter.run(storage.from_(BUCKET).list(None, {"limit": page_size, "offset": offset}))
            names += [item["name"] for item in page if item.get("id")]  # a folder entry has no id
            offset += len(page)
            if len(page) < page_size:
                break
        store.exporter.run(storage.empty_bucket(BUCKET))
        store.exporter.run(storage.delete_bucket(BUCKET))
    except StorageApiError as error:
        if str(error.status) != "404":
            raise
    return names


def _remove_own_assets(store: _Store, keys: list[str]) -> None:
    """Delete only the asset rows whose thumbnail is one of *keys* (this test bucket's), not the rest of the table.

    The bucket is this module's alone, so a row pointing into it was written here; captions and their children go
    with it (ON DELETE CASCADE). Anything else on the stack, a developer's data or another run's, is left alone.
    """
    if keys:
        table = store.client.schema("lens").table("asset")
        store.exporter.run(table.delete(returning="minimal").in_("thumbnail_key", keys).execute())


def _own(rows: list[dict[str, Any]], shas: Any) -> list[dict[str, Any]]:
    """The rows of *rows* for the assets in *shas*: the table may hold other data."""
    return [row for row in rows if row["sha256"] in shas]


@pytest.fixture(params=FLAVOURS)
def store(request):
    """A store of each flavour on a fresh bucket in the local stack; the bucket and its rows are removed afterwards."""
    opened = _open(request.param)
    _remove_own_assets(opened, _remove_bucket(opened))  # a run that died before its teardown
    opened.ensure_bucket()
    yield opened
    _remove_own_assets(opened, _remove_bucket(opened))
    opened.exporter.close()


@needs_stack
def test_teardown_removes_a_bucket_with_nested_objects(store) -> None:
    """A nested object (a folder entry in the top-level listing) doesn't stop the teardown deleting the bucket."""
    key = store.put(THUMB)
    files = store.client.storage.from_(BUCKET)
    store.exporter.run(files.upload("nested/dir/x.jpg", THUMB, {"content-type": "image/jpeg"}))
    assert key in _remove_bucket(store)
    with pytest.raises(StorageApiError) as caught:
        store.exporter.run(store.client.storage.get_bucket(BUCKET))
    assert str(caught.value.status) in ("400", "404")  # gone
    store.ensure_bucket()  # the fixture's own teardown expects a bucket


@needs_stack
def test_stack_put_get_and_exists(store) -> None:
    """Bytes go in under their hash and come back unchanged; a key never stored is absent."""
    key = store.put(THUMB)
    assert key == thumbnail_key(THUMB)
    assert store.get(key) == THUMB and store.exists(key)
    assert store.put(OTHER, "image/png") == thumbnail_key(OTHER) != key
    assert not store.exists("0" * 64)
    with pytest.raises(StorageApiError) as caught:
        store.get("0" * 64)
    assert str(caught.value.status) == "404"
    store.ensure_bucket()  # a second call leaves the bucket and its objects alone
    assert store.get(key) == THUMB


@needs_stack
def test_stack_replayed_and_repeated_uploads_leave_one_object(store) -> None:
    """Every upload is delivered and its response lost, then replayed: still one object per thumbnail."""
    transport = _DropFirstResponse()
    flaky = _open(store.exporter.flavour, transport)
    flaky.ensure_bucket()  # the replayed create is answered "already exists"
    assert flaky.put(THUMB) == thumbnail_key(THUMB)
    assert flaky.put(THUMB) == thumbnail_key(THUMB)  # and a plain repeat, itself dropped and replayed
    assert transport.dropped == 3  # the bucket creation and both uploads
    listed = store.exporter.run(store.client.storage.from_(BUCKET).list())
    assert [item["name"] for item in listed] == [thumbnail_key(THUMB)]
    assert store.get(thumbnail_key(THUMB)) == THUMB
    flaky.exporter.close()


@needs_stack
def test_stack_bucket_refuses_what_the_store_would_not_send(store) -> None:
    """The bucket itself enforces the type list and the size limit, whatever client writes to it."""
    files = store.client.storage.from_(BUCKET)
    with pytest.raises(StorageApiError) as caught:
        store.exporter.run(files.upload("a" * 64, THUMB, {"content-type": "text/plain"}))
    assert str(caught.value.status) == "415"
    with pytest.raises(StorageApiError) as caught:
        store.put(b"0" * (MAX_THUMBNAIL_BYTES + 1))
    assert str(caught.value.status) == "413"


@needs_stack
def test_stack_bucket_is_closed_to_the_publishable_key(store) -> None:
    """The bucket is private: the publishable key neither reads nor writes it."""
    import supabase

    if not ANON_KEY:
        pytest.skip("set LENS_TEST_SUPABASE_ANON_KEY (the local stack's publishable key)")
    key = store.put(THUMB)
    outsider = SupabaseThumbnailStore(supabase.create_client(URL, ANON_KEY), bucket=BUCKET)
    with pytest.raises(StorageApiError):
        outsider.get(key)
    with pytest.raises(StorageApiError) as caught:
        outsider.put(OTHER)
    assert str(caught.value.status) == "403"
    assert not store.exists(thumbnail_key(OTHER))
    # In the async client get_public_url is a coroutine, though it only builds a string.
    public_url = store.exporter.run(store.client.storage.from_(BUCKET).get_public_url(key))
    assert httpx.get(public_url).status_code >= 400


@needs_stack
def test_stack_asset_rows_reference_stored_thumbnails(store) -> None:
    """Upload, then write the row with the key: every asset row's key fetches that asset's thumbnail."""
    thumbs = {asset.sha256: f"thumbnail of {asset.name}".encode() for asset, _ in _dataset()}
    rows = []
    for asset, result in _dataset():
        key = store.put(thumbs[asset.sha256])
        rows.append(result_to_rows(dataclasses.replace(asset, thumbnail_key=key), result))
    store.exporter.write_many(rows)
    assets = _own(store.exporter.read_rows("asset"), thumbs)
    assert len(assets) == len(thumbs)
    for row in assets:
        assert row["thumbnail_key"] == thumbnail_key(thumbs[row["sha256"]])
        assert store.get(row["thumbnail_key"]) == thumbs[row["sha256"]]


LIGHTBOX = os.environ.get("LENS_TEST_LIGHTBOX_DATA")


@needs_stack
@pytest.mark.skipif(not LIGHTBOX, reason="set LENS_TEST_LIGHTBOX_DATA (an argus-lightbox data directory)")
def test_stack_lightbox_fixture_round_trips_with_its_thumbnails(store) -> None:
    """The public Lightbox fixture: every photo's caption and thumbnail go in and come back the same."""
    data = Path(LIGHTBOX)
    photos = json.loads((data / "index.json").read_text())["photos"]
    assert photos
    rows, results, thumbs = [], {}, {}
    for photo in photos:
        caption, explain = photo["caption"], photo.get("explain") or {}
        thumbs[photo["sha256"]] = (data / photo["thumb"]).read_bytes()
        asset = ExportAsset(
            sha256=photo["sha256"], name=photo["id"], width=photo["width"], height=photo["height"],
            exif=photo.get("exif") or {}, thumbnail_key=store.put(thumbs[photo["sha256"]], "image/webp"),
        )  # fmt: skip
        results[photo["sha256"]] = CaptionResult(
            final_caption=caption["final_caption"], caption_variants=caption["caption_variants"],
            selected_category=caption["selected_category"], raw_tags=caption["raw_tags"],
            raw_prose=caption["raw_prose"], backend_name=caption["backend_name"],
            compaction_notes=list(explain.get("compaction_notes") or []),
            metadata={"buckets": explain["buckets"]} if explain.get("buckets") else {},
        )  # fmt: skip
        rows.append(result_to_rows(asset, results[photo["sha256"]]))
    assert store.exporter.write_many(rows) == len(photos)
    assert {sha: result for sha, _, result in store.exporter.read_results() if sha in results} == results
    for row in _own(store.exporter.read_rows("asset"), thumbs):
        assert store.get(row["thumbnail_key"]) == thumbs[row["sha256"]]
        assert not any("gps" in key.lower() for key in row["exif"])


@needs_stack
def test_stack_teardown_leaves_other_assets_alone(store) -> None:
    """The fixture's cleanup removes the rows that point into its bucket, never a row someone else wrote."""
    (mine, mine_result), (other, other_result) = _dataset()[:2]
    store.exporter.write_many(
        [
            result_to_rows(dataclasses.replace(mine, thumbnail_key=store.put(THUMB)), mine_result),
            result_to_rows(dataclasses.replace(other, thumbnail_key=None), other_result),
        ]
    )
    try:
        _remove_own_assets(store, _remove_bucket(store))
        left = {row["sha256"] for row in store.exporter.read_rows("asset")}
        assert other.sha256 in left and mine.sha256 not in left
    finally:
        table = store.client.schema("lens").table("asset")
        store.exporter.run(table.delete(returning="minimal").eq("sha256", other.sha256).execute())
        store.ensure_bucket()  # the fixture's teardown expects its bucket
