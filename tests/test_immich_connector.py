"""Tests for the Immich connector (issues #7, #29)."""

import io
from unittest.mock import patch

import httpx
import pytest
from PIL import Image

from argus_lens.connectors import AssetRef, ImmichSink, ImmichSource, Sink, Source
from argus_lens.connectors.immich import LENS_TAG


def _png_bytes(size=(5, 5), color=(0, 0, 255)) -> bytes:
    """Return PNG-encoded bytes for a solid-color test image."""
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _search_page(ids: list[str], next_page: str | None) -> dict:
    """Build a fake ``/api/search/metadata`` response page for *ids*."""
    return {
        "albums": {"total": 0, "count": 0, "items": [], "facets": []},
        "assets": {
            "total": len(ids),
            "count": len(ids),
            "items": [{"id": i, "originalPath": f"/on/server/{i}.jpg"} for i in ids],
            "facets": [],
            "nextPage": next_page,
        },
    }


class _FakeResponse:
    """Fake httpx response carrying canned bytes/JSON and a status code."""

    def __init__(self, content: bytes = b"", json_data: dict | list | None = None, status_code: int = 200) -> None:
        """Store the response body, optional JSON payload, and status code."""
        self.content = content
        self._json_data = json_data
        self.status_code = status_code
        self.is_redirect = False

    def json(self):
        """Return the canned JSON payload."""
        return self._json_data

    def raise_for_status(self) -> None:
        """Raise httpx.HTTPStatusError for 4xx/5xx status codes, like the real client."""
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "error",
                request=httpx.Request("GET", "https://immich.local"),
                response=httpx.Response(self.status_code),
            )


def test_immich_implements_protocols():
    """ImmichSource and ImmichSink satisfy the Source and Sink protocols."""
    assert isinstance(ImmichSource("https://immich.local", "key"), Source)
    assert isinstance(ImmichSink("https://immich.local", "key"), Sink)


def test_url_and_headers():
    """Builds URLs from the base host and sends the API key with an overridable Accept header."""
    src = ImmichSource("https://immich.local/", "secret")
    assert src._url("/api/server-info/ping") == "https://immich.local/api/server-info/ping"
    headers = src._headers()
    assert headers["x-api-key"] == "secret"
    assert headers["Accept"] == "application/json"
    # binary endpoints override Accept so the server doesn't return JSON
    assert src._headers(accept="*/*")["Accept"] == "*/*"


# --- ImmichSource.list_assets ---


def test_list_assets_pages_until_next_page_is_null():
    """Follows the nextPage token across search pages and yields refs with API URIs."""
    pages = [
        _FakeResponse(json_data=_search_page(["a", "b"], next_page="2")),
        _FakeResponse(json_data=_search_page(["c"], next_page=None)),
    ]
    with patch("httpx.Client.post", side_effect=pages) as mock_post:
        refs = list(ImmichSource("https://immich.local", "key", page_size=2).list_assets())

    assert [r.id for r in refs] == ["a", "b", "c"]
    # refs carry the API download URL, never a server-side filesystem path
    assert refs[0].uri == "https://immich.local/api/assets/a/original"
    assert refs[0].path is None

    assert mock_post.call_count == 2
    first, second = mock_post.call_args_list
    assert first[0][0] == "https://immich.local/api/search/metadata"
    assert first.kwargs["json"] == {"page": 1, "size": 2, "type": "IMAGE"}
    assert second.kwargs["json"] == {"page": 2, "size": 2, "type": "IMAGE"}
    assert first.kwargs["headers"]["x-api-key"] == "key"


def test_list_assets_since_maps_to_updated_after():
    """Maps the `since` cursor to Immich's updatedAfter filter for incremental sync."""
    with patch(
        "httpx.Client.post", return_value=_FakeResponse(json_data=_search_page([], next_page=None))
    ) as mock_post:
        list(ImmichSource("https://immich.local", "key").list_assets(since="2026-07-01T00:00:00Z"))

    assert mock_post.call_args.kwargs["json"]["updatedAfter"] == "2026-07-01T00:00:00Z"


def test_list_assets_is_lazy_and_raises_on_http_error():
    """Makes no request until consumed, then propagates HTTP errors from the search API."""
    with patch("httpx.Client.post", return_value=_FakeResponse(status_code=401)) as mock_post:
        it = ImmichSource("https://immich.local", "key").list_assets()
        mock_post.assert_not_called()  # generator: no request until consumed
        with pytest.raises(httpx.HTTPStatusError):
            next(it)


# --- ImmichSource.list_albums / list_album_assets ---


def test_list_albums_maps_immich_fields():
    """Maps Immich's albumName/assetCount to snake_case with safe fallbacks."""
    albums_json = [
        {"id": "al1", "albumName": "Trip", "assetCount": 3},
        {"id": "al2"},  # missing name/count fall back to "" / 0
    ]
    with patch("httpx.Client.get", return_value=_FakeResponse(json_data=albums_json)) as mock_get:
        albums = ImmichSource("https://immich.local", "key").list_albums()

    assert albums == [
        {"id": "al1", "name": "Trip", "asset_count": 3},
        {"id": "al2", "name": "", "asset_count": 0},
    ]
    assert mock_get.call_args[0][0] == "https://immich.local/api/albums"
    assert mock_get.call_args.kwargs["headers"]["x-api-key"] == "key"


def test_list_albums_raises_on_http_error():
    """Propagates httpx.HTTPStatusError when the album listing fails."""
    with (
        patch("httpx.Client.get", return_value=_FakeResponse(status_code=401)),
        pytest.raises(httpx.HTTPStatusError),
    ):
        ImmichSource("https://immich.local", "key").list_albums()


def test_list_album_assets_keeps_images_and_encodes_album_id():
    """Keeps image assets only, falls back to the id for missing filenames, and encodes the album id."""
    album_json = {
        "assets": [
            {"id": "a", "originalFileName": "a.jpg", "type": "IMAGE"},
            {"id": "v", "originalFileName": "v.mp4", "type": "VIDEO"},
            {"id": "b"},  # missing type is treated as IMAGE; name falls back to id
        ]
    }
    with patch("httpx.Client.get", return_value=_FakeResponse(json_data=album_json)) as mock_get:
        assets = ImmichSource("https://immich.local", "key").list_album_assets("al/1")

    assert assets == [{"id": "a", "name": "a.jpg"}, {"id": "b", "name": "b"}]
    assert mock_get.call_args[0][0] == "https://immich.local/api/albums/al%2F1"


def _album_search_page(items: list[dict], next_page: str | None = None) -> _FakeResponse:
    """A ``POST /api/search/metadata`` answer holding *items*."""
    return _FakeResponse(json_data={"assets": {"items": items, "nextPage": next_page}})


def test_list_album_assets_searches_the_album_when_immich_3_lists_none():
    """Immich 3 answers ``GET /api/albums/{id}`` without ``assets``: the album's assets are then read through the
    metadata search limited to that album, every page, keeping images only (found against Immich v3.4.2, where
    the album came back empty)."""
    album = _FakeResponse(json_data={"id": "al1", "albumName": "Trip", "assetCount": 3})
    pages = [
        _album_search_page(
            [{"id": "a", "originalFileName": "a.jpg", "type": "IMAGE"}, {"id": "v", "type": "VIDEO"}], "2"
        ),
        _album_search_page([{"id": "b", "type": "IMAGE"}]),
    ]
    with (
        patch("httpx.Client.get", return_value=album),
        patch("httpx.Client.post", side_effect=pages) as mock_post,
    ):
        assets = ImmichSource("https://immich.local", "key", page_size=2).list_album_assets("al1")

    assert assets == [{"id": "a", "name": "a.jpg"}, {"id": "b", "name": "b"}]
    assert [call.args[0] for call in mock_post.call_args_list] == ["https://immich.local/api/search/metadata"] * 2
    assert [call.kwargs["json"] for call in mock_post.call_args_list] == [
        {"albumIds": ["al1"], "page": 1, "size": 2},
        {"albumIds": ["al1"], "page": 2, "size": 2},
    ]


def test_list_album_assets_refuses_a_search_that_is_not_limited_to_the_album():
    """Immich ignores a search field it doesn't know and answers with the whole library. More assets than the
    album holds is refused, so a caption run with write-back never reaches assets outside the album."""
    from argus_lens.connectors.immich import AlbumListingMismatch

    album = _FakeResponse(json_data={"id": "al1", "assetCount": 2})
    library = _album_search_page([{"id": str(n), "type": "IMAGE"} for n in range(3)], "2")
    with (
        patch("httpx.Client.get", return_value=album),
        patch("httpx.Client.post", return_value=library) as mock_post,
        pytest.raises(AlbumListingMismatch, match="not limited to the album"),
    ):
        ImmichSource("https://immich.local", "key").list_album_assets("al1")
    assert mock_post.call_count == 1  # stopped at the first page that overran


def test_list_album_assets_of_an_empty_immich_3_album_searches_nothing():
    """An album with no assets is an empty list, with no search made."""
    with (
        patch("httpx.Client.get", return_value=_FakeResponse(json_data={"id": "al1", "assetCount": 0})),
        patch("httpx.Client.post") as mock_post,
    ):
        assert ImmichSource("https://immich.local", "key").list_album_assets("al1") == []
    assert mock_post.call_count == 0


def test_list_album_assets_missing_asset_count_is_not_an_empty_album():
    """A missing or null ``assetCount`` is an error, not an empty album.

    Immich 3 omits ``assets``. Coercing a missing count to 0 skips the search and returns [], so a caption run
    processes nothing and reports success, and the bound that refuses an unbounded search never runs.
    """
    for album in ({"id": "al1"}, {"id": "al1", "assetCount": None}):
        with (
            patch("httpx.Client.get", return_value=_FakeResponse(json_data=album)),
            patch("httpx.Client.post") as mock_post,
            pytest.raises(KeyError, match="assetCount"),
        ):
            ImmichSource("https://immich.local", "key").list_album_assets("al1")
        assert mock_post.call_count == 0


# --- ImmichSource.asset_state / list_library_assets (#256) ---


def test_asset_state_reads_the_description_and_tag_values():
    """The description (trimmed, "" when unset) and each tag's full value, from ``GET /api/assets/{id}``."""
    asset = {
        "exifInfo": {"description": "  a robin  "},
        "tags": [{"name": "lens", "value": "argus-lens"}, {"name": "robin", "value": "birds/robin"}],
    }
    with patch("httpx.Client.get", return_value=_FakeResponse(json_data=asset)) as mock_get:
        state = ImmichSource("https://immich.local", "key").asset_state(AssetRef(id="a/1"))
    assert state == {"description": "a robin", "tags": ["argus-lens", "birds/robin"]}
    assert mock_get.call_args[0][0] == "https://immich.local/api/assets/a%2F1"

    bare = {"exifInfo": {"description": None}}
    with patch("httpx.Client.get", return_value=_FakeResponse(json_data=bare)):
        assert ImmichSource("https://immich.local", "key").asset_state(AssetRef(id="a")) == {
            "description": "",
            "tags": [],
        }


def test_asset_state_without_exif_info_is_an_error_not_an_empty_description():
    """An answer with no ``exifInfo`` raises: a write-back overwrites on "no description", so that must be
    something Immich said, not a field that went missing."""
    with (
        patch("httpx.Client.get", return_value=_FakeResponse(json_data={"id": "a", "tags": []})),
        pytest.raises(KeyError),
    ):
        ImmichSource("https://immich.local", "key").asset_state(AssetRef(id="a"))


def test_list_library_assets_pages_names_images_and_passes_since():
    """Every page of the metadata search, images only, with ``updatedAfter`` when *since* is given."""
    pages = [
        _album_search_page(
            [{"id": "a", "originalFileName": "a.jpg", "type": "IMAGE"}, {"id": "v", "type": "VIDEO"}], "2"
        ),
        _album_search_page([{"id": "b", "type": "IMAGE"}]),
    ]
    with patch("httpx.Client.post", side_effect=pages) as mock_post:
        assets = ImmichSource("https://immich.local", "key", page_size=2).list_library_assets(
            since="2026-12-01T00:00:00Z"
        )
    assert assets == [{"id": "a", "name": "a.jpg"}, {"id": "b", "name": "b"}]
    assert [call.kwargs["json"] for call in mock_post.call_args_list] == [
        {"page": 1, "size": 2, "type": "IMAGE", "updatedAfter": "2026-12-01T00:00:00Z"},
        {"page": 2, "size": 2, "type": "IMAGE", "updatedAfter": "2026-12-01T00:00:00Z"},
    ]


# --- ImmichSource.fetch_original ---


def _source_with(handler) -> tuple[ImmichSource, list[httpx.Request]]:
    """An ImmichSource whose client is *handler*; returns it plus the requests the handler saw."""
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        """Record *request*, then answer with *handler*."""
        seen.append(request)
        return handler(request)

    src = ImmichSource("https://immich.local", "key")
    src._client = httpx.Client(transport=httpx.MockTransport(record))
    return src, seen


def test_fetch_original_returns_raw_bytes():
    """Returns the undecoded original bytes with a binary Accept header."""
    src, seen = _source_with(lambda request: httpx.Response(200, content=b"raw-bytes"))
    assert src.fetch_original(AssetRef(id="abc")) == b"raw-bytes"
    assert str(seen[0].url) == "https://immich.local/api/assets/abc/original"
    assert seen[0].headers["Accept"] == "*/*"


def _redirecting_source(location: str) -> tuple[ImmichSource, list[httpx.Request]]:
    """An ImmichSource whose /original 302s to *location*; returns it plus the seen requests."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Redirect the /original request, serve bytes for anything else."""
        seen.append(request)
        if request.url.path.endswith("/original"):
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200, content=b"img")

    src = ImmichSource("https://immich.local", "secret")
    src._client = httpx.Client(transport=httpx.MockTransport(handler))
    return src, seen


def test_fetch_original_drops_api_key_on_cross_origin_redirect():
    """A redirect to another host is followed without the x-api-key header."""
    src, seen = _redirecting_source("https://cdn.example.com/blob")
    assert src.fetch_original(AssetRef(id="abc")) == b"img"
    assert seen[0].headers["x-api-key"] == "secret"
    assert seen[1].url.host == "cdn.example.com"
    assert "x-api-key" not in seen[1].headers


def test_fetch_original_keeps_api_key_on_same_origin_redirect():
    """A same-origin redirect keeps the key (Immich needs it to serve the file)."""
    src, seen = _redirecting_source("/storage/abc.jpg")
    assert src.fetch_original(AssetRef(id="abc")) == b"img"
    assert seen[1].url == "https://immich.local/storage/abc.jpg"
    assert seen[1].headers["x-api-key"] == "secret"


def test_fetch_original_caps_redirects():
    """A redirect loop raises instead of spinning forever."""
    src, _ = _redirecting_source("https://immich.local/api/assets/abc/original")
    with pytest.raises(httpx.TooManyRedirects):
        src.fetch_original(AssetRef(id="abc"))


# --- ImmichSource.fetch_image ---


def test_fetch_image_hits_original_endpoint():
    """Fetches the original-asset endpoint with a binary Accept header and decodes the image."""
    src, seen = _source_with(lambda request: httpx.Response(200, content=_png_bytes()))
    img = src.fetch_image(AssetRef(id="abc123"))

    assert img.size == (5, 5)
    assert str(seen[0].url) == "https://immich.local/api/assets/abc123/original"
    # binary fetch must not request a JSON response
    assert seen[0].headers["Accept"] == "*/*"


def test_fetch_image_percent_encodes_asset_id():
    """Percent-encodes asset IDs when building the original-asset URL."""
    src, seen = _source_with(lambda request: httpx.Response(200, content=_png_bytes()))
    src.fetch_image(AssetRef(id="x?a=1/../y"))

    # The id is encoded into a single safe path segment (no raw ? or / leaking).
    assert str(seen[0].url) == "https://immich.local/api/assets/x%3Fa%3D1%2F..%2Fy/original"


def test_fetch_image_raises_on_http_error():
    """Propagates httpx.HTTPStatusError when the asset fetch returns an error status."""
    src, _seen = _source_with(lambda request: httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        src.fetch_image(AssetRef(id="missing"))


def test_fetch_original_stops_once_body_exceeds_configured_max(monkeypatch):
    """A streamed original over IMMICH_MAX_ORIGINAL_BYTES is refused without reading the rest.

    ``/immich/pull`` and ``/immich/caption/stream`` call ``fetch_original`` once per asset.
    The bytes come from Immich's ``/api/assets/{id}/original`` (or a redirect target);
    an uncapped ``resp.content`` would hold the whole body in memory.
    """
    monkeypatch.setenv("IMMICH_MAX_ORIGINAL_BYTES", "12")
    read = 0

    def body():
        """Yield five 10-byte chunks (50 bytes), past the 12-byte cap."""
        nonlocal read
        for _ in range(5):
            read += 1
            yield b"0123456789"

    src, _seen = _source_with(lambda request: httpx.Response(200, content=body()))
    with pytest.raises(ValueError, match="exceeds") as exc_info:
        src.fetch_original(AssetRef(id="abc"))
    assert "abc" in str(exc_info.value)
    # Stopped once the cap was crossed, instead of buffering every chunk.
    assert read < 5


# --- ImmichSink.write ---


def test_write_sets_description_and_upserts_and_assigns_tags():
    """Sets the description, upserts keywords as tags, and bulk-assigns them to the asset."""
    responses = [
        _FakeResponse(
            json_data=[
                {"id": "t1", "name": "beach"},
                {"id": "t2", "name": "sunset"},
                {"id": "t3", "name": LENS_TAG},
            ]
        ),  # PUT /api/tags
        _FakeResponse(json_data={"count": 1}),  # PUT /api/tags/assets
        _FakeResponse(json_data={"id": "x"}),  # PUT /api/assets/x, after the tag is on
    ]
    with patch("httpx.Client.put", side_effect=responses) as mock_put:
        ImmichSink("https://immich.local", "key").write(
            AssetRef(id="x"), keywords=["beach", "sunset"], description="A sunset at the beach"
        )

    urls = [c[0][0] for c in mock_put.call_args_list]
    assert urls == [
        "https://immich.local/api/tags",
        "https://immich.local/api/tags/assets",
        "https://immich.local/api/assets/x",
    ]
    upsert_call, assign_call, desc_call = mock_put.call_args_list
    assert desc_call.kwargs["json"] == {"description": "A sunset at the beach"}
    assert upsert_call.kwargs["json"] == {"tags": ["beach", "sunset", LENS_TAG]}
    assert assign_call.kwargs["json"] == {"tagIds": ["t1", "t2", "t3"], "assetIds": ["x"]}
    assert desc_call.kwargs["headers"]["x-api-key"] == "key"


def test_write_percent_encodes_asset_id_in_description_update():
    """Percent-encodes asset IDs when building the asset-update URL."""
    responses = [
        _FakeResponse(json_data=[{"id": "t1", "name": LENS_TAG}]),  # PUT /api/tags
        _FakeResponse(json_data={"count": 1}),  # PUT /api/tags/assets
        _FakeResponse(json_data={}),  # PUT /api/assets/...
    ]
    with patch("httpx.Client.put", side_effect=responses) as mock_put:
        ImmichSink("https://immich.local", "key").write(AssetRef(id="x/../y"), keywords=[], description="d")

    assert mock_put.call_args[0][0] == "https://immich.local/api/assets/x%2F..%2Fy"


def test_write_attaches_ownership_tag_before_description_when_keywords_are_empty():
    """A description with no keywords still gets the argus-lens marker, attached before the write.

    Without that tag a later refresh treats the description as a person's and never replaces it
    (audit pack-argus-lens-b1a152f2ab).
    """
    responses = [
        _FakeResponse(json_data=[{"id": "t1", "name": LENS_TAG}]),
        _FakeResponse(json_data={"count": 1}),
        _FakeResponse(json_data={"id": "x"}),
    ]
    with patch("httpx.Client.put", side_effect=responses) as mock_put:
        ImmichSink("https://immich.local", "key").write(AssetRef(id="x"), keywords=[], description="A woman by a lake")

    urls = [c[0][0] for c in mock_put.call_args_list]
    assert urls == [
        "https://immich.local/api/tags",
        "https://immich.local/api/tags/assets",
        "https://immich.local/api/assets/x",
    ]
    upsert_call, assign_call, desc_call = mock_put.call_args_list
    assert upsert_call.kwargs["json"] == {"tags": [LENS_TAG]}
    assert assign_call.kwargs["json"] == {"tagIds": ["t1"], "assetIds": ["x"]}
    assert desc_call.kwargs["json"] == {"description": "A woman by a lake"}


def test_write_skips_empty_description_and_empty_keywords():
    """Skips API calls for empty values so blanks never clobber existing Immich metadata."""
    with patch("httpx.Client.put") as mock_put:
        ImmichSink("https://immich.local", "key").write(AssetRef(id="x"), keywords=[], description="")

    mock_put.assert_not_called()

    with patch(
        "httpx.Client.put",
        side_effect=[_FakeResponse(json_data=[{"id": "t1", "name": "a"}]), _FakeResponse(json_data={"count": 1})],
    ) as mock_put:
        ImmichSink("https://immich.local", "key").write(AssetRef(id="x"), keywords=["a"])

    # no description -> no PUT /api/assets, straight to tag upsert + assign
    assert [c[0][0] for c in mock_put.call_args_list] == [
        "https://immich.local/api/tags",
        "https://immich.local/api/tags/assets",
    ]


def test_write_raises_on_http_error_and_stops():
    """Stops after the first failing call and propagates the HTTP error."""
    with (
        patch("httpx.Client.put", return_value=_FakeResponse(status_code=403)) as mock_put,
        pytest.raises(httpx.HTTPStatusError),
    ):
        ImmichSink("https://immich.local", "key").write(AssetRef(id="x"), keywords=["a"], description="d")

    mock_put.assert_called_once()  # failed on the tag upsert; the description was not written
    assert mock_put.call_args[0][0] == "https://immich.local/api/tags"
    assert mock_put.call_args.kwargs["json"] == {"tags": ["a", LENS_TAG]}


def test_write_does_not_set_the_description_when_the_tag_write_fails():
    """A description without the argus-lens tag is later skipped as a person's; the tag has to land first."""
    with (
        patch("httpx.Client.put", return_value=_FakeResponse(status_code=503)) as mock_put,
        pytest.raises(httpx.HTTPStatusError),
    ):
        ImmichSink("https://immich.local", "key").write(
            AssetRef(id="x"), keywords=["argus-lens"], description="A woman by a lake"
        )

    assert [call[0][0] for call in mock_put.call_args_list] == ["https://immich.local/api/tags"]


def test_headers_withholds_api_key_over_plain_http(monkeypatch):
    """x-api-key is not sent over plain http:// unless the host is loopback or allow-listed."""
    monkeypatch.delenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", raising=False)

    plain = ImmichSource("http://immich.local", "secret")
    assert "x-api-key" not in plain._headers()
    assert plain._headers()["Accept"] == "application/json"

    tls = ImmichSource("https://immich.local", "secret")
    assert tls._headers()["x-api-key"] == "secret"

    loopback = ImmichSource("http://127.0.0.1:2283", "secret")
    assert loopback._headers()["x-api-key"] == "secret"

    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", "immich.local:80")
    assert plain._headers()["x-api-key"] == "secret"
