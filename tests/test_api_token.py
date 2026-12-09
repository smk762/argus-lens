"""The API token on write-capable endpoints (ADR 0020, #238): every route that is not a read needs
``Authorization: Bearer $ARGUS_LENS_API_TOKEN`` (or the older ``LENS_API_TOKEN``) unless the server is bound to
loopback and no token is set. The check is cortex's ``server.api_token`` (cortex ADR-0012)."""

from __future__ import annotations

import io
import sys
import types

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from argus_lens.backends.base import CaptionBackend  # noqa: E402
from argus_lens.server import create_app  # noqa: E402

TOKEN = "s3cret-lens-token"
TOKEN_VAR = "ARGUS_LENS_API_TOKEN"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
_READS = {"GET", "HEAD", "OPTIONS"}


class _StubBackend(CaptionBackend):
    """Caption backend stub that returns a fixed caption without any model."""

    name = "stub"
    requires_gpu = False

    def load(self, device: str = "auto") -> None:
        """No-op load."""

    def caption_image(self, image: Image.Image) -> str:
        """Return a fixed caption for any image."""
        return "a person, plain studio background, soft lighting"

    def unload(self) -> None:
        """No-op unload."""


def _app(**kwargs: object):  # noqa: ANN202
    """An app on the stub backend; closed without a token unless *open_without_token* is passed."""
    return create_app(default_backend=_StubBackend(), **kwargs)  # type: ignore[arg-type]


def _write_routes(app) -> list[tuple[str, str]]:  # noqa: ANN001
    """Every ``(method, path)`` the app serves that is not a read, except /admin/unload (its own token).

    Read from the OpenAPI schema, which lists the routes of an included router (``/v1``) too.
    """
    routes = [
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in sorted(operations)
        if method.upper() not in _READS and path != "/admin/unload"
    ]
    assert routes, "the app has no write-capable routes to check"
    return routes


def _png() -> bytes:
    """A small PNG."""
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    return buf.getvalue()


def test_every_write_route_is_closed_without_a_token_off_loopback() -> None:
    """With ARGUS_LENS_API_TOKEN unset, an app not told it is loopback-only answers every write-capable route with a
    503 that names the variable, before the request body is looked at. The routes are read from the app, so one
    added later is held to this too."""
    app = _app()
    client = TestClient(app, client=("203.0.113.7", 50000))
    paths = {path for _, path in _write_routes(app)}
    assert {"/caption", "/caption/url", "/caption/folder", "/caption/manifest", "/immich/pull"} <= paths
    assert "/v1/chat/completions" in paths
    for method, path in _write_routes(app):
        refused = client.request(method, path)
        assert refused.status_code == 503, (method, path, refused.text)
        assert TOKEN_VAR in refused.json()["detail"]


@pytest.mark.parametrize("open_without_token", [False, True])
def test_every_write_route_needs_the_token_once_it_is_set(monkeypatch, open_without_token: bool) -> None:
    """With ARGUS_LENS_API_TOKEN set, a missing or wrong token is a 401 on every write-capable route, on a
    loopback-only server too; the admin token is not an API token."""
    monkeypatch.setenv(TOKEN_VAR, TOKEN)
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "admin-token")
    app = _app(open_without_token=open_without_token)
    client = TestClient(app, client=("127.0.0.1", 50000))
    for method, path in _write_routes(app):
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Bearer admin-token"}):
            refused = client.request(method, path, headers=headers)
            assert refused.status_code == 401, (method, path, headers, refused.text)
            assert refused.headers["www-authenticate"] == "Bearer"
        # Past the token, the route itself answers: here it has no body to work on.
        assert client.request(method, path, headers=AUTH).status_code not in (401, 503), (method, path)


def test_a_caption_with_the_token_works(monkeypatch) -> None:
    """The right token captions; without it the same request is a 401."""
    monkeypatch.setenv(TOKEN_VAR, TOKEN)
    client = TestClient(_app())
    files = {"file": ("a.png", _png(), "image/png")}
    assert client.post("/caption", files=files).status_code == 401
    ok = client.post("/caption", files=files, headers=AUTH)
    assert ok.status_code == 200, ok.text
    assert ok.json()["final_caption"]


def test_reads_need_no_token_and_health_says_whether_writes_do(monkeypatch) -> None:
    """GET routes answer without a token (argus-iris reads /health), and /health reports ``api_token_required``:
    true off loopback, false on an open loopback server, true again once a token is set."""
    closed = TestClient(_app())
    for path in ("/health", "/profiles", "/backends", "/v1/models"):
        assert closed.get(path).status_code == 200, path
    assert closed.get("/health").json()["api_token_required"] is True

    opened = TestClient(_app(open_without_token=True))
    assert opened.get("/health").json()["api_token_required"] is False
    assert opened.post("/caption", files={"file": ("a.png", _png(), "image/png")}).status_code == 200
    monkeypatch.setenv(TOKEN_VAR, TOKEN)  # read per request: setting it needs no restart
    assert opened.get("/health").json()["api_token_required"] is True
    assert opened.post("/caption", files={"file": ("a.png", _png(), "image/png")}).status_code == 401


def test_admin_unload_keeps_its_own_token(monkeypatch) -> None:
    """/admin/unload is held to ARGUS_ADMIN_TOKEN alone (ADR 0019): argus-iris evicts with the admin token and
    holds no API token, and the API token does not unload."""
    monkeypatch.setenv(TOKEN_VAR, TOKEN)
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "admin-token")
    client = TestClient(_app())
    assert client.post("/admin/unload", headers={"Authorization": "Bearer admin-token"}).status_code == 200
    assert client.post("/admin/unload", headers=AUTH).status_code == 401
    monkeypatch.delenv("ARGUS_ADMIN_TOKEN")
    assert client.post("/admin/unload", headers=AUTH).status_code == 503


def test_the_old_name_lens_api_token_still_works(monkeypatch) -> None:
    """``LENS_API_TOKEN``, the name lens used before the suite-wide one, is still read: it closes the routes and
    its value is the token. When both are set the suite-wide name wins."""
    monkeypatch.setenv("LENS_API_TOKEN", TOKEN)
    client = TestClient(_app(open_without_token=True))
    files = {"file": ("a.png", _png(), "image/png")}
    assert client.get("/health").json()["api_token_required"] is True
    assert client.post("/caption", files=files).status_code == 401
    assert client.post("/caption", files=files, headers=AUTH).status_code == 200

    monkeypatch.setenv(TOKEN_VAR, "the-suite-wide-token")
    assert client.post("/caption", files=files, headers=AUTH).status_code == 401
    suite = {"Authorization": "Bearer the-suite-wide-token"}
    assert client.post("/caption", files=files, headers=suite).status_code == 200


@pytest.mark.parametrize(
    ("host", "token", "status", "warns"),
    [
        ("127.0.0.1", None, 200, False),
        ("::1", None, 200, False),
        ("localhost", None, 200, False),
        ("0.0.0.0", None, 503, True),
        ("192.168.1.5", None, 503, True),
        ("0.0.0.0", TOKEN, 401, False),
        ("127.0.0.1", TOKEN, 401, False),
    ],
)
def test_serve_opens_the_caption_endpoints_without_a_token_only_on_loopback(
    monkeypatch, host: str, token: str | None, status: int, warns: bool
) -> None:
    """The app ``serve`` builds captions without a token only when it binds loopback and no token is set. Off
    loopback without one it still starts (so /health answers) and says on stderr why its POSTs are closed."""
    from typer.testing import CliRunner

    from argus_lens.cli import app as cli

    built: dict = {}
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: built.update(app=app)))
    monkeypatch.setenv("ARGUS_BACKEND", "wd14")  # never loaded: the request below is refused or has no image
    monkeypatch.delenv("LENS_SOURCE_PATH", raising=False)
    if token:
        monkeypatch.setenv(TOKEN_VAR, token)
    res = CliRunner().invoke(cli, ["serve", "--host", host])
    assert res.exit_code == 0, res.output
    assert (f"{TOKEN_VAR} is not set" in res.output) is warns
    client = TestClient(built["app"], client=("127.0.0.1", 50000))
    assert client.get("/health").status_code == 200
    # No folder is configured, so an open server answers this listing request without touching a model.
    answer = client.post("/caption/folder", json={"folder": "x"})
    assert answer.status_code == (400 if status == 200 else status), answer.text
