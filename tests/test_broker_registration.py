"""`argus-lens serve` registers with the argus-iris broker at startup, and only when a broker URL is set."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import argus_lens.gpu  # noqa: E402
from argus_lens.server import create_app  # noqa: E402

from .test_meta_endpoints import _StubBackend  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def attempts() -> list[bool]:
    """What each finished registration attempt answered: False for one cortex refused to send."""
    return []


@pytest.fixture
def broker(monkeypatch, attempts):
    """Route every broker coordinator lens builds to an in-memory broker; return the requests it saw."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200 if request.method == "POST" else 204, json={})

    real = argus_lens.gpu.coordinator_from_env

    def with_transport():
        coord = real()
        # A URL is set only by the tests that mean to talk to the broker. A coordinator that is not the broker
        # must fail here: skipping the swap would send those tests at a real broker, or at nothing.
        if os.environ.get("ARGUS_GPU_BROKER_URL", "").strip():
            assert getattr(coord, "name", None) == "broker", coord
            assert hasattr(coord, "_async_transport") and hasattr(coord, "_transport"), "broker transports moved"
            coord._async_transport = httpx.MockTransport(handler)
            coord._transport = httpx.MockTransport(handler)
            register = coord.aregister

            async def aregister() -> bool:
                """Register as cortex does, then note that the attempt is over."""
                ok = await register()
                attempts.append(ok)
                return ok

            coord.aregister = aregister
        return coord

    monkeypatch.setattr(argus_lens.gpu, "coordinator_from_env", with_transport)
    monkeypatch.chdir(ROOT)  # ./gpu-tenant.yaml, as /app/gpu-tenant.yaml is in the image
    return seen


def _wait_for(seen: list, n: int) -> None:
    deadline = time.monotonic() + 5
    while len(seen) < n and time.monotonic() < deadline:
        time.sleep(0.01)


def test_startup_registers_and_shutdown_signs_off(broker, monkeypatch) -> None:
    """With the URL set, startup posts the manifest with the admin token; shutdown deletes the tenant."""
    monkeypatch.setenv("ARGUS_GPU_BROKER_URL", "http://broker.invalid:8120")
    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", "broker.invalid:8120")  # cortex 0.20: else no token over http
    monkeypatch.setenv("ARGUS_GPU_BROKER_TOKEN", "caller-secret")
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "admin-secret")
    with TestClient(create_app(open_without_token=True, default_backend=_StubBackend())):
        _wait_for(broker, 1)
        assert broker, "no registration at startup"
        post = broker[0]
        assert (post.method, post.url.path) == ("POST", "/tenants")
        assert post.headers["authorization"] == "Bearer caller-secret"
        assert post.headers["x-argus-admin-token"] == "admin-secret"
        body = httpx.Response(200, content=post.content).json()
        assert body["tenant"] == "argus-lens"
        assert [r["name"] for r in body["residents"]] == ["lens-captioner"]
    _wait_for(broker, 2)  # the sign-off may still be in flight when the client exits
    assert [(r.method, r.url.path) for r in broker] == [("POST", "/tenants"), ("DELETE", "/tenants/argus-lens")]
    assert broker[1].headers["authorization"] == "Bearer caller-secret"


def test_no_broker_url_registers_nothing(broker) -> None:
    """Without ARGUS_GPU_BROKER_URL the coordinator is local and startup talks to no broker."""
    app = create_app(open_without_token=True, default_backend=_StubBackend())
    with TestClient(app) as client:
        assert client.get("/health").json()["gpu"]["coordinator"] == "none"
        time.sleep(0.05)
    assert broker == []


@pytest.mark.parametrize("caller_token", ["caller-secret", None])
def test_no_token_goes_to_a_plain_http_broker_that_is_not_allow_listed(
    broker, attempts, monkeypatch, caller_token
) -> None:
    """Over plain ``http://`` to a host neither loopback nor in ``ARGUS_PLAIN_HTTP_KEY_HOSTS``, lens sends no token.

    With a caller token, cortex sends the broker nothing at all; without one, lens registers without its admin token.
    docs/gpu-sharing.md says so (pack 2e87180217).
    """
    monkeypatch.setenv("ARGUS_GPU_BROKER_URL", "http://broker.invalid:8120")
    monkeypatch.delenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", raising=False)  # the machine's own list may name any host
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "admin-secret")
    if caller_token:
        monkeypatch.setenv("ARGUS_GPU_BROKER_TOKEN", caller_token)
    else:
        monkeypatch.delenv("ARGUS_GPU_BROKER_TOKEN", raising=False)
    with TestClient(create_app(open_without_token=True, default_backend=_StubBackend())):
        _wait_for(attempts, 1)  # the app stays open until the attempt is over, sent or refused
        assert attempts, "registration was never attempted, so an empty broker log would prove nothing"
    if caller_token:
        assert not any(attempts)
        assert broker == [], "with a caller token on plain http, lens sends the broker nothing"
    else:
        assert broker, "without a token to keep back, lens still registers"
        for request in broker:
            assert "authorization" not in request.headers, request.url
            assert "x-argus-admin-token" not in request.headers, request.url
            assert b"admin-secret" not in request.content

    table = {
        row.split("|")[1].strip(): row
        for row in (ROOT / "docs/gpu-sharing.md").read_text(encoding="utf-8").splitlines()
        if row.startswith("| `ARGUS_")
    }
    url_row = table["`ARGUS_GPU_BROKER_URL`"]
    assert "travel in clear text" not in url_row
    assert "`ARGUS_PLAIN_HTTP_KEY_HOSTS`" in url_row, "the doc must name the allow-list that lets a token go over http"
