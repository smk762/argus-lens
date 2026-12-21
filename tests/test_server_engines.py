"""Every engine the server holds, the /v1 router's included, is seen by /admin/unload, /health and shutdown."""

from __future__ import annotations

import base64
import io
import threading

import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import argus_lens.openai_compat as compat  # noqa: E402
import argus_lens.server as server  # noqa: E402
from argus_lens.backends.base import CaptionBackend  # noqa: E402
from argus_lens.server import create_app  # noqa: E402


class _Counting(CaptionBackend):
    """A model-free backend that counts unloads; ``gate`` (when set) holds a caption until it is released."""

    requires_gpu = False

    def __init__(self, name: str, events: list[str] | None = None) -> None:
        self.name = name
        self.events = events if events is not None else []
        self.unloads = 0
        self.gate: threading.Event | None = None
        self.started = threading.Event()

    def load(self, device: str = "auto") -> None:  # noqa: D102
        pass

    def caption_image(self, image: Image.Image) -> str:  # noqa: D102
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(5)
        return "a person on a beach"

    def unload(self) -> None:  # noqa: D102
        self.unloads += 1
        self.events.append(self.name)


class _Recorder:
    """A lineage recorder stand-in: records nothing, counts closes."""

    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events if events is not None else []
        self.closes = 0

    def record(self, *args, **kwargs) -> None:  # noqa: D102
        pass

    def close(self) -> None:  # noqa: D102
        self.closes += 1
        self.events.append("recorder")


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="PNG")
    return buf.getvalue()


def _v1_body() -> dict:
    url = "data:image/png;base64," + base64.b64encode(_png()).decode()
    return {
        "model": "argus-stub",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}],
    }


def test_v1_engines_are_unloaded_reported_and_block_an_unload_while_busy(monkeypatch) -> None:
    """A Frigate (/v1) engine holds a model like any other: /health lists it, /admin/unload frees it, and a /v1
    caption in flight makes the unload a 409 (pack cced2d8b5d)."""
    v1 = _Counting("v1stub")
    monkeypatch.setattr(compat, "_MODEL_MAP", {"argus-stub": v1})
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "secret")
    app = create_app(open_without_token=True, default_backend=_Counting("stub"))
    with TestClient(app, headers={"Authorization": "Bearer secret"}) as client:
        assert client.post("/v1/chat/completions", json=_v1_body()).status_code == 200
        assert "v1:argus-stub" in client.get("/health").json()["gpu"]["resident"]

        v1.gate = threading.Event()
        v1.started.clear()
        caption = threading.Thread(target=lambda: client.post("/v1/chat/completions", json=_v1_body()))
        caption.start()
        try:
            assert v1.started.wait(5)
            busy = client.post("/admin/unload")
            assert busy.status_code == 409 and v1.unloads == 0
            assert client.get("/health").json()["busy"] is True
        finally:
            v1.gate.set()
            caption.join(5)

        reply = client.post("/admin/unload").json()
        assert reply["unloaded"] is True and v1.unloads == 1
        assert "v1:argus-stub" not in client.get("/health").json()["gpu"]["resident"]


def test_shutdown_closes_every_engine_and_the_recorder_once(monkeypatch) -> None:
    """Stopping the server drains and unloads each engine (the default, a switched-to one, the /v1 one) and closes
    the shared lineage recorder exactly once, after them (pack 85155b379d)."""
    events: list[str] = []  # unloads and the recorder's close, in the order they happened
    default, switched, v1 = _Counting("stub", events), _Counting("other", events), _Counting("v1stub", events)
    monkeypatch.setattr(compat, "_MODEL_MAP", {"argus-stub": v1})
    monkeypatch.setattr(server, "_resolve_backend", lambda name, **_: {"other": switched}[name])
    recorder = _Recorder(events)
    app = create_app(open_without_token=True, default_backend=default, recorder=recorder)
    with TestClient(app) as client:
        files = {"file": ("a.png", _png(), "image/png")}
        assert client.post("/caption", files=files).status_code == 200
        assert client.post("/caption", files=files, data={"backend": "other"}).status_code == 200  # a switch (#107)
        assert switched.started.is_set()
        assert client.post("/v1/chat/completions", json=_v1_body()).status_code == 200
        assert events == []
    assert default.unloads == 1 and switched.unloads == 1 and v1.unloads == 1
    assert recorder.closes == 1
    assert sorted(events[:-1]) == ["other", "stub", "v1stub"] and events[-1] == "recorder", events


def test_no_engine_is_built_once_shutdown_has_started(monkeypatch) -> None:
    """A backend switch that reaches the server after shutdown closed its engines is a 503. It used to build a
    new engine that nothing closed or unloaded, on the lineage recorder shutdown had already closed
    (audit pack-argus-lens-45d8f7f935)."""
    events: list[str] = []
    default, late = _Counting("stub", events), _Counting("late", events)
    built: list[str] = []

    def _resolve(name: str, **_: object) -> _Counting:
        built.append(name)
        return {"late": late}[name]

    monkeypatch.setattr(server, "_resolve_backend", _resolve)
    recorder = _Recorder(events)
    app = create_app(open_without_token=True, default_backend=default, recorder=recorder)
    files = {"file": ("a.png", _png(), "image/png")}
    with TestClient(app) as client:
        assert client.post("/caption", files=files).status_code == 200
    assert recorder.closes == 1  # shutdown ran

    # A request still in a worker thread when shutdown ran: the same call the route makes for a switch.
    reply = TestClient(app).post("/caption", files=files, data={"backend": "late"})
    assert reply.status_code == 503 and "shutting down" in reply.json()["detail"]
    assert built == [] and not late.started.is_set()
