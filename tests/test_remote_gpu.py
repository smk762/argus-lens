"""The startup warning for self-hosted remote models argus-iris doesn't manage (#200, interim)."""

from __future__ import annotations

import pytest
from structlog.testing import capture_logs

from argus_lens import remote_gpu
from argus_lens.backends.hybrid import HybridPipeline
from argus_lens.backends.openai_compat import OpenAICompatBackend
from argus_lens.engine import ArgusLens
from argus_lens.reconcile.verifiers.openai_compat import OpenAICompatVQAVerifier
from argus_lens.reconcile.verifiers.routing import TextRoutingVerifier
from argus_lens.refine.openai_compat import OpenAICompatRewriter
from argus_lens.refine.refiner import Refiner
from tests.test_eval import _StubProse, _StubTag

_NAMES = {"ollama.lan": {"192.168.1.20"}, "gpu-box": {"192.168.1.20"}, "api.cloud.example": {"8.8.8.8"}}


@pytest.fixture(autouse=True)
def _no_dns(monkeypatch):
    """Resolve the test's names from a table; an IP literal is itself; anything else doesn't resolve."""
    real = remote_gpu._addresses

    def _addresses(host: str) -> set[str]:
        if host in _NAMES:
            return _NAMES[host]
        try:
            import ipaddress

            ipaddress.ip_address(host)
        except ValueError:
            return set()
        return real(host)

    monkeypatch.setattr(remote_gpu, "_addresses", _addresses)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434/v1",
        "http://127.0.0.1:11434/v1",
        "http://[::1]:11434/v1",
        "http://192.168.1.20:11434/v1",
        "http://10.0.0.5/v1",
        "http://100.101.102.103:11434/v1",  # Tailscale
        "http://ollama.lan:11434/v1",
        "http://studio.local:11434/v1",
        "http://gpu-box:11434/v1",
    ],
)
def test_self_hosted_urls(url: str) -> None:
    """Loopback, private, CGNAT and local-suffix hosts (or names resolving to them) are on the suite's network."""
    assert remote_gpu.is_self_hosted(url)


@pytest.mark.parametrize("url", ["https://api.cloud.example/v1", "https://8.8.8.8/v1", "http://unresolved/v1", ""])
def test_cloud_or_unknown_urls_are_not_self_hosted(url: str) -> None:
    """A public host is a third-party cloud API: never warned about, never leased."""
    assert not remote_gpu.is_self_hosted(url)


def test_an_ipv6_address_is_classed_by_the_ipv4_address_it_embeds() -> None:
    """Every embedding form of a public address is public; those of a private or loopback one are self-hosted.

    The forms: IPv4-mapped, 6to4, Teredo, NAT64 (``64:ff9b::/96``, what DNS64 answers) and IPv4-compatible.
    """
    public = ("::ffff:8.8.8.8", "2002:808:808::1", "2001:0:808:808::f7f7:f7f7", "64:ff9b::808:808", "::8.8.8.8")
    private = ("::ffff:10.0.0.5", "2002:a00:5::1", "2001:0:808:808::f5ff:fffa", "64:ff9b::a00:5", "64:ff9b::7f00:1")
    private += ("::10.0.0.5", "::1", "::")
    assert [ip for ip in public if remote_gpu.is_self_hosted(f"http://[{ip}]/v1")] == []
    assert [ip for ip in private if not remote_gpu.is_self_hosted(f"http://[{ip}]/v1")] == []


def test_unmanaged_matches_live_ollama_services_by_host_and_port() -> None:
    """A URL is managed when a live iris ollama service has the same host (by name or address) and port."""
    services = [
        {"id": "ollama-dragon", "adapter": "ollama", "base_url": "http://192.168.1.20:11434"},
        {"id": "ollama-old", "adapter": "ollama", "base_url": "http://10.0.0.5:11434", "lapsed": True},
        {"id": "comfy", "adapter": "comfyui", "base_url": "http://10.0.0.6:11434"},
    ]
    urls = {
        "prose": "http://ollama.lan:11434/v1",  # a name for the dragon service's address: managed
        "refine": "http://192.168.1.20:8080/v1",  # same host, another port: not that service
        "verify": "http://10.0.0.5:11434/v1",  # its service lapsed
        "other": "http://10.0.0.6:11434/v1",  # a comfyui service is not an Ollama
        "cloud": "https://api.cloud.example/v1",  # public: never flagged
    }
    assert remote_gpu.unmanaged(urls, services) == {
        "refine": "http://192.168.1.20:8080/v1",
        "verify": "http://10.0.0.5:11434/v1",
        "other": "http://10.0.0.6:11434/v1",
    }


@pytest.mark.parametrize(
    "url",
    [
        "http://alice:hunter/22@10.0.0.5:11434/v1",  # urlsplit ends the host part at the "/": "alice:hunter" is left
        "http://alice:hunter?22@10.0.0.5:11434/v1",
        "http://alice:hunter#22@10.0.0.5:11434/v1",
        "http://alice:hunter22@[::1/v1",  # won't parse at all
        "http://alice@corp.com:hunter/22@10.0.0.5:11434/v1",  # an "@" in the user name: "corp.com:hunter" is left
        "alice:hunter22@10.0.0.9:11434/v1",  # no scheme: "alice" would be read as one
    ],
)
def test_a_log_line_never_carries_part_of_a_password(url: str) -> None:
    """A password with an unencoded ``/``, ``?`` or ``#`` cuts the host part short, so there is no ``@`` to cut
    the userinfo at: the endpoint is then not printed, rather than ``http://alice:hunter``
    (audit pack-argus-lens-62acf3fe2d)."""
    shown = remote_gpu._redacted(url)
    assert "alice" not in shown and "hunter" not in shown and "22" not in shown, shown


def test_a_well_formed_url_is_still_logged_as_its_host_and_port() -> None:
    """Userinfo, path and query go; the scheme, host and port stay."""
    assert remote_gpu._redacted("http://user:pass@10.0.0.5:11434/v1?key=1") == "http://10.0.0.5:11434"
    assert remote_gpu._redacted("https://ollama.lan/v1") == "https://ollama.lan"


def test_a_service_url_that_will_not_parse_matches_nothing() -> None:
    """iris's ``GET /services`` can list a ``base_url`` ``urlsplit`` refuses (an unclosed IPv6 bracket). It is no
    endpoint, as the docstring of ``_endpoint`` says, not a ``ValueError`` out of the check
    (audit pack-argus-lens-1f0967a4bc)."""
    services = [
        {"id": "ollama-broken", "adapter": "ollama", "base_url": "http://[::1"},
        {"id": "ollama-dragon", "adapter": "ollama", "base_url": "http://192.168.1.20:11434"},
    ]
    urls = {"prose": "http://ollama.lan:11434/v1", "verify": "http://10.0.0.5:11434/v1"}
    assert remote_gpu.unmanaged(urls, services) == {"verify": "http://10.0.0.5:11434/v1"}
    assert remote_gpu._endpoint("http://[::1") is None
    assert remote_gpu._endpoint("http://10.0.0.5:notaport/v1") is None


def test_redacted_returns_placeholder_for_malformed_url() -> None:
    """Logging a malformed bracketed IPv6 URL returns a safe placeholder instead of raising ValueError."""
    assert remote_gpu._redacted("http://[::1/x") == "<unparseable url>"
    assert remote_gpu._redacted("http://user:pw@host:11434/v1") == "http://host:11434"


def test_lifespan_logs_remote_model_check_failure(monkeypatch) -> None:
    """An exception from check_remote_models in lifespan is logged rather than lost on a discarded future."""
    pytest.importorskip("fastapi")
    import time

    from fastapi.testclient import TestClient

    from argus_lens import server
    from argus_lens.server import create_app

    from .test_meta_endpoints import _StubBackend

    logged: list[tuple[str, dict]] = []

    class _SpyLogger:
        def warning(self, event: str, **kwargs) -> None:
            logged.append((event, kwargs))

        def info(self, *_args, **_kwargs) -> None:
            pass

    def _boom(_engine) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(remote_gpu, "check_remote_models", _boom)
    monkeypatch.setattr(server, "logger", _SpyLogger())
    with TestClient(create_app(open_without_token=True, default_backend=_StubBackend())):
        deadline = time.monotonic() + 2.0
        while not logged and time.monotonic() < deadline:
            time.sleep(0.01)
    assert any(event == "remote_model_check_failed" and "boom" in kw.get("error", "") for event, kw in logged)


def _engine() -> ArgusLens:
    """A hybrid with remote prose, an OpenAI-compatible refiner, and a VQA verifier behind a text router."""
    prose = OpenAICompatBackend(base_url="http://ollama.lan:11434/v1", model_id="qwen3-vl:8b")
    pipeline = HybridPipeline(tag_backend=_StubTag("1girl"), prose_backend=prose)
    refiner = Refiner(OpenAICompatRewriter(base_url="http://gpu-box:11434/v1", model_id="qwen3:8b"))
    vqa = OpenAICompatVQAVerifier(base_url="http://10.0.0.5:11434/v1")
    verifier = TextRoutingVerifier(vqa, [OpenAICompatVQAVerifier(base_url="http://10.0.0.7/v1")])
    return ArgusLens(backend=pipeline, refiner=refiner, verifier=verifier)


def test_remote_model_urls_finds_prose_refine_and_verifier() -> None:
    """Each remote role is found, a verifier through the routing wrapper that holds it."""
    assert remote_gpu.remote_model_urls(_engine()) == {
        "prose": "http://ollama.lan:11434/v1",
        "refine": "http://gpu-box:11434/v1",
        "verify": "http://10.0.0.5:11434/v1",
    }
    local = ArgusLens(backend=HybridPipeline(tag_backend=_StubTag("1girl"), prose_backend=_StubProse("a woman")))
    assert remote_gpu.remote_model_urls(local) == {}


def test_check_warns_for_each_unmanaged_self_hosted_model(monkeypatch) -> None:
    """With a broker configured, a self-hosted model no iris ollama service serves is a warning naming its role."""
    monkeypatch.setenv("ARGUS_GPU_BROKER_URL", "http://iris:8700")
    monkeypatch.setenv("ARGUS_GPU_BROKER_TOKEN", "secret")
    seen: list[tuple[str, str | None]] = []

    def _services(url: str, token: str | None) -> list[dict]:
        seen.append((url, token))
        return [{"id": "ollama-dragon", "adapter": "ollama", "base_url": "http://192.168.1.20:11434"}]

    monkeypatch.setattr(remote_gpu, "_iris_services", _services)
    with capture_logs() as logs:
        found = remote_gpu.check_remote_models(_engine())
    assert seen == [("http://iris:8700", "secret")]
    assert found == {"verify": "http://10.0.0.5:11434/v1"}  # prose and refine reach the dragon service
    warnings = [e for e in logs if e["event"] == "remote_model_not_iris_managed"]
    assert [(w["role"], w["endpoint"]) for w in warnings] == [("verify", "http://10.0.0.5:11434")]


def test_check_is_a_no_op_without_a_broker(monkeypatch) -> None:
    """No ARGUS_GPU_BROKER_URL: nothing to compare against, and nothing is fetched."""
    monkeypatch.delenv("ARGUS_GPU_BROKER_URL", raising=False)
    monkeypatch.setattr("argus_cortex.settings.get", lambda name, default=None: default)
    monkeypatch.setattr(remote_gpu, "_iris_services", lambda *a: pytest.fail("fetched without a broker"))
    assert remote_gpu.check_remote_models(_engine()) == {}


def test_an_unreachable_broker_is_one_warning_never_an_error(monkeypatch) -> None:
    """The check runs at startup: a broker it can't read is reported, and the caption goes on."""
    monkeypatch.setenv("ARGUS_GPU_BROKER_URL", "http://iris:8700")

    def _down(*_args):
        raise OSError("connection refused")

    monkeypatch.setattr(remote_gpu, "_iris_services", _down)
    with capture_logs() as logs:
        assert remote_gpu.check_remote_models(_engine()) == {}
    assert [e["event"] for e in logs] == ["remote_model_check_failed"]


def test_serve_runs_the_check_at_startup(monkeypatch) -> None:
    """The server's lifespan runs the check (off the event loop) for its default engine."""
    import threading

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from argus_lens.server import create_app
    from tests.test_meta_endpoints import _StubBackend

    ran = threading.Event()
    checked: list = []

    def _check(engine) -> None:
        checked.append(engine)
        ran.set()

    monkeypatch.setattr(remote_gpu, "check_remote_models", _check)
    monkeypatch.delenv("LENS_SOURCE_PATH", raising=False)
    default = _StubBackend()
    with TestClient(create_app(open_without_token=True, default_backend=default)):
        assert ran.wait(5)
    assert len(checked) == 1 and checked[0].backend is default  # the default engine, once


def test_a_failed_lookup_is_not_cached(monkeypatch) -> None:
    """A DNS failure (resolver not up yet) is asked again: caching it would leave the URL unleased until restart."""
    import socket

    answers = [OSError("no resolver yet"), [(socket.AF_INET, 0, 0, "", ("10.0.0.7", 0))]]

    def fake_getaddrinfo(host, port):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(remote_gpu.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(remote_gpu, "_RESOLVED", {})
    assert remote_gpu._resolve("ollama-box") == frozenset()
    assert remote_gpu._resolve("ollama-box") == {"10.0.0.7"}
    assert remote_gpu._resolve("ollama-box") == {"10.0.0.7"}  # an answer is cached: no third lookup


def test_a_cached_dns_answer_expires(monkeypatch) -> None:
    """A re-addressed host is classified by its new address once the cached answer's TTL has passed."""
    clock = [1000.0]
    monkeypatch.setattr(remote_gpu.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(remote_gpu, "_RESOLVED", {})
    monkeypatch.setattr(remote_gpu, "_RESOLVED_TTL_S", 300.0, raising=False)
    answer = ["192.168.1.20"]
    lookups: list[str] = []

    def _getaddrinfo(host, *_args):
        lookups.append(host)
        return [(2, 1, 6, "", (answer[0], 0))]

    monkeypatch.setattr(remote_gpu.socket, "getaddrinfo", _getaddrinfo)
    assert remote_gpu._resolve("gpu-box") == {"192.168.1.20"}
    answer[0] = "8.8.8.8"  # the record is re-pointed
    clock[0] += 299.0
    assert remote_gpu._resolve("gpu-box") == {"192.168.1.20"} and len(lookups) == 1  # still cached
    clock[0] += 1.0
    assert remote_gpu._resolve("gpu-box") == {"8.8.8.8"} and len(lookups) == 2  # expired: asked again


def test_a_full_dns_cache_still_caches_new_hosts(monkeypatch) -> None:
    """A full cache makes room (expired answers first, then the oldest) instead of never caching a new host."""
    clock = [1000.0]
    monkeypatch.setattr(remote_gpu.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(remote_gpu, "_RESOLVED", {})
    monkeypatch.setattr(remote_gpu, "_RESOLVED_MAX", 2)
    monkeypatch.setattr(remote_gpu, "_RESOLVED_TTL_S", 300.0, raising=False)
    lookups: list[str] = []

    def _getaddrinfo(host, *_args):
        lookups.append(host)
        return [(2, 1, 6, "", ("192.168.1.20", 0))]

    monkeypatch.setattr(remote_gpu.socket, "getaddrinfo", _getaddrinfo)
    for host in ("a", "b", "c", "c"):
        remote_gpu._resolve(host)
    assert lookups == ["a", "b", "c"]  # c was cached although the cache was full
    assert set(remote_gpu._RESOLVED) == {"b", "c"}  # the oldest answer made room


def test_concurrent_lookups_never_break_the_dns_cache(monkeypatch) -> None:
    """Another thread's lookup landing while a full cache is evicting waits its turn instead of raising (#9275355eca)."""
    import threading

    clock = [1000.0]
    monkeypatch.setattr(remote_gpu.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(remote_gpu, "_RESOLVED_MAX", 2)
    monkeypatch.setattr(remote_gpu, "_RESOLVED_TTL_S", 300.0, raising=False)
    monkeypatch.setattr(remote_gpu.socket, "getaddrinfo", lambda host, *_: [(2, 1, 6, "", ("192.168.1.20", 0))])
    racer = threading.Thread(target=remote_gpu._resolve, args=("racer",), daemon=True)
    fired = []

    class _Racing(dict):
        """A dict whose eviction scan lets another thread's lookup run part-way through it."""

        def items(self):  # noqa: ANN202
            for i, item in enumerate(super().items()):
                if i == 1 and not fired:
                    fired.append(True)
                    racer.start()
                    racer.join(0.5)  # unguarded, it changes the dict mid-scan; guarded, it waits for the lock
                yield item

    monkeypatch.setattr(remote_gpu, "_RESOLVED", _Racing({"a": (0.0, frozenset()), "b": (0.0, frozenset())}))
    assert remote_gpu._resolve("main") == {"192.168.1.20"}
    racer.join(5)
    assert not racer.is_alive() and fired
    assert {"main", "racer"} <= set(remote_gpu._RESOLVED)


def test_iris_services_withholds_bearer_token_over_plain_http(monkeypatch) -> None:
    """_iris_services never sends the broker token over plain http:// unless loopback or allow-listed."""
    import httpx

    seen_headers: list[dict[str, str]] = []

    def _fake_get(url: str, *, headers: dict[str, str], **_kwargs):
        seen_headers.append(dict(headers))
        return httpx.Response(200, json=[], request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.delenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", raising=False)

    with capture_logs() as logs:
        remote_gpu._iris_services("http://iris.lan:8700", "secret-tok")
    assert seen_headers[-1] == {}
    assert any(e["event"] == "broker_token_refused_plaintext_http" for e in logs)

    remote_gpu._iris_services("https://iris.lan:8700", "secret-tok")
    assert seen_headers[-1] == {"Authorization": "Bearer secret-tok"}

    remote_gpu._iris_services("http://127.0.0.1:8700", "secret-tok")
    assert seen_headers[-1] == {"Authorization": "Bearer secret-tok"}

    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", "iris.lan:8700")
    remote_gpu._iris_services("http://iris.lan:8700", "secret-tok")
    assert seen_headers[-1] == {"Authorization": "Bearer secret-tok"}
