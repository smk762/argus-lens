"""Remote models (prose, refine, verify) lease ollama:<model> from argus-iris, never nested in lens's own lease (#200)."""

from __future__ import annotations

import contextlib
import types
from typing import Any

import pytest
from PIL import Image
from structlog.testing import capture_logs

from argus_lens import remote_gpu
from argus_lens.backends.hybrid import HybridPipeline
from argus_lens.backends.openai_compat import OpenAICompatBackend
from argus_lens.engine import LEASE_KIND_BATCH, ArgusLens
from argus_lens.reconcile.verifiers.openai_compat import OpenAICompatVQAVerifier
from argus_lens.refine.openai_compat import OpenAICompatRewriter
from argus_lens.refine.refiner import Refiner
from argus_lens.types import BackendKind
from tests.test_eval import _StubProse, _StubTag

_IMG = Image.new("RGB", (8, 8))
_PROSE_URL = "http://192.168.1.20:11434/v1"
_GRANT = "http://10.0.0.9:11434"  # the Ollama iris placed the call on


class _Broker:
    """A broker double: records each lease, refuses one taken inside another, grants ollama targets *grant*."""

    name = "broker"

    def __init__(self, grant: str | None = _GRANT) -> None:
        self.grant = grant
        self.held = 0
        self.leases: list[dict[str, Any]] = []
        self.events: list[tuple[str, str]] = []  # ("acquire" | "release", kind), in the order the engine made them
        self.grants_issued = 0
        self.releases = 0

    @contextlib.contextmanager
    def lease(self, *, caller: str, min_vram_mb: int, **kwargs: Any):  # noqa: ANN201, D102
        assert self.held == 0, f"{caller} leased while another lease was held"
        self.leases.append({"caller": caller, "min_vram_mb": min_vram_mb, **kwargs})
        kind = str(kwargs.get("kind"))
        self.events.append(("acquire", kind))
        self.held += 1
        try:
            remote = str(kwargs.get("target") or "").startswith("ollama:")
            self.grants_issued += 1
            yield types.SimpleNamespace(base_url=self.grant if remote else None)
        finally:
            self.held -= 1
            self.releases += 1
            self.events.append(("release", kind))


class _Remote:
    """Stands in for cortex's RemoteBackend: records the base_url of each call and answers *content*."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[str | None] = []

    def post_json(self, path: str, payload: dict, *, attempts: int = 3, base_url: str | None = None, **_: Any):  # noqa: ANN201, D102
        self.calls.append(base_url)
        return {"choices": [{"message": {"content": self.content}}]}

    def unload(self) -> None:  # noqa: D102
        pass


@pytest.fixture
def iris_serves(monkeypatch) -> list[str]:
    """iris serves every self-hosted URL; returns the URLs it was asked about."""
    asked: list[str] = []

    def serves(self, url: str) -> bool:
        asked.append(url)
        return remote_gpu.is_self_hosted(url)

    monkeypatch.setattr(remote_gpu.IrisServices, "serves", serves)
    return asked


def _remote_prose(monkeypatch, content: str = "A woman in a blue dress.", url: str = _PROSE_URL):
    """An openai-compat prose backend whose HTTP is a recording double."""
    prose = OpenAICompatBackend(base_url=url, model_id="qwen3-vl:8b-instruct")
    fake = _Remote(content)
    monkeypatch.setattr(prose, "load", lambda device="auto": setattr(prose, "_remote", fake))
    return prose, fake


def _ollama_leases(broker: _Broker) -> list[dict[str, Any]]:
    """The leases on ollama targets."""
    return [lease for lease in broker.leases if str(lease.get("target") or "").startswith("ollama:")]


def test_granted_url_keeps_the_configured_path() -> None:
    """iris grants an Ollama root; lens calls /v1 under it. No grant is None: the caller keeps the configured URL."""
    assert remote_gpu.granted_url("http://10.0.0.9:11434", _PROSE_URL) == "http://10.0.0.9:11434/v1"
    assert remote_gpu.granted_url("http://10.0.0.9:11434/", _PROSE_URL) == "http://10.0.0.9:11434/v1"
    assert remote_gpu.granted_url("http://10.0.0.9:8080/v1/", _PROSE_URL) == "http://10.0.0.9:8080/v1"
    assert remote_gpu.granted_url(None, _PROSE_URL) is None


def test_a_grant_without_a_scheme_is_an_http_url_not_itself() -> None:
    """``urlsplit("node:11434")`` reads ``node`` as the scheme and ``11434`` as a path, so the grant used to come
    back unchanged: no URL a client can call, and without the configured ``/v1``
    (audit pack-argus-lens-3c16c0e646)."""
    assert remote_gpu.granted_url("node:11434", _PROSE_URL) == "http://node:11434/v1"
    assert remote_gpu.granted_url("localhost:11434/", _PROSE_URL) == "http://localhost:11434/v1"
    assert remote_gpu.granted_url("10.0.0.9:8080/api/v1/", _PROSE_URL) == "http://10.0.0.9:8080/api/v1"
    assert remote_gpu.granted_url("  ", _PROSE_URL) is None


@pytest.mark.parametrize("grant", ["ftp://node:11434", "http://", "http:///v1", "http://[::1"])
def test_a_grant_that_is_no_http_url_names_nothing_to_call(grant: str) -> None:
    """None, and the reason is logged; the lease then fails the call (test_a_grant_that_names_no_host_fails_the_call)."""
    with capture_logs() as logs:
        assert remote_gpu.granted_url(grant, _PROSE_URL) is None
    assert [e["event"] for e in logs] == ["remote_grant_unusable"]


def test_hybrid_leases_its_tag_stage_then_the_remote_prose_separately(monkeypatch, iris_serves) -> None:
    """A local tagger + remote prose: the in-process lease covers the tags only, then prose leases ollama:<model>."""
    prose, fake = _remote_prose(monkeypatch)
    pipeline = HybridPipeline(tag_backend=_StubTag("1girl, blue_dress"), prose_backend=prose)
    pipeline.tag_backend.requires_gpu = True  # a local tag stage
    broker = _Broker()
    result = ArgusLens(backend=pipeline, coordinator=broker).caption(_IMG)

    assert [lease.get("kind") for lease in broker.leases] == ["caption", "prose"]  # _Broker refuses nesting
    (remote,) = _ollama_leases(broker)
    assert remote["target"] == "ollama:qwen3-vl:8b-instruct"
    assert remote["priority"] == "interactive"
    assert (remote["min_vram_mb"], remote["model_mb"]) == (8000, 6500)
    assert fake.calls == ["http://10.0.0.9:11434/v1"]  # sent where iris placed it
    assert "blue dress" in result.caption_variants["training_prose"]


def test_hybrid_with_a_cloud_prose_leases_its_tag_stage_alone() -> None:
    """The cloud call needs no GPU: the lease covers the tagger, sized for it, and is released before the call."""
    broker = _Broker()
    held_during_prose: list[int] = []

    class _CloudProse(_StubProse):
        kind = BackendKind.CLOUD

        def caption_image(self, image: Image.Image) -> str:
            held_during_prose.append(broker.held)
            return super().caption_image(image)

    tagger = _StubTag("1girl, blue_dress")
    tagger.name = "wd14"
    tagger.requires_gpu = True
    pipeline = HybridPipeline(tag_backend=tagger, prose_backend=_CloudProse("A woman in a blue dress."))
    ArgusLens(backend=pipeline, coordinator=broker).caption(_IMG)

    assert [(lease["kind"], lease["min_vram_mb"]) for lease in broker.leases] == [("caption", 1500)]
    assert held_during_prose == [0]


def test_a_remote_backend_alone_leases_at_batch_priority_in_a_batch(monkeypatch, iris_serves) -> None:
    """No in-process lease for a remote-only backend; a batch's prose leases as batch work."""
    prose, fake = _remote_prose(monkeypatch)
    broker = _Broker()
    ArgusLens(backend=prose, coordinator=broker).caption(_IMG, lease_kind=LEASE_KIND_BATCH)
    assert [(lease["kind"], lease["priority"]) for lease in broker.leases] == [("prose", "batch")]
    assert fake.calls == ["http://10.0.0.9:11434/v1"]


def test_a_cloud_or_unserved_url_is_not_leased(monkeypatch) -> None:
    """A URL iris doesn't serve (here: none) runs unleased at its configured address, as before."""
    monkeypatch.setattr(remote_gpu.IrisServices, "serves", lambda self, url: False)
    prose, fake = _remote_prose(monkeypatch, url="https://api.cloud.example/v1")
    broker = _Broker()
    ArgusLens(backend=prose, coordinator=broker).caption(_IMG)
    assert broker.leases == []
    assert fake.calls == [None]


def test_no_broker_means_no_remote_lease(monkeypatch, iris_serves) -> None:
    """The host-local flock (or no coordinator) never gates a remote call."""
    prose, fake = _remote_prose(monkeypatch)
    lock = _Broker()
    lock.name = "lease"
    ArgusLens(backend=prose, coordinator=lock).caption(_IMG)
    assert lock.leases == [] and iris_serves == []
    assert fake.calls == [None]


def test_the_refiner_leases_its_model_as_refine(monkeypatch, iris_serves) -> None:
    """The refiner's rewrite call leases ollama:<refine model> after the caption's own lease is released."""
    prose, _ = _remote_prose(monkeypatch)
    rewriter = OpenAICompatRewriter(base_url="http://192.168.1.21:11434/v1", model_id="qwen3:8b")
    fake = _Remote('{"training_prose": "A woman in a blue dress."}')
    rewriter._remote = fake
    broker = _Broker()
    engine = ArgusLens(backend=prose, coordinator=broker, refiner=Refiner(rewriter))
    engine.caption(_IMG, lease_kind=LEASE_KIND_BATCH)
    # The caption's own (prose) lease is released before the refine lease is taken, and nothing is left held.
    # (The refiner makes one rewriter call per lease pair; the order is what matters, not the count.)
    assert broker.events[:2] == [("acquire", "prose"), ("release", "prose")]
    refine_events = broker.events[2:]
    assert refine_events and refine_events == [("acquire", "refine"), ("release", "refine")] * (len(refine_events) // 2)
    assert len(broker.events) % 2 == 0 and broker.held == 0 and broker.releases == len(broker.leases)
    refines = [lease for lease in broker.leases if lease["kind"] == "refine"]
    assert refines and all(lease["target"] == "ollama:qwen3:8b" for lease in refines)
    assert all(lease["priority"] == "batch" for lease in refines)
    # Sent to the Ollama the broker granted, under the rewriter's own /v1 path: not its configured host.
    assert fake.calls and set(fake.calls) == {remote_gpu.granted_url(_GRANT, rewriter.base_url)}
    assert remote_gpu.granted_url(_GRANT, rewriter.base_url) == "http://10.0.0.9:11434/v1" != rewriter.base_url


def test_a_vqa_verifier_leases_each_question_as_verify(monkeypatch, iris_serves) -> None:
    """Reconciling runs after the caption's lease; each VQA question leases ollama:<verifier model>."""
    prose, _ = _remote_prose(monkeypatch, content="A woman in a blue dress.")
    pipeline = HybridPipeline(tag_backend=_StubTag("1girl, red_dress"), prose_backend=prose)
    pipeline.tag_backend.requires_gpu = True
    verifier = OpenAICompatVQAVerifier(base_url="http://192.168.1.22:11434/v1", model_id="qwen3-vl:8b-instruct")
    asked: list[str | None] = []

    def ask(model_id, image_url, prompt, *, max_tokens=10, attempts=3, base_url=None):  # noqa: ANN001, ANN202
        asked.append(base_url)
        return "red"

    monkeypatch.setattr(verifier._chat, "ask", ask)
    broker = _Broker()
    ArgusLens(backend=pipeline, coordinator=broker, verifier=verifier).caption(_IMG)
    # The tag stage's lease and the prose lease are each released before the next is taken, then every question
    # takes and releases a verify lease of its own: one lease per question asked, none held across two, none left.
    assert broker.events[:4] == [
        ("acquire", "caption"),
        ("release", "caption"),
        ("acquire", "prose"),
        ("release", "prose"),
    ]
    assert asked and broker.events[4:] == [("acquire", "verify"), ("release", "verify")] * len(asked)
    assert broker.held == 0 and broker.releases == len(broker.leases)
    verifies = [lease for lease in broker.leases if lease["kind"] == "verify"]
    assert len(verifies) == len(asked)
    assert all(lease["target"] == "ollama:qwen3-vl:8b-instruct" for lease in verifies)
    assert set(asked) == {"http://10.0.0.9:11434/v1"}


def test_iris_unreadable_means_unleased_not_failed(monkeypatch) -> None:
    """A /services read that fails leases nothing; the call goes to its configured URL."""

    def _down(*_args):
        raise OSError("connection refused")

    monkeypatch.setattr(remote_gpu, "_iris_services", _down)
    services = remote_gpu.IrisServices("http://iris:8700", None)
    assert not services.serves(_PROSE_URL)
    prose, fake = _remote_prose(monkeypatch)
    broker = _Broker()
    ArgusLens(backend=prose, coordinator=broker).caption(_IMG)
    assert broker.leases == [] and fake.calls == [None]


def test_a_failed_refresh_keeps_the_last_good_services_and_retries_sooner(monkeypatch) -> None:
    """A transient /services error doesn't hide live services for a whole TTL; the next read comes after retry_s."""
    clock = [1000.0]
    monkeypatch.setattr(remote_gpu.time, "monotonic", lambda: clock[0])
    replies: list[Any] = [[{"adapter": "ollama", "base_url": "http://192.168.1.20:11434"}], OSError("blip")]
    reads: list[float] = []

    def _read(*_args):
        reads.append(clock[0])
        reply = replies.pop(0) if replies else [{"adapter": "ollama", "base_url": "http://192.168.1.20:11434"}]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(remote_gpu, "_iris_services", _read)
    services = remote_gpu.IrisServices("http://iris:8700", None, ttl_s=300.0)  # retries after 15 s by default
    assert services.serves(_PROSE_URL)
    clock[0] += 300.0  # stale: this read fails
    assert services.serves(_PROSE_URL)  # ...but the last good snapshot still serves it
    clock[0] += 10.0
    assert services.serves(_PROSE_URL) and len(reads) == 2  # not retried before retry_s
    clock[0] += 5.0
    assert services.serves(_PROSE_URL) and len(reads) == 3  # retried after retry_s, not a whole TTL


def test_a_slow_refresh_does_not_hold_up_callers_with_a_snapshot(monkeypatch) -> None:
    """While one thread waits on a stalled GET /services, another caller answers from the last snapshot."""
    import threading

    clock = [1000.0]
    monkeypatch.setattr(remote_gpu.time, "monotonic", lambda: clock[0])
    live = [{"adapter": "ollama", "base_url": "http://192.168.1.20:11434"}]
    stalled, release = threading.Event(), threading.Event()
    reads: list[int] = []

    def _read(*_args):
        reads.append(1)
        if len(reads) > 1:  # the refresh: the broker stalls until the test lets it go
            stalled.set()
            release.wait(5)
        return live

    monkeypatch.setattr(remote_gpu, "_iris_services", _read)
    services = remote_gpu.IrisServices("http://iris:8700", None, ttl_s=300.0)
    assert services.serves(_PROSE_URL)
    clock[0] += 300.0  # stale: the next caller refreshes, and the broker stalls
    refresher = threading.Thread(target=services.serves, args=(_PROSE_URL,))
    refresher.start()
    try:
        assert stalled.wait(5)
        answers: list[bool] = []
        other = threading.Thread(target=lambda: answers.append(services.serves(_PROSE_URL)))
        other.start()
        other.join(1)
        assert answers == [True], "a caller with a snapshot waited on another thread's refresh"
        assert len(reads) == 2  # one refresh in flight, not one per caller
    finally:
        release.set()
        refresher.join(5)


def test_remote_leases_mirror_the_broker_without_its_flock_fallback(monkeypatch) -> None:
    """While iris is unreachable a remote call runs unleased: the local flock can't speak for another host's GPU."""
    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", "iris:8700")  # cortex 0.20: else no admin token over http
    from argus_cortex.gpu import LeaseCoordinator, NullCoordinator
    from argus_cortex.gpu_broker import BrokerCoordinator

    broker = BrokerCoordinator(
        "http://iris:8700", tenant="argus-lens", fallback=LeaseCoordinator(), detect_container=False
    )
    mirrored = remote_gpu.remote_coordinator(broker)
    assert isinstance(mirrored, BrokerCoordinator) and mirrored is not broker
    assert mirrored.url == broker.url and mirrored.tenant == "argus-lens"
    assert isinstance(mirrored.fallback, NullCoordinator)
    # The mirror re-posts the manifest to /tenants, so it carries lens's admin token too, or iris could lose it.
    with_token = BrokerCoordinator(
        "http://iris:8700", tenant="argus-lens", admin_token="s3cret", detect_container=False
    )
    assert remote_gpu.remote_coordinator(with_token)._admin_token == "s3cret"
    lock = types.SimpleNamespace(name="lease")
    assert remote_gpu.remote_coordinator(lock) is None
    assert remote_gpu.remote_coordinator(None) is None


def test_outside_an_engine_caption_nothing_is_leased() -> None:
    """A client used on its own (no engine scope) calls its configured URL."""
    with remote_gpu.remote_call("prose", "m", _PROSE_URL) as url:
        assert url is None


def test_a_grant_on_a_routable_host_is_handed_back_and_the_configured_url_called(monkeypatch, iris_serves) -> None:
    """iris naming a public Ollama never sends the prompt and image off the LAN: lens calls its own URL, unleased."""
    from structlog.testing import capture_logs

    prose, fake = _remote_prose(monkeypatch)
    broker = _Broker(grant="http://8.8.8.8:11434")
    held_at_call: list[int] = []
    post_json = fake.post_json
    monkeypatch.setattr(fake, "post_json", lambda *a, **k: held_at_call.append(broker.held) or post_json(*a, **k))
    with capture_logs() as logs:
        ArgusLens(backend=prose, coordinator=broker).caption(_IMG)
    assert fake.calls == [None]  # the configured (self-hosted) URL, not the granted one
    assert broker.grants_issued == 1  # a grant was actually acquired, not skipped
    assert held_at_call == [0]  # the grant was released before the call: it ran unleased
    assert broker.releases == 1 and broker.held == 0  # handed back, and still released after caption()
    (warning,) = [e for e in logs if e["event"] == "remote_lease_grant_not_self_hosted"]
    assert warning["endpoint"] == "http://8.8.8.8:11434" and warning["role"] == "prose"


@pytest.mark.parametrize("grant", ["http:///v1", "ftp://node:11434", "http://[::1"])
def test_a_grant_that_names_no_host_fails_the_call(monkeypatch, iris_serves, grant) -> None:
    """ADR 0023: nothing runs unleased on a GPU iris is placing others on, so the grant goes back and the call fails
    (pack 3ecf718bff)."""
    prose, fake = _remote_prose(monkeypatch)
    broker = _Broker(grant=grant)
    with capture_logs() as logs, pytest.raises(remote_gpu.GrantHostUnresolvable, match="not an http"):
        ArgusLens(backend=prose, coordinator=broker).caption(_IMG)
    assert fake.calls == []  # neither the granted URL nor the configured one
    assert broker.grants_issued == 1 and broker.releases == 1 and broker.held == 0
    (error,) = [e for e in logs if e["event"] == "remote_lease_grant_unresolvable"]
    assert error["role"] == "prose" and error["log_level"] == "error"


def test_a_call_unleased_because_iris_is_unreachable_is_logged(monkeypatch, iris_serves) -> None:
    """ADR 0017's exception runs the call, but never silently: each unleased call is a countable warning."""
    from structlog.testing import capture_logs

    class _Unreachable(_Broker):
        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **kwargs: Any):  # noqa: ANN201, D102
            self.leases.append({"caller": caller, **kwargs})
            yield types.SimpleNamespace(base_url=None, via="fallback")  # cortex's handle when iris can't be reached

    prose, fake = _remote_prose(monkeypatch)
    with capture_logs() as logs:
        ArgusLens(backend=prose, coordinator=_Unreachable()).caption(_IMG)
    assert fake.calls == [None]  # the call still runs, at its configured URL
    (warning,) = [e for e in logs if e["event"] == "remote_call_unleased"]
    assert warning["role"] == "prose" and warning["target"] == "ollama:qwen3-vl:8b-instruct"
    assert warning["endpoint"] == "http://192.168.1.20:11434"


def _unresolvable(monkeypatch, *names: str) -> None:
    """*names* resolve to no address, as a LAN name does inside a container that lacks the LAN's DNS."""
    resolve = remote_gpu._resolve
    monkeypatch.setattr(remote_gpu, "_resolve", lambda host: frozenset() if host in names else resolve(host))


def test_a_grant_whose_host_does_not_resolve_fails_the_call(monkeypatch, iris_serves) -> None:
    """#260: an unresolvable grant is not taken for a public address. The grant is handed back and the call fails."""
    from structlog.testing import capture_logs

    _unresolvable(monkeypatch, "node-a")
    prose, fake = _remote_prose(monkeypatch)
    broker = _Broker(grant="http://node-a:11434")
    with capture_logs() as logs, pytest.raises(remote_gpu.GrantHostUnresolvable, match="'node-a' does not resolve"):
        ArgusLens(backend=prose, coordinator=broker).caption(_IMG)
    assert fake.calls == []  # nothing ran, at the granted URL or unleased at the configured one
    assert broker.grants_issued == 1 and broker.releases == 1 and broker.held == 0  # handed back
    events = [e["event"] for e in logs]
    assert "remote_lease_grant_not_self_hosted" not in events
    (error,) = [e for e in logs if e["event"] == "remote_lease_grant_unresolvable"]
    assert error["endpoint"] == "http://node-a:11434" and error["role"] == "prose"


def test_an_unresolvable_refine_grant_keeps_the_caption_and_starts_the_cooldown(monkeypatch, iris_serves) -> None:
    """Refine catches the error like any outage: deterministic captions stay, and later images skip the endpoint."""

    class _RefineToNodeA(_Broker):
        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **kwargs: Any):  # noqa: ANN201, D102
            self.grant = "http://node-a:11434" if kwargs.get("kind") == "refine" else _GRANT
            with super().lease(caller=caller, min_vram_mb=min_vram_mb, **kwargs) as grant:
                yield grant

    _unresolvable(monkeypatch, "node-a")
    prose, prose_remote = _remote_prose(monkeypatch)
    expected_prose = prose_remote.content
    rewriter = OpenAICompatRewriter(base_url="http://192.168.1.21:11434/v1", model_id="qwen3:8b")
    rewriter._remote = fake = _Remote('{"training_prose": "A woman in a blue dress."}')
    refiner = Refiner(rewriter)
    # What assembly handed the refiner. Not a second caption() without one: the training variant drops tags at random
    # (assembly/training.py), so two captions of one image can differ.
    assembled: list[tuple[str, dict[str, str]]] = []
    refine = refiner.refine

    def spy(given, *args: Any, **kwargs: Any):  # noqa: ANN001, ANN202
        assembled.append((given.final_caption, dict(given.caption_variants)))
        return refine(given, *args, **kwargs)

    monkeypatch.setattr(refiner, "refine", spy)
    engine = ArgusLens(backend=prose, coordinator=_RefineToNodeA(), refiner=refiner)
    result = engine.caption(_IMG)
    # Kept the deterministic captions from that prose, not merely some non-empty string.
    assert result.final_caption and (result.final_caption, result.caption_variants) == assembled[0]
    assert result.raw_prose == expected_prose
    assert fake.calls == []  # the rewriter never ran, so this cannot be a parse of its reply
    # GrantHostUnresolvable is a ConnectionError: the outage path, not a parse error.
    error = result.metadata["refine"]["error"]
    assert error.startswith("GrantHostUnresolvable:")
    assert issubclass(remote_gpu.GrantHostUnresolvable, ConnectionError)
    assert not result.metadata["refine"]["accepted"]
    # Later images skip the endpoint for that cooldown, and still keep the same caption.
    skipped = engine.caption(_IMG)
    assert skipped.metadata["refine"]["skipped"] == "unavailable"
    assert skipped.final_caption and (skipped.final_caption, skipped.caption_variants) == assembled[1]
    assert "error" not in skipped.metadata["refine"]
    assert fake.calls == []


def test_host_class_tells_unresolvable_from_routable(monkeypatch) -> None:
    """A name with no addresses is neither self-hosted nor a public address; a local suffix needs no lookup."""
    _unresolvable(monkeypatch, "node-a", "node-a.lan")
    assert remote_gpu._host_class("http://node-a:11434") == "unresolvable"
    assert remote_gpu._host_class("http://node-a.lan:11434") == "self_hosted"
    assert remote_gpu._host_class("http://8.8.8.8:11434") == "routable"
    assert remote_gpu._host_class("http://10.0.0.9:11434") == "self_hosted"
    assert not remote_gpu.is_self_hosted("http://node-a:11434")
    # A scheme-less host:port is still that host. urlsplit would otherwise take the host as the scheme.
    assert remote_gpu._host_class("10.1.2.3:8188") == "self_hosted"
    assert remote_gpu._host_class("127.0.0.1:11434") == "self_hosted"
    assert remote_gpu._host_class("8.8.8.8:443") == "routable"
    assert remote_gpu._endpoint("10.1.2.3:8188")[2] == 8188


def test_a_resolver_try_again_is_asked_once_more(monkeypatch) -> None:
    """EAI_AGAIN is a blip, not a missing name: one more lookup before a grant host counts as unresolvable."""
    import socket

    answers = [
        socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"),
        [(0, 0, 0, "", ("10.0.0.9", 0))],
    ]

    def getaddrinfo(host, port):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(remote_gpu.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(remote_gpu, "_RESOLVED", {})
    assert remote_gpu._resolve("node-b") == frozenset({"10.0.0.9"})
    assert answers == []


def test_a_name_that_does_not_exist_is_asked_once(monkeypatch) -> None:
    """EAI_NONAME is an answer: no retry."""
    import socket

    calls: list[str] = []

    def getaddrinfo(host, port):
        calls.append(host)
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr(remote_gpu.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(remote_gpu, "_RESOLVED", {})
    assert remote_gpu._resolve("node-c") == frozenset()
    assert calls == ["node-c"]
