"""GPU leases for the remote models lens calls, from argus-iris (#200).

Lens's ``openai-compat`` prose backend, the refiner and the ``openai_compat`` verifier call ``/v1/chat/completions``
on a configured URL. When that URL is an Ollama, the model runs on a GPU iris manages, so each call takes a lease on
``ollama:<model>`` (kinds ``prose``, ``refine`` and ``verify`` in ``gpu-tenant.yaml``): iris can queue it by
priority, make room for it, and place it on a node that has the model. A grant's ``base_url`` names the Ollama to
call; lens keeps the configured URL's path (``/v1``) on it. The priority is the caption's: ``interactive`` for one
image, ``batch`` for ``caption-batch``.

A call is leased only when all of these hold (otherwise it runs as before, unleased):

* the coordinator is the broker (``ARGUS_GPU_BROKER_URL``). The host-local ``flock`` lease can't speak for another
  machine's GPU, so it never gates a remote call, and an unreachable broker means the call runs unleased;
* the URL is self-hosted: its host is not globally routable (loopback, private, link-local, CGNAT such as
  Tailscale) or is a ``localhost``/``.local``/``.lan``/``.internal``/``.home.arpa`` name. A public host is a
  third-party cloud API, which the suite doesn't lease;
* iris serves it: one of iris's live ``ollama`` services (``GET /services``) has the URL's host and port. A
  self-hosted URL iris doesn't serve would be refused or sent elsewhere, so it stays unleased, and
  :func:`check_remote_models` warns about it (``remote_model_not_iris_managed``) at startup.

Leases never nest: the engine takes them only outside its own in-process caption lease, and a hybrid whose prose
stage is remote leases its tag stage alone (``ArgusLens._infer``).
"""

from __future__ import annotations

import contextlib
import ipaddress
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import structlog

logger = structlog.get_logger()

_LOCAL_SUFFIXES = (".local", ".lan", ".internal", ".home.arpa")
_DEFAULT_PORTS = {"http": 80, "https": 443}
_TIMEOUT_S = 3.0


_RESOLVED: dict[str, tuple[float, frozenset[str]]] = {}
_RESOLVED_LOCK = threading.Lock()  # guards _RESOLVED; never held across a lookup
_RESOLVED_MAX = 256
_RESOLVED_TTL_S = 300.0


def _lookup(host: str) -> frozenset[str]:
    """``getaddrinfo`` for *host*, asked once more when the resolver answers "try again" (``EAI_AGAIN``).

    A grant host that does not resolve fails its call (ADR 0023), so a resolver blip should not read as a name that
    doesn't exist. A second ``EAI_AGAIN`` raises like any other lookup failure.
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        if exc.errno != socket.EAI_AGAIN:
            raise
        logger.info("resolve_retry", host=host, error=str(exc))
        infos = socket.getaddrinfo(host, None)
    return frozenset(str(info[4][0]) for info in infos)


def _resolve(host: str) -> frozenset[str]:
    """The addresses a name resolves to, cached for :data:`_RESOLVED_TTL_S`: a lease asks per call.

    An answer is kept for a bounded time, so a host that is re-addressed (a GPU box moved, a record re-pointed) is
    classified by its new addresses within minutes, not when lens restarts. Only an answer is cached. A lookup that
    fails (DNS not up yet at startup, a resolver blip) is asked again next time: caching the empty set would leave
    the URL unleased, as not self-hosted, until it expired. A full cache drops its expired answers, then its oldest.
    Leases ask from many threads at once, so the cache is read and changed under :data:`_RESOLVED_LOCK`; the lookup
    itself runs outside it, so a slow resolver holds up only its own caller.
    """
    now = time.monotonic()
    with _RESOLVED_LOCK:
        cached = _RESOLVED.get(host)
        if cached is not None and now - cached[0] < _RESOLVED_TTL_S:
            return cached[1]
    try:
        addresses = _lookup(host)
    except (OSError, UnicodeError):
        return frozenset()
    if addresses:
        with _RESOLVED_LOCK:
            _RESOLVED.pop(host, None)
            if len(_RESOLVED) >= _RESOLVED_MAX:
                for name in [name for name, (at, _) in _RESOLVED.items() if now - at >= _RESOLVED_TTL_S]:
                    del _RESOLVED[name]
            if len(_RESOLVED) >= _RESOLVED_MAX:
                del _RESOLVED[next(iter(_RESOLVED))]  # insertion order: the oldest answer
            _RESOLVED[host] = (now, addresses)
    return addresses


def _addresses(host: str) -> set[str]:
    """The IP addresses *host* is or resolves to (empty when it doesn't resolve)."""
    try:
        return {str(ipaddress.ip_address(host))}
    except ValueError:
        pass
    return set(_resolve(host))


class GrantHostUnresolvable(ConnectionError):
    """argus-iris granted an Ollama whose host name lens cannot resolve (#260), or that names no host to call.

    A :class:`ConnectionError`, so the refiner treats it as an outage and starts its cooldown.
    """


def _urlsplit(url: str):
    """``urlsplit`` of *url*, treating a scheme-less ``host:port`` as an authority.

    ``urlsplit`` only yields a hostname when the text has a scheme and ``//``. A bare ``gpu-box:8188`` would
    otherwise be parsed as scheme ``gpu-box`` and no host, and then classed as routable.
    """
    return urlsplit(url if "://" in url else f"//{url}")


#: IPv6 ranges whose low 32 bits are an IPv4 address: NAT64 (what DNS64 answers) and IPv4-compatible.
#: ``ipaddress`` calls both global whatever they embed, and has no property that unwraps them.
_IPV4_IN_LOW_BITS = (ipaddress.IPv6Network("64:ff9b::/96"), ipaddress.IPv6Network("::/96"))


def _is_routable(raw: str) -> bool:
    """Whether the address *raw* is globally routable, judged by the IPv4 address it embeds when it has one.

    A 6to4 or Teredo address is carried over the public internet to its IPv4 end, yet ``ipaddress`` calls both
    ranges non-global. ``argus_cortex.net.is_public_ip`` does too: it guards fetches, where refusing is safe.
    """
    ip = ipaddress.ip_address(raw.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if any(ip in network for network in _IPV4_IN_LOW_BITS):
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF).is_global
        ip = ip.ipv4_mapped or ip.sixtofour or (ip.teredo and ip.teredo[1]) or ip
    return ip.is_global


def _host_class(url: str) -> str:
    """``'self_hosted'``, ``'routable'`` or ``'unresolvable'`` for *url*'s host (a URL without one is routable)."""
    host = (_urlsplit(url).hostname or "").lower()
    if not host:
        return "routable"
    if host == "localhost" or host.endswith(_LOCAL_SUFFIXES):
        return "self_hosted"
    addresses = _addresses(host)
    if not addresses:
        return "unresolvable"
    # Not globally routable: loopback, private, link-local, CGNAT (Tailscale) and reserved ranges alike.
    if not all(_is_routable(raw) for raw in addresses):
        return "self_hosted"
    return "routable"


def is_self_hosted(url: str) -> bool:
    """Whether *url* points at a machine on the suite's own network rather than a third-party cloud API."""
    return _host_class(url) == "self_hosted"


def _endpoint(url: str) -> tuple[set[str], str, int | None] | None:
    """``(addresses, lower-cased host, port)`` of *url*, or None for a URL without a host or one that won't parse.

    ``urlsplit`` itself raises ``ValueError`` for some malformed URLs (an unclosed IPv6 bracket,
    ``http://[::1``), as reading the port does for a port that is no number.
    """
    try:
        parts = _urlsplit(url)
        host = (parts.hostname or "").lower()
        if not host:
            return None
        port = parts.port or _DEFAULT_PORTS.get(parts.scheme)
    except ValueError:
        return None
    return _addresses(host), host, port


def _same_endpoint(url: str, other: str) -> bool:
    """Whether two URLs reach the same host and port (by name, or by any shared address)."""
    a, b = _endpoint(url), _endpoint(other)
    if a is None or b is None or a[2] != b[2]:
        return False
    return a[1] == b[1] or bool(a[0] & b[0])


def unmanaged(urls: Mapping[str, str], services: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """The entries of *urls* (``{role: url}``) that are self-hosted but match no live iris ``ollama`` service."""
    ollama = [
        str(s.get("base_url") or "")
        for s in services
        if s.get("adapter") == "ollama" and not s.get("lapsed") and s.get("base_url")
    ]
    return {
        role: url
        for role, url in urls.items()
        if is_self_hosted(url) and not any(_same_endpoint(url, base) for base in ollama)
    }


def remote_model_urls(engine: Any) -> dict[str, str]:
    """``{role: base_url}`` of the remote OpenAI-compatible models *engine* calls: prose, refine, verify."""
    from argus_lens.backends.hybrid import HybridPipeline
    from argus_lens.backends.openai_compat import OpenAICompatBackend
    from argus_lens.reconcile.verifiers.openai_compat import OpenAICompatVQAVerifier
    from argus_lens.refine.openai_compat import OpenAICompatRewriter

    urls: dict[str, str] = {}
    backend = engine.backend
    prose = backend._prose if isinstance(backend, HybridPipeline) else backend
    if isinstance(prose, OpenAICompatBackend):
        urls["prose"] = str(prose._base_url)
    rewriter = getattr(getattr(engine, "_refiner", None), "rewriter", None)
    if isinstance(rewriter, OpenAICompatRewriter):
        urls["refine"] = rewriter.base_url
    verifier = getattr(getattr(engine, "_reconciler", None), "verifier", None)
    for _ in range(8):  # routing verifiers wrap their default: follow the chain, not a cycle
        if verifier is None:
            break
        if isinstance(verifier, OpenAICompatVQAVerifier):
            urls["verify"] = verifier.base_url
            break
        verifier = getattr(verifier, "default", None)
    return urls


def _redacted(url: str) -> str:
    """``scheme://host:port`` of *url*, for a log line: never its userinfo, path or query.

    ``urlsplit`` ends the host part at the first ``/``, ``?`` or ``#``, so a password holding one of them
    unencoded (``http://user:pa/ss@host``) leaves ``user:pa`` as the host and no ``@`` to cut at, or the wrong one
    when the user name is an email (``http://me@corp.com:pa/ss@host``). An ``@`` after the host part can't be told
    from that, so the host is then not printed at all; nor is it for a URL that won't parse. A URL with no scheme is
    read as ``host:port``, so its user name is not taken for the scheme.
    """
    try:
        parts = _urlsplit(url)
    except ValueError:
        return "<unparseable url>"
    if url.count("@") > parts.netloc.count("@"):
        return f"{parts.scheme}://<redacted>"
    return f"{parts.scheme}://{parts.netloc.rsplit('@', 1)[-1]}"


def _iris_services(broker_url: str, token: str | None) -> list[dict[str, Any]]:
    """iris's ``GET /services``."""
    import httpx
    from argus_cortex.net import PLAIN_HTTP_KEY_HOSTS_VAR, plaintext_credential_host

    headers: dict[str, str] = {}
    if token:
        if plaintext := plaintext_credential_host(broker_url):
            logger.warning(
                "broker_token_refused_plaintext_http",
                host=plaintext,
                allow_var=PLAIN_HTTP_KEY_HOSTS_VAR,
            )
        else:
            headers["Authorization"] = f"Bearer {token}"
    response = httpx.get(f"{broker_url.rstrip('/')}/services", headers=headers, timeout=_TIMEOUT_S, trust_env=False)
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, list):
        raise ValueError("GET /services did not answer a list")
    return [s for s in body if isinstance(s, dict)]


def check_remote_models(engine: Any) -> dict[str, str]:
    """Log a warning for each self-hosted remote model iris doesn't manage; return those ``{role: url}``.

    A no-op (``{}``) without ``ARGUS_GPU_BROKER_URL``. Never raises.
    """
    try:
        from argus_cortex import settings

        broker_url = settings.get("ARGUS_GPU_BROKER_URL")
        if not broker_url:
            return {}
        urls = remote_model_urls(engine)
        if not any(is_self_hosted(u) for u in urls.values()):
            return {}
        try:
            services = _iris_services(broker_url, settings.get("ARGUS_GPU_BROKER_TOKEN"))
        except Exception as exc:  # noqa: BLE001 - a startup check: report, never fail
            logger.warning("remote_model_check_failed", reason=f"could not read the broker's services: {exc}")
            return {}
        found = unmanaged(urls, services)
        for role, url in found.items():
            logger.warning(
                "remote_model_not_iris_managed",
                role=role,
                endpoint=_redacted(url),
                detail="no argus-iris ollama service serves this URL, so its GPU (or lack of one) is unseen and its "
                "calls are not queued; register the Ollama with iris, or point lens at one iris serves (#200)",
            )
        return found
    except Exception as exc:  # noqa: BLE001 - a startup check: report, never fail
        logger.warning("remote_model_check_failed", reason=str(exc))
        return {}


# --- leasing (#200) ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RemoteFootprint:
    """What one remote call asks iris for: the whole footprint, and the weights the Ollama keeps loaded after."""

    kind: str
    vram_mb: int
    model_mb: int


# The figures gpu-tenant.yaml declares for the usual models (tests/test_gpu_tenant.py keeps the two in step); iris
# uses its learned p95 per kind when that is larger. prose and verify: an 8B vision model (qwen3-vl:8b-instruct)
# and its image tokens; refine: an 8B text model (qwen3:8b) and its KV cache.
REMOTE_FOOTPRINTS: dict[str, RemoteFootprint] = {
    "prose": RemoteFootprint("prose", vram_mb=8000, model_mb=6500),
    "refine": RemoteFootprint("refine", vram_mb=6000, model_mb=5200),
    "verify": RemoteFootprint("verify", vram_mb=8000, model_mb=6500),
}

RemoteLease = Callable[[str, str, str], contextlib.AbstractContextManager[str | None]]

#: Set by the engine around the parts of a caption that hold no in-process lease; None (the default) never leases.
remote_lease: ContextVar[RemoteLease | None] = ContextVar("lens_remote_lease", default=None)


def ollama_target(model: str) -> str:
    """The lease target for an Ollama model: ``'qwen3:8b' -> 'ollama:qwen3:8b'``."""
    return f"ollama:{model.strip()}"


def granted_url(grant: str | None, configured: str) -> str | None:
    """The URL to call under a grant: the granted server with the configured path, or None for the configured URL.

    iris names an Ollama by its root (``http://node:11434``); lens's clients address the OpenAI-compatible ``/v1``
    under it. A grant that carries a path of its own is used as given.

    A grant with no scheme (``node:11434``) is read as ``http://node:11434``: ``urlsplit`` alone takes ``node``
    for the scheme and ``11434`` for a path, and the grant would come back unchanged, as no URL at all. A grant
    that is still not an http(s) URL with a host is logged and answers None too: :func:`make_remote_lease` hands it
    back and fails the call (ADR 0023).
    """
    if not grant or not grant.strip():
        return None
    given = grant.strip()
    absolute = given if "://" in given else f"http://{given}"
    try:
        parts = urlsplit(absolute)
        usable = parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        usable = False
    if not usable:
        logger.warning("remote_grant_unusable", reason="the granted base_url is not an http(s) URL with a host")
        return None
    if parts.path not in ("", "/"):
        return absolute.rstrip("/")
    return f"{parts.scheme}://{parts.netloc}{urlsplit(configured).path}".rstrip("/")


@contextlib.contextmanager
def remote_call(role: str, model: str, base_url: str) -> Iterator[str | None]:
    """Hold a lease for one *role* call to *model* at *base_url* when the engine set one; yield the URL to call.

    Yields None (call the configured URL) when no lease applies: outside an engine's caption, or for a URL the
    lease rules skip.
    """
    lease = remote_lease.get()
    if lease is None:
        yield None
        return
    with lease(role, model, base_url) as url:
        yield url


class IrisServices:
    """iris's live ``ollama`` services, read from ``GET /services`` and kept for *ttl_s*.

    A failed read keeps the last good snapshot (a transient error must not hide services iris is managing, so
    their calls would run unleased) and tries again after *retry_s* instead of a whole *ttl_s*. Only when no read
    has ever succeeded is the list empty, and then nothing is leased.
    """

    def __init__(self, broker_url: str, token: str | None, *, ttl_s: float = 300.0, retry_s: float = 15.0) -> None:
        self.broker_url = broker_url
        self.token = token
        self.ttl_s = ttl_s
        self.retry_s = retry_s
        self._lock = threading.Lock()  # guards the snapshot and its deadline, never held across a read
        self._refresh = threading.Lock()  # held by the one thread reading GET /services
        self._services: list[dict[str, Any]] = []
        self._next_read: float | None = None

    def _current(self) -> list[dict[str, Any]]:
        """The cached services, read again once due; a failed read keeps the last good ones and retries sooner.

        The read happens outside the cache lock, so a slow broker never holds up a caller that has a snapshot to
        use: one thread refreshes while the others keep using the last snapshot. Only before the first read has
        finished do callers wait for it, as there is nothing to use yet.
        """
        with self._lock:
            if self._next_read is not None and time.monotonic() < self._next_read:
                return self._services
            first = self._next_read is None
        if not self._refresh.acquire(blocking=first):
            with self._lock:  # another thread is refreshing: use the snapshot meanwhile
                return self._services
        try:
            with self._lock:  # a refresh that finished while this thread waited makes this one unnecessary
                if self._next_read is not None and time.monotonic() < self._next_read:
                    return self._services
            try:
                services, delay = _iris_services(self.broker_url, self.token), self.ttl_s
            except Exception as exc:  # noqa: BLE001 - a remote call then runs unleased; never fail a caption
                logger.warning("remote_lease_services_unreadable", reason=str(exc), kept=len(self._services))
                services, delay = None, min(self.retry_s, self.ttl_s)
            with self._lock:
                if services is not None:
                    self._services = services
                self._next_read = time.monotonic() + delay
                return self._services
        finally:
            self._refresh.release()

    def serves(self, url: str) -> bool:
        """Whether *url* is self-hosted and one of iris's live ollama services has its host and port."""
        return is_self_hosted(url) and not unmanaged({"url": url}, self._current())


def remote_coordinator(coordinator: Any) -> Any:
    """The coordinator remote leases go through, or None when they shouldn't be taken.

    Only a broker leases remote work. A cortex ``BrokerCoordinator`` is mirrored with no fallback, so that while iris
    is unreachable a remote call runs unleased instead of queueing on the host-local ``flock`` and waiting for free
    VRAM on a GPU the model doesn't use. Anything else named ``broker`` (a test double) is used as it is.
    """
    if getattr(coordinator, "name", None) != "broker":
        return None
    try:
        from argus_cortex.gpu import NullCoordinator
        from argus_cortex.gpu_broker import BrokerCoordinator
    except ImportError:  # pragma: no cover - cortex[remote] is a base dependency
        return coordinator
    if not isinstance(coordinator, BrokerCoordinator):
        return coordinator
    from argus_cortex import settings

    return BrokerCoordinator(
        coordinator.url,
        tenant=coordinator.tenant,
        token=settings.get("ARGUS_GPU_BROKER_TOKEN"),
        manifest=coordinator.manifest,
        fallback=NullCoordinator(),
        container_id=coordinator.container_id,
        detect_container=False,
        # The mirror posts the same manifest to /tenants: without lens's admin token it would re-register the tenant
        # without X-Argus-Admin-Token, and iris could lose the token it calls /admin/unload with.
        admin_token=getattr(coordinator, "_admin_token", None),
    )


def make_remote_lease(coordinator: Any, serves: Callable[[str], bool], priority: str) -> RemoteLease:
    """A :data:`RemoteLease` that leases through *coordinator* at *priority* for each URL *serves* accepts."""

    @contextlib.contextmanager
    def lease(role: str, model: str, base_url: str) -> Iterator[str | None]:
        if not serves(base_url):
            yield None
            return
        footprint = REMOTE_FOOTPRINTS[role]
        target = ollama_target(model)
        with contextlib.ExitStack() as held:
            grant = held.enter_context(
                coordinator.lease(
                    caller=f"lens-{role}",
                    min_vram_mb=footprint.vram_mb,
                    model_mb=footprint.model_mb,
                    kind=footprint.kind,
                    target=target,
                    priority=priority,
                )
            )
            if getattr(grant, "via", None) == "fallback":
                # ADR 0017's one exception: iris can't be reached (refused, timed out or 5xx), so nothing queues or
                # accounts for this call. Log each one, so an operator can count them and see a collision coming.
                logger.warning(
                    "remote_call_unleased",
                    role=role,
                    target=target,
                    endpoint=_redacted(base_url),
                    detail="argus-iris could not be reached, so this call runs unleased at its configured URL: "
                    "iris doesn't see it and may grant the same GPU to another tenant (ADR 0017)",
                )
            granted = getattr(grant, "base_url", None)
            url = granted_url(granted, base_url)
            if url is None and granted and granted.strip():
                # A grant that names nothing to call (why: granted_url's log line) fails the call as an unresolvable
                # one does: unleased at the configured URL, it would run on a GPU iris is placing others on (ADR 0023).
                logger.error(
                    "remote_lease_grant_unresolvable",
                    role=role,
                    target=target,
                    endpoint=_redacted(granted.strip()),
                    detail="argus-iris granted an Ollama whose base_url is not an http(s) URL with a host; the call "
                    "fails. Correct the ollama service iris has registered for this model",
                )
                held.close()
                raise GrantHostUnresolvable(
                    f"argus-iris granted {_redacted(granted.strip())} for {target}, which is not an http(s) URL with a "
                    "host: correct the ollama service registered with iris"
                )
            where = _host_class(url) if url is not None else "self_hosted"
            if url is not None and where == "unresolvable":
                # Not the same as a public address: the grant may well be a LAN GPU whose name lens's resolver
                # (a container's DNS, say) doesn't know. Hand the grant back and fail the call, so nothing runs
                # unleased on a GPU iris is placing other tenants on (#260).
                host = urlsplit(url).hostname
                logger.error(
                    "remote_lease_grant_unresolvable",
                    role=role,
                    target=target,
                    endpoint=_redacted(url),
                    detail="argus-iris granted an Ollama whose host name lens cannot resolve; the call fails. Register "
                    "the ollama service with iris by IP, or by a name lens's resolver knows",
                )
                held.close()
                raise GrantHostUnresolvable(
                    f"argus-iris granted {_redacted(url)} for {target}, but its host {host!r} does not resolve from "
                    "lens: register the ollama service with iris by IP, or by a name lens can resolve"
                )
            if url is not None and where == "routable":
                # The configured URL passed the self-hosted rule; a grant naming a routable host would send the
                # prompt and image off the suite's network. Hand the grant back and call the configured URL unleased.
                logger.warning(
                    "remote_lease_grant_not_self_hosted",
                    role=role,
                    target=target,
                    endpoint=_redacted(url),
                    detail="argus-iris granted an Ollama whose host is globally routable; the call runs unleased at "
                    "its configured URL instead. Check the ollama service iris has registered for this model",
                )
                held.close()
                url = None
            yield url

    return lease
