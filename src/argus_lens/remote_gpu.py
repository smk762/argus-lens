"""Warn when a self-hosted remote model runs outside argus-iris (#200, the interim step).

Lens leases only the models it runs in-process. Its ``openai-compat`` prose backend, the refiner and the
``openai_compat`` verifier call ``/v1/chat/completions`` on a configured URL with no lease, so when that URL is an
Ollama the broker can't see the work: it can't queue it, place it, or notice that the Ollama has no GPU (a tape run
in smk762/argus-lightbox#68 captioned 205 photos on a CPU Ollama for about 4.5 hours, and nothing said so).

Until those calls take their own ``ollama:<model>`` lease, :func:`check_remote_models` compares each configured URL
with the ``ollama`` services iris reads (``GET /services``) and logs ``remote_model_not_iris_managed`` for one that
matches none. Only self-hosted URLs are checked: a host that resolves to an address that is not globally routable
(loopback, private, link-local, CGNAT such as Tailscale), or a ``localhost``/``.local``/``.lan``/``.internal``/
``.home.arpa`` name. A public host is a
third-party cloud API, which the suite doesn't lease.

The check never fails or blocks a caption: no broker configured means nothing to compare against, and an
unreachable broker is one warning.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

import structlog

logger = structlog.get_logger()

_LOCAL_SUFFIXES = (".local", ".lan", ".internal", ".home.arpa")
_DEFAULT_PORTS = {"http": 80, "https": 443}
_TIMEOUT_S = 3.0


def _addresses(host: str) -> set[str]:
    """The IP addresses *host* is or resolves to (empty when it doesn't resolve)."""
    try:
        return {str(ipaddress.ip_address(host))}
    except ValueError:
        pass
    try:
        return {str(info[4][0]) for info in socket.getaddrinfo(host, None)}
    except (OSError, UnicodeError):
        return set()


def is_self_hosted(url: str) -> bool:
    """Whether *url* points at a machine on the suite's own network rather than a third-party cloud API."""
    host = (urlsplit(url).hostname or "").lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(_LOCAL_SUFFIXES):
        return True
    # Not globally routable: loopback, private, link-local, CGNAT (Tailscale) and reserved ranges alike.
    return any(not ipaddress.ip_address(raw.split("%", 1)[0]).is_global for raw in _addresses(host))


def _endpoint(url: str) -> tuple[set[str], str, int | None] | None:
    """``(addresses, lower-cased host, port)`` of *url*, or None for a URL without a host."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if not host:
        return None
    try:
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


def _iris_services(broker_url: str, token: str | None) -> list[dict[str, Any]]:
    """iris's ``GET /services``."""
    import httpx

    headers = {"Authorization": f"Bearer {token}"} if token else {}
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
            parts = urlsplit(url)
            logger.warning(
                "remote_model_not_iris_managed",
                role=role,
                endpoint=f"{parts.scheme}://{parts.netloc.rsplit('@', 1)[-1]}",  # never userinfo
                detail="no argus-iris ollama service serves this URL, so its GPU (or lack of one) is unseen and its "
                "calls are not queued; register the Ollama with iris, or point lens at one iris serves (#200)",
            )
        return found
    except Exception as exc:  # noqa: BLE001 - a startup check: report, never fail
        logger.warning("remote_model_check_failed", reason=str(exc))
        return {}
