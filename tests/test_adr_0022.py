"""ADR 0022 must say what the five-minute /services cache costs, and what a dead grant does.

The served-URL check keeps iris's ``GET /services`` for five minutes. An Ollama that dies in that window is still
leased, and a newly registered one is not. A grant whose ``base_url`` cannot be reached is not redirected. Those
facts were missing from ADR 0017, so a caption could fail where an unleased call would have run and nothing said so.
ADR 0017 is accepted and so never edited; ADR 0022 records them.
"""

from __future__ import annotations

from pathlib import Path

_ADR = (
    Path(__file__).resolve().parents[1] / "docs/adr/0022-keep-the-iris-services-snapshot-when-a-lease-or-grant-fails.md"
)


def test_adr_0022_documents_services_cache_staleness_and_unreachable_grant() -> None:
    """The record names both directions of the five-minute window, and the dead-grant behaviour."""
    text = " ".join(_ADR.read_text(encoding="utf-8").split())
    assert "An Ollama that has gone down is still treated as served" in text
    assert "grant may name it" in text or "grants can point at it" in text
    assert "newly registered Ollama is treated as unserved for up to five minutes" in text
    assert "not sent to the configured URL instead" in text
    assert "does not drop the `/services` snapshot" in text
    assert "Invalidating the cache on a lease or connection failure was considered and not taken" in text
    # Each caller, so a prose failure is not described as the refine or verify outcome.
    assert "OpenAICompatBackend.caption_image" in text and "that caption fails" in text
    assert "Refiner.refine" in text and "keeps the deterministic captions" in text
    assert "reconcile_verify_failed" in text and "the caption does not fail" in text
    assert "configured URL is still up" in text
    assert "/caption/batch` does not catch it" in text
    # Recorded in the reference docs: an accepted ADR is not edited after the fact.
    server_docs = (_ADR.parents[1] / "server.md").read_text(encoding="utf-8")
    assert "captions already produced in it are discarded" in server_docs
