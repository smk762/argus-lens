"""ADR 0023 must say that a grant whose host does not resolve fails the call, and how each caller takes it (#260)."""

from __future__ import annotations

from pathlib import Path

_ADR = Path(__file__).resolve().parents[1] / "docs/adr/0023-fail-a-call-whose-grant-host-does-not-resolve.md"


def test_adr_0023_documents_the_unresolvable_grant() -> None:
    """The record names the event, the error, what each caller does, and the operator's fix."""
    text = " ".join(_ADR.read_text(encoding="utf-8").split())
    assert "remote_lease_grant_unresolvable" in text and "GrantHostUnresolvable" in text
    assert "Nothing is sent" in text
    assert "A grant that names nothing to call" in text  # not only an unresolvable one (pack 3ecf718bff)
    assert "prose fails that caption" in text and "starts the unavailable cooldown" in text
    assert "reconcile_verify_failed" in text
    assert "by IP" in text
