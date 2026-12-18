"""ADR 0018's header check is withdrawn: a proxy that adds no header used to reach an open route."""

from __future__ import annotations

from pathlib import Path

_ADR = (
    Path(__file__).resolve().parents[1]
    / "docs/adr/0018-close-admin-unload-to-proxied-requests-without-a-token.md"
)


def test_adr_0018_marks_its_header_check_unsafe() -> None:
    """The decision section says the header check is not current, and names ADR 0019."""
    decision = _ADR.read_text(encoding="utf-8").split("## Decision", 1)[1]
    assert "Unsafe, and not the current decision" in decision
    assert "always requires `ARGUS_ADMIN_TOKEN`" in decision
    assert "not what the server does" in decision
