"""Shared fixtures for Argus Lens tests."""

import os

import pytest
from hypothesis import settings as _hyp

from argus_lens.declared import SETTINGS

# Property tests (hypothesis): CI runs a fixed set of examples, so a red run is the same run on a re-try and a
# green one doesn't hide a flake behind luck; a local run explores new ones. HYPOTHESIS_PROFILE=deep hunts
# (thousands of examples per test) when the code a property covers changes.
_hyp.register_profile("ci", derandomize=True, deadline=None, print_blob=True, database=None)
_hyp.register_profile("dev", deadline=None)
_hyp.register_profile("deep", deadline=None, max_examples=3000)
_hyp.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))


try:
    import fastapi.testclient as _fastapi_testclient
except ImportError:  # the server extra (or httpx) is not installed: those tests skip themselves
    pass
else:
    _TestClient = _fastapi_testclient.TestClient

    class _LoopbackTestClient(_TestClient):
        """Starlette's default Host, ``testserver``, is a DNS name, which lens refuses (ADR 0026)."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            """Default to a loopback address; a test that needs a name passes ``base_url``."""
            kwargs.setdefault("base_url", "http://127.0.0.1")
            super().__init__(*args, **kwargs)

    _fastapi_testclient.TestClient = _LoopbackTestClient


@pytest.fixture(autouse=True)
def _no_suite_file(monkeypatch):
    """A developer's suite file (``~/.config/argus/suite.env``) and suite-wide peer URLs never reach a test."""
    monkeypatch.setenv("ARGUS_ENV_FILE", "off")
    for name in ("ARGUS_OCR_URL", "ARGUS_PUPPET_URL", "ARGUS_PEER", "ARGUS_BUILD", "ARGUS_PLAIN_HTTP_KEY_HOSTS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _declared_unset(monkeypatch):
    """Nothing a developer exports for a declared setting, under its name or an old one, reaches a test: a live
    OCR or puppet server, a refiner, a token. A few are set again below, as a test needs them."""
    for setting in SETTINGS:
        for name in (setting.name, *setting.aliases):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _refine_off(monkeypatch, _declared_unset):
    """Refinement is on by default in serve/CLI; keep tests off the network unless they opt in. Set under the old
    name on purpose: a test that turns it on sets that name or the new one, and both beat nothing."""
    monkeypatch.setenv("ARGUS_REFINE", "off")


@pytest.fixture(autouse=True)
def _gpu_broker_unset(monkeypatch):
    """A developer's ARGUS_GPU_BROKER_URL alone selects the broker (cortex 0.15): keep tests off a live iris."""
    for name in ("ARGUS_GPU_COORDINATOR", "ARGUS_GPU_BROKER_URL", "ARGUS_GPU_TENANT_MANIFEST", "ARGUS_GPU_TENANT"):
        monkeypatch.delenv(name, raising=False)
