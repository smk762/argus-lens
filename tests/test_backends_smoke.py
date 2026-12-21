"""Backend smoke tests (issue #8).

Backends had no test coverage. These import each backend and assert the
class-level contract without loading any weights or hitting the network.

Every backend imports its heavy dependency (torch, onnxruntime, the cloud
SDKs, ...) lazily inside ``load()``/inference, so the module import and these
class-level checks need no optional dependency installed — they run in full CI.
If a backend ever moves an optional dependency to module import time, we skip
on its absence rather than fail, but a missing internal module is still a hard
error. Real inference tests should be added per backend as they are implemented.
"""

import importlib

import pytest

from argus_lens.backends.base import CaptionBackend
from argus_lens.types import BackendKind

# (module, class_name)
BACKENDS = [
    ("argus_lens.backends.ram", "RamBackend"),
    ("argus_lens.backends.wd14", "WD14Backend"),
    ("argus_lens.backends.florence2", "Florence2Backend"),
    ("argus_lens.backends.blip2", "BLIP2Backend"),
    ("argus_lens.backends.openai", "OpenAIBackend"),
    ("argus_lens.backends.replicate", "ReplicateBackend"),
    ("argus_lens.backends.hf_inference", "HFInferenceBackend"),
    ("argus_lens.backends.nvidia_nim", "NVIDIANIMBackend"),
]


@pytest.mark.parametrize(("module", "class_name"), BACKENDS)
def test_backend_class_contract(module, class_name):
    """Each backend class subclasses CaptionBackend and declares valid name/kind/style/requires_gpu."""
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        # Only skip for a genuinely-absent optional third-party dependency;
        # never mask a missing/broken internal (argus_lens) module.
        if (exc.name or "").startswith("argus_lens"):
            raise
        pytest.skip(f"optional dependency {exc.name!r} not installed for {module}")

    cls = getattr(mod, class_name)

    assert issubclass(cls, CaptionBackend)
    assert isinstance(cls.name, str) and cls.name
    assert isinstance(cls.kind, BackendKind)
    assert cls.style in {"photo", "anime"}
    # WD14 and the hybrid answer per instance: it depends on the device and the stages (ADR 0025).
    assert isinstance(cls.requires_gpu, bool | property)


def test_nvidia_nim_calls_through_cortex_remote_backend() -> None:
    """NIM posts its chat completion through cortex's RemoteBackend with the key as a bearer token (#172)."""
    import json

    import httpx
    from argus_cortex.backends import RemoteBackend
    from PIL import Image

    from argus_lens.backends.nvidia_nim import NVIDIANIMBackend

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request and answer with a caption."""
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": " a cat "}}]})

    backend = NVIDIANIMBackend(api_key="nvapi-test")
    backend.load()
    assert isinstance(backend._remote, RemoteBackend)
    remote = backend._remote
    remote._http = httpx.Client(
        base_url=remote.base_url, headers=remote.headers, transport=httpx.MockTransport(handler)
    )
    assert backend.caption_image(Image.new("RGB", (8, 8))) == "a cat"
    assert str(seen[0].url) == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer nvapi-test"
    assert json.loads(seen[0].content)["model"] == "microsoft/kosmos-2"


def test_hf_inference_posts_raw_jpeg_through_cortex_remote_backend() -> None:
    """HF Inference posts the JPEG bytes through cortex's RemoteBackend.post_bytes and reads the list reply (#172)."""
    import httpx
    from argus_cortex.backends import RemoteBackend
    from PIL import Image

    from argus_lens.backends.hf_inference import HFInferenceBackend

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request and answer the way the HF Inference API does, with a list."""
        seen.append(request)
        return httpx.Response(200, json=[{"generated_text": " a dog "}])

    backend = HFInferenceBackend(api_key="hf_test")
    backend.load()
    assert isinstance(backend._remote, RemoteBackend)
    remote = backend._remote
    remote._http = httpx.Client(
        base_url=remote.base_url, headers=remote.headers, transport=httpx.MockTransport(handler)
    )
    assert backend.caption_image(Image.new("RGB", (8, 8))) == "a dog"
    assert str(seen[0].url) == "https://api-inference.huggingface.co/models/Salesforce/blip2-opt-2.7b"
    assert seen[0].headers["authorization"] == "Bearer hf_test"
    assert seen[0].headers["content-type"] == "image/jpeg"
    assert seen[0].content[:2] == b"\xff\xd8"  # a JPEG, not JSON
    backend.unload()
    assert backend._remote is None
