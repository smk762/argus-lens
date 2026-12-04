"""Reconciling runs outside the caption's GPU lease; a local GPU verifier leases around its own model call (#183)."""

from __future__ import annotations

import contextlib
import threading
from typing import Any

import pytest
from PIL import Image

from argus_lens.backends.hybrid import HybridPipeline
from argus_lens.engine import ArgusLens
from argus_lens.reconcile.gpu_lease import gpu_lease, model_lease, on_gpu, verifier_lease
from argus_lens.reconcile.types import AttributeDispute, Verdict
from tests.test_eval import _StubProse, _StubTag

_IMG = Image.new("RGB", (8, 8))


class _Coordinator:
    """Records each lease's arguments and whether a lease is held."""

    name = "rec"

    def __init__(self) -> None:
        self.held = 0
        self.leases: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def lease(self, *, caller: str, min_vram_mb: int, **kwargs: Any):  # noqa: ANN201, D102
        self.leases.append({"caller": caller, "min_vram_mb": min_vram_mb, **kwargs})
        self.held += 1
        try:
            yield
        finally:
            self.held -= 1


class _SiblingVerifier:
    """Stands in for an HTTP verifier (puppet, OCR, VQA): records whether lens held a lease when it was asked."""

    name = "sibling"

    def __init__(self, coordinator: _Coordinator) -> None:
        self.coordinator = coordinator
        self.held_when_asked: list[int] = []

    def verify(self, image: Image.Image, dispute: AttributeDispute) -> Verdict:  # noqa: D102
        self.held_when_asked.append(self.coordinator.held)
        return Verdict(subject=dispute.subject, value=None, source=self.name)


class _LocalGpuVerifier:
    """Stands in for Molmo/Florence on CUDA: its model call takes the engine's lease."""

    name = "local-gpu"

    def __init__(self, coordinator: _Coordinator, device: str = "cuda") -> None:
        self.coordinator = coordinator
        self.device = device
        self.held_in_call: list[int] = []

    def verify(self, image: Image.Image, dispute: AttributeDispute) -> Verdict:  # noqa: D102
        with gpu_lease(self.device, caller=self.name, min_vram_mb=1234):
            self.held_in_call.append(self.coordinator.held)
        return Verdict(subject=dispute.subject, value=None, source=self.name)


def _engine(verifier_for, tags: str = "1girl, red_dress", prose: str = "A woman in a blue dress."):  # noqa: ANN001, ANN202
    """A GPU-leased hybrid engine whose tags and prose disagree on colour, so the verifier is asked."""
    coordinator = _Coordinator()
    pipeline = HybridPipeline(tag_backend=_StubTag(tags), prose_backend=_StubProse(prose))
    pipeline.requires_gpu = True  # a local backend: the caption takes a lease
    verifier = verifier_for(coordinator)
    return ArgusLens(backend=pipeline, coordinator=coordinator, verifier=verifier), coordinator, verifier


def test_a_sibling_call_runs_with_no_lease_held() -> None:
    """The caption's lease is released before the reconciler calls a sibling, so a GPU-sharing sibling can lease."""
    engine, coordinator, verifier = _engine(_SiblingVerifier)
    engine.caption(_IMG)
    assert [lease["caller"] for lease in coordinator.leases] == ["hybrid"]  # the caption leased...
    assert verifier.held_when_asked == [0]  # ...and had let go when the sibling was asked


@pytest.mark.parametrize(("batch", "kind"), [(False, "caption"), (True, "caption-batch")])
def test_a_local_gpu_verifier_leases_with_the_captions_kind(batch: bool, kind: str) -> None:
    """A model call on lens's GPU takes its own lease, of the caption's kind, after the caption's is released."""
    engine, coordinator, verifier = _engine(_LocalGpuVerifier)
    engine.caption_batch([_IMG]) if batch else engine.caption(_IMG)
    assert verifier.held_in_call == [1]  # its own lease, not the caption's still held
    (caption, verify) = coordinator.leases
    assert (caption["caller"], caption["kind"]) == ("hybrid", kind)
    assert verify == {"caller": "local-gpu", "min_vram_mb": 1234, "kind": kind}


def test_a_cpu_verifier_takes_no_lease() -> None:
    """Florence on its default CPU device leases nothing."""
    engine, coordinator, verifier = _engine(lambda c: _LocalGpuVerifier(c, device="cpu"))
    engine.caption(_IMG)
    assert verifier.held_in_call == [0]
    assert [lease["caller"] for lease in coordinator.leases] == ["hybrid"]


def test_gpu_lease_outside_a_caption_holds_nothing() -> None:
    """With no engine captioning, there is no coordinator to lease from: the call just runs."""
    assert verifier_lease.get() is None
    with gpu_lease("cuda", caller="x", min_vram_mb=1):
        pass


def test_florence_leases_a_load_then_nothing_while_resident(monkeypatch: pytest.MonkeyPatch) -> None:
    """Florence on CUDA asks for its footprint while cold and 0 once resident, since its weights already count."""
    from argus_lens.reconcile.verifiers import florence

    class _Inputs(dict):
        def to(self, device: str) -> _Inputs:  # noqa: D102
            return self

    class _Processor:
        def __call__(self, **_: Any) -> _Inputs:
            return _Inputs(input_ids=None, pixel_values=None)

        def batch_decode(self, generated: Any, **_: Any) -> list[str]:  # noqa: D102
            return ["text"]

        def post_process_generation(self, text: str, **_: Any) -> dict:  # noqa: D102
            return {"<OCR>": "HELLO"}

    class _Model:
        def to(self, device: str) -> _Model:  # noqa: D102
            return self

        def generate(self, **_: Any) -> str:  # noqa: D102
            return "ids"

    monkeypatch.setattr(florence, "load_florence", lambda *a, **k: (_Processor(), _Model()))
    monkeypatch.setattr(florence, "prefetch_hf_snapshot", lambda repo: None, raising=False)  # no network
    coordinator = _Coordinator()
    verifier = florence.FlorenceGroundingVerifier(device="cuda", trust_remote_code=False)
    claim = AttributeDispute(kind="text", subject="text", tags_say=(), prose_says=("HELLO",))
    token = verifier_lease.set(lambda caller, mb: coordinator.lease(caller=caller, min_vram_mb=mb))
    try:
        assert verifier.verify(_IMG, claim).value == "HELLO"
        verifier.verify(_IMG, claim)
    finally:
        verifier_lease.reset(token)
    assert [(lease["caller"], lease["min_vram_mb"]) for lease in coordinator.leases] == [
        ("florence", 2500),
        ("florence", 0),
    ]


@pytest.mark.parametrize(
    ("device", "leases"),
    [("cuda", True), ("cuda:1", True), ("0", True), ("auto", True), ("cpu", False), ("mps", False)],
)
def test_a_device_that_can_place_weights_on_a_gpu_leases(device: str, leases: bool) -> None:
    """Molmo passes its device as a ``device_map``: ``auto`` or a bare index lands on the GPU too, so it leases."""
    assert on_gpu(device) is leases


def test_a_cold_load_is_leased_once_while_concurrent_calls_wait_for_it() -> None:
    """Calls that arrive while the model is cold queue behind the loader and then ask for no room.

    Asking each for the footprint would wait for free VRAM the first call's weights now fill.
    """
    coordinator = _Coordinator()
    loaded = threading.Event()
    in_lease = threading.Event()
    release = threading.Event()
    follower_waiting = threading.Event()

    class _ObservedLock:
        """The cold-start lock, signalling when a caller has to wait for it."""

        def __init__(self) -> None:
            self._lock = threading.Lock()

        def __enter__(self) -> _ObservedLock:
            if not self._lock.acquire(blocking=False):
                follower_waiting.set()
                self._lock.acquire()
            return self

        def __exit__(self, *exc: object) -> None:
            self._lock.release()

    cold_start_lock = _ObservedLock()

    def call(first: bool) -> None:
        token = verifier_lease.set(lambda caller, mb: coordinator.lease(caller=caller, min_vram_mb=mb))
        try:
            with model_lease(
                "cuda",
                caller="molmo",
                footprint_mb=16000,
                is_loaded=loaded.is_set,
                cold_start_lock=cold_start_lock,
            ):
                if first:
                    in_lease.set()
                    release.wait(5)
                    loaded.set()  # the load finished under the lease
        finally:
            verifier_lease.reset(token)

    loader = threading.Thread(target=call, args=(True,))
    loader.start()
    assert in_lease.wait(5)
    follower = threading.Thread(target=call, args=(False,))
    follower.start()
    # Finish the load only once the follower is queued on the lock, or it may arrive after the load and never
    # exercise the queue at all.
    assert follower_waiting.wait(5)
    assert len(coordinator.leases) == 1
    release.set()
    loader.join(5)
    follower.join(5)
    assert not loader.is_alive() and not follower.is_alive()
    assert [lease["min_vram_mb"] for lease in coordinator.leases] == [16000, 0]


# --- weights are downloaded before the first lease, never under it (#191) ---


def _florence_fakes(monkeypatch: pytest.MonkeyPatch, coordinator: _Coordinator, events: list) -> None:
    """Fake Florence's download and load, recording how many leases each saw held."""
    from argus_lens.reconcile.verifiers import florence

    class _Inputs(dict):
        def to(self, device: str) -> _Inputs:  # noqa: D102
            return self

    class _Processor:
        def __call__(self, **_: Any) -> _Inputs:
            return _Inputs(input_ids=None, pixel_values=None)

        def batch_decode(self, generated: Any, **_: Any) -> list[str]:  # noqa: D102
            return ["text"]

        def post_process_generation(self, text: str, **_: Any) -> dict:  # noqa: D102
            return {"<OCR>": "HELLO"}

    class _Model:
        def to(self, device: str) -> _Model:  # noqa: D102
            return self

        def generate(self, **_: Any) -> str:  # noqa: D102
            return "ids"

    def load(*_: Any, **__: Any) -> tuple[_Processor, _Model]:
        events.append(("load", coordinator.held))
        return _Processor(), _Model()

    monkeypatch.setattr(florence, "load_florence", load)
    monkeypatch.setattr(
        florence, "prefetch_hf_snapshot", lambda repo: events.append(("download", coordinator.held)), raising=False
    )


def test_florence_downloads_its_weights_with_no_lease_held(monkeypatch: pytest.MonkeyPatch) -> None:
    """The download runs once, before the first lease; only the load runs under it."""
    from argus_lens.reconcile.verifiers import florence

    coordinator, events = _Coordinator(), []
    _florence_fakes(monkeypatch, coordinator, events)
    verifier = florence.FlorenceGroundingVerifier(device="cuda", trust_remote_code=False)
    claim = AttributeDispute(kind="text", subject="text", tags_say=(), prose_says=("HELLO",))
    token = verifier_lease.set(lambda caller, mb: coordinator.lease(caller=caller, min_vram_mb=mb))
    try:
        verifier.verify(_IMG, claim)
        verifier.verify(_IMG, claim)
    finally:
        verifier_lease.reset(token)
    assert events == [("download", 0), ("load", 1)]


def test_molmo_downloads_its_weights_with_no_lease_held(monkeypatch: pytest.MonkeyPatch) -> None:
    """Molmo's ~16 GB download happens before its first lease, not inside it."""
    from argus_lens.reconcile.verifiers import molmo

    coordinator, events = _Coordinator(), []
    monkeypatch.setattr(
        molmo, "prefetch_hf_snapshot", lambda repo: events.append(("download", repo, coordinator.held)), raising=False
    )

    def load(self: molmo.MolmoVerifier) -> None:
        events.append(("load", self.model_id, coordinator.held))
        raise RuntimeError("stop after the load: generation needs torch")

    monkeypatch.setattr(molmo.MolmoVerifier, "_ensure_model", load)
    verifier = molmo.MolmoVerifier(device="cuda", trust_remote_code=True)
    token = verifier_lease.set(lambda caller, mb: coordinator.lease(caller=caller, min_vram_mb=mb))
    try:
        with pytest.raises(RuntimeError, match="stop after the load"):
            verifier._answer(_IMG, "What colour is the dress?")
    finally:
        verifier_lease.reset(token)
    repo = "allenai/Molmo-7B-D-0924"
    assert events == [("download", repo, 0), ("load", repo, 1)]


def test_a_failed_download_is_tried_again_and_a_done_one_is_not() -> None:
    from argus_lens.reconcile.gpu_lease import Prefetch

    calls: list[int] = []

    def fetch() -> None:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("network down")

    prefetch = Prefetch(fetch)
    with pytest.raises(OSError):
        prefetch.ensure()
    prefetch.ensure()
    prefetch.ensure()
    assert len(calls) == 2
