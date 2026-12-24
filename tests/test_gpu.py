"""Tests for GPU lifecycle (#37) and the pluggable coordinator (#38)."""

from __future__ import annotations

import contextlib

import pytest
from PIL import Image

from argus_lens.backends.base import CaptionBackend
from argus_lens.engine import ArgusLens
from argus_lens.gpu import (
    DEFAULT_FOOTPRINT_MB,
    GpuLeaseTimeout,
    LeaseCoordinator,
    NullCoordinator,
    build_coordinator,
    coordinator_from_env,
    estimate_footprint_mb,
    free_vram_mb,
    resolve_min_vram_mb,
)


class _LifecycleBackend(CaptionBackend):
    """Local backend stub that counts load/unload calls (no model)."""

    name = "florence2"  # a local backend → footprint 2500 → lease used
    requires_gpu = True

    def __init__(self) -> None:
        self.loads = 0
        self.unloads = 0

    def load(self, device: str = "auto") -> None:  # noqa: D102
        self.loads += 1

    def caption_image(self, image: Image.Image) -> str:  # noqa: D102
        return "a caption"

    def unload(self) -> None:  # noqa: D102
        self.unloads += 1


def _img() -> Image.Image:
    return Image.new("RGB", (4, 4))


# --------------------------------------------------------------------------- #
# Capacity
# --------------------------------------------------------------------------- #


def test_estimate_footprint() -> None:
    """Per-backend footprints; cloud = 0; unknown/hybrid = default."""
    assert estimate_footprint_mb("wd14") == 1500
    assert estimate_footprint_mb("florence2") == 2500
    assert estimate_footprint_mb("openai") == 0
    assert estimate_footprint_mb("hybrid") == DEFAULT_FOOTPRINT_MB
    assert estimate_footprint_mb("") == DEFAULT_FOOTPRINT_MB


def test_free_vram_none_or_int() -> None:
    """Free-VRAM probe is None without CUDA, else a non-negative int."""
    v = free_vram_mb()
    assert v is None or (isinstance(v, int) and v >= 0)


def test_resolve_min_vram_mb_env_override(monkeypatch) -> None:
    """ARGUS_GPU_MIN_VRAM_MB overrides the per-backend estimate; junk is ignored."""
    monkeypatch.delenv("ARGUS_GPU_MIN_VRAM_MB", raising=False)
    assert resolve_min_vram_mb("florence2") == 2500  # falls back to the estimate
    monkeypatch.setenv("ARGUS_GPU_MIN_VRAM_MB", "12000")
    assert resolve_min_vram_mb("florence2") == 12000
    monkeypatch.setenv("ARGUS_GPU_MIN_VRAM_MB", "not-a-number")
    assert resolve_min_vram_mb("florence2") == 2500  # invalid → estimate


def test_registry_import_survives_malformed_model_idle_seconds(monkeypatch) -> None:
    """Malformed, non-finite, or negative MODEL_IDLE_SECONDS falls back to 300.0 instead of crashing import."""
    import importlib

    import argus_lens.registry as registry

    try:
        for bad in ("5m", "nan", "inf", "-10"):
            monkeypatch.setenv("ARGUS_LENS_MODEL_IDLE_SECONDS", bad)
            monkeypatch.delenv("ARGUS_MODEL_IDLE_SECONDS", raising=False)
            importlib.reload(registry)
            assert registry._DEFAULT_IDLE_SECONDS == 300.0, bad
    finally:
        monkeypatch.delenv("ARGUS_LENS_MODEL_IDLE_SECONDS", raising=False)
        monkeypatch.delenv("ARGUS_MODEL_IDLE_SECONDS", raising=False)
        importlib.reload(registry)


# --------------------------------------------------------------------------- #
# Coordinators
# --------------------------------------------------------------------------- #


def test_null_coordinator_is_passthrough() -> None:
    """The default coordinator grants immediately and does nothing."""
    entered = False
    with NullCoordinator().lease(caller="t", min_vram_mb=1000):
        entered = True
    assert entered


def test_local_lease_acquires_when_free(tmp_path) -> None:
    """A free lock is acquired and released around the body."""
    coord = LeaseCoordinator(lock_path=str(tmp_path / "g.lock"), timeout_s=1.0, probe=lambda _d: None)
    with coord.lease(caller="t", min_vram_mb=0):
        pass  # acquired without raising
    # A second lease succeeds because the first released.
    with coord.lease(caller="t", min_vram_mb=0):
        pass


def test_local_lease_times_out_when_held(tmp_path) -> None:
    """When the lock is already held, lease() times out."""
    import fcntl
    import os

    lock = str(tmp_path / "g.lock")
    coord = LeaseCoordinator(lock_path=lock, timeout_s=0.3, poll_s=0.05)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(TimeoutError), coord.lease(caller="t", min_vram_mb=1000):
            pass
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_build_coordinator_and_from_env(monkeypatch) -> None:
    """Factory builds each kind and validates; env selects the default + timeout."""
    assert build_coordinator("none").name == "none"
    assert build_coordinator("lease").name == "lease"
    with pytest.raises(ValueError, match="unknown GPU coordinator"):
        build_coordinator("gothmog")  # dropped: cortex has none and lease covers the suite

    monkeypatch.delenv("ARGUS_GPU_COORDINATOR", raising=False)
    monkeypatch.delenv("ARGUS_GPU_LEASE_TIMEOUT_S", raising=False)
    assert coordinator_from_env().name == "none"
    monkeypatch.setenv("ARGUS_GPU_COORDINATOR", "lease")
    monkeypatch.setenv("ARGUS_GPU_LEASE_TIMEOUT_S", "42")
    coord = coordinator_from_env()
    assert coord.name == "lease"
    assert coord.timeout_s == 42.0  # env timeout threaded through


def test_lease_timeout_is_gpu_lease_timeout(tmp_path) -> None:
    """A held lock raises GpuLeaseTimeout (a TimeoutError subclass callers can catch)."""
    import fcntl
    import os

    lock = str(tmp_path / "g.lock")
    coord = LeaseCoordinator(lock_path=lock, timeout_s=0.2, poll_s=0.05)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(GpuLeaseTimeout), coord.lease(caller="t", min_vram_mb=1000):
            pass
        assert issubclass(GpuLeaseTimeout, TimeoutError)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# --------------------------------------------------------------------------- #
# Engine lifecycle
# --------------------------------------------------------------------------- #


def test_engine_unload_and_reload() -> None:
    """unload() releases the backend; the next caption reloads it."""
    b = _LifecycleBackend()
    eng = ArgusLens(backend=b)
    eng.caption(_img())
    assert b.loads == 1 and eng._loaded
    eng.unload()
    assert b.unloads == 1 and not eng._loaded
    eng.caption(_img())
    assert b.loads == 2


def test_unload_if_idle() -> None:
    """unload_if_idle unloads only after the TTL and only when previously used."""
    b = _LifecycleBackend()
    eng = ArgusLens(backend=b)
    assert eng.unload_if_idle(0) is False  # never used → nothing to unload
    eng.caption(_img())
    assert eng.unload_if_idle(10_000) is False  # not idle yet
    assert eng.unload_if_idle(0) is True  # idle >= 0 → unloads
    assert not eng._loaded


def test_unload_if_idle_judges_idleness_again_under_the_lock() -> None:
    """A caption that ran while the reaper waited for the lock counts as use: its model stays (pack b7376f720a)."""
    import time

    b = _LifecycleBackend()
    eng = ArgusLens(backend=b)
    eng.caption(_img())
    eng._last_used = time.monotonic() - 100
    lock = eng._load_lock

    class _CaptionedMeanwhile:
        """The engine's lock, taken just after another thread's whole inference."""

        def __enter__(self) -> None:
            eng._last_used = time.monotonic()
            lock.acquire()

        def __exit__(self, *exc: object) -> None:
            lock.release()

    eng._load_lock = _CaptionedMeanwhile()
    assert eng.unload_if_idle(50) is False
    assert b.unloads == 0 and eng._loaded
    eng._load_lock = lock
    eng._last_used = time.monotonic() - 100
    assert eng.unload_if_idle(50) is True


def test_vram_status_shape(monkeypatch) -> None:
    """vram_status reports backend, residency, coordinator, free VRAM, idle time."""
    monkeypatch.delenv("ARGUS_GPU_COORDINATOR", raising=False)
    eng = ArgusLens(backend=_LifecycleBackend())
    s = eng.vram_status()
    assert s["backend"] == "florence2"
    assert s["loaded"] is False
    assert s["coordinator"] == "none"
    assert s["idle_s"] is None
    assert "free_vram_mb" in s  # key must survive (regression guard)


def test_reaper_does_not_unload_during_inference() -> None:
    """An in-flight caption is not unloaded by unload()/unload_if_idle (#42 F1)."""
    import threading

    started = threading.Event()
    release = threading.Event()

    class _Blocking(_LifecycleBackend):
        def caption_image(self, image: Image.Image) -> str:
            started.set()
            release.wait(2.0)
            return "a caption"

    b = _Blocking()
    eng = ArgusLens(backend=b)
    t = threading.Thread(target=lambda: eng.caption(_img()))
    t.start()
    assert started.wait(2.0)
    # Mid-inference: idleness measured from the *start* boundary is 0, and the
    # engine is busy → neither the reaper nor an explicit unload may free it.
    assert eng.unload_if_idle(0) is False
    assert eng.unload() is False
    assert b.unloads == 0
    release.set()
    t.join(2.0)
    assert eng.unload_if_idle(0) is True  # now idle → unloads


def test_cloud_hybrid_bypasses_lease() -> None:
    """A hybrid with requires_gpu=False takes no lease despite a non-zero name footprint (#42 F6)."""

    class _CloudHybrid(_LifecycleBackend):
        name = "hybrid"  # footprint 4000, but...
        requires_gpu = False  # ...no local GPU

    events: list[str] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            events.append("leased")
            yield

    ArgusLens(backend=_CloudHybrid(), coordinator=_Recording()).caption(_img())
    assert events == []


def test_two_local_lease_instances_serialize(tmp_path) -> None:
    """Two coordinators on the same lock file mutually exclude."""
    lock = str(tmp_path / "g.lock")
    held = LeaseCoordinator(lock_path=lock, timeout_s=1.0)
    other = LeaseCoordinator(lock_path=lock, timeout_s=0.3, poll_s=0.05)
    with held.lease(caller="a", min_vram_mb=0), pytest.raises(TimeoutError), other.lease(caller="b", min_vram_mb=0):
        pass


def test_coordinator_lease_wraps_inference() -> None:
    """A local backend's inference runs inside the coordinator lease, sized by footprint."""
    events: list[tuple] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            events.append(("enter", caller, min_vram_mb))
            try:
                yield
            finally:
                events.append(("exit",))

    eng = ArgusLens(backend=_LifecycleBackend(), coordinator=_Recording())
    eng.caption(_img())
    assert events[0] == ("enter", "florence2", 2500)
    assert events[-1] == ("exit",)


def test_resident_model_leases_without_vram_wait() -> None:
    """Once loaded, the lease asks for no free VRAM: the model's own weights already fill it."""
    requested: list[int] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            requested.append(min_vram_mb)
            yield

    eng = ArgusLens(backend=_LifecycleBackend(), coordinator=_Recording())
    eng.caption(_img())
    eng.caption(_img())
    eng.unload()
    eng.caption(_img())
    assert requested == [2500, 0, 2500]


def test_a_model_the_registry_evicted_is_cold_again() -> None:
    """The registry's idle sweep frees a model without telling the engine: the engine must not still report it
    resident (model_state, loaded) or reload it under a lease that asks for no room (pack 8a59796e69)."""
    from argus_lens.backends.base import LocalBackend
    from argus_lens.registry import ModelRegistry

    registry = ModelRegistry(idle_seconds=-1.0)  # every unreferenced model is idle at the next sweep

    class _Cached(LocalBackend):
        name = "florence2"

        def __init__(self) -> None:
            self._registry = registry

        def caption_image(self, image: Image.Image) -> str:  # noqa: D102
            with self._acquire("florence2:cpu", object):
                return "a caption"

    requested: list[int] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            requested.append(min_vram_mb)
            yield

    eng = ArgusLens(backend=_Cached(), coordinator=_Recording(), device="cpu")
    eng.caption(_img())
    assert eng.loaded and eng.model_state == "cpu"
    registry._evict_idle()  # what the sweeper thread does every 30 s
    assert not eng.loaded and eng.model_state == "unloaded"
    eng.caption(_img())
    assert requested == [2500, 2500]  # the reload asks for its footprint, not 0
    assert eng.loaded and eng.model_state == "cpu"


def test_a_caption_behind_a_reload_after_eviction_asks_for_no_room() -> None:
    """After the registry's sweep, one caption reloads a hybrid; one that arrives during its tag stage, while the
    prose model is still out of the registry, waits for it and then leases as resident. Asking for the footprint
    again would wait on VRAM the engine's own weights now hold."""
    import threading

    from argus_lens.backends.base import LocalBackend
    from argus_lens.backends.hybrid import HybridPipeline
    from argus_lens.registry import ModelRegistry

    registry = ModelRegistry(idle_seconds=-1.0)
    in_tag_stage, finish_tag_stage = threading.Event(), threading.Event()
    finish_tag_stage.set()

    class _Tags(LocalBackend):
        name = "wd14"
        emits_tags = True

        def __init__(self) -> None:
            self._registry = registry

        def caption_image(self, image: Image.Image) -> str:  # noqa: D102
            with self._acquire("wd14:cpu", object):
                in_tag_stage.set()
                assert finish_tag_stage.wait(10)
                return "1girl"

    class _Prose(LocalBackend):
        name = "florence2"

        def __init__(self) -> None:
            self._registry = registry

        def caption_image(self, image: Image.Image) -> str:  # noqa: D102
            with self._acquire("florence2:cpu", object):
                return "a caption"

    requested: list[int] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            requested.append(min_vram_mb)
            yield

    eng = ArgusLens(backend=HybridPipeline(_Tags(), _Prose()), coordinator=_Recording(), device="cpu", refiner=None)
    first = eng.caption(_img())
    registry._evict_idle()
    assert not eng.loaded and eng.vram_status()["loaded"] is False  # /health's gpu.loaded agrees with model_state
    in_tag_stage.clear()
    finish_tag_stage.clear()
    outcomes: dict[str, object] = {}  # a thread's exception is otherwise lost, and the test would pass without it

    def _caption(who: str) -> None:
        try:
            outcomes[who] = eng.caption(_img())
        except BaseException as exc:  # noqa: BLE001 - re-raised in the test thread below
            outcomes[who] = exc

    reloading = threading.Thread(target=_caption, args=("reloading",))
    reloading.start()
    assert in_tag_stage.wait(10)
    follower = threading.Thread(target=_caption, args=("follower",))
    follower.start()
    # The follower reads residency (not resident: the prose model is not back yet) and queues behind the reload.
    for _ in range(200):
        if eng.active == 2:
            break
        threading.Event().wait(0.01)
    assert eng.active == 2
    finish_tag_stage.set()
    reloading.join(10)
    follower.join(10)
    assert not reloading.is_alive() and not follower.is_alive()
    for who in ("reloading", "follower"):
        if isinstance(outcomes[who], BaseException):
            raise outcomes[who]
        assert outcomes[who].final_caption == first.final_caption, who
    footprint = resolve_min_vram_mb("hybrid")
    assert requested == [footprint, footprint, 0]
    assert eng.vram_status()["loaded"] is True


def test_lease_shares_the_suite_lock(monkeypatch, tmp_path) -> None:
    """Lens builds cortex's lease on cortex's default lock, so it serialises with curator."""
    from argus_cortex.gpu import default_lock_path

    monkeypatch.setenv("ARGUS_GPU_COORDINATOR", "lease")
    monkeypatch.delenv("ARGUS_GPU_LEASE_PATH", raising=False)
    coord = ArgusLens(backend=_LifecycleBackend())._coordinator
    assert isinstance(coord, LeaseCoordinator)
    assert coord.lock_path == default_lock_path()


def test_engine_honors_min_vram_override(monkeypatch) -> None:
    """ARGUS_GPU_MIN_VRAM_MB flows into the lease request (#38)."""
    monkeypatch.setenv("ARGUS_GPU_MIN_VRAM_MB", "9000")
    requested: list[int] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            requested.append(min_vram_mb)
            yield

    ArgusLens(backend=_LifecycleBackend(), coordinator=_Recording()).caption(_img())
    assert requested == [9000]


def test_cloud_backend_bypasses_lease() -> None:
    """A zero-footprint (cloud) backend does not take the lease."""

    class _Cloud(_LifecycleBackend):
        name = "openai"
        requires_gpu = False

    events: list[str] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            events.append("leased")
            yield

    eng = ArgusLens(backend=_Cloud(), coordinator=_Recording())
    eng.caption(_img())
    assert events == []


def test_idle_reaper_starts_and_close_stops() -> None:
    """An idle_unload_s engine starts a reaper thread that close() stops."""
    eng = ArgusLens(backend=_LifecycleBackend(), idle_unload_s=0.05)
    assert eng._reaper_thread is not None and eng._reaper_thread.is_alive()
    eng.close()
    eng._reaper_thread.join(timeout=2)
    assert not eng._reaper_thread.is_alive()
