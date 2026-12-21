"""Model lifecycle: explicit registry eviction on unload (#63) and prefetch outside the GPU lease (#64)."""

import contextlib
import sys
import types

import pytest
from PIL import Image

from argus_lens.backends import _download
from argus_lens.backends.base import CaptionBackend, LocalBackend
from argus_lens.backends.blip2 import BLIP2Backend
from argus_lens.backends.florence2 import Florence2Backend
from argus_lens.backends.hybrid import HybridPipeline
from argus_lens.backends.ram import RamBackend
from argus_lens.backends.wd14 import WD14Backend
from argus_lens.engine import ArgusLens
from argus_lens.registry import ModelRegistry


def _img() -> Image.Image:
    return Image.new("RGB", (16, 16), "gray")


class _RegistryTagger(LocalBackend):
    """A local backend that caches its 'model' in a registry, like wd14/florence2/ram."""

    name = "florence2"  # a known footprint (2500 MB), so the engine takes a lease
    emits_tags = True

    def __init__(self, registry: ModelRegistry, events: list | None = None) -> None:
        """Use *registry* and record prefetch/inference order in *events*."""
        self._registry = registry
        self.events = events if events is not None else []
        self.prefetches = 0

    def prefetch(self) -> None:
        """Record the prefetch."""
        self.prefetches += 1
        self.events.append("prefetch")

    def caption_image(self, image: Image.Image) -> str:
        """Acquire the cached model per device, then 'infer'."""
        with self._acquire(f"stub:{self.resolve_device()}", lambda: object()):
            self.events.append("infer")
            return "beach, sunset"


# -- registry.evict ------------------------------------------------------------------


def test_registry_evict_frees_idle_and_refuses_in_use():
    """evict() frees an unreferenced model, refuses one in use, and ignores unknown keys."""
    registry = ModelRegistry(idle_seconds=3600)
    with registry.acquire("a", lambda: "model-a"):
        assert registry.evict("a") is False  # in use: never pulled out from under a caption
        assert "a" in registry.status()
    assert registry.evict("a") is True
    assert registry.status() == {}
    assert registry.evict("a") is False
    assert registry.evict("never-loaded") is False


# -- LocalBackend.unload --------------------------------------------------------------


def test_a_registry_backend_holds_nothing_before_its_first_caption_or_after_unload():
    """With no key in the registry, an unload frees nothing, so ``holds_models`` says so (pack 1109e487ec)."""
    backend = _RegistryTagger(ModelRegistry(idle_seconds=3600))
    backend.load("cpu")
    assert backend.holds_models is False
    backend.caption_image(_img())
    assert backend.holds_models is True
    backend.unload()
    assert backend.holds_models is False


def test_a_backend_without_a_registry_holds_its_model_until_unload():
    """A model kept outside the registry is never seen there, so it counts as held."""

    class _Own(LocalBackend):
        name = "own"

        def caption_image(self, image: Image.Image) -> str:
            return "x"

    assert _Own().holds_models is True


def test_unload_evicts_only_this_backends_keys():
    """unload() evicts the keys this instance acquired, and leaves other models cached."""
    registry = ModelRegistry(idle_seconds=3600)
    backend = _RegistryTagger(registry)
    backend.load("cpu")
    backend.caption_image(_img())
    with registry.acquire("someone-else", lambda: object()):
        pass
    assert set(registry.status()) == {"stub:cpu", "someone-else"}

    backend.unload()
    assert set(registry.status()) == {"someone-else"}


def test_unload_keeps_a_model_in_use_and_retries_later():
    """A model still referenced survives unload() and is evicted by the next one."""
    registry = ModelRegistry(idle_seconds=3600)
    backend = _RegistryTagger(registry)
    backend.load("cpu")
    backend.caption_image(_img())
    with registry.acquire("stub:cpu", lambda: pytest.fail("cached, must not reload")):
        backend.unload()
        assert "stub:cpu" in registry.status()
    backend.unload()
    assert registry.status() == {}


@pytest.mark.parametrize("cls", [WD14Backend, Florence2Backend, BLIP2Backend, RamBackend])
def test_registry_backends_no_longer_noop_unload(cls):
    """The built-in registry-backed backends inherit the evicting unload instead of a no-op (#63)."""
    assert cls.unload is LocalBackend.unload


def test_engine_unload_frees_the_registry_model():
    """engine.unload() (what /admin/unload and the idle reaper call) actually empties the registry."""
    registry = ModelRegistry(idle_seconds=3600)
    engine = ArgusLens(backend=_RegistryTagger(registry), device="cpu", coordinator=_NoLease())
    engine.caption(_img())
    assert registry.status()
    assert engine.unload() is True
    assert registry.status() == {}
    engine.caption(_img())  # reloads lazily
    assert registry.status()


# -- prefetch outside the lease ---------------------------------------------------------


class _NoLease:
    name = "none"

    @contextlib.contextmanager
    def lease(self, *, caller: str, min_vram_mb: int, **_):
        yield


def test_prefetch_runs_before_the_lease_and_only_once():
    """Weights are fetched before the GPU lease is entered, once per engine (#64)."""
    events: list[str] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            events.append("lease")
            try:
                yield
            finally:
                events.append("release")

    backend = _RegistryTagger(ModelRegistry(idle_seconds=3600), events)
    engine = ArgusLens(backend=backend, device="cpu", coordinator=_Recording())
    engine.caption(_img())
    engine.caption(_img())
    assert events == ["prefetch", "lease", "infer", "release", "lease", "infer", "release"]
    assert backend.prefetches == 1


def test_failed_prefetch_takes_no_lease_and_retries():
    """A download failure surfaces without ever taking the lease, and the next caption retries it."""
    leases: list[str] = []

    class _Recording:
        name = "rec"

        @contextlib.contextmanager
        def lease(self, *, caller: str, min_vram_mb: int, **_):
            leases.append(caller)
            yield

    class _Flaky(_RegistryTagger):
        def prefetch(self) -> None:
            """Fail the first download."""
            super().prefetch()
            if self.prefetches == 1:
                raise ConnectionError("hub unreachable")

    backend = _Flaky(ModelRegistry(idle_seconds=3600))
    engine = ArgusLens(backend=backend, device="cpu", coordinator=_Recording())
    with pytest.raises(ConnectionError):
        engine.caption(_img())
    assert leases == []
    engine.caption(_img())
    assert backend.prefetches == 2 and leases == ["florence2"]


def test_hybrid_prefetches_both_stages():
    """HybridPipeline forwards prefetch to its tag and prose backends."""
    tag, prose = _RegistryTagger(ModelRegistry()), _RegistryTagger(ModelRegistry())
    HybridPipeline(tag_backend=tag, prose_backend=prose).prefetch()
    assert tag.prefetches == prose.prefetches == 1


def test_default_prefetch_is_a_noop():
    """Backends without weights to fetch (cloud APIs, custom backends) inherit a harmless no-op."""

    class _Cloud(CaptionBackend):
        def load(self, device: str = "auto") -> None:
            """No-op."""

        def caption_image(self, image: Image.Image) -> str:
            """Return nothing."""
            return ""

        def unload(self) -> None:
            """No-op."""

    assert _Cloud().prefetch() is None


def test_builtin_prefetch_targets(monkeypatch, tmp_path):
    """wd14/ram fetch their files; florence2/blip2 snapshot their HF repo."""
    calls: list = []
    monkeypatch.setattr(WD14Backend, "_ensure_model", lambda self: calls.append("wd14"))
    monkeypatch.setattr(RamBackend, "_ensure_checkpoint", lambda self: calls.append("ram"))
    monkeypatch.setattr(_download, "prefetch_hf_snapshot", lambda repo: calls.append(repo))
    WD14Backend().prefetch()
    RamBackend().prefetch()
    Florence2Backend(model_id="org/florence").prefetch()
    BLIP2Backend(model_id="org/blip2").prefetch()
    assert calls == ["wd14", "ram", "org/florence", "org/blip2"]


def test_prefetch_hf_snapshot_skips_duplicate_weight_formats(monkeypatch):
    """The HF snapshot skips .bin-style duplicates transformers won't load when safetensors exist."""
    seen = {}
    fake = types.ModuleType("huggingface_hub")
    fake.snapshot_download = lambda repo_id, **kw: seen.update(repo=repo_id, **kw)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    _download.prefetch_hf_snapshot("microsoft/Florence-2-base")
    assert seen["repo"] == "microsoft/Florence-2-base"
    assert "*.bin" in seen["ignore_patterns"] and "*.safetensors" not in seen["ignore_patterns"]

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # not installed: silently skipped
    _download.prefetch_hf_snapshot("any/repo")


def test_close_lets_a_running_caption_finish_and_record_before_closing_the_recorder():
    """close() during an inference waits for it: the caption is recorded, then the recorder closes and the model
    unloads. Before, the recorder closed at once and the caption's record() hit a closed store, and the model
    stayed loaded (audit pack-argus-lens-57ac9d57af)."""
    import threading

    from argus_lens.backends.base import CaptionBackend
    from argus_lens.engine import ArgusLens

    started, release = threading.Event(), threading.Event()

    class _Slow(CaptionBackend):
        name = "slow"
        requires_gpu = False

        def load(self, device: str = "auto") -> None:
            pass

        def caption_image(self, image: Image.Image) -> str:
            started.set()
            release.wait(10)
            return "a person standing"

        def unload(self) -> None:
            pass

    class _Recorder:
        def __init__(self) -> None:
            self.closed = False
            self.recorded: list[str] = []

        def record(self, asset, result, **kw) -> None:
            if self.closed:
                raise RuntimeError("record() on a closed recorder")
            self.recorded.append(kw["name"])

        def close(self) -> None:
            self.closed = True

    recorder = _Recorder()
    engine = ArgusLens(backend=_Slow(), recorder=recorder)
    out: dict = {}
    caption = threading.Thread(target=lambda: out.setdefault("result", engine.caption(_img())))
    caption.start()
    assert started.wait(10)
    closer = threading.Thread(target=engine.close)
    closer.start()
    closer.join(0.2)
    assert closer.is_alive() and not recorder.closed  # waiting for the inference
    release.set()
    caption.join(10)
    closer.join(10)
    assert out["result"].final_caption and len(recorder.recorded) == 1
    assert recorder.closed and not engine.loaded


def test_close_that_times_out_unloads_once_the_straggler_finishes():
    """A close() whose drain times out cannot unload (an inference is running); the last inference to finish
    on the closed engine unloads instead, so the model never stays resident on a closed engine."""
    import threading

    from argus_lens.backends.base import CaptionBackend
    from argus_lens.engine import ArgusLens

    started, release = threading.Event(), threading.Event()

    class _Slow(CaptionBackend):
        name = "slow"
        requires_gpu = False
        unloads = 0

        def load(self, device: str = "auto") -> None:
            pass

        def caption_image(self, image: Image.Image) -> str:
            started.set()
            release.wait(10)
            return "a person standing"

        def unload(self) -> None:
            self.unloads += 1

    backend = _Slow()
    engine = ArgusLens(backend=backend)
    caption = threading.Thread(target=lambda: engine.caption(_img()))
    caption.start()
    assert started.wait(10)
    engine.close(drain_timeout_s=0.05)
    assert engine.loaded and backend.unloads == 0  # still running: close() could not unload
    release.set()
    caption.join(10)
    assert not engine.loaded and backend.unloads == 1


def test_close_waits_for_the_caption_after_its_inference(monkeypatch):
    """close() waits for the whole caption, not just the model call: composing (and refining) after inference
    can outlast it. CI's torch job hit this window, where close() saw no inference running, closed the
    recorder, and the caption went unrecorded."""
    import threading

    import argus_lens.engine as engine_mod
    from argus_lens.backends.base import CaptionBackend
    from argus_lens.engine import ArgusLens

    composing, release = threading.Event(), threading.Event()
    real_compose = engine_mod.compose_caption_result

    def _slow_compose(**kw):
        composing.set()
        release.wait(10)
        return real_compose(**kw)

    monkeypatch.setattr(engine_mod, "compose_caption_result", _slow_compose)

    class _Quick(CaptionBackend):
        name = "quick"
        requires_gpu = False

        def load(self, device: str = "auto") -> None:
            pass

        def caption_image(self, image: Image.Image) -> str:
            return "a person standing"

        def unload(self) -> None:
            pass

    class _Recorder:
        def __init__(self) -> None:
            self.closed = False
            self.recorded: list[str] = []

        def record(self, asset, result, **kw) -> None:
            assert not self.closed, "record() on a closed recorder"
            self.recorded.append(kw["name"])

        def close(self) -> None:
            self.closed = True

    recorder = _Recorder()
    engine = ArgusLens(backend=_Quick(), recorder=recorder)
    caption = threading.Thread(target=lambda: engine.caption(_img()))
    caption.start()
    assert composing.wait(10)  # inference is over; the caption is composing
    closer = threading.Thread(target=engine.close)
    closer.start()
    closer.join(0.2)
    assert closer.is_alive() and not recorder.closed
    release.set()
    caption.join(10)
    closer.join(10)
    assert recorder.recorded == ["image"] and recorder.closed


def test_a_closed_engine_refuses_to_caption_and_never_reloads():
    """After close() a caption raises EngineClosed instead of loading the model again with the idle reaper stopped,
    which would pin it forever (audit pack-argus-lens-2d94645017)."""
    from argus_lens.backends.base import CaptionBackend
    from argus_lens.engine import ArgusLens, EngineClosed

    class _Counting(CaptionBackend):
        name = "counting"
        requires_gpu = False
        loads = 0

        def load(self, device: str = "auto") -> None:
            self.loads += 1

        def caption_image(self, image: Image.Image) -> str:
            return "a person standing"

        def unload(self) -> None:
            pass

    backend = _Counting()
    engine = ArgusLens(backend=backend, idle_unload_s=60)
    engine.caption(_img())
    engine.close()
    assert backend.loads == 1 and not engine.loaded
    with pytest.raises(EngineClosed):
        engine.caption(_img())
    with pytest.raises(EngineClosed):
        engine._ensure_loaded()
    assert backend.loads == 1 and not engine.loaded


def test_a_closed_engine_does_not_prefetch_weights():
    """After close(), caption() fails fast before starting prefetch()."""
    from argus_lens.backends.base import CaptionBackend
    from argus_lens.engine import ArgusLens, EngineClosed

    class _Prefetching(CaptionBackend):
        name = "prefetching"
        requires_gpu = False
        prefetches = 0

        def prefetch(self) -> None:
            self.prefetches += 1

        def load(self, device: str = "auto") -> None:
            pass

        def caption_image(self, image: Image.Image) -> str:
            return "a person standing"

        def unload(self) -> None:
            pass

    backend = _Prefetching()
    engine = ArgusLens(backend=backend, idle_unload_s=60)
    engine.close()
    with pytest.raises(EngineClosed):
        engine.caption(_img())
    assert backend.prefetches == 0


def test_unload_after_the_idle_sweep_reports_nothing_freed():
    """#261: a model the registry's idle sweep already freed is not reported as unloaded a second time."""
    registry = ModelRegistry(idle_seconds=0)
    engine = ArgusLens(backend=_RegistryTagger(registry), device="cpu", coordinator=_NoLease())
    engine.caption(_img())
    registry._evict_idle()  # the sweep ARGUS_MODEL_IDLE_SECONDS runs every 30s
    assert registry.status() == {} and engine.loaded is False
    assert engine.unload() is False
    engine.caption(_img())  # reloads lazily, and a resident model is still reported as freed
    assert engine.unload() is True


def test_unload_forgets_keys_the_idle_sweep_already_freed():
    """A key the sweep freed is dropped, so a later unload does not keep treating it as this engine's model."""
    registry = ModelRegistry(idle_seconds=0)
    backend = _RegistryTagger(registry)
    engine = ArgusLens(backend=backend, device="cpu", coordinator=_NoLease())
    engine.caption(_img())
    registry._evict_idle()
    assert engine.unload() is False
    assert backend.models_evicted is False
    assert not backend._registry_keys


def test_unload_reports_nothing_freed_while_another_caller_holds_the_model():
    """evict refuses a model another engine still holds; this unload must not say the VRAM was freed."""
    registry = ModelRegistry(idle_seconds=3600)
    backend = _RegistryTagger(registry)
    engine = ArgusLens(backend=backend, device="cpu", coordinator=_NoLease())
    engine.caption(_img())
    key = next(iter(backend._registry_keys))
    with registry.acquire(key, lambda: object()):
        assert engine.unload() is False
        assert registry.is_cached(key)
        assert engine.loaded
    assert engine.unload() is True
    assert not registry.is_cached(key)


def test_admin_unload_says_false_for_an_idle_swept_model(monkeypatch):
    """#261: /admin/unload answers unloaded: false when the sweep had already freed the model."""
    import io

    from fastapi.testclient import TestClient

    from argus_lens.server import create_app

    monkeypatch.delenv("LENS_SOURCE_PATH", raising=False)
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "secret")
    registry = ModelRegistry(idle_seconds=0)
    app = create_app(open_without_token=True, default_backend=_RegistryTagger(registry), coordinator=_NoLease())
    client = TestClient(app, headers={"Authorization": "Bearer secret"})
    buf = io.BytesIO()
    _img().save(buf, format="PNG")
    assert client.post("/caption", files={"file": ("x.png", buf.getvalue(), "image/png")}).status_code == 200
    assert registry.status()
    registry._evict_idle()
    assert client.post("/admin/unload").json()["unloaded"] is False


class _RegistryProse(_RegistryTagger):
    """The prose half of a two-model hybrid, cached in the same registry under its own key."""

    name = "blip2"
    emits_tags = False

    def caption_image(self, image: Image.Image) -> str:
        """Acquire its own cached model, then 'infer'."""
        with self._acquire(f"prose:{self.resolve_device()}", lambda: object()):
            return "A beach at sunset."


def test_unload_of_a_hybrid_whose_sweep_freed_one_stage_reports_the_other_freed():
    """#261 review: with one of two models swept, unload still frees the resident one and says so."""
    registry = ModelRegistry(idle_seconds=3600)
    hybrid = HybridPipeline(tag_backend=_RegistryTagger(registry), prose_backend=_RegistryProse(registry))
    engine = ArgusLens(backend=hybrid, device="cpu", coordinator=_NoLease())
    engine.caption(_img())
    assert set(registry.status()) == {"stub:cpu", "prose:cpu"}
    registry.evict("stub:cpu")  # what the idle sweep does to one model
    assert engine.unload() is True
    assert registry.status() == {}
    engine.caption(_img())
    registry.evict("stub:cpu")
    registry.evict("prose:cpu")
    assert engine.unload() is False  # both swept: nothing freed


def test_unload_of_a_hosted_api_backend_frees_no_vram():
    """A cloud backend holds nothing on this GPU, so /admin/unload never reports it freed."""
    from argus_lens.backends.base import CloudBackend

    class _Cloud(CloudBackend):
        name = "cloud-stub"

        def load(self, device: str = "auto") -> None:
            """No-op."""

        def caption_image(self, image: Image.Image) -> str:
            """A fixed caption."""
            return "A beach."

        def unload(self) -> None:
            """No-op."""

    engine = ArgusLens(backend=_Cloud(api_key="k"), device="cpu", coordinator=_NoLease())
    engine.caption(_img())
    assert engine.unload() is False
