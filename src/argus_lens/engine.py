"""ArgusLens — the main entry point for structured image captioning."""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import importlib.util
import inspect
import io
import threading
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import structlog
from PIL import Image

from argus_lens.assembly.composer import compose_caption_result
from argus_lens.assembly.tag_reconcile import is_monochrome
from argus_lens.backends.base import CaptionBackend, LocalBackend
from argus_lens.backends.hybrid import HybridPipeline
from argus_lens.backends.replay import ReplayBackend, ReplayMiss
from argus_lens.priority import priority_for_lease_kind, sibling_priority
from argus_lens.remote_gpu import IrisServices, RemoteLease, make_remote_lease, remote_coordinator, remote_lease
from argus_lens.retry import clear_gpu_cache, run_with_oom_retry
from argus_lens.types import (
    BackendKind,
    CaptionResult,
    CategoryConfig,
    resolve_target_profile,
)

logger = structlog.get_logger()

# GPU lease kinds, declared in gpu-tenant.yaml. The argus-iris broker reads each
# kind's priority and preemptibility from that manifest: one image someone is
# waiting on is ``interactive``; a multi-image job is ``batch`` and yields to it.
# Every lease is per image, so a yield lands at the next image boundary. The
# local coordinators ignore the kind.
LEASE_KIND_CAPTION = "caption"
LEASE_KIND_BATCH = "caption-batch"
CLOSE_DRAIN_TIMEOUT_S = 30.0  # close() waits this long for running inferences before unloading

# Backend string -> constructor lookup
_BACKEND_REGISTRY: dict[str, type] = {}


def _torch_installed() -> bool:
    """Whether torch can be found, without importing it."""
    try:
        return importlib.util.find_spec("torch") is not None
    except ValueError:  # already imported, by something that left no __spec__
        return True


def _register_backends() -> None:
    """Lazily populate the backend registry from built-in modules."""
    if _BACKEND_REGISTRY:
        return
    from argus_lens.backends.blip2 import BLIP2Backend
    from argus_lens.backends.florence2 import Florence2Backend
    from argus_lens.backends.hf_inference import HFInferenceBackend
    from argus_lens.backends.nvidia_nim import NVIDIANIMBackend
    from argus_lens.backends.openai import OpenAIBackend
    from argus_lens.backends.openai_compat import OpenAICompatBackend
    from argus_lens.backends.ram import RamBackend
    from argus_lens.backends.replicate import ReplicateBackend
    from argus_lens.backends.wd14 import WD14Backend

    _BACKEND_REGISTRY.update(
        {
            "wd14": WD14Backend,
            "ram": RamBackend,
            "blip2": BLIP2Backend,
            "florence2": Florence2Backend,
            "openai": OpenAIBackend,
            "openai-compat": OpenAICompatBackend,
            "hf-inference": HFInferenceBackend,
            "replicate": ReplicateBackend,
            "nvidia-nim": NVIDIANIMBackend,
            "replay": ReplayBackend,
        }
    )


# Engine kwargs that are forwarded to backend constructors (when accepted).
_BACKEND_CTOR_KWARGS: tuple[str, ...] = (
    "api_key",
    "model_id",
    "system_prompt",
    "prompt",
    "temperature",
    "model_dir",
    "model_repo",
    "florence_model_id",
    "threshold",
    "base_url",
    "vocab_packs",
)


def _resolve_backend(
    backend: str | CaptionBackend,
    **kwargs: Any,
) -> CaptionBackend:
    """Resolve a backend string or instance into a ``CaptionBackend``."""
    if isinstance(backend, CaptionBackend):
        return backend

    _register_backends()

    # Hybrid shorthand: "hybrid:wd14+openai"
    if backend.startswith("hybrid:"):
        parts = backend[7:].split("+", 1)
        if len(parts) != 2:
            raise ValueError(f"Hybrid backend format: 'hybrid:tag+prose' (got {backend!r})")
        tag_name, prose_name = parts
        tag = _resolve_backend(tag_name.strip(), **kwargs)
        prose = _resolve_backend(prose_name.strip(), **kwargs)
        return HybridPipeline(tag_backend=tag, prose_backend=prose)

    # Default hybrid = wd14 + florence2
    if backend == "hybrid":
        from argus_lens.backends.florence2 import Florence2Backend
        from argus_lens.backends.wd14 import WD14Backend

        wd14_kwargs = {}
        florence_kwargs = {}
        for key in ("model_dir", "model_repo", "threshold"):
            if key in kwargs:
                wd14_kwargs[key] = kwargs[key]
        if "florence_model_id" in kwargs:
            florence_kwargs["model_id"] = kwargs["florence_model_id"]
        return HybridPipeline(
            tag_backend=WD14Backend(**wd14_kwargs),
            prose_backend=Florence2Backend(**florence_kwargs),
        )

    if backend not in _BACKEND_REGISTRY:
        available = ", ".join(sorted(_BACKEND_REGISTRY.keys()) + ["hybrid"])
        raise ValueError(f"Unknown backend {backend!r}. Choose from: {available}")

    cls = _BACKEND_REGISTRY[backend]
    # Only forward what this constructor accepts: the hybrid shorthand shares
    # one kwargs dict between both stages, so ``hybrid:wd14+openai-compat``
    # must not hand ``base_url``/``model_id`` to WD14.
    params = inspect.signature(cls.__init__).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    ctor_kwargs: dict[str, Any] = {}
    from argus_lens.backends.florence2 import Florence2Backend

    is_florence = issubclass(cls, Florence2Backend)
    for key in _BACKEND_CTOR_KWARGS:
        if key in kwargs:
            if key == "florence_model_id":
                # Florence-2 only: there it is the more specific id and wins over a
                # shared ``model_id`` (meant for the other hybrid stage); any other
                # backend never sees it, so it can't replace that backend's model_id.
                if not is_florence:
                    continue
                key_out = "model_id"
            elif key == "model_id" and is_florence and "florence_model_id" in kwargs:
                continue
            else:
                key_out = key
            if accepts_any or key_out in params:
                ctor_kwargs[key_out] = kwargs[key]
    return cls(**ctor_kwargs)


def _image_hash(data: bytes) -> str:
    """Short SHA-256 fingerprint for deduplication."""
    return hashlib.sha256(data).hexdigest()[:20]


@dataclass(frozen=True)
class ImageAsset:
    """Identity of an ingested image, carried alongside the decoded pixels.

    ``sha256`` is the hex digest of the **original file bytes** — the same
    content key cortex stores on ``source_asset.sha256`` — so a replay backend
    can look the recorded caption up (#45). It is ``None`` for a pre-decoded PIL
    input, whose original bytes are already gone. ``uri`` points at where the
    bytes came from (a path or ``http(s)://`` URL) and serves as a fallback key.
    """

    name: str
    sha256: str | None = None
    uri: str | None = None
    # The original bytes, kept for the lineage recorder's blob write; not identity.
    data: bytes | None = field(default=None, repr=False, compare=False)


def _split_top_level(text: str) -> list[str]:
    """Split *text* on the commas that sit outside any ``{...}`` group."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c == "{":
            depth += 1
        elif c == "}" and depth:
            depth -= 1
        elif c == "," and not depth:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def _expand_braces(pattern: str) -> list[str]:
    """Expand ``{a,b}`` groups, carrying the text around a group onto every alternative.

    ``IMG_*.{jpg,png}`` -> ``IMG_*.jpg``, ``IMG_*.png``; ``raw/*.{png,jpg}`` -> ``raw/*.png``, ``raw/*.jpg``.
    Groups nest. An unmatched brace is dropped, as before.
    """
    start = pattern.find("{")
    if start < 0:
        return [pattern.replace("}", "")]
    depth = 0
    for end in range(start, len(pattern)):
        if pattern[end] == "{":
            depth += 1
        elif pattern[end] == "}":
            depth -= 1
            if not depth:
                break
    else:
        # Unmatched: drop the brace, then split on the commas it was hiding ("*.{png,jpg" -> "*.png", "jpg").
        unbraced = pattern[:start] + pattern[start + 1 :]
        return [expanded for part in _split_top_level(unbraced) for expanded in _expand_braces(part)]
    prefix, body, suffix = pattern[:start], pattern[start + 1 : end], pattern[end + 1 :]
    return [
        expanded for alternative in _split_top_level(body) for expanded in _expand_braces(prefix + alternative + suffix)
    ]


def _find_images(directory: Path, glob: str, *, recursive: bool) -> list[Path]:
    """Return the files under *directory* matching *glob*, sorted and de-duplicated.

    *glob* is a comma list; brace groups expand with their prefix and suffix
    (``IMG_*.{png,jpg}`` is ``IMG_*.png,IMG_*.jpg``), and a bare entry is an extension. File-name patterns match case-insensitively, so a
    camera's ``IMG_1.JPG`` is found by ``*.jpg``. Each directory entry is listed
    once and tested against every pattern, so a case-insensitive filesystem (or
    overlapping patterns) can't yield one image twice. A pattern with a path
    separator is passed to ``Path.glob`` unchanged (case-sensitive, no extension
    shorthand), so ``raw/*.jpg`` means what it says. Such a pattern may not be
    absolute or contain ``..`` (``ValueError``). Any match, by name or by path, that
    resolves outside *directory* (a symlinked file or folder) is left out: a glob
    names files under the directory, nothing else.
    """
    name_patterns: list[str] = []
    found: set[Path] = set()
    base = directory.resolve()
    patterns = [p for entry in _split_top_level(glob) for p in _expand_braces(entry)]
    for pattern in patterns:
        pattern = pattern.strip()
        if not pattern:
            continue
        if "/" in pattern or "\\" in pattern:
            parts = pattern.replace("\\", "/").split("/")
            if ".." in parts or not parts[0] or parts[0].endswith(":"):
                raise ValueError(f"glob pattern must stay inside the directory: {pattern!r}")
            found.update(directory.rglob(pattern) if recursive else directory.glob(pattern))
        else:
            # Only a bare extension ("jpg") gets the shorthand; "IMG_*.jpg" is already a pattern.
            name_patterns.append((pattern if any(c in pattern for c in "*?[") else f"*.{pattern}").lower())
    if name_patterns:
        candidates = directory.rglob("*") if recursive else directory.iterdir()
        found.update(p for p in candidates if any(fnmatch.fnmatchcase(p.name.lower(), pat) for pat in name_patterns))
    return sorted(p for p in found if p.is_file() and p.resolve().is_relative_to(base))


def _drop_sidecar_collisions(image_paths: list[Path], directory: Path) -> list[Path]:
    """Keep one image per ``<stem>.txt`` sidecar; skip (and warn about) the rest.

    ``IMG_1.jpg`` and ``IMG_1.png`` in one folder would share ``IMG_1.txt``, and
    the second caption would silently replace the first. The sidecar name is a
    contract with argus-forge, so it isn't changed: like the server, the first
    image (sorted) owns the sidecar and each later one is skipped loudly.
    """
    owners: dict[Path, Path] = {}
    kept: list[Path] = []
    for p in image_paths:
        sidecar = p.with_suffix(".txt")
        owner = owners.setdefault(sidecar, p)
        if owner is p:
            kept.append(p)
            continue
        logger.warning(
            "caption_sidecar_collision_skipped",
            image=p.relative_to(directory).as_posix(),
            kept=owner.relative_to(directory).as_posix(),
            sidecar=sidecar.relative_to(directory).as_posix(),
        )
    return kept


def _source_name(source: str | Path | bytes | Image.Image) -> str:
    """The name :func:`_load_image` gives *source*'s asset, without reading it."""
    if isinstance(source, Image.Image):
        return "image"
    if isinstance(source, bytes):
        return "bytes"
    if isinstance(source, str) and source.lower().startswith(("http://", "https://")):
        return PurePosixPath(urlparse(source).path).name or "image"
    return Path(source).name


def _unique_names(names: list[str]) -> list[str]:
    """Return *names* with repeats suffixed ``#2``, ``#3``, … so each is a distinct key.

    The first occurrence of a name keeps it; a suffix never reuses a name that
    appears literally in the input, so the output has no duplicates.
    """
    literal = set(names)
    used: set[str] = set()
    out: list[str] = []
    for name in names:
        candidate, n = name, 1
        while candidate in used or (candidate != name and candidate in literal):
            n += 1
            candidate = f"{name}#{n}"
        used.add(candidate)
        out.append(candidate)
    return out


def _load_image(source: str | Path | bytes | Image.Image) -> tuple[ImageAsset, Image.Image]:
    """Load an image from various source types.

    Accepts PIL images, raw bytes, file paths, or ``http(s)://`` URLs. URLs go
    through :func:`argus_lens.url_fetch.fetch_url` (``argus_cortex.net``), which
    refuses non-public addresses unless ``ARGUS_LENS_URL_ALLOWED_HOSTS`` names the host (#110).
    Returns ``(asset, pil_image)`` — the asset carries the original-bytes sha256
    when it is recoverable (everything except a pre-decoded PIL input).
    """
    if isinstance(source, Image.Image):
        return ImageAsset(name=_source_name(source)), source.convert("RGB")
    if isinstance(source, bytes):
        asset = ImageAsset(name=_source_name(source), sha256=hashlib.sha256(source).hexdigest(), data=source)
        return asset, Image.open(io.BytesIO(source)).convert("RGB")
    # Case-insensitive like the scheme itself (and /caption/url's check): "HTTP://..." is a
    # URL, never a server-side path.
    if isinstance(source, str) and source.lower().startswith(("http://", "https://")):
        from argus_lens.url_fetch import fetch_url

        content = fetch_url(source)
        asset = ImageAsset(
            name=_source_name(source), sha256=hashlib.sha256(content).hexdigest(), uri=source, data=content
        )
        return asset, Image.open(io.BytesIO(content)).convert("RGB")
    path = Path(source)
    if path.exists():
        data = path.read_bytes()
        asset = ImageAsset(name=_source_name(path), sha256=hashlib.sha256(data).hexdigest(), uri=str(path), data=data)
        return asset, Image.open(io.BytesIO(data)).convert("RGB")
    raise FileNotFoundError(f"Image not found: {source}")


def _export_partial(results: dict[str, CaptionResult], directory: Path, output_format: str) -> None:
    """Write the captions a failed directory run did finish. Its own failure is logged, not raised: the caller is
    about to raise the error that ended the run."""
    from argus_lens.exporters import export_results, export_results_to_file

    try:
        if output_format == "txt":
            export_results(results, directory, output_format)
        else:
            export_results_to_file(results, directory / f"captions.partial.{output_format}", output_format)
    except Exception as exc:  # noqa: BLE001 - must not replace the error that ended the run
        logger.warning("partial_export_failed", captions=len(results), error=str(exc))
    else:
        logger.warning("directory_run_failed_partial_export", captions=len(results), format=output_format)


class EngineClosed(RuntimeError):
    """A caption was asked of an engine after ``close()``: it would reload a model nothing will unload."""


class ArgusLens:
    """Structured image captioning engine.

    Wraps one or more backends with the assembly pipeline to produce
    structured, variant-aware captions for training and generation.

    Examples::

        engine = ArgusLens(backend="hybrid")
        result = engine.caption("photo.jpg", trigger_word="sks_person")
        print(result.final_caption)
        print(result.caption_variants["training"])

        # Cloud backend, no GPU needed
        engine = ArgusLens(backend="openai", api_key="sk-...")
        result = engine.caption("photo.jpg")
    """

    def __init__(
        self,
        backend: str | CaptionBackend = "hybrid",
        *,
        device: str = "auto",
        categories: tuple[CategoryConfig, ...] | None = None,
        oom_retry_max_wait_s: float = 180.0,
        oom_retry_interval_s: float = 5.0,
        verifier: Any | None = None,
        refiner: Any | None = None,
        coordinator: Any | None = None,
        idle_unload_s: float | None = None,
        recorder: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Resolve the backend and store configuration; models load lazily on first caption.

        When *verifier* (an ``AttributeVerifier``) is supplied, a reconciliation
        pass fixes prose colour/pose claims that contradict the tags (#36) before
        assembly. Without one, inference is unchanged.

        When *refiner* (an :class:`argus_lens.refine.Refiner`) is supplied, an
        LLM rewrites selected caption variants after assembly; each rewrite is
        validated by the coherence post-check and the deterministic caption is
        kept if it fails (see :mod:`argus_lens.refine`).

        *coordinator* (a ``GpuCoordinator``) gates heavy inference behind a
        capacity lease (#38); it defaults to the environment
        (``ARGUS_GPU_COORDINATOR``, or the broker when ``ARGUS_GPU_BROKER_URL`` alone is set), i.e. ``none``
        unless configured.
        *idle_unload_s* enables a background reaper that unloads the model after
        that many idle seconds (#37).

        *recorder* (a :class:`argus_lens.lineage.LineageRecorder`) writes every
        live caption into the cortex lineage store, the tape the ``replay``
        backend, argus-lightbox and argus-halo read. Replayed captions are never
        recorded. Without one, lens stays DB-free.
        """
        self._backend = _resolve_backend(backend, **kwargs)
        self._device = device
        # load() sets the device only at the first caption, but that caption's lease is decided before it, from
        # requires_gpu, which for WD14 follows the device (ADR 0025).
        stages = (
            (self._backend.tag_backend, self._backend.prose_backend)
            if isinstance(self._backend, HybridPipeline)
            else (self._backend,)
        )
        for stage in stages:
            if isinstance(stage, LocalBackend):
                stage.device = device
        self._categories = categories
        self._oom_retry_max_wait_s = oom_retry_max_wait_s
        self._oom_retry_interval_s = oom_retry_interval_s
        self._loaded = False
        # What model_state reports once loaded, "cpu" or "gpu": fixed at load (_resolved_state).
        self._loaded_state = "gpu"
        self._load_lock = threading.Lock()
        # Held from a cold engine's footprint-sized lease until its first inference returns, so
        # concurrent cold requests don't each wait for room the first one's weights now fill.
        self._cold_start_lock = threading.Lock()
        self._kwargs = kwargs
        self._last_used: float | None = None
        self._active = 0  # in-flight inferences; guarded by _load_lock
        self._captions = 0  # live captions, inference through lineage write; guarded by _load_lock
        self._drained = threading.Condition(self._load_lock)  # notified whenever _active or _captions drops
        # Serialises lineage writes against close(): no record() reaches a closed recorder.
        self._record_lock = threading.Lock()
        self._closed = False
        # Weights are fetched once, outside the GPU lease (#64). Separate lock: a
        # multi-minute download must not block unload() or the busy counter.
        self._prefetched = False
        self._prefetch_lock = threading.Lock()

        self._reconciler = None
        if verifier is not None:
            from argus_lens.reconcile import Reconciler  # noqa: PLC0415 - optional feature

            self._reconciler = Reconciler(verifier)
        self._refiner = refiner
        self._recorder = recorder

        if coordinator is not None:
            self._coordinator = coordinator
        else:
            from argus_lens.gpu import coordinator_from_env  # noqa: PLC0415

            self._coordinator = coordinator_from_env()
        # Remote-model leases (#200): the broker client they go through and iris's services, built on first use.
        self._remote_lock = threading.Lock()
        self._remote_state: tuple[Any, IrisServices | None] | None = None

        self._idle_unload_s = idle_unload_s
        self._reaper_stop: threading.Event | None = None
        self._reaper_thread: threading.Thread | None = None
        if idle_unload_s and idle_unload_s > 0:
            self._start_idle_reaper(idle_unload_s)

    @property
    def backend(self) -> CaptionBackend:
        """Return the resolved ``CaptionBackend`` instance."""
        return self._backend

    @property
    def coordinator(self) -> Any:
        """The ``GpuCoordinator`` this engine leases the GPU from (``argus_cortex.gpu``)."""
        return self._coordinator

    @property
    def active(self) -> int:
        """Inferences in flight now (an unload refuses while any are)."""
        return self._active

    @property
    def idle_s(self) -> float | None:
        """Seconds since the last inference boundary (start or end); None before the first."""
        return (time.monotonic() - self._last_used) if self._last_used is not None else None

    @property
    def model_state(self) -> str:
        """Where the model is, in cortex's ``ResidentState`` terms: ``unloaded``, ``cpu`` (loaded with
        ``device="cpu"``, or ``"auto"`` on a host without CUDA) or ``gpu`` (loaded on any other device)."""
        if not self._resident():
            return "unloaded"
        return self._loaded_state

    def _resident(self) -> bool:
        """Loaded, and the model still in the registry: its idle sweep can free it without :meth:`unload`."""
        return self._loaded and not getattr(self._backend, "models_evicted", False)

    def _resolved_state(self) -> str:
        """``"cpu"`` or ``"gpu"`` for the device the model was just loaded on; called at load, never from /health.

        ``"auto"`` gets the resolution ``LocalBackend.resolve_device`` applies at load (CPU without CUDA). Resolving
        it imports torch, so it runs here, in the loading thread, not on the event loop that serves ``/health``; a
        torch whose import fails (a broken CUDA library raises ``OSError``) reads as CPU rather than raising.
        """
        device = self._device
        if device == "auto" and not _torch_installed() and getattr(self._backend, "requires_gpu", False):
            return "gpu"  # [wd14-gpu]: no torch to ask, and the backend runs on the GPU (ADR 0025)
        if device == "auto":
            from argus_lens import retry  # noqa: PLC0415

            try:
                device = retry.resolve_device()
            except Exception as exc:  # noqa: BLE001 - /health must answer whatever torch does
                logger.warning("device_resolve_failed", error=str(exc))
                device = "cpu"
        return "cpu" if device == "cpu" else "gpu"

    @property
    def loaded(self) -> bool:
        """True while the backend's model is resident (loaded, and not unloaded or evicted since)."""
        return self._resident()

    def unload(self) -> bool:
        """Release the backend's model/resources and free the CUDA cache (#37).

        Returns ``True`` if it freed a resident model. A model the registry's idle sweep already freed, or a hosted
        API, is still unloaded (the backend drops its handles) but answers ``False``: the call released no VRAM
        (#261). A hybrid whose sweep freed one stage answers ``True`` while the other stage is resident. Refuses
        (returns ``False``) while an inference is in flight — freeing the model mid-caption would crash the
        running request. Idempotent and thread-safe; reloads lazily next caption.
        """
        return self._unload()

    def _unload(self, idle_ttl_s: float | None = None) -> bool:
        """:meth:`unload`, only when idle for *idle_ttl_s* if given: judged under the lock that marks a caption busy,
        so a caption that ran while this waited for the lock counts as use."""
        with self._load_lock:
            if self._active > 0:
                logger.info("unload_skipped_active", active=self._active)
                return False
            if not self._loaded:
                return False
            if idle_ttl_s is not None:
                idle_s = self.idle_s
                if idle_s is None or idle_s < idle_ttl_s:
                    return False
            resident = getattr(self._backend, "holds_models", True)
            still_held = False
            try:
                self._backend.unload()
            finally:
                # A registry backend (or a hybrid of one) can refuse the evict while another engine still holds
                # the model. Leave this engine loaded then, so the next unload retries, and do not report the
                # VRAM as freed. A hosted API's holds_models stays true and it has no registry: that answer is
                # unchanged.
                tracks = getattr(self._backend, "_registry", None) is not None or hasattr(self._backend, "_tag")
                still_held = tracks and bool(getattr(self._backend, "holds_models", False))
                if not still_held:
                    self._loaded = False
        clear_gpu_cache()
        return bool(resident) and not still_held

    def unload_if_idle(self, idle_ttl_s: float) -> bool:
        """Unload the model when it has been idle at least *idle_ttl_s* seconds.

        Returns what :meth:`unload` returns: ``True`` if it freed a resident model. Skips while a caption is in
        flight, and measures idleness from the last inference *boundary* (start or end), so a long-running caption
        is never mistaken for idle.
        """
        # A cheap look first, so the reaper neither waits for the lock nor logs a skip while a caption runs.
        idle_s = self.idle_s
        if not self._loaded or self._active > 0 or idle_s is None or idle_s < idle_ttl_s:
            return False
        return self._unload(idle_ttl_s)

    def vram_status(self) -> dict[str, Any]:
        """Report residency, backend, coordinator, free VRAM, and idle time (#37)."""
        from argus_lens.gpu import free_vram_mb  # noqa: PLC0415

        return {
            "backend": self._backend.name,
            "loaded": self._resident(),  # as model_state has it: not a model the registry has since freed
            "coordinator": getattr(self._coordinator, "name", "none"),
            "free_vram_mb": free_vram_mb(),
            "idle_s": self.idle_s,
        }

    def close(self, drain_timeout_s: float = CLOSE_DRAIN_TIMEOUT_S, *, close_recorder: bool = True) -> None:
        """Stop the idle reaper (if running), let in-flight inferences finish, unload the model and close the
        lineage recorder.

        Waits up to *drain_timeout_s* for running captions, from inference through their lineage write, since
        ``unload()`` refuses while an inference runs and a caption composes and refines after it. A caption still
        running when the wait times out is returned unrecorded, with a warning, never written to a closed store.
        Once drained the engine is closed: a later inference raises :class:`EngineClosed` rather than reload the
        model with the idle reaper stopped. Pass ``close_recorder=False`` when other engines share the recorder:
        the owner closes it once they have all drained.
        """
        if self._reaper_stop is not None:
            self._reaper_stop.set()
        with self._drained:
            if not self._drained.wait_for(lambda: self._active == 0 and self._captions == 0, timeout=drain_timeout_s):
                logger.warning("close_with_captions_running", active=self._active, captions=self._captions)
            self._closed = True  # under _load_lock: no inference starts between the drain and the unload
        self.unload()
        if not close_recorder:
            return
        with self._record_lock:
            if self._recorder is not None:
                self._recorder.close()

    @contextlib.contextmanager
    def _live_caption(self) -> Iterator[None]:
        """Count one caption from its inference to its lineage write, so close() waits for all of it: the
        composing and refining after inference can outlast the model call."""
        with self._load_lock:
            self._captions += 1
        try:
            yield
        finally:
            with self._load_lock:
                self._captions -= 1
                self._drained.notify_all()

    def _start_idle_reaper(self, idle_unload_s: float) -> None:
        """Start a daemon thread that unloads the model after idle periods (#37).

        The loop holds only a *weakref* to the engine, so a dropped (un-``close``d)
        engine is still garbage-collected — the reaper then observes ``None`` and
        exits instead of pinning the engine and its VRAM forever.
        """
        import weakref  # noqa: PLC0415

        self._reaper_stop = threading.Event()
        stop = self._reaper_stop
        interval = min(idle_unload_s, 30.0)
        ref = weakref.ref(self)

        def _loop() -> None:
            """Poll for idleness until stopped or the engine is collected."""
            while not stop.wait(interval):
                engine = ref()
                if engine is None:
                    return
                try:
                    engine.unload_if_idle(idle_unload_s)
                except Exception as exc:  # noqa: BLE001 - a reaper hiccup must not crash the app
                    logger.warning("idle_reaper_error", error=str(exc))
                del engine  # don't hold the ref across the wait

        self._reaper_thread = threading.Thread(target=_loop, name="argus-idle-reaper", daemon=True)
        self._reaper_thread.start()

    def _warn_if_low_vram(self) -> None:
        """Log a warning when free VRAM looks too small for the backend to load."""
        if not getattr(self._backend, "requires_gpu", False):
            return
        from argus_lens.gpu import estimate_footprint_mb, free_vram_mb  # noqa: PLC0415

        free = free_vram_mb()
        needed = estimate_footprint_mb(self._footprint_name())
        if free is not None and needed and free < needed:
            logger.warning("low_vram_before_load", backend=self._backend.name, free_mb=free, needed_mb=needed)

    def _tag_stage_alone(self) -> bool:
        """Whether this is a hybrid whose prose stage is hosted elsewhere, so only its tag stage is leased here."""
        if not isinstance(self._backend, HybridPipeline):
            return False
        prose = self._backend.prose_backend
        return bool(getattr(prose, "remote_model", False)) or getattr(prose, "kind", None) is BackendKind.CLOUD

    def _footprint_name(self) -> str:
        """The backend name a lease is sized by: the tag stage's own when it is leased alone."""
        return self._backend.tag_backend.name if self._tag_stage_alone() else self._backend.name

    def _ensure_loaded(self) -> None:
        """Configure the backend device once, lazily, before first inference.

        Device placement flows through ``load(device)`` (#21): the backend
        records the engine's configured device and uses it for subsequent
        (lazy) model loads. ``caption_image`` itself stays device-free.

        Thread-safe: a single engine may be shared across request threads
        (e.g. the server's per-model engine pool), so the check-and-set is
        guarded to call ``load()`` exactly once. Double-checked locking keeps
        the common (already-loaded) path lock-free.
        """
        if self._loaded:
            return
        with self._load_lock:
            if self._closed:
                raise EngineClosed("this engine is closed; build a new one to caption")
            if not self._loaded:
                self._warn_if_low_vram()
                self._backend.load(self._device)
                self._loaded_state = self._resolved_state()
                self._loaded = True

    def _ensure_prefetched(self) -> None:
        """Download the backend's weights once, before any GPU lease is taken (#64).

        Concurrent first callers wait for the one download rather than starting
        their own. A failed download leaves the flag unset, so the next caption retries.
        """
        if self._prefetched:
            return
        with self._prefetch_lock:
            if not self._prefetched:
                self._backend.prefetch()
                self._prefetched = True

    def _infer(self, pil: Image.Image, kind: str = LEASE_KIND_CAPTION) -> tuple[str, str]:
        """Run backend inference behind the GPU capacity lease (#38).

        Marks the engine busy (so the idle reaper / ``unload`` won't free the
        model mid-inference) and stamps idleness at both boundaries. The lease
        serialises heavy GPU work against other tenants; cloud backends (no GPU
        footprint) bypass it. *kind* names the work for the broker (#118).

        Reconciling runs after the lease is released, still marked busy (#183):
        a sibling it calls (argus-puppet, retina OCR, a VQA host) may share the
        GPU and need a lease of its own to answer.
        """
        from argus_lens.gpu import resolve_min_vram_mb  # noqa: PLC0415

        with self._load_lock:
            if self._closed:
                raise EngineClosed("this engine is closed; build a new one to caption")
        self._ensure_prefetched()  # network-bound: never under the GPU lease
        footprint = resolve_min_vram_mb(self._footprint_name())
        use_lease = getattr(self._backend, "requires_gpu", False) and footprint > 0
        # A hybrid whose prose stage is hosted elsewhere leases its tag stage alone. A remote model's call takes its
        # own lease from iris afterwards (#200), and a lease taken inside another could deadlock; a cloud API call
        # needs no GPU, so it must not hold the lease while it waits on the network.
        split = use_lease and self._tag_stage_alone()
        # Mark busy *before* reading residency, in the same critical section, so
        # unload()/the idle reaper can't free the model between the read and the
        # lease: a model sized as resident stays resident until this inference ends.
        with self._load_lock:
            if self._closed:
                raise EngineClosed("this engine is closed; build a new one to caption")
            self._active += 1
            self._last_used = time.monotonic()
            resident = self._resident()
            if self._loaded and not resident:
                # The registry freed the model while it sat idle: this caption loads it again, so it is a cold
                # start that needs its footprint free, not a resident model that asks for no room. _loaded is
                # left alone: residency is asked again behind the cold-start lock, and clearing the flag here
                # would undo the load of a caption already reloading (a hybrid's prose model is still out of
                # the registry while its tag stage runs), so its follower would lease the footprint again.
                logger.info("model_evicted_by_registry", backend=self._backend.name)
        try:
            tags, prose = "", ""
            for _attempt in range(3):
                with contextlib.ExitStack() as cold_start:
                    if use_lease and not resident:
                        # Single-flight the load: requests that arrive while the model is cold queue
                        # here, not on the coordinator. Whoever follows the loader finds the model
                        # resident and asks for no room. (A failed load leaves it cold, and the next
                        # request in line tries the load itself.)
                        cold_start.enter_context(self._cold_start_lock)
                        resident = self._resident()
                        if resident:
                            cold_start.close()
                    # The lease waits for min_vram_mb *free*, and a resident model is already
                    # counted as used: asking for the footprint again would wait on our own
                    # weights. Only a load needs room; a resident model just takes the lock.
                    # Read residency again once the lock is held. Another tenant can evict the shared
                    # cache after the read above and before the lease; a 0 MB lease would then load
                    # into a full card.
                    min_vram_mb = 0 if resident else footprint
                    lease = (
                        self._coordinator.lease(caller=self._backend.name, min_vram_mb=min_vram_mb, kind=kind)
                        if use_lease
                        else contextlib.nullcontext()
                    )
                    with lease:
                        if use_lease and min_vram_mb == 0 and not self._resident():
                            resident = False
                            continue
                        if use_lease:
                            tags, prose = self._infer_locked(pil, stage="tags" if split else "all")
                        else:
                            with self._remote_scope(kind):  # no in-process lease held: a remote call may lease
                                tags, prose = self._infer_locked(pil)
                break
            else:
                raise RuntimeError("model residency changed under every lease attempt")
            if split:
                with self._remote_scope(kind):
                    _, prose = self._infer_locked(pil, stage="prose")
            return self._reconcile(pil, tags, prose, kind)
        finally:
            self._end_inference()

    def _end_inference(self) -> None:
        """Mark one inference (or replay lookup) finished; the last to finish on a closed engine unloads it.

        ``close()`` unloads only once drained: when its wait times out, ``unload()`` refuses while inferences
        run, and with the reaper stopped nothing else would free the model. So the straggler that brings the
        count to zero does the deferred unload.
        """
        with self._load_lock:
            self._active -= 1
            self._last_used = time.monotonic()
            self._drained.notify_all()
            deferred_unload = self._closed and self._active == 0 and self._loaded
        if deferred_unload:
            self.unload()

    def _infer_locked(self, pil: Image.Image, stage: str = "all") -> tuple[str, str]:
        """Load (if needed) and run inference; retries on CUDA OOM (#9).

        *stage* runs one stage of a hybrid alone (``"tags"`` or ``"prose"``, the other side ``""``); ``"all"`` runs
        the whole backend. The ``"prose"`` stage follows a ``"tags"`` stage of the same inference, which loaded the
        model and keeps it loaded (it counts as active), so it doesn't load again: a ``close()`` whose drain timed out
        between the stages must not fail a caption whose tag stage already ran.
        """
        if stage != "prose":
            self._ensure_loaded()

        def _call() -> tuple[str, str]:
            """Invoke the backend once, normalising its output into ``(tags, prose)``."""
            if isinstance(self._backend, HybridPipeline):
                if stage == "tags":
                    return self._backend.tag_backend.caption_image(pil), ""
                if stage == "prose":
                    return "", self._backend.prose_backend.caption_image(pil)
                return self._backend.caption_image_split(pil)
            raw = self._backend.caption_image(pil)
            # Taggers feed the tag side; anime-style custom backends are treated as taggers too.
            if self._emits_tags(self._backend):
                return raw, ""
            return "", raw

        def _on_oom(exc: Exception, attempt: int) -> None:
            """Log the OOM failure for this attempt."""
            logger.warning("backend_oom", backend=self._backend.name, attempt=attempt, error=str(exc))

        def _on_retry(wait_s: float, attempt: int) -> None:
            """Log the backoff wait before the next retry."""
            logger.info("backend_oom_retry", backend=self._backend.name, attempt=attempt, wait_s=round(wait_s, 1))

        tags, prose = run_with_oom_retry(  # type: ignore[misc]
            _call,
            max_wait_s=self._oom_retry_max_wait_s,
            interval_s=self._oom_retry_interval_s,
            cleanup_fn=clear_gpu_cache,
            on_oom=_on_oom,
            on_retry=_on_retry,
        )

        return tags, prose

    def _remote_lease(self, kind: str) -> RemoteLease | None:
        """The lease for remote-model calls made for work of *kind*, or None when they aren't leased (#200)."""
        with self._remote_lock:
            if self._remote_state is None:
                coordinator = remote_coordinator(self._coordinator)
                services = None
                if coordinator is not None:
                    from argus_cortex import settings  # noqa: PLC0415

                    broker_url = getattr(self._coordinator, "url", None) or settings.get("ARGUS_GPU_BROKER_URL") or ""
                    services = IrisServices(broker_url, settings.get("ARGUS_GPU_BROKER_TOKEN"))
                self._remote_state = (coordinator, services)
            coordinator, services = self._remote_state
        if coordinator is None or services is None:
            return None
        return make_remote_lease(coordinator, services.serves, priority_for_lease_kind(kind))

    @contextlib.contextmanager
    def _remote_scope(self, kind: str) -> Iterator[None]:
        """Let remote-model calls inside lease from iris as work of *kind*. Never entered under the caption lease."""
        token = remote_lease.set(self._remote_lease(kind))
        try:
            yield
        finally:
            remote_lease.reset(token)

    def _reconcile(self, pil: Image.Image, tags: str, prose: str, kind: str) -> tuple[str, str]:
        """Fix prose colour/pose/count/text claims the tags or the image contradict (#36), outside the lease.

        A sibling the reconciler calls (argus-puppet, retina OCR) gets this work's
        priority class. A verifier that runs a model on lens's GPU (Molmo, Florence
        on CUDA) leases it around each model call, with this caption's *kind*
        (:mod:`argus_lens.reconcile.gpu_lease`, #183).
        """
        if self._reconciler is None or not tags or not prose:
            return tags, prose
        from argus_lens.reconcile.gpu_lease import verifier_lease  # noqa: PLC0415 - optional feature

        def lease(caller: str, min_vram_mb: int) -> contextlib.AbstractContextManager[object]:
            """Lease the GPU for one verifier model call, as this caption's kind."""
            return self._coordinator.lease(caller=caller, min_vram_mb=min_vram_mb, kind=kind)

        priority = sibling_priority.set(priority_for_lease_kind(kind))
        leasing = verifier_lease.set(lease)
        try:
            with self._remote_scope(kind):  # a remote VQA verifier leases its model from iris (#200)
                outcome = self._reconciler.reconcile(pil, tags, prose)
        finally:
            verifier_lease.reset(leasing)
            sibling_priority.reset(priority)
        if outcome.changes:
            logger.info("reconciled_prose", changes=[c.__dict__ for c in outcome.changes])
        if outcome.errors:
            # A GPU verifier may have OOM'd; free the cache before the next image.
            clear_gpu_cache()
        return tags, outcome.prose

    def _replay_lookup(self, asset: ImageAsset, name: str | None = None) -> CaptionResult:
        """Return the recorded caption for *asset* from the cortex lineage store (#45).

        Replay short-circuits the assembly pipeline: the recorded
        ``CaptionResult`` is returned verbatim (profile knobs like *target_style*
        or the token budget must not re-mangle captured output). A missing
        recording raises :class:`ReplayMiss` — every demo image is on the tape, so
        a miss is a real error, not a cue to fall back to a live model.

        *name* is the caller's display name for the image (e.g. an upload's
        filename passed via ``names=``); it labels the :class:`ReplayMiss` so a
        streamed/reported miss ties back to the file the caller sent, rather than
        the ingest name (``"bytes"``) a raw-bytes source carries.
        """
        # Count the lookup as in-flight, like _infer: unload() refuses and close() drains while it runs, and a
        # closed engine refuses it even when the backend is still marked loaded.
        with self._load_lock:
            if self._closed:
                raise EngineClosed("this engine is closed; build a new one to caption")
            self._active += 1
            self._last_used = time.monotonic()
        try:
            self._ensure_loaded()
            result = self._backend.lookup(sha256=asset.sha256, uri=asset.uri)  # type: ignore[attr-defined]
        finally:
            self._end_inference()
        if result is None:
            raise ReplayMiss(sha256=asset.sha256, uri=asset.uri, name=name or asset.name)
        return result

    def caption(
        self,
        image: str | Path | bytes | Image.Image,
        *,
        trigger_word: str = "",
        target_style: str = "photo",
        target_category: str = "identity",
        target_backend: str | None = "sdxl",
        checkpoint: str | None = None,
        token_budget_override: int | None = None,
        hybrid_preset: str | None = None,
        prose_bias: float | None = None,
        prose_enrichment: bool = True,
        lease_kind: str = LEASE_KIND_CAPTION,
    ) -> CaptionResult:
        """Caption a single image.

        Accepts file paths, raw bytes, PIL Images, or ``http(s)://`` URLs.

        When *prose_enrichment* is enabled (default), novel scene tokens
        extracted from prose output (e.g. Florence-2) are appended to the
        training variant at lowest priority.

        *hybrid_preset* (e.g. ``"keywords"``, ``"balanced"``, ``"descriptive"``)
        or a continuous *prose_bias* (0.0 = pure tags, 1.0 = full prose) tunes
        how much prose survives the tag/prose fusion.

        *lease_kind* names the GPU work for the broker: a caller looping over
        many images passes :data:`LEASE_KIND_BATCH` so a single interactive
        caption can go first.
        """
        asset, pil = _load_image(image)
        if isinstance(self._backend, ReplayBackend):
            return self._replay_lookup(asset)

        profile = resolve_target_profile(
            target_style=target_style,
            target_category=target_category,
            target_backend=target_backend,
            checkpoint=checkpoint,
            token_budget_override=token_budget_override,
            hybrid_preset=hybrid_preset,
            prose_bias=prose_bias,
            categories=self._categories,
        )

        with self._live_caption():
            tags, prose = self._infer(pil, lease_kind)

            result = compose_caption_result(
                trigger_word=trigger_word,
                tags=tags,
                prose=prose,
                target_profile=profile,
                prose_enrichment=prose_enrichment,
                categories=self._categories,
                backend_name=self._backend.name,
                monochrome=is_monochrome(pil),
            )
            return self._finish(result, profile, trigger_word, pil, asset, asset.name, lease_kind)

    def _emits_tags(self, backend: CaptionBackend) -> bool:
        """Whether a standalone *backend*'s output is the tag side (as :meth:`_infer_locked` routes it)."""
        return bool(getattr(backend, "emits_tags", False)) or backend.style == "anime"

    def _backends_metadata(self) -> dict[str, str | None]:
        """Which models made this caption: ``metadata["backends"]`` (#188).

        ``tag`` and ``prose`` name the stages (``None`` for a side nothing produced);
        ``tag_model`` / ``prose_model`` their model ids where they take one, and
        ``prompt_preset`` the prose stage's named prompt (``"custom"`` for literal text).
        Never a base URL or a key: a URL can name a private host.
        """
        backend = self._backend
        if isinstance(backend, HybridPipeline):
            tag, prose = backend.tag_backend, backend.prose_backend
        elif self._emits_tags(backend):
            tag, prose = backend, None
        else:
            tag, prose = None, backend
        return {
            "tag": tag.name if tag is not None else None,
            "tag_model": tag.model_name if tag is not None else None,
            "prose": prose.name if prose is not None else None,
            "prose_model": prose.model_name if prose is not None else None,
            "prompt_preset": prose.prompt_preset if prose is not None else None,
        }

    def _refine(
        self, result: CaptionResult, profile: Any, trigger_word: str, pil: Image.Image, kind: str = LEASE_KIND_CAPTION
    ) -> CaptionResult:
        """Apply the optional LLM refiner (validated, falls back to *result*); a remote rewriter leases as *kind*."""
        if self._refiner is None:
            return result
        with self._remote_scope(kind):
            return self._refiner.refine(result, profile, trigger_word=trigger_word, image=pil)

    def _finish(
        self,
        result: CaptionResult,
        profile: Any,
        trigger_word: str,
        pil: Image.Image,
        asset: ImageAsset,
        name: str,
        kind: str = LEASE_KIND_CAPTION,
    ) -> CaptionResult:
        """Stamp which models made a live caption, refine it, then record it when a recorder is set."""
        result.metadata["backends"] = self._backends_metadata()
        result = self._refine(result, profile, trigger_word, pil, kind)
        if self._recorder is not None:
            with self._record_lock:
                if self._closed:
                    logger.warning("lineage_skipped_engine_closed", name=name)
                else:
                    self._recorder.record(
                        asset, result, name=name, profile=profile, params={"trigger_word": trigger_word}
                    )
        return result

    def caption_batch(
        self,
        images: list[str | Path | bytes | Image.Image],
        *,
        names: list[str] | None = None,
        trigger_word: str = "",
        target_style: str = "photo",
        target_category: str = "identity",
        target_backend: str | None = "sdxl",
        checkpoint: str | None = None,
        token_budget_override: int | None = None,
        hybrid_preset: str | None = None,
        prose_bias: float | None = None,
        progress: Any | None = None,
        on_miss: Callable[[str, ReplayMiss], None] | None = None,
    ) -> dict[str, CaptionResult]:
        """Caption multiple images, returning ``{name: CaptionResult}``.

        Identical images are deduplicated by hash. *names* overrides the result
        keys (one per image) — pass it when the source union loses the filename
        (e.g. raw upload bytes). Without it the key is the file's own name. Images
        that share a key (``a/x.jpg`` and ``b/x.jpg``) each keep a result: the first
        is ``x.jpg``, the next ``x.jpg#2``.

        *on_miss* controls a replay :class:`ReplayMiss` (an image with no recorded
        caption): with no handler a miss raises and aborts the batch (fail-fast);
        pass a ``on_miss(name, exc)`` callback to instead skip that image (it is
        left out of the returned dict) and keep captioning the rest, so one
        un-recorded image can't discard the whole batch (#48).
        """
        # Replay returns recordings verbatim and never touches the profile or
        # the dedup cache, so skip resolving them on that path (mirrors caption()).
        replay = isinstance(self._backend, ReplayBackend)
        profile = (
            None
            if replay
            else resolve_target_profile(
                target_style=target_style,
                target_category=target_category,
                target_backend=target_backend,
                checkpoint=checkpoint,
                token_budget_override=token_budget_override,
                hybrid_preset=hybrid_preset,
                prose_bias=prose_bias,
                categories=self._categories,
            )
        )

        # Decode one image at a time (like caption_stream): pre-decoding the
        # whole batch would hold every full-size RGB image in memory at once,
        # which a large /caption/folder walk can't afford.
        total = len(images)
        results: dict[str, CaptionResult] = {}
        caption_cache: dict[str, tuple[str, str]] = {}
        given = list(names or [])[:total]
        keys = _unique_names(given + [_source_name(source) for source in images[len(given) :]])

        for idx, source in enumerate(images):
            asset, pil = _load_image(source)
            name = keys[idx]

            if replay:
                try:
                    results[name] = self._replay_lookup(asset, name)
                except ReplayMiss as miss:
                    if on_miss is None:
                        raise
                    on_miss(name, miss)
                    continue  # skip this image (and its progress tick); keep going
            else:
                buf = io.BytesIO()
                pil.save(buf, format="PNG")
                h = _image_hash(buf.getvalue())

                with self._live_caption():
                    if h not in caption_cache:
                        caption_cache[h] = self._infer(pil, LEASE_KIND_BATCH)

                    cached_tags, cached_prose = caption_cache[h]
                    composed = compose_caption_result(
                        trigger_word=trigger_word,
                        tags=cached_tags,
                        prose=cached_prose,
                        target_profile=profile,
                        image_index=idx,
                        categories=self._categories,
                        backend_name=self._backend.name,
                        monochrome=is_monochrome(pil),
                    )
                    results[name] = self._finish(composed, profile, trigger_word, pil, asset, name, LEASE_KIND_BATCH)

            if progress is not None:
                progress(idx + 1, total, name, results[name])

        return results

    def caption_stream(
        self,
        images: list[str | Path | bytes | Image.Image],
        *,
        names: list[str] | None = None,
        trigger_word: str = "",
        target_style: str = "photo",
        target_category: str = "identity",
        target_backend: str | None = "sdxl",
        checkpoint: str | None = None,
        token_budget_override: int | None = None,
        hybrid_preset: str | None = None,
        prose_bias: float | None = None,
    ) -> Generator[tuple[str, CaptionResult | ReplayMiss], None, None]:
        """Yield ``(name, CaptionResult)`` as each image is processed.

        *names* overrides the yielded name per image — pass it when the source
        loses the filename (e.g. raw upload bytes).

        A replay image with no recorded caption is yielded as ``(name,
        ReplayMiss)`` rather than raising: a generator can't resume past a raise,
        so surfacing the miss as a per-item value keeps the stream going for the
        images after it (#48). Callers should branch on the item type.
        """
        replay = isinstance(self._backend, ReplayBackend)
        profile = (
            None
            if replay
            else resolve_target_profile(
                target_style=target_style,
                target_category=target_category,
                target_backend=target_backend,
                checkpoint=checkpoint,
                token_budget_override=token_budget_override,
                hybrid_preset=hybrid_preset,
                prose_bias=prose_bias,
                categories=self._categories,
            )
        )

        for idx, source in enumerate(images):
            asset, pil = _load_image(source)
            name = names[idx] if names and idx < len(names) else asset.name

            if replay:
                try:
                    yield name, self._replay_lookup(asset, name)
                except ReplayMiss as miss:
                    yield name, miss
                continue

            with self._live_caption():  # not held across the yield: a paused consumer must not stall close()
                tags, prose = self._infer(pil, LEASE_KIND_BATCH)
                result = compose_caption_result(
                    trigger_word=trigger_word,
                    tags=tags,
                    prose=prose,
                    target_profile=profile,
                    image_index=idx,
                    categories=self._categories,
                    backend_name=self._backend.name,
                    monochrome=is_monochrome(pil),
                )
                result = self._finish(result, profile, trigger_word, pil, asset, name, LEASE_KIND_BATCH)
            yield name, result

    def caption_directory(
        self,
        path: str | Path,
        *,
        glob: str = "*.{png,jpg,jpeg,webp}",
        recursive: bool = False,
        trigger_word: str = "",
        target_style: str = "photo",
        target_category: str = "identity",
        target_backend: str | None = "sdxl",
        checkpoint: str | None = None,
        token_budget_override: int | None = None,
        hybrid_preset: str | None = None,
        prose_bias: float | None = None,
        output_format: str = "txt",
        overwrite: bool = False,
        progress: Any | None = None,
        on_miss: Callable[[str, ReplayMiss], None] | None = None,
    ) -> dict[str, CaptionResult]:
        """Caption all images in a directory and export results.

        Supported output formats: ``"txt"`` (sidecar files), ``"json"``,
        ``"jsonl"``, ``"csv"``.

        With *recursive*, sub-directories are walked too. Results are keyed by
        the image's POSIX path relative to *path* (just the filename for a
        flat walk), so ``a/IMG_1.jpg`` and ``b/IMG_1.jpg`` stay distinct and
        ``.txt`` sidecars land next to their images. Extensions match
        case-insensitively (``*.jpg`` finds ``IMG_1.JPG``). Images that would
        share a ``<stem>.txt`` sidecar (``IMG_1.jpg`` + ``IMG_1.png``) are not
        both captioned: the first (sorted) owns it and the rest are skipped
        with a ``caption_sidecar_collision_skipped`` warning.

        *on_miss* is forwarded to :meth:`caption_batch`: with a handler a replay
        miss skips that image (no sidecar) and captioning continues, instead of
        one un-recorded image aborting the whole directory (#48).

        Any other failure (an unreadable image, a backend error, an interrupt)
        still ends the run and is raised, but the captions finished before it are
        written first: as ``.txt`` sidecars, so the next run resumes after them,
        or as ``captions.partial.<format>``, which leaves the ``captions.<format>``
        of an earlier complete run alone.
        """
        directory = Path(path)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        image_paths = _find_images(directory, glob, recursive=recursive)

        if output_format == "txt":
            image_paths = _drop_sidecar_collisions(image_paths, directory)
        if not overwrite and output_format == "txt":
            image_paths = [p for p in image_paths if not p.with_suffix(".txt").exists()]

        if not image_paths:
            return {}

        finished: dict[str, CaptionResult] = {}

        def _collect(current: int, count: int, name: str, result: CaptionResult) -> None:
            """Keep each caption as it is made, so a later failure can't discard it."""
            finished[name] = result
            if progress is not None:
                progress(current, count, name, result)

        try:
            results = self.caption_batch(
                images=image_paths,
                names=[p.relative_to(directory).as_posix() for p in image_paths],
                trigger_word=trigger_word,
                target_style=target_style,
                target_category=target_category,
                target_backend=target_backend,
                checkpoint=checkpoint,
                token_budget_override=token_budget_override,
                hybrid_preset=hybrid_preset,
                prose_bias=prose_bias,
                progress=_collect,
                on_miss=on_miss,
            )
        except BaseException:  # an interrupt too: hours of captions may be done
            if finished:
                _export_partial(finished, directory, output_format)
            raise

        from argus_lens.exporters import export_results

        export_results(results, directory, output_format)
        return results

    def available_backends(self) -> dict[str, dict[str, Any]]:
        """Return info about all registered backends and their availability."""
        _register_backends()
        result: dict[str, dict[str, Any]] = {}
        for name, cls in _BACKEND_REGISTRY.items():
            try:
                instance = cls()
                if isinstance(instance, LocalBackend):
                    # WD14's requires_gpu follows the device: answer for this engine's, not "auto".
                    instance.device = getattr(self, "_device", None)
                result[name] = {
                    "name": name,
                    "kind": instance.kind.value,
                    "style": instance.style,
                    "requires_gpu": instance.requires_gpu,
                    "available": instance.is_available(),
                    "reason": instance.availability_reason(),
                }
            except Exception as exc:
                result[name] = {
                    "name": name,
                    "available": False,
                    "reason": str(exc),
                }
        # The default hybrid is wd14 + florence2: available only when both are.
        stages = [result.get("wd14", {}), result.get("florence2", {})]
        reasons = [s.get("reason") for s in stages if not s.get("available") and s.get("reason")]
        result["hybrid"] = {
            "name": "hybrid",
            "kind": "composite",
            "style": "photo",
            "requires_gpu": any(s.get("requires_gpu") for s in stages),
            "available": all(s.get("available") for s in stages),
            "reason": "; ".join(reasons) or None,
        }
        return result
