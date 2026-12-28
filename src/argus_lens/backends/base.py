"""Backend protocol and base classes for local and cloud captioners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from argus_cortex import backends as cortex_backends
from argus_cortex import settings
from PIL import Image

from argus_lens.backends.output import BackendOutput, Tag
from argus_lens.types import BackendKind


class CaptionBackend(cortex_backends.Backend, ABC):
    """Protocol that all captioning backends must implement.

    A specialisation of cortex's :class:`argus_cortex.backends.Backend`, the
    suite's common lifecycle contract (``load`` / ``unload`` /
    ``is_available``), with the captioning calls added and the lifecycle
    methods made abstract. ``kind`` stays lens's own
    :class:`argus_lens.types.BackendKind`, whose ``cloud`` value clients read.

    Subclasses set class-level attributes (*name*, *kind*, *style*,
    *requires_gpu*) and implement the lifecycle methods.

    Two base classes are provided for convenience:

    * ``LocalBackend`` — loads models into GPU/CPU memory.
    * ``CloudBackend`` — calls hosted APIs via HTTP.

    Custom backends can subclass either, or implement ``CaptionBackend``
    directly.
    """

    name: str = "base"
    kind: BackendKind = BackendKind.LOCAL
    style: str = "photo"
    # True for taggers (WD14, RAM++): their output feeds the assembly pipeline's
    # tag side rather than its prose side when run standalone.
    emits_tags: bool = False
    requires_gpu: bool = False

    @property
    def model_name(self) -> str | None:
        """The model id this backend runs, recorded in ``metadata["backends"]`` (#188).

        A backend with a ``model_id`` (the cloud backends) reports it. A local one
        overrides this with its checkpoint; ``None`` means it has no choice of model.
        Never a URL or a key: callers record it as is.
        """
        model = getattr(self, "model_id", None)
        return model if isinstance(model, str) and model else None

    @property
    def prompt_preset(self) -> str | None:
        """The named prompt preset this backend sends, or ``"custom"`` for literal text; ``None`` if it has none."""
        return None

    @abstractmethod
    def load(self, device: str = "auto") -> None:
        """Load model weights / initialise client.

        For local backends this loads into GPU/CPU.  For cloud backends
        this may validate the API key or initialise the HTTP client.
        Called lazily on first use.
        """

    @abstractmethod
    def caption_image(self, image: Image.Image) -> str:
        """Generate a raw caption for a single image.

        Returns unstructured text (tags or prose) that will be fed into
        the assembly pipeline.
        """

    def annotate_image(self, image: Image.Image) -> BackendOutput:
        """Structured output: tags (with confidence/region/source when known) and/or prose (#57).

        Every backend has this. The default wraps :meth:`caption_image` according to the
        backend's output kind: a tagger (``emits_tags``) has its comma-separated string split
        into unscored :class:`Tag` objects; anything else (Florence-2, BLIP-2, cloud VLMs) is
        returned as prose. Backends that know per-tag scores (WD14, RAM++) override this so the
        scores survive into provenance.
        """
        raw = self.caption_image(image)
        if self.emits_tags:
            labels = (t.strip() for t in raw.split(","))
            return BackendOutput(tags=[Tag(label=label, source=self.name) for label in labels if label])
        return BackendOutput(prose=raw.strip())

    @abstractmethod
    def unload(self) -> None:
        """Release resources (GPU memory, HTTP connections, etc.)."""

    @property
    def models_evicted(self) -> bool:
        """Whether a model this backend loaded was freed without :meth:`unload` (see ``LocalBackend``); never here."""
        return False

    @property
    def holds_models(self) -> bool:
        """Whether, once loaded, this backend still holds a model that :meth:`unload` would free (#261)."""
        return True

    def prefetch(self) -> None:
        """Fetch model weights to local disk without touching the device (#64).

        The engine calls this *before* taking the GPU capacity lease, so a
        first-use download (gigabytes, possibly minutes) never holds the GPU
        hostage from other tenants. Default: nothing to fetch.
        """
        return  # noqa: PLR1711 - an intentionally empty hook, not an abstract method

    def is_available(self) -> bool:
        """Return True if this backend can be used right now.

        Override to check for model files, API keys, etc.
        """
        return True

    def availability_reason(self) -> str | None:
        """Human-readable reason if not available."""
        return None


class LocalBackend(CaptionBackend, cortex_backends.LocalBackend):
    """Base class for backends that run inference locally (GPU/CPU).

    The captioning form of cortex's :class:`argus_cortex.backends.LocalBackend`:
    one class per repo, the lens one a subclass of the suite's. Lens overrides
    every method, because it resolves the device late (cortex resolves it in
    ``load``) and never picks ``mps``.

    Device placement follows the :class:`CaptionBackend` contract: the
    target device is supplied once via :meth:`load` and remembered on the
    instance, so ``caption_image`` stays device-free. Subclasses read the
    remembered intent via ``self._device`` (lazy model loaders should pass
    it through :meth:`resolve_device`).
    """

    kind = BackendKind.LOCAL
    requires_gpu = True

    # Raw device intent ("auto" | "cpu" | "cuda" | "cuda:N"), set by load().
    _device: str = "auto"

    @property
    def device(self) -> str:
        """The resolved device, as cortex's contract names it.

        Resolved on each read from the intent :meth:`load` remembered, so
        nothing probes for a GPU before a model is actually loaded.
        """
        return self.resolve_device()

    @device.setter
    def device(self, value: str | None) -> None:
        """Take a device intent; ``None`` (cortex's ``__init__`` default) keeps the current one."""
        if value is not None:
            self._device = value

    def load(self, device: str = "auto") -> None:
        """Remember the target device for subsequent (lazy) model loads."""
        self._device = device

    def _acquire(self, key: str, loader: Callable[[], Any]) -> AbstractContextManager[Any]:
        """Acquire *key* from this backend's model registry, remembering it for :meth:`unload`."""
        self.__dict__.setdefault("_registry_keys", set()).add(key)
        return self._registry.acquire(key, loader)

    def unload(self) -> None:
        """Evict this backend's cached models from the shared registry so VRAM is actually freed (#63).

        Only keys this instance acquired are evicted. A model still in use (a
        caption in flight on another engine sharing the cache) is left loaded and
        retried on the next unload. Backends that don't use a registry override this.
        """
        registry = getattr(self, "_registry", None)
        if registry is None:
            return
        for key in list(self.__dict__.get("_registry_keys", ())):
            # evict is false both when another caller still holds the model and when the idle sweep already
            # freed it. Only the first stays in the registry; a key that is already gone is forgotten, or the
            # next unload would keep reporting it.
            if registry.evict(key) or not registry.is_cached(key):
                self._registry_keys.discard(key)

    @property
    def models_evicted(self) -> bool:
        """Whether a model this instance loaded has since been freed from the registry behind its back.

        The registry's idle sweep (``ARGUS_LENS_MODEL_IDLE_SECONDS``) and another engine's :meth:`unload` free models
        without telling the engine that loaded them; the next caption then loads them again. Before the first
        caption nothing was loaded, so nothing was evicted.
        """
        registry = getattr(self, "_registry", None)
        if registry is None:
            return False
        return any(not registry.is_cached(key) for key in list(self.__dict__.get("_registry_keys", ())))

    @property
    def holds_models(self) -> bool:
        """Whether any model this instance loaded is still in the registry, so :meth:`unload` would free it.

        Not ``not models_evicted``: with two models, the sweep can free one and leave the other resident (#261).
        A backend that keeps its model outside the registry holds it until :meth:`unload`. One that keeps it in the
        registry holds nothing before its first caption or after an :meth:`unload` that evicted every key.
        """
        registry = getattr(self, "_registry", None)
        if registry is None:
            return True
        return any(registry.is_cached(key) for key in list(self.__dict__.get("_registry_keys", ())))

    def resolve_device(self, device: str | None = None) -> str:
        """Resolve ``"auto"`` to ``"cuda"`` or ``"cpu"``.

        With no argument, resolves the device remembered by :meth:`load`.
        """
        if device is None:
            device = self._device
        if device != "auto":
            return device
        from argus_lens.retry import resolve_device

        return resolve_device()


class CloudBackend(CaptionBackend):
    """Base class for backends that call hosted APIs.

    Handles API key resolution: constructor > env var > config file.
    """

    kind = BackendKind.CLOUD
    requires_gpu = False
    holds_models = False  # a hosted API: unloading frees no VRAM here

    env_var: str = ""
    estimated_cost_per_image: float | None = None

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Store credentials and prompt overrides; nothing is validated until :meth:`load`."""
        self._api_key = api_key
        self._model_id = model_id
        self._system_prompt = system_prompt
        self._extra = kwargs

    def _env_key(self) -> str:
        """The key from the environment or the suite file: ``env_var``, and the old names a subclass declares."""
        return settings.get(self.env_var, "") or ""

    def resolve_api_key(self) -> str:
        """Resolve API key from constructor, env var, or raise."""
        if self._api_key:
            return self._api_key
        if self.env_var:
            key = self._env_key()
            if key:
                return key
        raise ValueError(
            f"{self.name} backend requires an API key. Pass api_key= or set {self.env_var} environment variable."
        )

    def load(self, device: str = "auto") -> None:
        """Validate the API key eagerly; *device* is ignored for cloud backends."""
        self.resolve_api_key()

    def unload(self) -> None:
        """Do nothing by default; subclasses close HTTP clients here."""
        pass

    def is_available(self) -> bool:
        """Return True if an API key can be resolved."""
        try:
            self.resolve_api_key()
            return True
        except ValueError:
            return False

    def availability_reason(self) -> str | None:
        """Return a hint naming the missing env var, or None if a key is configured."""
        if self.is_available():
            return None
        return f"API key not configured (set {self.env_var})"

    @property
    def default_system_prompt(self) -> str:
        """Generic captioning instructions used when no custom prompt is supplied."""
        return (
            "You are an image captioning assistant. Describe the image in detail, "
            "focusing on the subject's appearance, clothing, pose, expression, "
            "the setting, lighting, and any notable actions. "
            "Be specific and concise. Do not start with 'The image shows' or similar filler."
        )

    @property
    def system_prompt(self) -> str:
        """Effective system prompt: constructor override or the default."""
        return self._system_prompt or self.default_system_prompt


class RemoteHTTPBackend(CloudBackend):
    """A cloud backend whose HTTP client is cortex's :class:`~argus_cortex.backends.RemoteBackend`.

    ``openai-compat``, ``nvidia-nim`` and ``hf-inference`` share this unload: close the client
    and drop the reference so a later caption opens a new one.
    """

    _remote: Any = None

    def unload(self) -> None:
        """Close the HTTP client and drop the reference."""
        if self._remote is not None:
            self._remote.unload()
            self._remote = None
