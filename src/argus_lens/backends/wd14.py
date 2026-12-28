"""WD14 tagger backend — anime-style booru tags via ONNX Runtime."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import structlog
from PIL import Image

from argus_lens.backends.base import LocalBackend
from argus_lens.backends.output import BackendOutput, Tag
from argus_lens.declared import WD14_MODEL_DIR, WD14_MODEL_REPO, WD14_MODEL_SHA256, WD14_TAGS_SHA256
from argus_lens.registry import ModelRegistry, get_default_registry

logger = structlog.get_logger()

_HF_REPO = "SmilingWolf/wd-vit-tagger-v3"
_MODEL_FILENAME = "wd-vit-tagger-v3.onnx"
_TAGS_FILENAME = "selected_tags.csv"
# Other SmilingWolf v3 taggers share the model.onnx + selected_tags.csv layout
# and can be selected with ``model_repo`` / ``ARGUS_LENS_WD14_MODEL_REPO``. EVA02-Large
# is the most accurate of the family (and the slowest).
WD14_V3_REPOS: tuple[str, ...] = (
    "SmilingWolf/wd-vit-tagger-v3",
    "SmilingWolf/wd-swinv2-tagger-v3",
    "SmilingWolf/wd-convnext-tagger-v3",
    "SmilingWolf/wd-vit-large-tagger-v3",
    "SmilingWolf/wd-eva02-large-tagger-v3",
)
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "wd14_tagger"

# Each known repo is downloaded from a fixed commit, not ``main``, and each file is checked against its SHA-256
# (from the Hub's LFS pointer for model.onnx; hashed from the pinned file for the CSV, which all five share). An
# upstream push or a tampered repo then fails the download instead of silently changing the model or its tags.
# A repo not listed here (a ARGUS_LENS_WD14_MODEL_REPO override) is refused unless ARGUS_LENS_WD14_MODEL_SHA256 and ARGUS_LENS_WD14_TAGS_SHA256
# give its digests: it is then fetched from main and checked against them, so a push upstream fails the download.
_PINNED: dict[str, tuple[str, str]] = {  # repo -> (commit, model.onnx sha256)
    "SmilingWolf/wd-vit-tagger-v3": (
        "7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f",
        "35f23693620b668f4d53fd3c62bf65e40af739bc52c7eb0fbc49258b58d065b6",
    ),
    "SmilingWolf/wd-swinv2-tagger-v3": (
        "627aef95638667ddcaa3ac8ae625e88ea5b02f51",
        "e6774bff34d43bd49f75a47db4ef217dce701c9847b546523eb85ff6dbba1db1",
    ),
    "SmilingWolf/wd-convnext-tagger-v3": (
        "d39e46de298d27340111b64965e20b8185c407e6",
        "1b8a7abf13d9b8368267df47501d523789c4aeae66b2296ad98483239dfa32eb",
    ),
    "SmilingWolf/wd-vit-large-tagger-v3": (
        "ae469aa2e4706a3af08d3673cf73a11d1add314c",
        "e4c8001b000a6c98f2db10794f7c406daa79873d071d6ca924330fa053fa1845",
    ),
    "SmilingWolf/wd-eva02-large-tagger-v3": (
        "b25b82a03f7282e41aa2f257a52c7583b710bd1c",
        "9e768793060c7939b277ccb382783e8670e8a042d29d77aa736be0c8cc898bfc",
    ),
}
_PINNED_TAGS_SHA256 = "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"

# In selected_tags.csv, rating tags (general/sensitive/questionable/explicit)
# are marked with category 9. They are excluded from training captions.
_RATING_CATEGORY = 9
# WD-ViT-v3 expects 448px square input; read from the model when possible.
_DEFAULT_IMAGE_SIZE = 448


def _model_filename(repo: str) -> str:
    """Local ONNX filename for *repo* (``wd-vit-tagger-v3.onnx`` for the default)."""
    return f"{repo.rstrip('/').rsplit('/', 1)[-1]}.onnx"


class UnpinnedRepo(RuntimeError):
    """A WD14 repo with no bundled pin and no digests in the environment; nothing is downloaded."""


def _digests(repo: str) -> tuple[str, str, str]:
    """``(revision, model sha256, tags sha256)`` for *repo*: its pin, or the digests the environment gives.

    A repo with no pin needs both ``ARGUS_LENS_WD14_MODEL_SHA256`` and ``ARGUS_LENS_WD14_TAGS_SHA256``; without them it raises
    :class:`UnpinnedRepo` rather than run whatever ``main`` holds today.
    """
    pin = _PINNED.get(repo)
    if pin is not None:
        return pin[0], pin[1], _PINNED_TAGS_SHA256
    model_sha256 = (WD14_MODEL_SHA256.get() or "").lower()
    tags_sha256 = (WD14_TAGS_SHA256.get() or "").lower()
    if not (model_sha256 and tags_sha256):
        raise UnpinnedRepo(
            f"WD14 repo {repo!r} has no bundled pin: set ARGUS_LENS_WD14_MODEL_SHA256 and ARGUS_LENS_WD14_TAGS_SHA256 to the SHA-256 of "
            "its model.onnx and selected_tags.csv to use it"
        )
    return "main", model_sha256, tags_sha256


# Files whose digest has been checked in this process, so a model is hashed once per process, not on every load.
# The key is the file's identity and change stamps: device, inode, size, mtime and ctime. os.utime can put an mtime
# back, but any write or utime moves the ctime, so a file replaced with same-size bytes is hashed again. The pin
# it was checked against is part of the key: a file verified against one digest vouches for that digest alone.
_MAX_VERIFIED = 64
_VERIFIED: dict[tuple[str, int, int, int, int, int, str], None] = {}
_VERIFIED_LOCK = threading.Lock()


def _stat_key(path: Path, st: os.stat_result, sha256: str) -> tuple[str, int, int, int, int, int, str]:
    """The :data:`_VERIFIED` key for *path* with stat *st*, checked against pin *sha256*."""
    return (str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, sha256.lower())


def _is_verified(key: tuple[str, int, int, int, int, int, str]) -> bool:
    """Return True when *key* is cached, refreshing its recency when ``_VERIFIED`` is a dict."""
    with _VERIFIED_LOCK:
        if key not in _VERIFIED:
            return False
        if isinstance(_VERIFIED, dict):
            _VERIFIED.pop(key, None)
            _VERIFIED[key] = None
        return True


def _remember_verified(key: tuple[str, int, int, int, int, int, str]) -> None:
    """Record *key*, dropping stale entries for the same path and enforcing :data:`_MAX_VERIFIED`."""
    with _VERIFIED_LOCK:
        if isinstance(_VERIFIED, dict):
            for stale in [k for k in _VERIFIED if k[0] == key[0]]:
                del _VERIFIED[stale]
            _VERIFIED[key] = None
            while len(_VERIFIED) > _MAX_VERIFIED:
                del _VERIFIED[next(iter(_VERIFIED))]
        else:
            for stale in [k for k in _VERIFIED if k[0] == key[0]]:
                _VERIFIED.discard(stale)
            _VERIFIED.add(key)
            while len(_VERIFIED) > _MAX_VERIFIED:
                _VERIFIED.pop()


def _check_digest(path: Path, sha256: str) -> None:
    """Raise :class:`DigestMismatch` unless the file at *path* has SHA-256 *sha256*."""
    from argus_cortex.hashing import sha256_file

    from argus_lens.backends._download import DigestMismatch

    with path.open("rb") as fh:
        # The stat comes from the opened handle, and it is taken again after hashing: a file changed
        # mid-hash is checked but never cached. The digest itself is cortex's streaming file hash.
        key = _stat_key(path, os.fstat(fh.fileno()), sha256)
        if _is_verified(key):
            return
        digest = sha256_file(path)
        unchanged = _stat_key(path, os.fstat(fh.fileno()), sha256) == key
        try:
            named = path.stat()
        except OSError:
            unchanged = False
        else:
            held = os.fstat(fh.fileno())
            unchanged = unchanged and named.st_ino == held.st_ino and named.st_dev == held.st_dev
    if digest != sha256.lower():
        raise DigestMismatch(f"{path}: sha256 {digest} is not the pinned {sha256}; delete it to download it again")
    if unchanged:
        _remember_verified(key)


def _download_model(dest_dir: Path, repo: str = _HF_REPO) -> None:
    """Download WD14 model files for *repo* from HuggingFace if not present.

    The tag CSV has a fixed name, so *dest_dir* must hold *repo* alone: callers pass
    the shared cache root only for the default repo, and a per-repo subdir otherwise.
    Every file is checked against its digest (see :func:`_digests`), downloaded or not.
    """
    from argus_lens.backends._download import stream_download

    revision, model_sha256, tags_sha256 = _digests(repo)
    dest_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"https://huggingface.co/{repo}/resolve/{revision}"
    remote_files = {
        _model_filename(repo): (f"{base_url}/model.onnx", model_sha256),
        _TAGS_FILENAME: (f"{base_url}/selected_tags.csv", tags_sha256),
    }

    from argus_cortex.fs import safe_join

    for filename, (url, sha256) in remote_files.items():
        # The filename is derived from the repo. safe_join refuses one that leaves dest_dir.
        dest = safe_join(dest_dir, filename, label="wd14 file")
        if dest.exists():
            _check_digest(dest, sha256)
        else:
            stream_download(url, dest, event="wd14.download", sha256=sha256)


class WD14Backend(LocalBackend):
    """WD14 v3 tagger producing comma-separated booru tags.

    Model files (``<repo-name>.onnx`` + ``selected_tags.csv``) are
    auto-downloaded from HuggingFace on first use if not found locally.
    *model_repo* (or ``ARGUS_LENS_WD14_MODEL_REPO``) picks the tagger; the default is
    ``SmilingWolf/wd-vit-tagger-v3`` (see ``WD14_V3_REPOS``).

    Search order for model directory (each is checked for a ``<repo-name>/``
    subdir first, then flat):
    1. *model_dir* constructor argument (auto-downloads into
       ``<model_dir>/<repo-name>/``, never over files already there)
    2. ``ARGUS_LENS_WD14_MODEL_DIR`` environment variable
    3. ``~/.cache/wd14_tagger/`` for the default model, or
       ``~/.cache/wd14_tagger/<repo-name>/`` for any other (auto-downloads
       here if needed; separate dirs keep each model's tag CSV paired)
    """

    name = "wd14"
    style = "anime"
    emits_tags = True

    def __init__(
        self,
        model_dir: str | Path | None = None,
        threshold: float = 0.35,
        registry: ModelRegistry | None = None,
        model_repo: str | None = None,
    ) -> None:
        """Configure the model directory, tag confidence threshold, model repo, and model registry."""
        self._model_dir = Path(model_dir) if model_dir else None
        self._repo = model_repo or WD14_MODEL_REPO.get() or _HF_REPO
        self._model_filename = _model_filename(self._repo)
        self.threshold = threshold
        self._registry = registry or get_default_registry()
        self._cpu_key: str | None = None  # registry key of a loaded session that runs on the CPU

    @property
    def requires_gpu(self) -> bool:
        """True when the session would run on CUDA, so the engine takes a GPU lease for it (ADR 0025).

        A loaded session that ONNX Runtime put on the CPU needs none. Once it is evicted the next load tries CUDA
        again, so the answer goes back to what that load would ask for.
        """
        if self._cpu_key == self._cache_key(self._device) and self._registry.is_cached(self._cpu_key):
            return False
        try:
            return self._select_providers(self._device)[0] == "CUDAExecutionProvider"
        except ImportError:
            return False

    @property
    def model_name(self) -> str:
        """The WD14 model repo, e.g. ``SmilingWolf/wd-eva02-large-tagger-v3`` (#188)."""
        return self._repo

    def _search_dirs(self) -> list[Path]:
        """Return candidate model directories in search-priority order."""
        dirs: list[Path] = []
        if self._model_dir:
            dirs.append(self._model_dir)
        env_dir = WD14_MODEL_DIR.get()
        if env_dir:
            dirs.append(Path(env_dir))
        dirs.append(self._default_cache_dir())
        return dirs

    def _repo_dirname(self) -> str:
        """Per-repo subdirectory name (the ONNX filename without its suffix)."""
        return self._model_filename.removesuffix(".onnx")

    def _default_cache_dir(self) -> Path:
        """Auto-download location: the shared cache root, or a per-repo subdir."""
        if self._repo == _HF_REPO:
            return _DEFAULT_CACHE_DIR
        return _DEFAULT_CACHE_DIR / self._repo_dirname()

    def _find_model(self) -> Path | None:
        """Return the first existing model file among the search dirs, or None.

        Each dir is checked for a ``<repo-name>/`` subdir (where downloads into a
        caller-supplied dir land) before the flat layout.
        """
        for d in self._search_dirs():
            for candidate in (d / self._repo_dirname() / self._model_filename, d / self._model_filename):
                if candidate.exists():
                    return candidate
        return None

    def _may_fetch_missing_tags(self, parent: Path) -> bool:
        """True when a missing tags CSV may be downloaded into *parent*.

        Only the default cache, or a per-repo subdirectory of a known search root (its parent is searched, and
        it is not itself a search dir). A caller flat dir stays read-only even when its name is the repo dirname.
        """
        if parent == self._default_cache_dir():
            return True
        search_dirs = self._search_dirs()
        return parent.name == self._repo_dirname() and parent not in search_dirs and parent.parent in search_dirs

    def _ensure_model(self) -> Path:
        """Find model on disk, downloading to the default cache dir if missing."""
        model_path = self._find_model()
        if model_path is not None:
            # A cached file is held to the same digest as a fresh download: a truncated, corrupted or
            # replaced model or CSV fails loudly instead of being served from the cache indefinitely.
            _, model_sha256, tags_sha256 = _digests(self._repo)
            _check_digest(model_path, model_sha256)
            tags_path = model_path.parent / _TAGS_FILENAME
            if tags_path.exists():
                _check_digest(tags_path, tags_sha256)
            elif self._may_fetch_missing_tags(model_path.parent):
                # A download cut short after the model, or a deleted CSV: the dir holds this repo alone (the
                # default cache, or a per-repo subdir of a search root), so fetch the missing CSV there.
                # The model is kept. Name alone is not enough: a caller flat dir can share the repo dirname.
                _download_model(model_path.parent, self._repo)
                # The fetch can replace either file: both digests are checked again before the path is used.
                _check_digest(model_path, model_sha256)
                _check_digest(tags_path, tags_sha256)
            else:
                # A caller's flat dir is never written to: say what is missing here, not later in the loader.
                raise RuntimeError(
                    f"WD14 tags CSV not found at {tags_path}: put the model's {_TAGS_FILENAME} there, "
                    f"or remove {model_path.name} so that both are downloaded"
                )
            return model_path

        if self._model_dir is not None:
            # A caller-supplied dir may already hold another model and its CSV:
            # download into a per-repo subdir and never delete or overwrite there.
            target_dir = self._model_dir / self._repo_dirname()
        else:
            target_dir = self._default_cache_dir()
            # The model and tag CSV must stay a matched pair: when the model is
            # missing (fresh install or a version bump renamed it), drop any CSV
            # left over from a previous model so both are re-downloaded together.
            # Safe only here, where the cache dir holds this repo alone.
            stale_csv = target_dir / _TAGS_FILENAME
            if stale_csv.exists():
                stale_csv.unlink()
        _download_model(target_dir, self._repo)

        model_path = target_dir / self._model_filename
        if not model_path.exists():
            raise RuntimeError(f"WD14 download failed: {model_path} not found after download")
        return model_path

    def is_available(self) -> bool:
        """Return True if onnxruntime and numpy are importable."""
        try:
            __import__("onnxruntime")
            __import__("numpy")
        except ImportError:
            return False
        return True

    def availability_reason(self) -> str | None:
        """Name the missing package (onnxruntime or numpy), or None if usable."""
        try:
            __import__("onnxruntime")
        except ImportError:
            return "Missing package: onnxruntime (pip install argus-lens[wd14])"
        try:
            __import__("numpy")
        except ImportError:
            return "Missing package: numpy"
        return None

    @staticmethod
    def _select_providers(device: str) -> list[str]:
        """Choose ONNX Runtime execution providers for a device intent.

        ONNX Runtime uses providers rather than torch devices. An explicit CPU
        request is honoured; otherwise CUDA is preferred when the runtime
        exposes it. onnxruntime-gpu lists CUDA on a host with no GPU too, so
        for ``auto`` an installed torch that sees no card also means CPU.
        Torch stays optional, so the ``[wd14-gpu]`` install (onnxruntime-gpu,
        no torch) still selects CUDA. A torch that fails to import (a broken
        CUDA library raises ``OSError``) says nothing either way.
        """
        import onnxruntime as ort

        if device.startswith("cpu"):
            return ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return ["CPUExecutionProvider"]
        if device == "auto":
            try:
                import torch
            except (ImportError, OSError):
                pass
            else:
                if not torch.cuda.is_available():
                    return ["CPUExecutionProvider"]
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    @staticmethod
    def _device_key(device: str) -> str:
        """Coarse cache key (``cpu`` / ``gpu`` / ``gpu:N``) for a device intent.

        Derived from the device string alone — no onnxruntime import — so the
        inference entrypoint stays import-light. Intents for the first card
        (``auto`` / ``cuda`` / ``cuda:0``) collapse to one cached session; any
        other card gets its own, since its session is pinned there.
        """
        if device.startswith("cpu"):
            return "cpu"
        index = device.removeprefix("cuda:") if device.startswith("cuda:") else "0"
        return "gpu" if index == "0" else f"gpu:{index}"

    def _cache_key(self, device: str) -> str:
        """Registry key for the cached session: device intent + model source.

        Provider-coarse and import-light (the actual ONNX provider selection
        happens lazily inside ``_loader``), but includes the configured model
        directory so two backends pointing at different models never share
        one cached session.
        """
        model_key = str(self._model_dir) if self._model_dir else WD14_MODEL_DIR.get() or "default"
        if self._repo != _HF_REPO:
            model_key = f"{model_key}:{self._repo}"
        return f"wd14:{self._device_key(device)}:{model_key}"

    def _loader(self, device: str) -> tuple[Any, list[tuple[str, int]], str]:
        """Create the ONNX session and load the tag vocabulary from the CSV."""
        import csv

        model_path = self._ensure_model()
        tags_path = model_path.parent / _TAGS_FILENAME
        if not tags_path.exists():
            raise RuntimeError(f"WD14 tags CSV not found at {tags_path}")

        with tags_path.open(newline="", encoding="utf-8") as fh:
            tags = [(row["name"], int(row["category"])) for row in csv.DictReader(fh)]

        session = self._session(model_path, device)
        input_name = session.get_inputs()[0].name
        return session, tags, input_name

    def _session(self, model_path: Path, device: str) -> Any:
        """Open the ONNX session, and say so when a CUDA request ends up on the CPU."""
        import onnxruntime as ort

        providers = self._select_providers(device)
        if providers[0] != "CUDAExecutionProvider":
            return ort.InferenceSession(str(model_path), providers=providers)
        # The CUDA libraries come from the nvidia-* wheels torch installs, which the loader does not search.
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        # Allocate what is asked for: the default doubles the arena, to twice the VRAM WD14 needs.
        options: dict[str, Any] = {"arena_extend_strategy": "kSameAsRequested"}
        if device.startswith("cuda:"):
            options["device_id"] = int(device.removeprefix("cuda:"))
        session = ort.InferenceSession(str(model_path), providers=[("CUDAExecutionProvider", options), providers[1]])
        # ONNX Runtime falls back to the CPU without raising when the CUDA provider cannot load.
        if "CUDAExecutionProvider" not in session.get_providers():
            logger.warning("wd14_cuda_unavailable", device=device, providers=session.get_providers())
        return session

    @staticmethod
    def _input_size(session: Any) -> int:
        """Read the square input size (H/W) from the ONNX session."""
        shape = session.get_inputs()[0].shape  # NHWC, e.g. [batch, 448, 448, 3]
        for dim in shape[1:3]:
            if isinstance(dim, int) and dim > 0:
                return dim
        return _DEFAULT_IMAGE_SIZE

    @staticmethod
    def _to_rgb(image: Image.Image) -> Image.Image:
        """RGB copy of *image*, with any transparency composited onto white."""
        if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            flat = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            flat.alpha_composite(rgba)
            return flat.convert("RGB")
        return image.convert("RGB")

    @staticmethod
    def _preprocess(image: Image.Image, size: int) -> Any:
        """Flatten alpha onto white, pad to square (white), resize, and convert to BGR float32 [0,255].

        Matches the SmilingWolf WD-v3 preprocessing: transparent regions become
        white, not the (usually black) RGB stored under them.
        """
        import numpy as np

        img = WD14Backend._to_rgb(image)
        w, h = img.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        canvas = canvas.resize((size, size), Image.BICUBIC)
        arr = np.asarray(canvas, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
        return np.ascontiguousarray(np.expand_dims(arr, 0))

    def annotate_image(self, image: Image.Image) -> BackendOutput:
        """Return the tags above the threshold with their scores, excluding rating tags (#57)."""
        tags = [Tag(label=name, score=round(score, 4), source=self.name) for name, score in self._scored_tags(image)]
        return BackendOutput(tags=tags)

    def caption_image(self, image: Image.Image) -> str:
        """Return comma-separated booru tags above the threshold, excluding rating tags."""
        return ", ".join(name for name, _score in self._scored_tags(image))

    def _scored_tags(self, image: Image.Image) -> list[tuple[str, float]]:
        """Run the tagger: ``(tag, probability)`` above the threshold, rating tags excluded, in vocab order."""
        device = self._device
        cache_key = self._cache_key(device)
        with self._acquire(cache_key, lambda: self._loader(device)) as (session, tags, input_name):
            get_providers = getattr(session, "get_providers", None)
            on_cpu = get_providers is not None and "CUDAExecutionProvider" not in get_providers()
            self._cpu_key = cache_key if on_cpu else None
            img_np = self._preprocess(image, self._input_size(session))
            probs = session.run(None, {input_name: img_np})[0][0]
            if len(probs) != len(tags):
                raise RuntimeError(
                    f"WD14 model output ({len(probs)}) does not match tag count ({len(tags)}); "
                    "the model and selected_tags.csv are out of sync"
                )
            return [
                (name, float(prob))
                for (name, category), prob in zip(tags, probs, strict=True)
                if prob > self.threshold and category != _RATING_CATEGORY
            ]

    def prefetch(self) -> None:
        """Download the ONNX model + tag CSV if missing, outside the GPU lease (#64)."""
        self._ensure_model()
