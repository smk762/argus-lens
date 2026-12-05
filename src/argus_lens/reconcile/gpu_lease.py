"""The GPU lease a local verifier takes around its own model call (#183).

Reconciling runs after the caption's lease is released, so the sibling HTTP
calls it makes (argus-puppet, retina OCR, an OpenAI-compatible VQA host) never
wait while lens holds the GPU. A sibling that shares the GPU may need a lease
from the same broker to answer at all. A verifier that runs a model on lens's
own GPU (Molmo, or Florence on CUDA) still needs a lease. It takes one here,
around each model call only.

``ArgusLens._reconcile`` sets :data:`verifier_lease` to its coordinator's lease for
each caption, with the caption's lease kind, so the work keeps its priority class
(``caption`` or ``caption-batch`` in ``gpu-tenant.yaml``). Outside a caption, or
on a device that can't be a GPU (``cpu``, ``mps``), :func:`gpu_lease` holds nothing.

A model's weights are downloaded before its first lease, never under it (#64, #191):
:class:`Prefetch` runs a verifier's download once, outside :func:`model_lease`.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from contextvars import ContextVar

# (caller, min_vram_mb) -> the engine coordinator's lease context manager, or None outside a caption.
LeaseFactory = Callable[[str, int], AbstractContextManager[object]]

verifier_lease: ContextVar[LeaseFactory | None] = ContextVar("lens_verifier_lease", default=None)


@contextlib.contextmanager
def gpu_lease(device: str, *, caller: str, min_vram_mb: int) -> Iterator[None]:
    """Hold the engine's GPU lease for a model call on *device*; nothing on a CPU device or outside a caption.

    *min_vram_mb* is the VRAM a load needs. Pass 0 once the model is resident: the
    lease waits for that much *free*, and resident weights already count as used.
    """
    factory = verifier_lease.get()
    if factory is None or not on_gpu(device):
        yield
        return
    with factory(caller, min_vram_mb):
        yield


def on_gpu(device: str) -> bool:
    """Whether *device* may place a model on a GPU: ``cuda``/``cuda:N``, a bare index, or ``auto`` (a device map)."""
    key = str(device).strip().lower()
    return key.startswith("cuda") or key.isdigit() or key == "auto"


@contextlib.contextmanager
def model_lease(
    device: str,
    *,
    caller: str,
    footprint_mb: int,
    is_loaded: Callable[[], bool],
    cold_start_lock: threading.Lock,
) -> Iterator[None]:
    """Lease for one model call, sized for a load only while the model is cold, with the load single-flighted.

    Calls that arrive while the model is cold queue on *cold_start_lock*, not on the
    coordinator: whoever follows the loader finds the model resident and asks for no
    room. Asking for *footprint_mb* again would wait for free VRAM the first call's
    weights now fill, until the lease times out.
    """
    with contextlib.ExitStack() as cold_start:
        if not is_loaded():
            cold_start.enter_context(cold_start_lock)
            if is_loaded():
                cold_start.close()
        with gpu_lease(device, caller=caller, min_vram_mb=0 if is_loaded() else footprint_mb):
            yield


class Prefetch:
    """Run *fetch* (a weights download) once, before a model's first lease (#191).

    A cold ``from_pretrained`` would otherwise download the weights inside :func:`model_lease`, holding
    lens's GPU lease for the whole transfer (about 16 GB for Molmo-7B-D) and blocking every other tenant.
    Thread-safe: concurrent first calls download once. A failed download is not remembered, so the next call
    tries again.
    """

    def __init__(self, fetch: Callable[[], None]) -> None:
        self._fetch = fetch
        self._done = False
        self._lock = threading.Lock()

    def ensure(self) -> None:
        """Download, unless it has already succeeded. Call it with no lease held."""
        if self._done:
            return
        with self._lock:
            if not self._done:
                self._fetch()
                self._done = True
