"""The GPU lease a local verifier takes around its own model call (#183).

Reconciling runs after the caption's lease is released, so the sibling HTTP
calls it makes (argus-puppet, retina OCR, an OpenAI-compatible VQA host) never
wait while lens holds the GPU. A sibling that shares the GPU may need a lease
from the same broker to answer at all. A verifier that runs a model on lens's
own GPU (Molmo, or Florence on CUDA) still needs a lease. It takes one here,
around each model call only.

``ArgusLens._infer`` sets :data:`verifier_lease` to its coordinator's lease for
each caption, with the caption's lease kind, so the work keeps its priority class
(``caption`` or ``caption-batch`` in ``gpu-tenant.yaml``). Outside a caption, or
on a CPU device, :func:`gpu_lease` holds nothing.
"""

from __future__ import annotations

import contextlib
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
    if factory is None or not str(device).startswith("cuda"):
        yield
        return
    with factory(caller, min_vram_mb):
        yield
