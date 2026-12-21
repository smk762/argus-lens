"""OpenAI-compatible /v1 API shim for Frigate GenAI integration.

Exposes two endpoints:

    GET  /v1/models                 — list available argus-* model IDs
    POST /v1/chat/completions       — vision captioning in OpenAI request/response format

Configure Frigate's config.yml to use this server:

    genai:
      enabled: true
      provider: openai
      base_url: http://<morpheus-ip>:8080/v1
      model: argus-hybrid     # or argus-florence2 / argus-wd14
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import threading
import time
import uuid
from typing import Any, NoReturn

import structlog

try:
    from fastapi import APIRouter, HTTPException
    from pydantic import BaseModel
except ImportError as exc:
    raise ImportError("OpenAI compat requires: pip install argus-lens[server]") from exc

from PIL import Image

from argus_lens.engine import ArgusLens
from argus_lens.types import CaptionResult

logger = structlog.get_logger(__name__)

# ── Model ID registry ──────────────────────────────────────────────────────────
# Keys are the strings Frigate sends in the "model" field.
# Values are the argus-lens backend strings passed to ArgusLens().

_MODEL_MAP: dict[str, str] = {
    "argus-wd14": "wd14",
    "argus-florence2": "florence2",
    "argus-hybrid": "hybrid",
}

# ── Content assembly ───────────────────────────────────────────────────────────
# Order matters: set the scene first, then activity, then visual identifiers.
# "identity" is intentionally omitted — surveillance context / privacy.

_BUCKET_ORDER = ("setting", "action", "wardrobe", "pose_composition", "lighting")


def _assemble_content(result: CaptionResult) -> str:
    """Flatten structured caption_variants into a single surveillance-safe string."""
    parts: list[str] = []
    for key in _BUCKET_ORDER:
        val = result.caption_variants.get(key, "").strip()
        if val:
            if not val.endswith((".", "!", "?")):
                val += "."
            parts.append(val)
    # Fall back to final_caption when buckets are empty (e.g. pure WD14 run)
    return " ".join(parts) if parts else result.final_caption


# ── Image extraction ───────────────────────────────────────────────────────────

# Largest decoded image accepted inline (matches url_fetch.MAX_BYTES). The
# base64 text is checked against this before decoding, so an oversized payload
# is refused without allocating its decoded copy.
MAX_IMAGE_BYTES = 50 * 1024 * 1024
_MAX_B64_CHARS = 4 * ((MAX_IMAGE_BYTES + 2) // 3)


def _extract_image_bytes(content: list[dict[str, Any]]) -> bytes:
    """Return raw image bytes from an OpenAI-format message content list.

    Only inline ``data:image/*;base64,<b64>`` URIs are accepted (Frigate
    always sends this form). An ``http(s)://`` URL is refused with a 400
    rather than fetched: fetching client-supplied URLs would let anyone who
    can reach /v1 make this server GET internal-only hosts (cloud metadata,
    LAN services) and read the reply back through the caption (SSRF). Schemes
    and the media type are matched case-insensitively, and any other form (a
    ``data:`` URI that isn't a base64 image, one with no payload, another scheme)
    is a 400 too, so nothing but an inline image can reach the decoder.
    """
    for item in content:
        if item.get("type") != "image_url":
            continue
        url: str = ((item.get("image_url") or {}).get("url") or "").strip()
        if not url:
            continue
        scheme = url.partition(":")[0].lower()
        if scheme in ("http", "https"):
            _openai_error(
                400,
                "Remote image URLs are not supported; send the image inline as a data: URI",
                "invalid_request_error",
                "remote_url_not_supported",
                param="messages",
            )
        header, comma, b64 = url.partition(",")
        media_type, *params = header[len("data:") :].split(";")
        # Some clients line-wrap base64 (MIME style); strict validation below
        # would reject that whitespace, so drop it first.
        b64 = "".join(b64.split())
        if (
            scheme != "data"
            or not comma
            or not b64
            or not media_type.strip().lower().startswith("image/")
            or "base64" not in {p.strip().lower() for p in params}
        ):
            _openai_error(
                400,
                "Image must be an inline data:image/*;base64 URI",
                "invalid_request_error",
                "invalid_image",
                param="messages",
            )
        if len(b64) > _MAX_B64_CHARS:
            _openai_error(
                413,
                f"Inline image is larger than {MAX_IMAGE_BYTES} bytes",
                "invalid_request_error",
                "image_too_large",
                param="messages",
            )
        try:
            raw = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):  # ValueError: a non-ASCII character in the payload
            _openai_error(
                400,
                "Image data URI is not valid base64",
                "invalid_request_error",
                "invalid_image",
                param="messages",
            )
        # The character budget rounds the cap up to a whole base64 group, so a payload can be one or two
        # bytes over MAX_IMAGE_BYTES and still pass it. The cap is the decoded size.
        if len(raw) > MAX_IMAGE_BYTES:
            _openai_error(
                413,
                f"Inline image is larger than {MAX_IMAGE_BYTES} bytes",
                "invalid_request_error",
                "image_too_large",
                param="messages",
            )
        return raw
    return b""


def _decode_image(content: list[dict[str, Any]]) -> Image.Image:
    """Decode the inline image in *content* to RGB, raising the OpenAI-shaped 4xx on failure.

    Blocking (base64 + full PIL decode); callers run it in a worker thread.
    """
    img_bytes = _extract_image_bytes(content)
    if not img_bytes:
        _openai_error(422, "No image found in message content", "invalid_request_error", "no_image")
    try:
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as exc:
        # PIL's message can echo internals; the client only needs to know it was undecodable.
        logger.info("v1_invalid_image", error=repr(exc))
        _openai_error(400, "Invalid image data", "invalid_request_error", "invalid_image")


# ── Lazy engine pool ───────────────────────────────────────────────────────────


class _EnginePool:
    """Thread-safe per-model-ID engine cache.  Engines are initialised on first use."""

    def __init__(self, **engine_kwargs: Any) -> None:
        """Store kwargs forwarded to every lazily constructed ``ArgusLens`` engine."""
        self._kwargs = engine_kwargs
        self._engines: dict[str, ArgusLens] = {}
        self._lock = threading.Lock()

    def get(self, model_id: str) -> ArgusLens:
        """Return the cached engine for *model_id*, constructing it on first use."""
        if model_id in self._engines:
            return self._engines[model_id]
        with self._lock:
            if model_id not in self._engines:
                backend = _MODEL_MAP[model_id]
                self._engines[model_id] = ArgusLens(backend=backend, **self._kwargs)
        return self._engines[model_id]

    def engines(self) -> dict[str, ArgusLens]:
        """The engines built so far, by model ID: a snapshot, taken without the lock a first-use build holds."""
        return dict(self._engines)


# ── Pydantic request model ─────────────────────────────────────────────────────


class _ImageURL(BaseModel):
    """OpenAI ``image_url`` payload: a data URI or http(s) URL."""

    url: str
    detail: str = "auto"


class _ContentPart(BaseModel):
    """One element of a multimodal message content list (text or image_url)."""

    type: str
    image_url: _ImageURL | None = None
    text: str | None = None


class _Message(BaseModel):
    """Chat message whose content is either a plain string or multimodal parts."""

    role: str
    content: list[_ContentPart] | str


class _ChatCompletionRequest(BaseModel):
    """Request body for ``POST /v1/chat/completions`` (OpenAI chat format)."""

    model: str = "argus-hybrid"
    messages: list[_Message]
    max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False


# ── Router factory ─────────────────────────────────────────────────────────────


def create_openai_router(
    *, allowed_backends: set[str] | None = None, pool: _EnginePool | None = None, **engine_kwargs: Any
) -> APIRouter:
    """Return an APIRouter with the OpenAI-compatible /v1 endpoints.

    Mount at ``/v1`` in the parent FastAPI app:

        app.include_router(create_openai_router(), prefix="/v1")

    Any ``engine_kwargs`` (e.g. ``model_dir``, ``florence_model_id``) are
    forwarded to every ArgusLens engine created by this router.
    *allowed_backends* (the server's ``ARGUS_LENS_ALLOWED_BACKENDS`` pin, ``None`` =
    no pin) limits the models offered and accepted to those whose backend is
    allowed, so /v1 cannot load a model the native endpoints refuse.
    """
    router = APIRouter(tags=["openai-compat"])
    # The server passes its own pool, so /admin/unload, the busy check, /health and shutdown see these engines.
    pool = pool if pool is not None else _EnginePool(**engine_kwargs)
    models = {
        mid: backend for mid, backend in _MODEL_MAP.items() if allowed_backends is None or backend in allowed_backends
    }

    @router.get("/models")
    async def list_models() -> dict[str, Any]:
        """Return registered argus-* model IDs in OpenAI list format."""
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "created": 0,
                    "owned_by": "argus-lens",
                }
                for mid in models
            ],
        }

    @router.post("/chat/completions")
    async def chat_completions(req: _ChatCompletionRequest) -> dict[str, Any]:
        """Caption a security camera snapshot and return an OpenAI-shaped response.

        Frigate sends the snapshot as a base64 data URI inside the ``image_url``
        content part of the last user message.  The response ``content`` field
        contains a plain-English description assembled from the structured
        caption buckets (setting → action → wardrobe → pose).
        """
        if req.stream:
            _openai_error(400, "Streaming is not supported", "invalid_request_error", "stream_not_supported")

        if req.model not in models:
            _openai_error(
                404,
                f"Model '{req.model}' not found. Available: {list(models)}",
                "invalid_request_error",
                "model_not_found",
            )

        # The image comes from the last *user* message (Frigate sends one); a
        # multimodal system/assistant turn is never captioned in its place.
        user_msg = next((m for m in reversed(req.messages) if m.role == "user"), None)
        raw_parts: list[dict[str, Any]] = []
        if user_msg is not None and isinstance(user_msg.content, list):
            raw_parts = [part.model_dump() for part in user_msg.content]

        # base64 + full image decode is CPU-bound (seconds for a near-limit
        # image): run it off the event loop like the caption call.
        pil = await asyncio.to_thread(_decode_image, raw_parts)

        try:
            # First use constructs the engine (backend imports); keep that
            # off the event loop too, not just the caption call.
            engine = await asyncio.to_thread(pool.get, req.model)
            result: CaptionResult = await asyncio.to_thread(engine.caption, pil)
        except Exception:
            # Backend errors can carry model paths, CUDA/driver details or
            # library internals: log them, keep the client message generic.
            logger.exception("v1_caption_failed", model=req.model)
            _openai_error(503, "Caption backend error (see server log)", "server_error", "backend_unavailable")

        content = _assemble_content(result)
        ts = int(time.time())
        return {
            # Random, not the timestamp: two completions in the same second must not share an id.
            "id": f"argus-cmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": ts,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    return router


# ── Error helper ───────────────────────────────────────────────────────────────


def _openai_error(
    status: int,
    message: str,
    error_type: str,
    code: str,
    param: str | None = None,
) -> NoReturn:
    """Raise an HTTPException whose detail matches the OpenAI error envelope."""
    body: dict[str, Any] = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
        }
    }
    if param:
        body["error"]["param"] = param
    raise HTTPException(status_code=status, detail=body)
