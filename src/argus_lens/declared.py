"""Every variable lens reads, declared once (cortex ADR-0010). ``.env.example`` is generated from :data:`SETTINGS`,
and CI fails when the two differ::

    python -m argus_cortex.settings --env-example argus_lens.declared:SETTINGS

Lens's own variables are ``ARGUS_LENS_<NAME>``; the names they had before are still read, with a deprecation
warning. Each value comes from the process environment, else the Argus suite file. What keeps its name:

* third-party names (``HF_TOKEN``, ``OPENAI_API_KEY``, ``IMMICH_URL``, ...), and ``HF_TRUST_REMOTE_CODE``;
* cortex's (``CORTEX_*``, ``ARGUS_GPU_*``, ``ARGUS_ADMIN_TOKEN``), which every GPU service shares;
* what docker-compose reads, not lens (``LENS_BIND_ADDRESS``, ``ARGUS_GPU_LOCK_DIR``).
"""

from __future__ import annotations

from argus_cortex.peers import peer_token_env
from argus_cortex.settings import Setting, service_env

_BACKENDS = "Backend selection"
_CLOUD = "Cloud backend credentials (each backend reads its own key; set the ones you use)"
_COMPAT = "Generic OpenAI-compatible backend (--backend openai-compat)"
_REFINE = "LLM refinement (optional)"
_RECONCILE = "Reconcile (optional)"
_MODELS = "Local models"
_GPU = "GPU sharing"
_BROKER = "argus-iris GPU broker"
_LINEAGE = "Lineage recording (the replay tape)"
_SERVER = "Server"
_IMMICH = "Immich"


def _lens(name: str, help: str, *aliases: str, **kw) -> Setting:  # noqa: A002, ANN003 - Setting's own field names
    return Setting(service_env("lens", name), help, aliases=aliases, **kw)


# ── Backend selection ────────────────────────────────────────────────
BACKEND = _lens(
    "BACKEND",
    "Default backend for `argus-lens serve` (hybrid, wd14, florence2, openai, openai-compat, replay, ...).\n"
    "Equivalent to `serve --backend`. A hybrid with WD14 tags and a VLM's prose: hybrid:wd14+openai-compat.",
    "ARGUS_BACKEND",
    default="hybrid",
    section=_BACKENDS,
)
ALLOWED_BACKENDS = _lens(
    "ALLOWED_BACKENDS",
    "Comma-separated backends a caption request may pick, as `serve --allow-backend`. The default is always allowed.\n"
    "Unset: any registered backend.",
    "ARGUS_ALLOWED_BACKENDS",
    example="hybrid,wd14",
    section=_BACKENDS,
)

# ── Cloud credentials: the vendors' own names ───────────────────────
OPENAI_API_KEY = Setting("OPENAI_API_KEY", "The openai backend's key.", secret=True, section=_CLOUD)
REPLICATE_API_TOKEN = Setting("REPLICATE_API_TOKEN", "The replicate backend's token.", secret=True, section=_CLOUD)
HF_TOKEN = Setting(
    "HF_TOKEN", "The hf-inference backend's token, and Hugging Face downloads.", secret=True, section=_CLOUD
)
NVIDIA_API_KEY = Setting("NVIDIA_API_KEY", "The nvidia-nim backend's key.", secret=True, section=_CLOUD)

# ── Generic OpenAI-compatible backend ────────────────────────────────
OPENAI_COMPAT_BASE_URL = _lens(
    "OPENAI_COMPAT_BASE_URL",
    "Any server speaking the OpenAI /chat/completions format: Ollama, vLLM, LM Studio, LocalAI, llama.cpp, or a\n"
    "hosted proxy. Unset: Ollama on localhost.",
    "ARGUS_OPENAI_COMPAT_BASE_URL",
    example="http://localhost:11434/v1",
    section=_COMPAT,
)
OPENAI_COMPAT_MODEL = _lens(
    "OPENAI_COMPAT_MODEL",
    "The model to ask; pick any vision-capable one.",
    "ARGUS_OPENAI_COMPAT_MODEL",
    example="llava",
    section=_COMPAT,
)
OPENAI_COMPAT_API_KEY = _lens(
    "OPENAI_COMPAT_API_KEY",
    "Optional: most local servers need no key.",
    "ARGUS_OPENAI_COMPAT_API_KEY",
    secret=True,
    section=_COMPAT,
)
OPENAI_COMPAT_PROMPT = _lens(
    "OPENAI_COMPAT_PROMPT",
    'User prompt: a preset (detailed, straightforward, descriptive, booru, count) or literal text. "straightforward"\n'
    "suits JoyCaption and Qwen3-VL for training.",
    "ARGUS_OPENAI_COMPAT_PROMPT",
    example="detailed",
    section=_COMPAT,
)
OPENAI_COMPAT_MAX_SIDE = _lens(
    "OPENAI_COMPAT_MAX_SIDE",
    "Longest image side, in pixels, sent to the server. Unset: 1024.",
    "ARGUS_OPENAI_COMPAT_MAX_SIDE",
    example="1024",
    section=_COMPAT,
)
JUDGE_API_KEY = _lens(
    "JUDGE_API_KEY",
    "API key for the `--judge-model` endpoint of the eval command.",
    "ARGUS_JUDGE_API_KEY",
    secret=True,
    section=_COMPAT,
)

# ── LLM refinement ───────────────────────────────────────────────────
REFINE = _lens(
    "REFINE",
    "Refinement is on by default. off, 0, false, no or none turns it off.",
    "ARGUS_REFINE",
    example="off",
    section=_REFINE,
)
REFINE_MODEL = _lens(
    "REFINE_MODEL",
    "Rewrites assembled captions with a chat model; every rewrite is validated (identity, token budget, grounding)\n"
    "and falls back to the deterministic caption. A text-only instruct model is enough. Unset: qwen3:8b.",
    "ARGUS_REFINE_MODEL",
    example="qwen3:8b",
    section=_REFINE,
)
REFINE_BASE_URL = _lens(
    "REFINE_BASE_URL",
    "Where the model is served. Unset: Ollama on localhost.",
    "ARGUS_REFINE_BASE_URL",
    example="http://localhost:11434/v1",
    section=_REFINE,
)
REFINE_API_KEY = _lens(
    "REFINE_API_KEY",
    "The refinement endpoint's key, if it needs one.",
    "ARGUS_REFINE_API_KEY",
    secret=True,
    section=_REFINE,
)
REFINE_VARIANTS = _lens(
    "REFINE_VARIANTS",
    "Comma-separated variants to rewrite. Unset: all.",
    "ARGUS_REFINE_VARIANTS",
    example="training,training_prose",
    section=_REFINE,
)
REFINE_IMAGE = _lens(
    "REFINE_IMAGE",
    "true sends the image to a vision model as well.",
    "ARGUS_REFINE_IMAGE",
    example="true",
    section=_REFINE,
)
REFINE_REASONING_EFFORT = _lens(
    "REFINE_REASONING_EFFORT",
    "Reasoning effort sent to the endpoint. Unset: none.",
    "ARGUS_REFINE_REASONING_EFFORT",
    example="none",
    section=_REFINE,
)

# ── Reconcile ────────────────────────────────────────────────────────
TEXT_VERIFIER = _lens(
    "TEXT_VERIFIER",
    "Which reader checks text claims; `--text-verifier` overrides it. Unset: ocr when an OCR server is configured.",
    "LENS_TEXT_VERIFIER",
    section=_RECONCILE,
)
OCR_URL = _lens(
    "OCR_URL",
    "The argus-retina OCR server's origin, e.g. http://<OCR_HOST>:8133. Blank: the suite-wide ARGUS_OCR_URL if set.",
    "LENS_OCR_URL",
    section=_RECONCILE,
)
POSE_URL = _lens(
    "POSE_URL",
    "argus-puppet's origin (e.g. http://<PUPPET_HOST>:8220). Set: posture words in the prose are checked against\n"
    "puppet's measured stance (POST /pose) ahead of the --reconcile verifier; the image goes to this host only.\n"
    "Blank: the suite-wide ARGUS_PUPPET_URL if that is set, else off. `off` = never, whatever the suite-wide name says.",
    "LENS_POSE_URL",
    section=_RECONCILE,
)
POSE_TIMEOUT_S = _lens(
    "POSE_TIMEOUT_S",
    "Per-read timeout of one pose call, seconds. Unset: 30.",
    "LENS_POSE_TIMEOUT_S",
    example="30",
    section=_RECONCILE,
)

# ── Local models ─────────────────────────────────────────────────────
WD14_MODEL_DIR = _lens(
    "WD14_MODEL_DIR",
    "WD14 ONNX model directory. Unset: ~/.cache/wd14_tagger/, downloaded from Hugging Face on first use.",
    "WD14_MODEL_DIR",
    section=_MODELS,
)
WD14_MODEL_REPO = _lens(
    "WD14_MODEL_REPO",
    "WD14 v3 tagger to use (default SmilingWolf/wd-vit-tagger-v3). The most accurate is\n"
    "SmilingWolf/wd-eva02-large-tagger-v3; non-default repos download into a per-repo subdirectory of the cache.\n"
    "The five SmilingWolf v3 repos are pinned to a commit and checked against their SHA-256; any other repo is\n"
    "refused unless both digests below are set (it is then fetched from main and checked).",
    "WD14_MODEL_REPO",
    section=_MODELS,
)
WD14_MODEL_SHA256 = _lens(
    "WD14_MODEL_SHA256", "SHA-256 of an unpinned repo's model.onnx.", "WD14_MODEL_SHA256", section=_MODELS
)
WD14_TAGS_SHA256 = _lens(
    "WD14_TAGS_SHA256", "SHA-256 of an unpinned repo's selected_tags.csv.", "WD14_TAGS_SHA256", section=_MODELS
)
RAM_MODEL_DIR = _lens(
    "RAM_MODEL_DIR",
    "Directory holding the RAM++ checkpoint, searched after the constructor's.",
    "RAM_MODEL_DIR",
    section=_MODELS,
)
RAM_VOCAB_PACKS = _lens(
    "RAM_VOCAB_PACKS",
    "RAM++ vocabulary packs, separated like PATH (a colon on Linux).",
    "RAM_VOCAB_PACKS",
    section=_MODELS,
)
TRUST_REMOTE_CODE = Setting(
    "HF_TRUST_REMOTE_CODE",
    "true lets a model repository run its own Python (Florence-2, Molmo). Off unless an operator says so.",
    default="false",
    section=_MODELS,
)
HF_HOME = Setting(
    "HF_HOME",
    "Hugging Face cache directory for transformer models (Florence-2, BLIP-2); read by the library, not by lens.\n"
    "Unset: ~/.cache/huggingface.",
    section=_MODELS,
)

# ── GPU sharing ──────────────────────────────────────────────────────
IDLE_UNLOAD_S = _lens(
    "IDLE_UNLOAD_S",
    "Unload models after N idle seconds so another GPU tenant (ComfyUI) gets the VRAM back; they reload on the next\n"
    "request. Unset: keep loaded. Leave it unset with the argus-iris broker: iris owns idle eviction.",
    "ARGUS_IDLE_UNLOAD_S",
    section=_GPU,
)
MODEL_IDLE_SECONDS = _lens(
    "MODEL_IDLE_SECONDS",
    "How long a model may sit idle before the registry's reaper may free it, in seconds.",
    "ARGUS_MODEL_IDLE_SECONDS",
    default="300",
    section=_GPU,
)
GPU_MIN_VRAM_MB = Setting(
    "ARGUS_GPU_MIN_VRAM_MB",
    "VRAM a lease asks for, in MB, overriding the per-backend estimate (for a model whose footprint differs).",
    section=_GPU,
)
GPU_LOCK_DIR = Setting(
    "ARGUS_GPU_LOCK_DIR",
    "Docker: the host directory holding the shared lease lock, mounted by every argus GPU service. Read by\n"
    "docker-compose.yaml, not by lens. Create it for the argus group only, at every boot, with the tmpfiles.d line\n"
    "`d /run/argus-gpu 2770 root argus -` in /etc/tmpfiles.d/argus-gpu.conf, then: sudo systemd-tmpfiles --create",
    default="/run/argus-gpu",
    section=_GPU,
)

# ── argus-iris GPU broker: cortex's names, shared by every GPU service ─
GPU_BROKER_URL = Setting(
    "ARGUS_GPU_BROKER_URL",
    "The URL and token are all lens needs: it registers its gpu-tenant.yaml (shipped in the image) at startup and\n"
    "leases through iris from then on. Where iris listens, by IP (e.g. http://<GPU_BROKER_HOST>:8120): the container\n"
    "does not resolve LAN host names. Use https://, or keep a plain http:// URL on loopback or a host listed in\n"
    "ARGUS_PLAIN_HTTP_KEY_HOSTS: a LAN address that is neither sends the token in clear text.",
    section=_BROKER,
)
GPU_BROKER_TOKEN = Setting(
    "ARGUS_GPU_BROKER_TOKEN",
    "Shared caller token (Authorization: Bearer). Host .env only.",
    secret=True,
    section=_BROKER,
)
ADMIN_TOKEN = Setting(
    "ARGUS_ADMIN_TOKEN",
    "Bearer token guarding POST /admin/unload. Lens sends it to iris when it registers, and iris calls the route\n"
    "with it to evict lens's model. Use the suite's shared value. Unset, the route is closed (503) on every server,\n"
    "loopback-bound ones included (ADR 0019), so set it wherever argus-iris evicts lens.",
    secret=True,
    section=_BROKER,
)

# ── Lineage recording ────────────────────────────────────────────────
RECORD_LINEAGE = _lens(
    "RECORD_LINEAGE",
    "1 records every live caption into the cortex lineage store (needs CORTEX_PG_URL); CORTEX_S3_* also stores the\n"
    "original bytes. Never set on a replay host: it reads the same CORTEX_PG_URL.",
    "LENS_RECORD_LINEAGE",
    example="1",
    section=_LINEAGE,
)
CORTEX_PG_URL = Setting(
    "CORTEX_PG_URL", "The lineage database, for recording and for --backend replay.", secret=True, section=_LINEAGE
)
CORTEX_S3_ENDPOINT = Setting(
    "CORTEX_S3_ENDPOINT", "Blob store endpoint, read by argus-cortex's store.", section=_LINEAGE
)
CORTEX_S3_BUCKET = Setting("CORTEX_S3_BUCKET", "Blob store bucket, read by argus-cortex's store.", section=_LINEAGE)
CORTEX_S3_ACCESS_KEY = Setting(
    "CORTEX_S3_ACCESS_KEY", "Blob store access key, read by argus-cortex's store.", secret=True, section=_LINEAGE
)
CORTEX_S3_SECRET_KEY = Setting(
    "CORTEX_S3_SECRET_KEY", "Blob store secret key, read by argus-cortex's store.", secret=True, section=_LINEAGE
)

# ── Server ───────────────────────────────────────────────────────────
BIND_ADDRESS = Setting(
    "LENS_BIND_ADDRESS",
    "Docker: the host address the port is published on, read by docker-compose.yaml, not by lens. Default 127.0.0.1\n"
    "(this host only). Set the host's LAN address, or 0.0.0.0, for argus-iris, Frigate or a studio on another\n"
    "machine to reach it. Every route that is not a read needs the API token below, on any address. Reads do not:\n"
    "GET /folders, GET /immich/albums and the other GET routes answer without a token, so a LAN or 0.0.0.0 bind\n"
    "exposes folder listings and Immich album and asset metadata to that network. Restrict those reads at the\n"
    "network layer (a firewall or a reverse proxy) before widening the bind. The read routes themselves take no token.",
    default="127.0.0.1",
    section=_SERVER,
)
API_TOKEN = Setting(
    peer_token_env("lens"),  # ARGUS_LENS_API_TOKEN: one suite-file line configures lens and its callers
    "Bearer token every route that is not a read needs (caption, folder, manifest, URL, Immich writes,\n"
    "/v1/chat/completions); each POST but /admin/unload. GET routes are unauthenticated; see LENS_BIND_ADDRESS.\n"
    "Required on every server, loopback included: with it unset those endpoints answer 503. Callers send the same\n"
    "value (Frigate: api_key). ARGUS_LENS_API_TOKEN is the suite-wide name (cortex ADR-0012): set in the suite\n"
    "file, it reaches lens and every caller that uses cortex's peers.peer_token.",
    aliases=("LENS_API_TOKEN",),
    secret=True,
    section=_SERVER,
)
CORS_ORIGINS = _lens(
    "CORS_ORIGINS",
    "Comma-separated origins allowed CORS and cross-site writes. The Docker image runs `serve --cors`, which trusts\n"
    "only http://localhost:3000; set this when the studio is served from another host/port (e.g. a LAN IP).",
    "LENS_CORS_ORIGINS",
    section=_SERVER,
)
TRUSTED_HOSTS = _lens(
    "TRUSTED_HOSTS",
    "Host names (no port) this server is reached by, comma-separated. A request under any other name is a 403, reads\n"
    "included (DNS rebinding guard). An IP, localhost, lens and argus-lens need no entry; a page served from this\n"
    "server under lens or argus-lens needs one to write.",
    "LENS_TRUSTED_HOSTS",
    section=_SERVER,
)
READ_ONLY = _lens(
    "READ_ONLY",
    "1 refuses every request that would write (sidecars, Immich pulls and write-back), as `serve --read-only`.\n"
    "A mistyped value stops the server from starting.",
    "LENS_READ_ONLY",
    example="1",
    section=_SERVER,
)
MAX_UPLOAD_MB = _lens(
    "MAX_UPLOAD_MB",
    "Largest file a caption request may upload, in MB, per file (images and manifests). Over it is a 413. Unset: 50.",
    "LENS_MAX_UPLOAD_MB",
    example="50",
    section=_SERVER,
)
SOURCE_PATH = _lens(
    "SOURCE_PATH",
    "Root folder exposed by GET /folders and POST /caption/folder; both are confined to this root. Equivalent to\n"
    "`serve --source-root`. Native `serve`: unset = folder browsing and folder captioning disabled. Docker\n"
    "(docker-compose.yaml): the HOST folder bind-mounted read-write at /data/images in the container; sidecars are\n"
    "written next to the images.",
    "LENS_SOURCE_PATH",
    example="/data/images",
    section=_SERVER,
)
URL_ALLOWED_HOSTS = _lens(
    "URL_ALLOWED_HOSTS",
    "Hosts (host or host:port) POST /caption/url may fetch from, beyond the public internet.",
    "LENS_URL_ALLOWED_HOSTS",
    section=_SERVER,
)
URL_FETCH = _lens("URL_FETCH", "off turns URL fetching off.", "LENS_URL_FETCH", default="on", section=_SERVER)

# ── Immich ───────────────────────────────────────────────────────────
IMMICH_URL = Setting(
    "IMMICH_URL", "Your Immich server; with the key below it enables the /immich routes.", section=_IMMICH
)
IMMICH_API_KEY = Setting("IMMICH_API_KEY", "An Immich API key.", secret=True, section=_IMMICH)
IMMICH_MAX_ORIGINAL_BYTES = Setting(
    "IMMICH_MAX_ORIGINAL_BYTES", "Cap on one downloaded original, in bytes. Unset: 50 MiB.", section=_IMMICH
)

SETTINGS = (
    BACKEND,
    ALLOWED_BACKENDS,
    OPENAI_API_KEY,
    REPLICATE_API_TOKEN,
    HF_TOKEN,
    NVIDIA_API_KEY,
    OPENAI_COMPAT_BASE_URL,
    OPENAI_COMPAT_MODEL,
    OPENAI_COMPAT_API_KEY,
    OPENAI_COMPAT_PROMPT,
    OPENAI_COMPAT_MAX_SIDE,
    JUDGE_API_KEY,
    REFINE,
    REFINE_MODEL,
    REFINE_BASE_URL,
    REFINE_API_KEY,
    REFINE_VARIANTS,
    REFINE_IMAGE,
    REFINE_REASONING_EFFORT,
    TEXT_VERIFIER,
    OCR_URL,
    POSE_URL,
    POSE_TIMEOUT_S,
    WD14_MODEL_DIR,
    WD14_MODEL_REPO,
    WD14_MODEL_SHA256,
    WD14_TAGS_SHA256,
    RAM_MODEL_DIR,
    RAM_VOCAB_PACKS,
    TRUST_REMOTE_CODE,
    HF_HOME,
    IDLE_UNLOAD_S,
    MODEL_IDLE_SECONDS,
    GPU_MIN_VRAM_MB,
    GPU_LOCK_DIR,
    GPU_BROKER_URL,
    GPU_BROKER_TOKEN,
    ADMIN_TOKEN,
    RECORD_LINEAGE,
    CORTEX_PG_URL,
    CORTEX_S3_ENDPOINT,
    CORTEX_S3_BUCKET,
    CORTEX_S3_ACCESS_KEY,
    CORTEX_S3_SECRET_KEY,
    BIND_ADDRESS,
    API_TOKEN,
    CORS_ORIGINS,
    TRUSTED_HOSTS,
    READ_ONLY,
    MAX_UPLOAD_MB,
    SOURCE_PATH,
    URL_ALLOWED_HOSTS,
    URL_FETCH,
    IMMICH_URL,
    IMMICH_API_KEY,
    IMMICH_MAX_ORIGINAL_BYTES,
)
