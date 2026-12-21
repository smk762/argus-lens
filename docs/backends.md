# Backends and prompts

Which model produces the tags and prose, and how to steer it. The assembly pipeline that runs afterwards is the same for every backend.

## OpenAI-compatible VLMs (prompt presets)

The `openai-compat` backend (alone, or as the prose stage of `hybrid:wd14+openai-compat` / `hybrid:ram+openai-compat`) sends each image to any `/v1/chat/completions` server that accepts `image_url` data URIs: Ollama, vLLM, LM Studio, LocalAI, llama.cpp or a hosted gateway. It needs no API key for local servers. Prefer non-thinking model variants (`qwen3-vl:8b-instruct` rather than `qwen3-vl:8b`): thinking variants can spend the whole token budget reasoning and return no caption.

`--prompt` (or `prompt=` in Python) takes a preset name or literal prompt text:

| Preset | Asks the model for | Use it for |
|---|---|---|
| `straightforward` (default) | A concise caption that starts with the main subject and medium, uses confident, definite language, and focuses on concrete details (colour, shape, texture, spatial relationships). No mood, speculation, absences or "This image is" opener. | Captions from capable VLMs (Qwen3-VL 8B, JoyCaption). This is JoyCaption Beta One's trained wording, kept as trained. Lightbox's demo captions use it. **Default** since #104: on a 205-photo run with `qwen3-vl:2b-instruct` it cut mood/meta wording about 5x and halved prose length compared with `detailed`, without `grounded`'s rule-following slips. |
| `detailed` | "Describe this image in detail." | The pre-#104 default. Small VLMs answer it with editorial copy (mood words, "This image shows …" openers, ~2x the length). |
| `grounded` | `straightforward` without "confident, definite language", plus: on a black-and-white or sepia image, say so and name no colours; give counts only for things counted one by one; quote text only when every letter is legible; name no army, side, organisation or rank unless it is written in the image. | Small general VLMs (e.g. `qwen3-vl:2b-instruct` on CPU), which state guessed counts and misread names as fact. Opt-in: at 2B the model follows these rules unreliably and can introduce new slips. |
| `descriptive` | "Write a long descriptive caption for this image in a formal tone." | Long, formal prose. JoyCaption's descriptive mode. |
| `booru` | "Write a list of Booru-like tags for this image." | Booru-style tags from a VLM. JoyCaption's booru mode. |

There is also a `count` preset, which asks only for the number of people visible. It is not a caption prompt.

Whatever the prompt, assembly drops editorial prose before it reaches a variant: a sentence that is only mood or meta commentary ("The overall atmosphere is peaceful", "This is a detailed description of the image") and a mood sub-clause ("…, creating a serene scene") go to `removed_phrases`. A sentence that also names a count, colour or position is kept.

| Variable | Default | Description |
|---|---|---|
| `ARGUS_LENS_OPENAI_COMPAT_BASE_URL` | `http://localhost:11434/v1` (Ollama) | Endpoint (`--base-url`, `base_url=`) |
| `ARGUS_LENS_OPENAI_COMPAT_MODEL` | `llava` | Model ID (`--model-id`, `model_id=`) |
| `ARGUS_LENS_OPENAI_COMPAT_API_KEY` | -- | API key, if the server needs one (`--api-key`, `api_key=`) |
| `ARGUS_LENS_OPENAI_COMPAT_PROMPT` | `straightforward` | Preset name or literal prompt text (`--prompt`, `prompt=`) |
| `ARGUS_LENS_OPENAI_COMPAT_MAX_SIDE` | `1024` | Long edge, in pixels, that images are downscaled to before sending (`max_image_side=`); `0` sends full size. A 3600×2400 photo costs about 4k vision tokens and overflows Ollama's default 4096 context, while 1024 px is about 1.1k. |

Arguments win over environment variables, which win over the defaults.

## Photo libraries, RAM++ and vocabulary packs

**Photo libraries: use RAM++ for tags.** WD14 is a Danbooru tagger, right for booru/anime checkpoints but a poor index for everyday photos. `ram` is [RAM++](https://github.com/xinyu1205/recognize-anything) (Recognize Anything Plus): 4585 photo-domain tags ("beach", "christmas market", "wedding dress") with calibrated per-tag thresholds, emitted with scores. Run it alone (`ARGUS_LENS_BACKEND=ram`) or as the tag stage of a hybrid (`hybrid:ram+florence2`, `hybrid:ram+openai-compat`). It needs only `[torch]` (~1 GB VRAM in fp16, ~50 ms/image on an RTX 3090). The ~3 GB checkpoint downloads to `~/.cache/ram_plus/` on first use (override with `ARGUS_LENS_RAM_MODEL_DIR`), and `threshold=` swaps the calibrated cut-offs for one uniform value.

**Custom RAM++ tags (vocabulary packs).** RAM++ stores each tag as 51 CLIP-embedded text descriptions, so you can add tags it doesn't know without retraining. `argus-lens ram-vocab build tags.txt --out packs/fashion --name fashion` writes 51 descriptions per tag with any OpenAI-compatible LLM (the `ARGUS_REFINE_*` endpoint by default, e.g. a local Ollama model; same prompts as upstream), embeds them with CLIP ViT-B/16, and writes a pack (`manifest.json` + `embeddings.safetensors`, about 70 KB per tag). A tag list is one tag per line, optionally `tag<TAB>threshold` (default 0.5); a descriptions JSON (`[{"tag": ["desc", ...]}]`, upstream's format) skips the LLM step. Use it with `RamBackend(vocab_packs=[...])` or `ARGUS_LENS_RAM_VOCAB_PACKS=packs/fashion`. Pack tags extend the built-in 4585 (a pack tag that duplicates a built-in one replaces it), and report `source="ram:<pack>"` in provenance. `builtin_vocab=False` tags with the packs alone. `argus-lens ram-vocab inspect <pack>` summarises one. Built from upstream's 200 OpenImages-Uncommon descriptions, a pack reproduces 5 of the 6 tags in upstream's published open-set example; the sixth scores 0.498 against the 0.5 threshold.

Newer models plug in directly: `--wd14-repo SmilingWolf/wd-eva02-large-tagger-v3` for tags, and `hybrid:wd14+openai-compat --model-id qwen3-vl:8b-instruct --prompt straightforward` for prose from Qwen3-VL, JoyCaption or any served VLM. For small general VLMs (e.g. `qwen3-vl:2b-instruct` on CPU), try `--prompt grounded`. See [prompt presets](#openai-compatible-vlms-prompt-presets).

## Dataset curation workflow

[`workflows/`](https://github.com/smk762/argus-lens/blob/dev/workflows/README.md) contains a complete, resumable pipeline for a large people-photo library (`<name>/pics/<shoot_id>/*.jpg`). It captions each image once, groups images by shared identity, wardrobe, setting and action tags, flags multi-person images for face ID, and exports SDXL and Flux training datasets. It builds on these result fields:

- `metadata["buckets"]`: un-truncated per-category tags and prose, with no-match tags kept apart in `unclassified`
- `metadata["subjects"]`: a headcount estimate (`count`, `multiple`, `agree`, `evidence`)
- `caption_variants["training_prose"]`: sentence-form training captions for T5 models (Flux, SD3), next to the tag-form `training` caption for CLIP models (SDXL)

## Remote code (`trust_remote_code`)

Nothing in lens runs Python from a model repository unless `HF_TRUST_REMOTE_CODE=true` is set (or `trust_remote_code=True` is passed in code).

By default, the Florence-2 backend and the `florence` reconcile verifier use [`florence-community/Florence-2-base`](https://huggingface.co/florence-community/Florence-2-base) weights which are natively supported in `transformers` -- no `trust_remote_code` needed.

The legacy [`microsoft/Florence-2-base`](https://huggingface.co/microsoft/Florence-2-base) weights require `HF_TRUST_REMOTE_CODE=true`, which executes arbitrary Python from the model repository at load time. Only enable this for models you trust. Without the flag, naming legacy weights is refused when the backend or verifier is built.

The `molmo` reconcile verifier always needs remote code, so without the flag `--reconcile molmo` is refused up front rather than silently abstaining. WD14 and RAM++ load static weights and never run remote code.
