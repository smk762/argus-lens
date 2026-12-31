# `argus-lens`

Structured image captioning for training and generation.

**Usage**:

```console
$ argus-lens [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--install-completion`: Install completion for the current shell.
* `--show-completion`: Show completion for the current shell, to copy it or customize the installation.
* `--help`: Show this message and exit.

**Commands**:

* `caption`: Caption images in a file or directory.
* `backends`: List available captioning backends and...
* `eval`: Score caption quality over a dataset and...
* `serve`: Start the Argus Lens micro-server (FastAPI).
* `ram-vocab`: Build and inspect RAM++ vocabulary packs...

## `argus-lens caption`

Caption images in a file or directory.

**Usage**:

```console
$ argus-lens caption [OPTIONS] {path}
```

**Arguments**:

* `path <path>`: Image file or directory to caption  [required]

**Options**:

* `-b, --backend <str>`: Captioning backend  [default: hybrid]
* `-t, --trigger <str>`: Trigger word to prepend
* `-s, --style <str>`: Target style: photo or anime  [default: photo]
* `-c, --category <str>`: Variant for final_caption: a category, or training / training_prose / zeroshot  [default: identity]
* `--target-backend <str>`: Diffusion backend (sdxl, flux, sd3)  [default: sdxl]
* `--hybrid-preset <str>`: Tag/prose balance: tags, keywords, balanced, descriptive, prose
* `--prose-bias <float>`: Continuous tag/prose balance: 0.0 (pure tags) .. 1.0 (full prose)
* `-o, --output <path>`: Output file for a single image (written as --format)
* `-f, --format <str>`: Output format: txt, json, jsonl, csv  [default: txt]
* `--overwrite`: Overwrite existing caption files
* `-r, --recursive`: Walk sub-directories (results keyed by relative path)
* `--api-key <str>`: API key for cloud backends (unsafe on shared hosts: visible in process list/history; prefer OPENAI_API_KEY / ARGUS_LENS_OPENAI_COMPAT_API_KEY or --api-key-file)
* `--api-key-file <path>`: Read cloud backend API key from a file (safer than --api-key on shared hosts)
* `--model-id <str>`: Model ID override
* `--base-url <str>`: Endpoint URL for openai-compat backend (e.g. http://localhost:11434/v1)
* `--prompt <str>`: openai-compat user prompt: preset (straightforward <span style="color: #000000; text-decoration-color: #000000">, detailed, grounded, descriptive, booru) or literal text</span>
* `--wd14-repo <str>`: WD14 v3 tagger repo, e.g. SmilingWolf/wd-eva02-large-tagger-v3
* `--reconcile <str>`: Fix prose colour/pose vs tags via a verifier: tag-prior, openai-compat, florence, molmo, ocr, pose (with ARGUS_LENS_POSE_URL set, posture also goes to argus-puppet)
* `--verifier-url <str>`: Base URL for the openai-compat verifier
* `--verifier-model <str>`: Model id for the verifier
* `--verifier-key <str>`: API key for the verifier (unsafe on shared hosts: visible in process list/history; prefer --verifier-key-file). Unset: ARGUS_LENS_OPENAI_COMPAT_API_KEY, only when the verifier is on the host of ARGUS_LENS_OPENAI_COMPAT_BASE_URL
* `--verifier-key-file <path>`: Read verifier API key from a file (safer than --verifier-key on shared hosts)
* `--verifier-device <str>`: Device for florence/molmo verifiers (cpu|cuda)  [default: cpu]
* `--text-verifier <str>`: Reader for names/quotes the prose claims to read: ocr, florence, openai-compat, molmo [ARGUS_LENS_TEXT_VERIFIER; ocr when an OCR URL is set, else the --reconcile verifier]
* `--ocr-url <str>`: argus-retina OCR server, e.g. http://ocr:8133 [ARGUS_LENS_OCR_URL]
* `--refine / --no-refine`: Rewrite captions with an LLM, validated (on unless ARGUS_LENS_REFINE=off)  [default: refine]
* `--refine-model <str>`: OpenAI-compatible chat model for refinement [ARGUS_LENS_REFINE_MODEL, qwen3:8b]
* `--refine-url <str>`: Base URL for the refine model [ARGUS_LENS_REFINE_BASE_URL, local Ollama]
* `--refine-key <str>`: API key for the refine model (unsafe on shared hosts: visible in process list/history; prefer ARGUS_LENS_REFINE_API_KEY or --refine-key-file)
* `--refine-key-file <path>`: Read refine API key from a file (safer than --refine-key on shared hosts)
* `--refine-variants <str>`: Comma-separated variants to rewrite, or &#x27;all&#x27; [ARGUS_LENS_REFINE_VARIANTS, all]
* `--refine-image`: Send the image to the refine model (vision models)
* `-v, --verbose`: Verbose output
* `--help`: Show this message and exit.

## `argus-lens backends`

List available captioning backends and their status.

**Usage**:

```console
$ argus-lens backends [OPTIONS]
```

**Options**:

* `--help`: Show this message and exit.

## `argus-lens eval`

Score caption quality over a dataset and print a scorecard.

Works reference-free on any image directory (tag/prose contradiction,
token-budget adherence, redundancy). A ``.jsonl`` manifest with
``expected_tags`` / ``target_caption`` additionally unlocks tag-coverage
recall and reference CLIPScore. ``--judge-model`` adds faithfulness: the
share of claims, before and after assembly, that a vision judge says the
image doesn&#x27;t support. ``--judge-saved`` judges an earlier run&#x27;s captions
without captioning again, so the judge needn&#x27;t run beside the captioner; the
images are matched by content, and the captioning options are ignored.

**Usage**:

```console
$ argus-lens eval [OPTIONS] {path}
```

**Arguments**:

* `path <path>`: Image directory (reference-free) or .jsonl golden manifest  [required]

**Options**:

* `-b, --backend <str>`: Captioning backend  [default: hybrid]
* `-s, --style <str>`: Target style for directory datasets  [default: photo]
* `-c, --category <str>`: Target category for directory datasets  [default: identity]
* `--target-backend <str>`: Diffusion backend (token budget)  [default: sdxl]
* `-t, --trigger <str>`: Trigger word to prepend
* `--hybrid-preset <str>`: Tag/prose balance preset
* `--prose-bias <float>`: Tag/prose balance 0.0..1.0
* `--clip`: Also compute CLIPScore (needs the &#x27;eval&#x27; extra)
* `--clip-device <str>`: Device for the CLIP model  [default: cpu]
* `-o, --output <path>`: Write the full scorecard JSON here
* `--baseline <path>`: Baseline scorecard JSON to compare against
* `--fail-on-regression`: Exit non-zero if any gate metric regressed vs --baseline
* `--api-key <str>`: API key for cloud backends
* `--model-id <str>`: Model ID override
* `--base-url <str>`: Endpoint URL for openai-compat backend
* `--reconcile <str>`: Apply an attribute verifier before scoring: tag-prior, openai-compat, florence, molmo, ocr, pose
* `--verifier-url <str>`: Base URL for the openai-compat verifier
* `--verifier-model <str>`: Model id for the verifier
* `--verifier-key <str>`: API key for the verifier
* `--verifier-device <str>`: Device for florence/molmo verifiers (cpu|cuda)  [default: cpu]
* `--text-verifier <str>`: Reader for names/quotes the prose claims to read: ocr, florence, openai-compat, molmo [ARGUS_LENS_TEXT_VERIFIER; ocr when an OCR URL is set, else the --reconcile verifier]
* `--ocr-url <str>`: argus-retina OCR server, e.g. http://ocr:8133 [ARGUS_LENS_OCR_URL]
* `--judge-model <str>`: Score each caption claim against the image with this vision model
* `--judge-url <str>`: OpenAI-compatible endpoint serving --judge-model  [default: http://localhost:11434/v1]
* `--judge-key <str>`: API key for the judge endpoint [ARGUS_LENS_JUDGE_API_KEY]
* `--judge-threshold <float range>`: Judge scores (0-100) below this mark a claim unsupported  [default: 50.0; 0&lt;=x&lt;=100]
* `--judge-saved <path>`: Judge the captions in this saved scorecard (--output) instead of captioning; needs --judge-model
* `-v, --verbose`: Per-image progress
* `--help`: Show this message and exit.

## `argus-lens serve`

Start the Argus Lens micro-server (FastAPI).

Exposes both the native /caption endpoints and an OpenAI-compatible
/v1/chat/completions endpoint suitable for use as a Frigate GenAI provider:

    genai:
      enabled: true
      provider: openai
      base_url: http://&lt;this-host&gt;:&lt;port&gt;/v1
      api_key: &lt;ARGUS_LENS_API_TOKEN&gt;
      model: argus-hybrid

Every POST endpoint needs ARGUS_LENS_API_TOKEN (or the older
LENS_API_TOKEN) as a bearer token, on every --host including 127.0.0.1,
and answers 503 until it is set. Frigate sends its api_key that way.

**Usage**:

```console
$ argus-lens serve [OPTIONS]
```

**Options**:

* `-p, --port <int>`: Port to listen on  [default: 8080]
* `--host <str>`: Host to bind to. Every POST needs ARGUS_LENS_API_TOKEN as a bearer token, on any host  [default: 127.0.0.1]
* `-b, --backend <str>`: Default backend for /caption endpoints [ARGUS_LENS_BACKEND, else hybrid]
* `--cors`: Enable CORS for the localhost dev frontend (:3000)
* `--cors-origin <list[str]>`: Allowed CORS origin (repeatable; implies CORS; or ARGUS_LENS_CORS_ORIGINS)
* `--cors-any`: Allow ANY origin to read, credential-less (public demos only; implies CORS)
* `--source-root <str>`: Root folder for /folders browsing (UI picker)
* `--read-only`: Refuse sidecar/XMP writes, Immich pulls and write-back (or ARGUS_LENS_READ_ONLY=1)
* `--allow-backend <list[str]>`: Backend a caption request may pick (repeatable; the default is always allowed; or ARGUS_LENS_ALLOWED_BACKENDS). Unset: any registered backend
* `--help`: Show this message and exit.

## `argus-lens ram-vocab`

Build and inspect RAM++ vocabulary packs (custom tags, #62).

**Usage**:

```console
$ argus-lens ram-vocab [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `build`: Build a pack: write 51 descriptions per...
* `inspect`: Show a pack&#x27;s manifest and check it...

### `argus-lens ram-vocab build`

Build a pack: write 51 descriptions per tag with an LLM (or use supplied ones), embed them with CLIP.

**Usage**:

```console
$ argus-lens ram-vocab build [OPTIONS] {source}
```

**Arguments**:

* `source <file>`: Tag list (one per line, optional TAB threshold) or descriptions JSON ([{tag: }]).  [required]

**Options**:

* `-o, --out <path>`: Directory to write the pack into.  [required]
* `-n, --name <str>`: Pack name; pack tags report source &#x27;ram:&lt;name&gt;&#x27;.  [required]
* `--threshold <float>`: Threshold for tags without their own (upstream&#x27;s open-set default).  [default: 0.5]
* `--descriptions <file>`: Descriptions JSON already written for some of SOURCE&#x27;s tags (e.g. descriptions.partial.json): only the rest are written. SOURCE still gives the tags and their thresholds.
* `--license <str>`: Licence of the tag list / descriptions, recorded in the manifest.
* `--base-url <str>`: OpenAI-compatible endpoint for writing descriptions [ARGUS_LENS_REFINE_BASE_URL].
* `--model <str>`: LLM that writes the descriptions [ARGUS_LENS_REFINE_MODEL].
* `--api-key <str>`: API key for the endpoint [ARGUS_LENS_REFINE_API_KEY].
* `--device <str>`: Device for the CLIP text encoder.  [default: auto]
* `--help`: Show this message and exit.

### `argus-lens ram-vocab inspect`

Show a pack&#x27;s manifest and check it against the built-in vocabulary.

**Usage**:

```console
$ argus-lens ram-vocab inspect [OPTIONS] {pack}
```

**Arguments**:

* `pack <dir>`: Pack directory.  [required]

**Options**:

* `--help`: Show this message and exit.
