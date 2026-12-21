# Refinement (LLM rewrite, validated)

Deterministic assembly always runs first, and every variant passes a coherence post-check that repairs dangling words, orphan sentences, openers, hedging and duplicate tags. For more fluent captions, a `Refiner` can rewrite selected variants with any OpenAI-compatible chat model. A rewrite is **accepted only if it passes the same post-check** plus rules for identity suppression, token budget and grounding in the tagger/prose output. Otherwise the deterministic caption is kept.

`argus-lens serve` and `argus-lens caption` refine **by default**: every variant is rewritten with `qwen3:8b` on local Ollama (`ARGUS_LENS_REFINE_MODEL`, `ARGUS_LENS_REFINE_BASE_URL`, `ARGUS_LENS_REFINE_API_KEY` to point elsewhere; `ARGUS_LENS_REFINE_VARIANTS` or `--refine-variants` to narrow it). Opt out with `ARGUS_LENS_REFINE=off` or `--no-refine`. If the endpoint is unreachable, captioning carries on deterministically and retries refinement after a 60 s cooldown. For CLIP targets (SDXL), `training_prose` rewrites are held to one or two short sentences.

```python
from argus_lens.refine import OpenAICompatRewriter, Refiner

refiner = Refiner(OpenAICompatRewriter(model_id="qwen3:8b"), variants=("training", "training_prose"))
engine = ArgusLens(backend="hybrid", refiner=refiner)
```

```bash
argus-lens caption ./images/ --recursive --refine-model qwen3:14b   # refine is on by default; --no-refine to skip
```

`result.metadata["refine"]` records what was accepted or rejected, and why (see the [caption result reference](caption-result.md#metadata)).

| Variable | Default | Description |
|---|---|---|
| `ARGUS_LENS_REFINE` | on | `off` (or `0`/`false`/`no`/`none`) disables refinement |
| `ARGUS_LENS_REFINE_MODEL` | `qwen3:8b` | Chat model for the rewrite (`--refine-model`) |
| `ARGUS_LENS_REFINE_BASE_URL` | `http://localhost:11434/v1` (Ollama) | OpenAI-compatible endpoint (`--refine-url`) |
| `ARGUS_LENS_REFINE_API_KEY` | -- | API key, if the endpoint needs one (`--refine-key`) |
| `ARGUS_LENS_REFINE_VARIANTS` | `all` | Comma-separated variants to rewrite (`--refine-variants`) |
| `ARGUS_LENS_REFINE_IMAGE` | `false` | `true`/`1`/`yes` also sends the image (downscaled to 1024 px) for vision models (`--refine-image`) |
| `ARGUS_LENS_REFINE_REASONING_EFFORT` | `none` | `reasoning_effort` sent with each request. `none` turns off "thinking" on hybrid reasoning models such as Qwen3, which otherwise spend the token budget reasoning and return nothing. Set it empty to never send the parameter. A server that rejects it with HTTP 400 is retried once without it, and it isn't sent again. |
