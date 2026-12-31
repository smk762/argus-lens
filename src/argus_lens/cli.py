"""Argus Lens CLI — command-line interface for image captioning."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

from argus_lens.declared import (
    BACKEND,
    JUDGE_API_KEY,
    OPENAI_COMPAT_API_KEY,
    OPENAI_COMPAT_BASE_URL,
    REFINE_IMAGE,
    REFINE_VARIANTS,
)

try:
    import typer
    from typer import Argument, Option
except ImportError as _exc:
    print("CLI requires: pip install argus-lens[cli]", file=sys.stderr)
    raise SystemExit(1) from _exc

app = typer.Typer(
    name="argus-lens",
    help="Structured image captioning for training and generation.",
    no_args_is_help=True,
)


def _make_verifier(
    reconcile: str | None,
    verifier_url: str | None,
    verifier_model: str | None,
    verifier_key: str | None,
    verifier_device: str,
    text_verifier: str | None = None,
    ocr_url: str | None = None,
) -> object | None:
    """Build an attribute verifier from CLI flags, or ``None`` when disabled."""
    if not reconcile:
        return None
    from argus_lens.reconcile import build_verifier

    try:
        return build_verifier(
            reconcile,
            base_url=verifier_url,
            model_id=verifier_model,
            api_key=verifier_key,
            device=verifier_device,
            text_verifier=text_verifier,
            ocr_url=ocr_url,
        )
    except ValueError as exc:  # an unknown name, or a model that needs HF_TRUST_REMOTE_CODE
        hint = "--reconcile" if not (text_verifier or ocr_url) else "--reconcile / --text-verifier / --ocr-url"
        raise typer.BadParameter(str(exc), param_hint=hint) from exc


def _resolve_key(value: str | None, key_file: Path | None, *, flag: str, file_flag: str) -> str | None:
    """Resolve an API key from a direct flag or a file path, refusing ambiguous or unreadable inputs."""
    if value is not None and key_file is not None:
        raise typer.BadParameter(f"pass either {flag} or {file_flag}, not both", param_hint=file_flag)
    if key_file is None:
        return value
    if not key_file.exists() or key_file.is_dir():
        raise typer.BadParameter(f"{file_flag} must name an existing file: {key_file}", param_hint=file_flag)
    try:
        secret = key_file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise typer.BadParameter(f"could not read {file_flag} ({key_file}): {exc}", param_hint=file_flag) from exc
    if not secret:
        raise typer.BadParameter(f"{file_flag} is empty: {key_file}", param_hint=file_flag)
    return secret


_LOCAL_OLLAMA_URL = "http://localhost:11434/v1"  # the default of both the openai-compat backend and its verifier


def _origin(url: str) -> tuple[str, str, int | None] | None:
    """``(scheme, host, port)`` of *url* as httpx, which sends the request, reads it; None when it names no host."""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return None
    return (parsed.scheme, parsed.host, parsed.port) if parsed.host else None


def _fallback_verifier_key(verifier_url: str | None) -> str | None:
    """The openai-compat backend's key, only for a verifier on the endpoint that key was configured for.

    A ``--verifier-url`` elsewhere is refused, so the key never leaves for a host it was not meant for. The
    built-in local default, which nobody named, just gets no key when the key belongs to another endpoint.
    """
    key = OPENAI_COMPAT_API_KEY.get()
    if not key:
        return None
    configured = _origin(OPENAI_COMPAT_BASE_URL.get() or _LOCAL_OLLAMA_URL)
    if configured is not None and _origin(verifier_url or _LOCAL_OLLAMA_URL) == configured:
        return key
    if not verifier_url:
        return None
    raise typer.BadParameter(
        f"{OPENAI_COMPAT_API_KEY.name} is only sent to the host of {OPENAI_COMPAT_BASE_URL.name}; "
        "pass --verifier-key-file (or --verifier-key) for this one",
        param_hint="--verifier-url",
    )


@app.command()
def caption(
    path: Path = Argument(..., help="Image file or directory to caption"),
    backend: str = Option("hybrid", "--backend", "-b", help="Captioning backend"),
    trigger: str = Option("", "--trigger", "-t", help="Trigger word to prepend"),
    style: str = Option("photo", "--style", "-s", help="Target style: photo or anime"),
    category: str = Option(
        "identity",
        "--category",
        "-c",
        help="Variant for final_caption: a category, or training / training_prose / zeroshot",
    ),
    target_backend: str = Option("sdxl", "--target-backend", help="Diffusion backend (sdxl, flux, sd3)"),
    hybrid_preset: str | None = Option(
        None, "--hybrid-preset", help="Tag/prose balance: tags, keywords, balanced, descriptive, prose"
    ),
    prose_bias: float | None = Option(
        None, "--prose-bias", help="Continuous tag/prose balance: 0.0 (pure tags) .. 1.0 (full prose)"
    ),
    output: Path | None = Option(None, "--output", "-o", help="Output file for a single image (written as --format)"),
    fmt: str = Option("txt", "--format", "-f", help="Output format: txt, json, jsonl, csv"),
    overwrite: bool = Option(False, "--overwrite", help="Overwrite existing caption files"),
    recursive: bool = Option(False, "--recursive", "-r", help="Walk sub-directories (results keyed by relative path)"),
    api_key: str | None = Option(
        None,
        "--api-key",
        help="API key for cloud backends (unsafe on shared hosts: visible in process list/history; "
        "prefer OPENAI_API_KEY / ARGUS_LENS_OPENAI_COMPAT_API_KEY or --api-key-file)",
    ),
    api_key_file: Path | None = Option(
        None,
        "--api-key-file",
        help="Read cloud backend API key from a file (safer than --api-key on shared hosts)",
    ),
    model_id: str | None = Option(None, "--model-id", help="Model ID override"),
    base_url: str | None = Option(
        None, "--base-url", help="Endpoint URL for openai-compat backend (e.g. http://localhost:11434/v1)"
    ),
    prompt: str | None = Option(
        None,
        "--prompt",
        help="openai-compat user prompt: preset (straightforward [default], detailed, grounded, descriptive, booru) or literal text",
    ),
    wd14_repo: str | None = Option(
        None, "--wd14-repo", help="WD14 v3 tagger repo, e.g. SmilingWolf/wd-eva02-large-tagger-v3"
    ),
    reconcile: str | None = Option(
        None,
        "--reconcile",
        help="Fix prose colour/pose vs tags via a verifier: tag-prior, openai-compat, florence, molmo, ocr, pose "
        "(with ARGUS_LENS_POSE_URL set, posture also goes to argus-puppet)",
    ),
    verifier_url: str | None = Option(None, "--verifier-url", help="Base URL for the openai-compat verifier"),
    verifier_model: str | None = Option(None, "--verifier-model", help="Model id for the verifier"),
    verifier_key: str | None = Option(
        None,
        "--verifier-key",
        help="API key for the verifier (unsafe on shared hosts: visible in process list/history; "
        "prefer --verifier-key-file). Unset: ARGUS_LENS_OPENAI_COMPAT_API_KEY, only when the verifier is on the host "
        "of ARGUS_LENS_OPENAI_COMPAT_BASE_URL",
    ),
    verifier_key_file: Path | None = Option(
        None,
        "--verifier-key-file",
        help="Read verifier API key from a file (safer than --verifier-key on shared hosts)",
    ),
    verifier_device: str = Option("cpu", "--verifier-device", help="Device for florence/molmo verifiers (cpu|cuda)"),
    text_verifier: str | None = Option(
        None,
        "--text-verifier",
        help="Reader for names/quotes the prose claims to read: ocr, florence, openai-compat, molmo "
        "[ARGUS_LENS_TEXT_VERIFIER; ocr when an OCR URL is set, else the --reconcile verifier]",
    ),
    ocr_url: str | None = Option(
        None, "--ocr-url", help="argus-retina OCR server, e.g. http://ocr:8133 [ARGUS_LENS_OCR_URL]"
    ),
    refine: bool = Option(
        True, "--refine/--no-refine", help="Rewrite captions with an LLM, validated (on unless ARGUS_LENS_REFINE=off)"
    ),
    refine_model: str | None = Option(
        None, "--refine-model", help="OpenAI-compatible chat model for refinement [ARGUS_LENS_REFINE_MODEL, qwen3:8b]"
    ),
    refine_url: str | None = Option(
        None, "--refine-url", help="Base URL for the refine model [ARGUS_LENS_REFINE_BASE_URL, local Ollama]"
    ),
    refine_key: str | None = Option(
        None,
        "--refine-key",
        help="API key for the refine model (unsafe on shared hosts: visible in process list/history; "
        "prefer ARGUS_LENS_REFINE_API_KEY or --refine-key-file)",
    ),
    refine_key_file: Path | None = Option(
        None,
        "--refine-key-file",
        help="Read refine API key from a file (safer than --refine-key on shared hosts)",
    ),
    refine_variants: str | None = Option(
        None,
        "--refine-variants",
        help="Comma-separated variants to rewrite, or 'all' [ARGUS_LENS_REFINE_VARIANTS, all]",
    ),
    refine_image: bool = Option(False, "--refine-image", help="Send the image to the refine model (vision models)"),
    verbose: bool = Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Caption images in a file or directory."""
    from argus_lens import ArgusLens
    from argus_lens.backends.replay import ReplayMiss

    if output is not None and path.is_dir():
        # A directory writes per-image sidecars or a --format file in it; a dropped -o would look like success.
        raise typer.BadParameter(
            "--output names the file for a single image; for a directory use --format, which writes into it",
            param_hint="--output",
        )
    if output is not None and output.is_dir():
        # -o must name a file; a directory here fails only after the model has run.
        raise typer.BadParameter("--output names a directory; give a file path", param_hint="--output")
    if output is not None and output.exists() and not overwrite:
        raise typer.BadParameter(
            f"--output path already exists: {output} (pass --overwrite to replace it)",
            param_hint="--output",
        )

    api_key = _resolve_key(api_key, api_key_file, flag="--api-key", file_flag="--api-key-file")
    verifier_key = _resolve_key(verifier_key, verifier_key_file, flag="--verifier-key", file_flag="--verifier-key-file")
    if verifier_key is None and reconcile:
        verifier_key = _fallback_verifier_key(verifier_url)
    refine_key = _resolve_key(refine_key, refine_key_file, flag="--refine-key", file_flag="--refine-key-file")

    kwargs = {}
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    if prompt:
        kwargs["prompt"] = prompt
    if wd14_repo:
        kwargs["model_repo"] = wd14_repo
    if model_id:
        if backend in ("florence2", "blip2"):
            kwargs["florence_model_id" if backend == "florence2" else "model_id"] = model_id
        else:
            kwargs["model_id"] = model_id

    verifier = _make_verifier(
        reconcile, verifier_url, verifier_model, verifier_key, verifier_device, text_verifier, ocr_url
    )
    refiner = None
    from argus_lens.refine import refine_opted_out

    if refine and not refine_opted_out():
        from argus_lens.refine import OpenAICompatRewriter, Refiner, parse_variants

        refiner = Refiner(
            OpenAICompatRewriter(base_url=refine_url, model_id=refine_model, api_key=refine_key),
            variants=parse_variants(refine_variants or REFINE_VARIANTS.get() or "all"),
            send_image=refine_image or (REFINE_IMAGE.get() or "").lower() in ("1", "true", "yes"),
        )
    from argus_lens.lineage import recorder_from_env

    engine = ArgusLens(backend=backend, verifier=verifier, refiner=refiner, recorder=recorder_from_env(), **kwargs)
    from argus_lens.remote_gpu import check_remote_models

    check_remote_models(engine)  # warns when a self-hosted remote model runs outside argus-iris (#200)

    if path.is_file():
        try:
            result = engine.caption(
                path,
                trigger_word=trigger,
                target_style=style,
                target_category=category,
                target_backend=target_backend,
                hybrid_preset=hybrid_preset,
                prose_bias=prose_bias,
            )
        except ReplayMiss as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
        if output:
            from argus_lens.exporters import export_results_to_file

            export_results_to_file({path.name: result}, output, fmt)
            typer.echo(f"Exported to {output}")
        else:
            typer.echo(result.final_caption)
            if verbose:
                typer.echo(f"\nVariants: {json.dumps(result.caption_variants, indent=2)}")
    elif path.is_dir():
        count = 0
        misses: list[str] = []

        def _progress(current: int, total: int, name: str, _result: object) -> None:
            """Track completion count and echo per-image progress when verbose."""
            nonlocal count
            count = current
            if verbose:
                typer.echo(f"  [{current}/{total}] {name}")

        def _on_miss(name: str, exc: ReplayMiss) -> None:
            """Report a replay miss and keep captioning the rest of the directory (#48)."""
            misses.append(name)
            typer.echo(f"  [miss] {name}: {exc}", err=True)

        results = engine.caption_directory(
            path,
            trigger_word=trigger,
            target_style=style,
            target_category=category,
            target_backend=target_backend,
            hybrid_preset=hybrid_preset,
            prose_bias=prose_bias,
            output_format=fmt,
            overwrite=overwrite,
            recursive=recursive,
            progress=_progress if verbose else None,
            on_miss=_on_miss,
        )
        typer.echo(f"Captioned {len(results)} images -> {fmt}")
        if misses:
            typer.echo(f"{len(misses)} image(s) had no recorded caption (replay miss)", err=True)
            raise typer.Exit(1)
    else:
        typer.echo(f"Error: {path} is not a file or directory", err=True)
        raise typer.Exit(1)


@app.command()
def backends() -> None:
    """List available captioning backends and their status."""
    from argus_lens import ArgusLens

    engine = ArgusLens.__new__(ArgusLens)
    info = engine.available_backends()

    for name, meta in sorted(info.items()):
        status = "available" if meta.get("available") else "unavailable"
        kind = meta.get("kind", "?")
        reason = meta.get("reason") or ""
        marker = "+" if meta.get("available") else "-"
        line = f"  [{marker}] {name:<16} ({kind:<10}) {status}"
        if reason:
            line += f"  -- {reason}"
        typer.echo(line)


ram_vocab_app = typer.Typer(help="Build and inspect RAM++ vocabulary packs (custom tags, #62).", no_args_is_help=True)
app.add_typer(ram_vocab_app, name="ram-vocab")


@ram_vocab_app.command("build")
def ram_vocab_build(
    source: Path = Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Tag list (one per line, optional TAB threshold) or descriptions JSON ([{tag: [desc, ...]}]).",
    ),
    out: Path = Option(..., "--out", "-o", help="Directory to write the pack into."),
    name: str = Option(..., "--name", "-n", help="Pack name; pack tags report source 'ram:<name>'."),
    threshold: float = Option(0.5, help="Threshold for tags without their own (upstream's open-set default)."),
    descriptions_file: Path | None = Option(
        None,
        "--descriptions",
        exists=True,
        dir_okay=False,
        help="Descriptions JSON already written for some of SOURCE's tags (e.g. descriptions.partial.json): "
        "only the rest are written. SOURCE still gives the tags and their thresholds.",
    ),
    license: str | None = Option(None, help="Licence of the tag list / descriptions, recorded in the manifest."),
    base_url: str | None = Option(
        None, help="OpenAI-compatible endpoint for writing descriptions [ARGUS_LENS_REFINE_BASE_URL]."
    ),
    model: str | None = Option(None, help="LLM that writes the descriptions [ARGUS_LENS_REFINE_MODEL]."),
    api_key: str | None = Option(None, help="API key for the endpoint [ARGUS_LENS_REFINE_API_KEY]."),
    device: str = Option("auto", help="Device for the CLIP text encoder."),
) -> None:
    """Build a pack: write 51 descriptions per tag with an LLM (or use supplied ones), embed them with CLIP."""
    from argus_lens.backends._ram.build import build_pack, read_tag_input
    from argus_lens.backends._ram.embed import ClipTextEmbedder
    from argus_lens.backends._ram.packs import CLIP_MODEL

    parsed = read_tag_input(source)
    descriptions = dict(parsed.descriptions)
    if descriptions_file is not None:
        written = read_tag_input(descriptions_file).descriptions
        descriptions.update({t: written[t] for t in parsed.tags if written.get(t) and not descriptions.get(t)})
    todo = [t for t in parsed.tags if not descriptions.get(t)]
    source_info: dict[str, object] = {"input": source.name}
    if todo:
        from argus_lens.backends._ram.describe import DescriptionWriter

        writer = DescriptionWriter(base_url=base_url, model_id=model, api_key=api_key)
        typer.echo(f"Writing descriptions for {len(todo)} tag(s) with {writer.model_id} at {writer.base_url} ...")
        try:
            writer.describe_all(todo, on_progress=lambda i, n, tag: typer.echo(f"  [{i}/{n}] {tag}"), into=descriptions)
        except BaseException:
            # Keep the descriptions already paid for: the partial file is valid input, and a
            # re-run with it only writes the tags still empty. BaseException so a Ctrl-C (the
            # usual way to stop a long run) saves them too; the exception is re-raised.
            partial = out / "descriptions.partial.json"
            out.mkdir(parents=True, exist_ok=True)
            payload = json.dumps({t: descriptions.get(t, []) for t in parsed.tags}, indent=1)
            # Write beside the target and swap it in with os.replace, so a write that fails (disk full,
            # a second Ctrl-C) leaves the earlier partial file, with its paid-for descriptions, intact.
            tmp = partial.with_name(partial.name + ".tmp")
            try:
                with tmp.open("w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, partial)
            finally:
                tmp.unlink(missing_ok=True)
            # The partial file holds descriptions only: re-running from SOURCE keeps its per-tag thresholds.
            typer.echo(
                f"Description writing stopped; completed tags saved to {partial}. "
                f"Re-run with the same tag list and --descriptions {partial}.",
                err=True,
            )
            raise
        finally:
            writer.close()
        source_info.update(llm=writer.model_id, endpoint=writer.base_url, prompts="upstream")
    else:
        source_info["descriptions"] = "supplied"

    typer.echo(f"Embedding {len(parsed.tags) * 51} descriptions with {CLIP_MODEL} ...")
    manifest = build_pack(
        out,
        name=name,
        tags=parsed.tags,
        descriptions=descriptions,
        embed=ClipTextEmbedder(device=device).embed,
        thresholds=parsed.thresholds,
        default_threshold=threshold,
        description_source=source_info,
        license=license,
    )
    typer.echo(f"Wrote pack {manifest.name!r} with {len(manifest.tags)} tag(s) to {out}")


@ram_vocab_app.command("inspect")
def ram_vocab_inspect(pack: Path = Argument(..., exists=True, file_okay=False, help="Pack directory.")) -> None:
    """Show a pack's manifest and check it against the built-in vocabulary."""
    from argus_lens.backends._ram.packs import PackManifest
    from argus_lens.backends._ram.vocab import load_tag_vocabulary

    manifest = PackManifest.read(pack)
    builtin = set(load_tag_vocabulary()[0])
    overrides = [t for t in manifest.tags if t in builtin]
    typer.echo(f"{manifest.name}: {len(manifest.tags)} tag(s), created {manifest.created or 'unknown'}")
    typer.echo(f"  licence: {manifest.license or 'unspecified'}")
    typer.echo(f"  description source: {json.dumps(manifest.description_source)}")
    if overrides:
        typer.echo(f"  replaces {len(overrides)} built-in tag(s): {', '.join(overrides[:10])}")
    for tag, thr in list(zip(manifest.tags, manifest.thresholds, strict=True))[:20]:
        typer.echo(f"  {thr:.2f}  {tag}")
    if len(manifest.tags) > 20:
        typer.echo(f"  ... and {len(manifest.tags) - 20} more")


@app.command("eval")
def eval_command(
    path: Path = Argument(..., help="Image directory (reference-free) or .jsonl golden manifest"),
    backend: str = Option("hybrid", "--backend", "-b", help="Captioning backend"),
    style: str = Option("photo", "--style", "-s", help="Target style for directory datasets"),
    category: str = Option("identity", "--category", "-c", help="Target category for directory datasets"),
    target_backend: str = Option("sdxl", "--target-backend", help="Diffusion backend (token budget)"),
    trigger: str = Option("", "--trigger", "-t", help="Trigger word to prepend"),
    hybrid_preset: str | None = Option(None, "--hybrid-preset", help="Tag/prose balance preset"),
    prose_bias: float | None = Option(None, "--prose-bias", help="Tag/prose balance 0.0..1.0"),
    clip: bool = Option(False, "--clip", help="Also compute CLIPScore (needs the 'eval' extra)"),
    clip_device: str = Option("cpu", "--clip-device", help="Device for the CLIP model"),
    output: Path | None = Option(None, "--output", "-o", help="Write the full scorecard JSON here"),
    baseline: Path | None = Option(None, "--baseline", help="Baseline scorecard JSON to compare against"),
    fail_on_regression: bool = Option(
        False, "--fail-on-regression", help="Exit non-zero if any gate metric regressed vs --baseline"
    ),
    api_key: str | None = Option(None, "--api-key", help="API key for cloud backends"),
    model_id: str | None = Option(None, "--model-id", help="Model ID override"),
    base_url: str | None = Option(None, "--base-url", help="Endpoint URL for openai-compat backend"),
    reconcile: str | None = Option(
        None,
        "--reconcile",
        help="Apply an attribute verifier before scoring: tag-prior, openai-compat, florence, molmo, ocr, pose",
    ),
    verifier_url: str | None = Option(None, "--verifier-url", help="Base URL for the openai-compat verifier"),
    verifier_model: str | None = Option(None, "--verifier-model", help="Model id for the verifier"),
    verifier_key: str | None = Option(None, "--verifier-key", help="API key for the verifier"),
    verifier_device: str = Option("cpu", "--verifier-device", help="Device for florence/molmo verifiers (cpu|cuda)"),
    text_verifier: str | None = Option(
        None,
        "--text-verifier",
        help="Reader for names/quotes the prose claims to read: ocr, florence, openai-compat, molmo "
        "[ARGUS_LENS_TEXT_VERIFIER; ocr when an OCR URL is set, else the --reconcile verifier]",
    ),
    ocr_url: str | None = Option(
        None, "--ocr-url", help="argus-retina OCR server, e.g. http://ocr:8133 [ARGUS_LENS_OCR_URL]"
    ),
    judge_model: str | None = Option(
        None, "--judge-model", help="Score each caption claim against the image with this vision model"
    ),
    judge_url: str = Option(
        "http://localhost:11434/v1", "--judge-url", help="OpenAI-compatible endpoint serving --judge-model"
    ),
    judge_key: str | None = Option(
        None, "--judge-key", help="API key for the judge endpoint [ARGUS_LENS_JUDGE_API_KEY]"
    ),
    judge_threshold: float = Option(
        50.0, "--judge-threshold", min=0, max=100, help="Judge scores (0-100) below this mark a claim unsupported"
    ),
    judge_report: Path | None = Option(
        None,
        "--judge-saved",
        help="Judge the captions in this saved scorecard (--output) instead of captioning; needs --judge-model",
    ),
    verbose: bool = Option(False, "--verbose", "-v", help="Per-image progress"),
) -> None:
    """Score caption quality over a dataset and print a scorecard.

    Works reference-free on any image directory (tag/prose contradiction,
    token-budget adherence, redundancy). A ``.jsonl`` manifest with
    ``expected_tags`` / ``target_caption`` additionally unlocks tag-coverage
    recall and reference CLIPScore. ``--judge-model`` adds faithfulness: the
    share of claims, before and after assembly, that a vision judge says the
    image doesn't support. ``--judge-saved`` judges an earlier run's captions
    without captioning again, so the judge needn't run beside the captioner; the
    images are matched by content, and the captioning options are ignored.
    """
    from dataclasses import replace

    from argus_lens import ArgusLens
    from argus_lens.eval import compare_to_baseline, format_scorecard, judge_saved, load_dataset, run_eval
    from argus_lens.eval.metrics import try_build_clip_scorer
    from argus_lens.eval.report import format_comparison

    if judge_report and not judge_model:
        typer.echo("--judge-saved needs --judge-model", err=True)
        raise typer.Exit(1)
    if judge_report and clip:
        typer.echo("--clip can't be added to a saved scorecard: use it on the captioning run", err=True)
        raise typer.Exit(1)

    def _read_scorecard(file: Path, label: str) -> dict:
        """Load a scorecard JSON object, or exit with a message naming *label*."""
        try:
            loaded = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            typer.echo(f"Could not read {label.lower()} {file}: {exc}", err=True)
            raise typer.Exit(1) from exc
        if not isinstance(loaded, dict):
            typer.echo(f"{label} must be a JSON object, got {type(loaded).__name__}", err=True)
            raise typer.Exit(1)
        return loaded

    # Read the baseline before the (possibly long, GPU/API-costly) run, so a bad
    # --baseline fails fast instead of after the scorecard has been computed.
    base = _read_scorecard(baseline, "Baseline") if baseline else None
    saved = _read_scorecard(judge_report, "Saved scorecard") if judge_report else None

    try:
        dataset = load_dataset(path)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Could not load dataset: {exc}", err=True)
        raise typer.Exit(1) from exc
    if not dataset:
        typer.echo(f"No images found in {path}", err=True)
        raise typer.Exit(1)
    if path.is_dir():
        dataset = [
            replace(it, target_style=style, target_category=category, target_backend=target_backend) for it in dataset
        ]

    def _progress(current: int, total: int, item: object) -> None:
        """Echo per-image progress when verbose."""
        typer.echo(f"  [{current}/{total}] {getattr(item, 'image', '')}")

    judge = None
    if judge_model:
        from argus_lens.eval.faithfulness import OpenAICompatJudge

        judge = OpenAICompatJudge(model_id=judge_model, base_url=judge_url, api_key=judge_key or JUDGE_API_KEY.get())

    if saved is not None and judge is not None:
        try:
            scorecard = judge_saved(
                saved, dataset, judge, judge_threshold=judge_threshold, progress=_progress if verbose else None
            )
        except ValueError as exc:
            typer.echo(f"Could not judge {judge_report}: {exc}", err=True)
            raise typer.Exit(1) from exc
    else:
        kwargs = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        if model_id:
            if backend in ("florence2", "blip2"):
                kwargs["florence_model_id" if backend == "florence2" else "model_id"] = model_id
            else:
                kwargs["model_id"] = model_id
        verifier = _make_verifier(
            reconcile, verifier_url, verifier_model, verifier_key, verifier_device, text_verifier, ocr_url
        )
        engine = ArgusLens(backend=backend, verifier=verifier, **kwargs)

        clip_scorer = None
        if clip:
            clip_scorer = try_build_clip_scorer(device=clip_device)
            if clip_scorer is None:
                typer.echo("CLIPScore skipped: install argus-lens[eval] (torch + transformers)", err=True)

        scorecard = run_eval(
            engine,
            dataset,
            clip_scorer=clip_scorer,
            trigger_word=trigger,
            hybrid_preset=hybrid_preset,
            prose_bias=prose_bias,
            judge=judge,
            judge_threshold=judge_threshold,
            progress=_progress if verbose else None,
        )

    typer.echo(format_scorecard(scorecard))

    if output:
        output.write_text(json.dumps(scorecard.to_dict(), indent=2), encoding="utf-8")
        typer.echo(f"\nScorecard written to {output}")

    # A run where every image errored scored nothing: always a hard failure, so a
    # broken run never exits 0 (regardless of --baseline / --fail-on-regression).
    all_failed = scorecard.n_errors == scorecard.n and scorecard.n > 0
    if all_failed:
        typer.echo(f"\nAll {scorecard.n} images errored — no metrics computed.", err=True)

    if base is not None:
        base_config = base.get("config") or {}
        for key in ("judge_model", "judge_threshold"):
            if base_config.get(key) and scorecard.config.get(key) and base_config[key] != scorecard.config[key]:
                typer.echo(
                    f"Warning: baseline {key} is {base_config[key]!r}, this run used {scorecard.config[key]!r}; "
                    "unsupported-claim rates are not comparable across judges.",
                    err=True,
                )
        comparison = compare_to_baseline(scorecard.aggregates, base.get("aggregates", base))
        typer.echo("\n" + format_comparison(comparison))
        if fail_on_regression and comparison["regressed"]:
            raise typer.Exit(1)
    elif fail_on_regression:
        typer.echo("--fail-on-regression needs --baseline to compare against; skipping regression gate.", err=True)

    if all_failed:
        raise typer.Exit(1)


@app.command()
def serve(
    port: int = Option(8080, "--port", "-p", help="Port to listen on"),
    host: str = Option(
        "127.0.0.1",
        "--host",
        help="Host to bind to. Every POST needs ARGUS_LENS_API_TOKEN as a bearer token, on any host",
    ),
    backend: str | None = Option(
        None, "--backend", "-b", help="Default backend for /caption endpoints [ARGUS_LENS_BACKEND, else hybrid]"
    ),
    cors: bool = Option(False, "--cors", help="Enable CORS for the localhost dev frontend (:3000)"),
    cors_origin: list[str] = Option(
        [], "--cors-origin", help="Allowed CORS origin (repeatable; implies CORS; or ARGUS_LENS_CORS_ORIGINS)"
    ),
    cors_any: bool = Option(
        False, "--cors-any", help="Allow ANY origin to read, credential-less (public demos only; implies CORS)"
    ),
    source_root: str | None = Option(None, "--source-root", help="Root folder for /folders browsing (UI picker)"),
    read_only: bool = Option(
        False, "--read-only", help="Refuse sidecar/XMP writes, Immich pulls and write-back (or ARGUS_LENS_READ_ONLY=1)"
    ),
    allow_backend: list[str] = Option(
        [],
        "--allow-backend",
        help="Backend a caption request may pick (repeatable; the default is always allowed; "
        "or ARGUS_LENS_ALLOWED_BACKENDS). Unset: any registered backend",
    ),
) -> None:
    """Start the Argus Lens micro-server (FastAPI).

    Exposes both the native /caption endpoints and an OpenAI-compatible
    /v1/chat/completions endpoint suitable for use as a Frigate GenAI provider:

        genai:
          enabled: true
          provider: openai
          base_url: http://<this-host>:<port>/v1
          api_key: <ARGUS_LENS_API_TOKEN>
          model: argus-hybrid

    Every POST endpoint needs ARGUS_LENS_API_TOKEN (or the older
    LENS_API_TOKEN) as a bearer token, on every --host including 127.0.0.1,
    and answers 503 until it is set. Frigate sends its api_key that way.
    """
    try:
        import uvicorn
    except ImportError as _exc:
        typer.echo("Server requires: pip install argus-lens[server]", err=True)
        raise typer.Exit(1) from _exc

    from argus_cortex import settings
    from argus_cortex.server import api_token_required

    from argus_lens.server import API_TOKEN, create_app

    # Shared values kept in the suite file (HF_TOKEN, CORTEX_PG_URL, a cloud key) reach the code that reads
    # os.environ. Only unset variables are filled, so this service's own environment still wins.
    settings.apply()
    # The bind address earns no exemption: a same-host proxy or tunnel makes every caller arrive from loopback
    # (ADR 0020, as ADR 0019 for /admin/unload). The server still starts, so /health answers.
    if not api_token_required(API_TOKEN, open_without_token=True):
        typer.echo(
            f"{API_TOKEN.name} is not set: every POST endpoint (caption, folder, manifest, URL, Immich, /v1) "
            "answers 503 until it is set. Callers send it as Authorization: Bearer.",
            err=True,
        )
    app = create_app(
        default_backend=backend or BACKEND.get() or "hybrid",
        cors=cors,
        cors_origins=cors_origin or None,
        cors_allow_any=cors_any,
        source_root=source_root,
        read_only=read_only or None,
        allowed_backends=allow_backend or None,
    )
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    app()
