# CLAUDE.md — argus-lens

This file holds only what no check catches. The rules a check enforces are in [INVARIANTS.md](INVARIANTS.md): a failing test there names its row. [README.md](README.md) and the reference pages in [docs/](docs/) are the source of truth for behaviour; read the README's "assembly pipeline" section before touching `assembly/`.

## What this is

The **captioning** stage of the Argus suite. Lens takes images and builds structured captions: category variants (identity, wardrobe, pose_composition, setting, lighting, action) plus `training`, `training_prose` and `zeroshot`. It writes the `final_caption` as a `<image_stem>.txt` sidecar next to the source image. The model is only an input. The value is the assembly pipeline that runs after it, `assembly/composer.compose_caption_result`, which every backend's output goes through.

```
argus-quarry -> argus-curator -> argus-lens -> argus-forge -> your trainer -> argus-proof
```

## Argus suite
<!-- argus-suite: keep this block; argus-ci checks for it -->
This repo is part of the Argus suite. The suite map below lists every sibling and what it owns; check it before
building something a sibling may already do. **On every release, update this repo's row and capabilities in
argus-cortex's SUITE.md** (a PR to argus-cortex in the same release).

@../argus-core/SUITE.md

Not checked out? Read https://github.com/smk762/argus-cortex/blob/main/SUITE.md

## Must never happen

The rules once listed here all have a check and moved to [INVARIANTS.md](INVARIANTS.md), first cells unchanged (ADRs cite
this heading and its groups: Sidecars, Wire schema, Server safety, Backends, RAM++ port). A new rule with no check yet
goes here as a row marked **UNENFORCED** until one exists.

## Conventions the code doesn't show

- Register a new backend in `engine._register_backends`. A tagger sets `emits_tags = True` so that its output feeds the tag side of a hybrid.
- Local vs cloud backends: lens's `CaptionBackend` and `LocalBackend` subclass cortex's `Backend` and `LocalBackend` (`argus_cortex.backends`) but override every method; `kind` stays lens's own enum, because `cloud` is on the wire. A `LocalBackend` gets its device once through `load(device)` and resolves it late (`device` is a property). GPU work goes through the `argus_cortex.gpu` lease and the OOM retry. A `CloudBackend` takes its key from the constructor arg or an env var and skips the lease. Don't blur the two.
- Replay depends only on cortex's documented lineage schema, not on the `argus-cortex` store layer. Lineage *writing* (`lineage.py`) does use `argus_cortex.store`.
- Reconcile verifiers live in `reconcile/verifiers/`, routed by kind in `routing.py`; how routing, the pose table, sibling priority and the post-lease GPU rule work is in the docstrings of `routing.py`, `pose.py`, `priority.py` and `reconcile/gpu_lease.py`.
- Per-request backends (#107): `create_app` keeps one `ArgusLens` per name, the default first. A new engine shares the recorder and refiner kwargs.
- `backends/_ram/` is a vendored, inference-only RAM++ port: Apache-2.0 (`LICENSE-RAM`), with Microsoft's MIT Swin in `swin.py`. Keep both licences with the code.
- `types.py` uses plain `@dataclass`es, not Pydantic. Token budgets (SDXL 60, Flux/SD3 200) and the category hint words live there.
- Every route that is not a read takes `ARGUS_LENS_API_TOKEN` (alias `LENS_API_TOKEN`) as a bearer token, through cortex's `server.api_token` as one app-wide dependency in `create_app`; don't add a per-route check or a local copy of it. Without the token those routes answer `503` on every bind address, loopback included (ADR 0020); `create_app(open_without_token=True)` is for tests and an embedder with its own auth, and `serve` never passes it. `/admin/unload` has its own token. CORS is off by default.
- Versions come from git tags (`hatch-vcs`). Never hand-edit one; tag `vX.Y.Z` to release (`release.yml` publishes to PyPI and GHCR).
- Use `structlog`.
- `make dev` / `make check`. One test: `uv run --no-sync pytest tests/test_assembly.py::test_name -q`.
- **Why the rules above exist** is in [docs/adr/](docs/adr/README.md), one ADR per decision. Check it before reversing one, and write a new ADR (superseding the old) when a PR changes a decision.

## Branches

`dev` is the default branch and the base for every PR. Cut feature branches from `origin/dev` and bring them up to date by merging `origin/dev`, never `main`. Never push work to `main` or open a PR against it, except the release PR from `dev`: `main` must never be ahead of `dev`, with one exception. A release fast-forwards `main` to a `dev` commit that passed CI (`git push origin origin/dev:main`), then tags it. If `main` is protected, the release is a reviewed PR from `dev` into `main`, and merging it leaves a merge commit on `main` alone. That merge commit is the one exception to the rule: it leaves `main` one commit ahead of `dev` with an identical tree. Leave it there and don't merge `main` back into `dev`. Anything else on `main` that `dev` lacks is a mistake (`git diff origin/dev origin/main` must be empty). Once `main` carries such a commit it can't be fast-forwarded, so later releases are PRs too.
