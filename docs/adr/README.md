# Architecture decision records

argus-lens's own decisions, one per file, in the MADR format that
[cortex ADR-0001](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0001-record-architecture-decisions.md) sets
out. Suite-wide decisions live in [argus-cortex's `docs/adr/`](https://github.com/smk762/argus-cortex/tree/dev/docs/adr);
lens's records build on these:

- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md):
  share code through argus-cortex; talk across repos over HTTP.
- [cortex ADR-0003](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0003-paved-roads-for-dangerous-operations.md):
  one cortex helper per dangerous operation (`fs`, `net`, `auth`, `limits`).
- [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md):
  share the GPU through one lease contract.
- [cortex ADR-0005](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0005-dev-is-the-default-branch-main-only-takes-releases.md):
  `dev` is the default branch; `main` only takes releases.
- [cortex ADR-0006](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0006-ci-through-argus-ci-reusable-workflows-pinned-at-v1.md):
  CI through argus-ci's reusable workflows, pinned at `@v1`.

Start a new record from [`0000-template.md`](0000-template.md) with the next free number, and add it to this table. An
accepted ADR is never edited: a change of mind is a new ADR that supersedes it, and only the old one's `status` and
`superseded-by` change.

The records below were backfilled from `CLAUDE.md` and merged PRs (#194). They were accepted by smk762.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-run-every-backends-output-through-one-assembly-pipeline.md) | Run every backend's output through one assembly pipeline; the model is only an input | accepted | 2026-04-17 |
| [0002](0002-write-captions-as-sidecars-that-never-overwrite-silently.md) | Write captions as sidecars next to the image, and never overwrite one silently | accepted | 2026-04-17 |
| [0003](0003-keep-the-caption-result-wire-schema-additive.md) | Keep the `CaptionResult` wire schema additive, and record provenance without secrets | accepted | 2026-11-13 |
| [0004](0004-check-disputed-prose-claims-with-an-independent-verifier.md) | Check disputed prose claims with an independent verifier, which may abstain but never guesses | accepted | 2026-07-08 |
| [0005](0005-replay-recorded-captions-verbatim-and-record-lineage-only-on-opt-in.md) | Replay recorded captions verbatim, never fall back to a live model, and record lineage only on opt-in | accepted | 2026-07-19 |
| [0006](0006-check-text-claims-over-http-and-drop-only-on-contradiction.md) | Check text claims against an OCR transcription read over HTTP, and drop one only when it is contradicted | accepted | 2026-11-20 |
| [0007](0007-check-posture-words-against-argus-puppet-over-http.md) | Check posture words against argus-puppet's measured stance over HTTP, and never let a failed read change one | accepted | 2026-11-21 |
| [0008](0008-reconcile-after-the-captions-gpu-lease-is-released.md) | Reconcile after the caption's GPU lease is released, and give sibling calls the caption's priority | accepted | 2026-12-02 |
| [0009](0009-fence-the-unauthenticated-server-at-the-source-root-and-the-network.md) | Fence the unauthenticated server at the source root and the network | accepted | 2026-07-01 |
| [0010](0010-run-model-repo-code-only-when-hf-trust-remote-code-is-set.md) | Run Python from a model repository only when `HF_TRUST_REMOTE_CODE` is set, in every loader | accepted | 2026-04-17 |
| [0011](0011-vendor-an-inference-only-ram-plus-port.md) | Vendor an inference-only RAM++ port, held to the upstream checkpoint's layout | accepted | 2026-10-25 |
| [0012](0012-let-a-request-choose-its-backend-never-fall-back.md) | Let a caption request choose its backend, with one engine per name and never a fallback | accepted | 2026-11-15 |
| [0013](0013-one-dataset-schema-module-for-every-database-exporter.md) | Keep one dataset schema module that every database exporter writes | accepted | 2026-11-29 |
| [0014](0014-lens-backends-specialise-cortex-backends.md) | Lens's backend classes specialise cortex's, and model calls go through cortex's `RemoteBackend` | accepted | 2026-11-30 |
| [0015](0015-refine-by-default-and-keep-only-rewrites-that-pass-the-checks.md) | Refine every variant with an LLM by default, and keep a rewrite only if it passes the caption checks | accepted | 2026-10-24 |
| [0016](0016-close-admin-unload-without-a-token-unless-bound-to-loopback.md) | Close `/admin/unload` without a token unless the server is bound to loopback | superseded by 0018, 0019 | 2026-12-04 |
| [0017](0017-lease-remote-ollama-models-from-argus-iris.md) | Lease the remote Ollama models lens calls (prose, refine, verify) from argus-iris, never nested in lens's own lease | accepted | 2026-12-05 |
| [0018](0018-close-admin-unload-to-proxied-requests-without-a-token.md) | Close `/admin/unload` to proxied requests without a token, even on loopback | superseded by 0019 | 2026-12-06 |
| [0019](0019-always-require-the-admin-token-for-admin-unload.md) | Always require `ARGUS_ADMIN_TOKEN` for `/admin/unload`, on every bind address | accepted | 2026-12-07 |
| [0020](0020-require-an-api-token-for-write-capable-endpoints-off-loopback.md) | Require an API token (`ARGUS_LENS_API_TOKEN`) for write-capable endpoints, on every bind address | accepted | 2026-12-12 |
| [0021](0021-never-replace-an-immich-description-lens-did-not-write-unless-asked.md) | Never replace an Immich description lens did not write, unless asked | accepted | 2026-12-12 |
| [0022](0022-keep-the-iris-services-snapshot-when-a-lease-or-grant-fails.md) | Keep the iris `/services` snapshot when a lease or a granted host fails, and never redirect a dead grant | accepted | 2026-12-12 |
| [0023](0023-fail-a-call-whose-grant-host-does-not-resolve.md) | Fail a remote call whose granted host does not resolve | accepted | 2026-12-13 |
| [0024](0024-write-prose-as-the-immich-description.md) | Write prose as the Immich description | accepted | 2026-12-14 |
| [0025](0025-run-wd14-on-the-gpu-in-the-images-under-a-lease.md) | Run WD14 on the GPU in the images, under a lease | accepted | 2026-12-21 |
| [0026](0026-refuse-an-unlisted-host-on-every-request.md) | Refuse an unlisted Host on every request, and trust lens's own service names | proposed | 2026-12-31 |

`0000-template.md` is cortex's template, not a decision; its link to ADR-0001 points at cortex's record.
