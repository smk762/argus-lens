---
status: accepted
date: 2026-11-15
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [server, backends, wire]
---

# 0012. Let a caption request choose its backend, with one engine per name and never a fallback

## Context and problem

The server's backend was fixed at start-up (`--backend` / `ARGUS_BACKEND`), and no caption endpoint accepted one. A
client learned which backend was active only after a caption, from `backend_name` (#107, "Today"). argus-studio's
caption page wanted a backend picker (smk762/argus-studio#69), and Studio could only list `/backends` read-only and say
the backend couldn't be switched (#107).

## Decision drivers

- A request naming an unusable backend must be refused with the reason: "It should never silently fall back to another
  backend" (#107, "Ask").
- Switching "may load a second model into a shared GPU" (#107, citing #37), so a deployment should be able to pin the
  allowed set (#107).
- A client must be able to read the default without captioning anything (#107, "Acceptance").

## Considered options

1. **An optional `backend` on every caption endpoint, one lazily built engine per name, refuse what can't run.**
   Chosen (#108).
2. **Fall back to the default backend.** Rejected by #107: "never silently fall back".
3. **A per-request `model` and `GET /models`.** Optional in #107; left for a follow-up (#108, "Not in this PR").

## Decision

- Every caption endpoint (`/caption`, `/caption/url`, `/caption/batch`, `/caption/stream`, `/caption/folder`,
  `/caption/manifest[/stream]`, `/immich/caption/stream`) takes an optional `backend`; omitted, the default captions
  (#108).
- `create_app` in `src/argus_lens/server.py` keeps `engines: dict[str, ArgusLens]`, the default first. A switched-to
  backend gets its own `ArgusLens`, built on first use and kept, with the same recorder and refiner kwargs and the
  idle-unload reaper, "so a one-off switch frees its VRAM again" and "a switched-to backend's captions still land on
  the lineage tape" (code comment in `create_app`; #108; `CLAUDE.md` "Conventions the code doesn't show").
- A name that is unknown, unavailable or not allowed is a 400 carrying the reason. It is checked before uploads are
  read or a stream opens, so a streaming endpoint answers 400, not per-line errors (#108). The first-use import and
  availability probe run off the event loop (`ba707b8`).
- `--allow-backend` / `ARGUS_ALLOWED_BACKENDS` pins the names a request may pick; the default is always allowed, and
  unset means any registered backend (#108). `/v1` honours the same list (`ba707b8`).
- `/health` names `backend` and `allowed_backends`; `/backends` becomes `{default, allowed, backends}` (#108).
- `/admin/unload` unloads every pooled engine, not only the default (#108).

Checked by `tests/test_backend_selection.py`, including `test_unknown_backend_is_a_400`,
`test_stream_refuses_a_bad_backend_before_streaming` and `test_admin_unload_frees_switched_engines_too` (`CLAUDE.md`
"Must never happen", Backends and Server safety rows).

## Consequences

- Good: Studio can offer a picker, and a bad choice fails before any work starts (#107; #108).
- Good: existing deployments behave as before; the backend map stays under `backends`, so smk762/argus-studio#213 kept
  working (#108, "Changes to watch").
- Bad: each switched-to backend can hold its own model in VRAM until idle unload or `/admin/unload`; the allowlist is
  the operator's control (#107; #108).
- Bad: the `hybrid` entry in `/backends` changed from always `available: true` to reporting its parts (#108).

## When to revisit

Not recorded.

## Sources

- #107 (the ask, the no-fallback rule, the allowlist suggestion); smk762/argus-studio#69 and #213.
- #108 (the implementation, allowlist, `/health` and `/backends` fields, `/admin/unload`).
- `ba707b8` (v0.12.0 release review: resolve backends off the event loop; `/v1` honours the allowlist).
- `src/argus_lens/server.py` `create_app` (`_engine_for_sync`, `_engine_for`).
- `CLAUDE.md` "Must never happen" and "Conventions the code doesn't show" (Per-request backends).
