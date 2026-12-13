# GPU sharing (lifecycle and coordinator)

When argus-lens shares a GPU with another process (e.g. an image generator), it can behave as a good tenant. Two independent, opt-in mechanisms:

**Lifecycle** — the model loads lazily and can be freed on demand:

```python
engine = ArgusLens(backend="hybrid", idle_unload_s=120)  # auto-unload after 2 min idle
engine.caption("photo.jpg")
engine.unload()          # free VRAM now; reloads lazily on the next caption
engine.vram_status()     # {backend, loaded, coordinator, free_vram_mb, idle_s}
```

For `argus-lens serve`, set `ARGUS_IDLE_UNLOAD_S` (seconds) to turn on the same idle unload; it is off when unset. Separately, the WD14, RAM++ and BLIP-2 backends share a process-wide model cache that evicts a model no caller holds after `ARGUS_MODEL_IDLE_SECONDS` of idleness (default 300).

The server exposes `GET /health` and `POST /admin/unload`, so an external scheduler can free lens's VRAM on demand. Both follow argus-cortex's resident contract, which argus-iris reads: `/health` carries `model_state` (`unloaded`, `cpu` or `gpu`, the furthest-loaded of the pooled engines), `busy` (a caption is running) and `idle_s` at the top level, beside the `gpu` block and the suite's `ServiceHealth` fields (one body is both contracts); `/admin/unload` answers `model_state` and `unloaded`, or `409 {"status": "busy", "active": n}` while a caption runs, unloading nothing.

**Coordinator** — gate heavy inference behind the suite's shared GPU lease ([`argus_cortex.gpu`](https://github.com/smk762/argus-cortex)), so lens, argus-curator and any other argus GPU service on the host take turns. Selected via env (defaults to `none`, i.e. unchanged behaviour, unless `ARGUS_GPU_BROKER_URL` is set):

| `ARGUS_GPU_COORDINATOR` | Behaviour | Needs |
|---|---|---|
| `none` (default without a broker URL) | no gating | — |
| `lease` | one argus GPU job at a time via a host-wide file lock, started only once the card has room | POSIX; NVML (`nvidia-ml-py`, pulled in by the `local`/`torch`/`wd14-gpu` extras) for the VRAM wait |
| `broker` (default with `ARGUS_GPU_BROKER_URL`) | [argus-iris](https://github.com/smk762/argus-iris), the suite's GPU broker, grants each lease: it queues by priority, places the work on a node and evicts idle models first; falls back to `ARGUS_GPU_BROKER_FALLBACK` when iris is unreachable | `ARGUS_GPU_BROKER_URL`; httpx + PyYAML (`argus-cortex[remote,yaml]`, pulled in by the same extras) |

```bash
# Share the GPU with argus-curator: both name the same lock file
ARGUS_GPU_COORDINATOR=lease ARGUS_GPU_LEASE_PATH=/run/argus-gpu/argus-gpu.lock argus-lens serve
```

The lease takes the lock, then waits until NVML reports enough free VRAM, which accounts for tenants that never take the lock (ComfyUI, Ollama). Lens asks for its per-backend VRAM estimate only when the model still has to load; once it is resident the lease just takes the lock. Without NVML (or on a CPU host) the VRAM wait is skipped and the lease is the lock alone. Cloud backends (zero VRAM footprint) bypass the lease, and OOM retry remains the reactive backstop.

Reconciliation (`--reconcile`) runs after the caption's lease is released (#183). The sibling calls it makes (argus-puppet's pose check, retina OCR, an OpenAI-compatible VQA host) never wait while lens holds the GPU, so a sibling on the same GPU can take its own lease and answer. A verifier that runs a model on lens's own GPU (`molmo`, or `florence` with a CUDA device) leases around each model call instead, with the caption's lease kind (`caption` or `caption-batch`), so it keeps the caption's priority. Its lease asks for the model's footprint only while the model still has to load: about 16 GB for Molmo-7B-D, and the `florence2` estimate for Florence. `florence` on its default CPU device takes no lease.

The default lock is `/run/argus-gpu/argus-gpu.lock` when that directory exists and `<tempdir>/argus-gpu.lock` otherwise, the same file argus-curator uses. Containers each have their own `/tmp`, so in Docker point `ARGUS_GPU_LEASE_PATH` at a directory every GPU service mounts (see `docker-compose.yaml`). `docker-compose.yaml` does that, and with a broker URL the lease is iris's fallback. To use the lease without a broker, set `ARGUS_GPU_COORDINATOR=lease` in the suite file (`/etc/argus/suite.env`, which the compose file mounts), where every argus service on the host reads it; the compose file does not pass `ARGUS_GPU_COORDINATOR` or `ARGUS_GPU_BROKER_FALLBACK` through from `.env`.

argus-cortex creates the lock file `0660` and keeps it in a directory only the argus group can enter ([cortex docs/gpu.md](https://github.com/smk762/argus-cortex/blob/dev/docs/gpu.md), ADR-0014). Any account that can reach the file can also hold it, and while it holds the file every lens and curator caption waits up to `ARGUS_GPU_LEASE_TIMEOUT_S`, so never put it straight in a shared temp directory. The compose file mounts `ARGUS_GPU_LOCK_DIR` (default `/run/argus-gpu`, the same as argus-curator's): root-owned, group `argus` (gid 8120, which both images join through `group_add`), mode `2770`, so the lock file gets group `argus`. `/run` is emptied at boot, so a tmpfiles.d line makes it:

```sh
echo 'd /run/argus-gpu 2770 root argus -' | sudo tee /etc/tmpfiles.d/argus-gpu.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/argus-gpu.conf
```

Accounts outside the group can't open, plant or hold the lock there. A world-writable directory (the old `/tmp/argus-gpu`, mode `1777`) still works, but cortex logs a warning. To move off it, make `/run/argus-gpu` as above, set `ARGUS_GPU_LOCK_DIR=/run/argus-gpu` in `.env` if it named `/tmp/argus-gpu`, and switch every GPU service on the host (curator, forge, retina's `singguard` and `faces`) at the same time, so they all lock the same file. Outside Docker, point `ARGUS_GPU_LEASE_PATH` at a file in such a directory rather than the `<tempdir>` default. The lock is opened with `O_NOFOLLOW`; how long a holder may keep it is argus-cortex's to cap.

Extra knobs (all optional, and host-wide: every argus service should agree on them): `ARGUS_GPU_MIN_VRAM_MB` overrides the per-backend footprint the lease waits for (e.g. for Florence-2-large or a non-default hybrid); `ARGUS_GPU_LEASE_TIMEOUT_S` caps how long the lease waits (default 300 s, raising `GpuLeaseTimeout`, a `TimeoutError`); `ARGUS_GPU_LEASE_PATH` sets the lock file (default `/run/argus-gpu/argus-gpu.lock` if that directory exists, else `<tempdir>/argus-gpu.lock`); `ARGUS_GPU_LOCK_DIR` is read by `docker-compose.yaml` alone, never by lens: it names the host directory (default `/run/argus-gpu`) mounted at `/run/argus-gpu`, where the compose file fixes `ARGUS_GPU_LEASE_PATH` to `/run/argus-gpu/argus-gpu.lock`, so in Docker it is the one to set and outside Docker it does nothing. Lens does not refuse to start over that directory's owner, group or mode: argus-cortex only logs a warning for a world-writable one, so the `2770`, group `argus` layout above is advice to follow, not a rule enforced at start; `ARGUS_GPU_DEVICE` picks the card the VRAM wait probes. `ARGUS_ADMIN_TOKEN` protects `POST /admin/unload`; unset, the route is closed (`503`) on every bind address, so lens needs it for iris to evict.

**The argus-iris broker.** Set `ARGUS_GPU_BROKER_URL` and `ARGUS_GPU_BROKER_TOKEN` and each lease is a request to iris rather than a local lock (#118); `ARGUS_GPU_COORDINATOR` can stay unset. `argus-lens serve` registers [`gpu-tenant.yaml`](../gpu-tenant.yaml) with iris at startup (the image ships it at `/app/gpu-tenant.yaml`, where argus-cortex looks), re-registers every five minutes and signs off on shutdown, so iris knows the resident before the first caption. It never blocks startup: an unreachable broker is retried in the background. Iris places the resident on the node whose agent sees the `argus-lens` container, at that node's host and the container's published port, so the manifest names no host.

**Remote models (#200, [ADR 0017](adr/0017-lease-remote-ollama-models-from-argus-iris.md)).** The `openai-compat` prose backend, the refiner and the `openai_compat` verifier call a model on an OpenAI-compatible `/v1` URL. With the broker configured, each call to an Ollama iris serves leases `ollama:<model>` (kinds `prose`, `refine`, `verify` in `gpu-tenant.yaml`) at the caption's priority (`interactive`, or `batch` for `caption-batch`), and goes to the Ollama the grant names, with the configured `/v1` path kept. "iris serves it" means the URL is self-hosted (its host is not globally routable) and one of iris's live `ollama` services (`GET /services`, re-read every five minutes) has its host and port. Any other call runs unleased at its configured URL, as before: a cloud API, an Ollama iris doesn't serve, no broker, or a broker that can't be reached (the host-local `flock` never gates a remote call). A call that runs unleased because the broker can't be reached (refused, timed out or 5xx) logs `remote_call_unleased` each time: count those to see how much GPU work iris didn't account for during an outage. A grant whose Ollama host is globally routable is handed back, and the call goes unleased to its configured URL with a `remote_lease_grant_not_self_hosted` warning, so a public address registered with iris never receives a prompt or image. A grant whose host name lens cannot resolve is not taken for a public address: it is handed back and the call fails with `GrantHostUnresolvable`, logged as `remote_lease_grant_unresolvable` ([ADR 0023](adr/0023-fail-a-call-whose-grant-host-does-not-resolve.md)). A failed prose call fails that caption; refine keeps the deterministic captions and starts its unavailable cooldown; verify leaves the prose. Register each `ollama` service with iris by IP, or by a name lens's resolver knows: Docker containers don't use the LAN's DNS, so a bare LAN host name usually won't resolve inside lens's. At startup `serve` and `caption` log `remote_model_not_iris_managed` for a self-hosted URL iris doesn't serve; register that Ollama with iris to have it leased. Leases never nest: a hybrid whose prose is remote leases its tag stage in-process, then the prose call on its own.

| Variable | Value |
|---|---|
| `ARGUS_GPU_BROKER_URL` | where iris listens, e.g. `http://<GPU_BROKER_HOST>:8120`; an IP in Docker, which does not resolve LAN host names. Both tokens below travel in clear text over `http://`: on a network you don't trust, put iris behind TLS and use its `https://` URL |
| `ARGUS_GPU_BROKER_TOKEN` | the suite's shared caller token, sent as `Authorization: Bearer` (host `.env`, never a repo) |
| `ARGUS_GPU_BROKER_FALLBACK` | `lease` (default) or `none`: the coordinator used when iris is unreachable or answers 5xx |
| `ARGUS_ADMIN_TOKEN` | the suite's shared admin token; lens sends it to iris when it registers, so iris can call `POST /admin/unload` to evict lens's model |

`gpu-tenant.yaml` declares two kinds of work. `caption` (one image someone waits on: `/caption`, `/caption/url`, the `/v1` shim) is `interactive`. `caption-batch` (`/caption/batch`, `/caption/stream`, folder, manifest and Immich runs, `caption_directory`) is `batch` and preemptible. Every image takes its own lease, so a yield lands at the next image boundary. Library callers pass `lease_kind=LEASE_KIND_BATCH` to `caption()` when they loop. The manifest also lists the loaded model as an `argus-http` resident that iris evicts through `/admin/unload`; lens has no evict-to-CPU or wake route, so the next caption reloads it. Leave `ARGUS_IDLE_UNLOAD_S` unset on the broker: iris owns idle eviction.
