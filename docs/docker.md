# Docker

For fresh hosts or isolated deployment with GPU passthrough. No pip install needed on the host.

```bash
# Build and run
./build-docker.sh
docker compose up
```

This builds a CUDA 12.6 base image (Ubuntu 24.04, Python 3.13 from uv), installs all extras into it, and runs `argus-lens serve` on port 8080. The image distrusts emSign ECC Root CA - G3 and the Comodo AAA cross-sign in the system trust store, and installs hash-pinned pip 26.2.2 before project dependencies. Rebuild without layer cache after pulling these Dockerfiles (`docker build --no-cache`, or `docker compose build --no-cache`).

## Standalone image (GHCR)

A self-contained image built from `Dockerfile.standalone` is published to GHCR on each release — no local build needed:

```bash
# lens.env holds ARGUS_LENS_API_TOKEN=<token> (keep mode 600, out of version control)
docker run -p 127.0.0.1:8100:8100 --env-file lens.env \
  -v /path/to/images:/data ghcr.io/smk762/argus-lens:latest
```

Avoid passing `-e ARGUS_LENS_API_TOKEN=...` inline: that exposes the token in argv and shell history, and
`docker inspect` still shows container environment variables (on shared hosts, restrict Docker socket access or
use Docker secrets).

This example is local-only: the server binds `0.0.0.0` inside the container, and the bearer token is all that
guards the caption endpoints, which write `.txt` sidecars into `/data`. `-p 127.0.0.1:8100:8100`
publishes it on this host's loopback alone. A bare `-p 8100:8100` publishes it on every interface (Docker's default,
and Docker's published ports bypass `ufw`). To serve the LAN, put a TLS reverse proxy in front, as in
[Reaching lens from other machines](#configuration), and set `ARGUS_ADMIN_TOKEN`.

If you only read captions back over HTTP and want nothing written next to the images, mount the folder read-only
and say so: `-v /path/to/images:/data:ro -e ARGUS_LENS_READ_ONLY=1`.

Folder browsing and captioning are confined to `ARGUS_LENS_SOURCE_PATH`, which the image sets to the mounted `/data`.
Setting `ARGUS_LENS_SOURCE_PATH` moves that boundary: every directory under the new path becomes readable through the
folder and manifest endpoints and writable by sidecars. Keep it inside the mounted volume unless you mean to expose
more of the container's filesystem.

It installs the same extras as the compose build (`server,local-gpu,openai,replicate,lineage`), so lineage recording (`ARGUS_LENS_RECORD_LINEAGE=1`) works in it. Build with `--build-arg EXTRAS=server,openai,replicate` for a light cloud-only image.

## Configuration

Copy or create a `.env` file for the Docker deployment:

| Variable | Default | Description |
|---|---|---|
| `ARGUS_LENS_BACKEND` | `hybrid` | Captioning backend (`hybrid`, `wd14`, `ram`, `florence2`, `openai`, `hybrid:ram+florence2`, etc.) |
| `OPENAI_API_KEY` / `REPLICATE_API_TOKEN` / `HF_TOKEN` / `NVIDIA_API_KEY` | -- | API key for the matching cloud backend (each backend reads its own variable) |
| `IMMICH_URL` / `IMMICH_API_KEY` | -- | Immich server URL + API key for the `/immich/*` endpoints (unset: those endpoints return 503) |
| `ARGUS_PORT` | `8080` | Host port for the server |
| `LENS_BIND_ADDRESS` | `127.0.0.1` | Host address the port is published on; set the LAN address or `0.0.0.0` for argus-iris, Frigate or another machine to reach lens (the caption endpoints are guarded by `ARGUS_LENS_API_TOKEN` alone) |
| `ARGUS_LENS_WD14_MODEL_DIR` | `~/.cache/wd14_tagger/` | WD14 ONNX model directory (auto-downloads on first use) |
| `ARGUS_LENS_WD14_MODEL_SHA256`, `ARGUS_LENS_WD14_TAGS_SHA256` | unset | SHA-256 of `model.onnx` and `selected_tags.csv` for a `ARGUS_LENS_WD14_MODEL_REPO` that isn't one of the five pinned v3 repos; without both, such a repo is refused |
| `HF_HOME` | `~/.cache/huggingface` | HuggingFace model cache (auto-downloads on first use) |
| `HF_TRUST_REMOTE_CODE` | `false` | Only needed for legacy `microsoft/Florence-2-*` weights. See [Security](backends.md#remote-code-trust_remote_code) |
| `ARGUS_LENS_ALLOWED_BACKENDS` | -- | Comma-separated backends a caption request may pick with `backend` (the default is always allowed; unset: any registered backend) |
| `ARGUS_LENS_IDLE_UNLOAD_S` | -- | Free the model's VRAM after this many idle seconds; it reloads on the next caption (unset: stay loaded). Leave unset with the broker |
| `ARGUS_GPU_BROKER_URL` / `ARGUS_GPU_BROKER_TOKEN` | -- | The argus-iris broker and its caller token; the URL alone selects the broker, with the host-wide lease as its fallback. See [GPU sharing](gpu-sharing.md) |
| `ARGUS_ADMIN_TOKEN` | -- | Bearer token for `POST /admin/unload` (`Authorization: Bearer <token>`, checked by `argus_cortex.auth`; a missing or wrong token is a `401`; unset: `503`, on every bind address. Set it whenever iris evicts lens) |
| `ARGUS_LENS_MODEL_IDLE_SECONDS` | `300` | Idle seconds before the shared WD14/RAM++/BLIP-2 model cache evicts an unused model |
| `ARGUS_LENS_CORS_ORIGINS` | -- | Comma-separated origins allowed CORS and cross-site writes (the image runs `--cors`, which trusts only `localhost:3000`) |
| `ARGUS_LENS_TRUSTED_HOSTS` | -- | Comma-separated host names (no port) this server is reached by. A request under any other name is a `403`, reads and `/health` included; an IP address, `localhost`, `lens` and `argus-lens` need no entry. See [Host names](server.md#host-names) |
| `ARGUS_LENS_API_TOKEN` | -- | Bearer token every `POST` endpoint needs. The suite-wide name (cortex ADR-0012): in the suite file it reaches lens and its callers; the older `LENS_API_TOKEN` is still read (`Authorization: Bearer <token>`; Frigate: `api_key`). **Required**, in Docker and out of it: with it unset the caption, folder, manifest, URL, Immich and `/v1/chat/completions` endpoints answer `503` ([ADR 0020](adr/0020-require-an-api-token-for-write-capable-endpoints-off-loopback.md)). Secret |
| `ARGUS_LENS_READ_ONLY` | -- | `1` refuses sidecar/XMP writes, Immich pulls and write-back with a 403 (advertised as `read_only` on `/health`) |
| `ARGUS_LENS_URL_ALLOWED_HOSTS` | -- | Comma-separated `host` or `host:port` entries `POST /caption/url` may fetch even when they resolve to a private/LAN address, e.g. `immich.lan:2283`. List `host:port`: a bare `host` entry allows every port on that host, admin and metadata ports included, so use one only for a host whose every port may be fetched (unset: only public addresses) |
| `ARGUS_LENS_MAX_UPLOAD_MB` | `50` | Largest file a caption request may upload, per file (images on `/caption`, `/caption/batch`, `/caption/stream`; the manifest on `/caption/manifest[/stream]`); over it is a `413` |
| `ARGUS_LENS_URL_FETCH` | `on` | `off` refuses every `POST /caption/url` fetch (clients upload bytes to `/caption` instead) |
| `ARGUS_LENS_SOURCE_PATH` | compose default `/data/images`; the standalone image's default is `/data` | Compose mounts the host folder read-write at `/data/images`. The standalone image (`Dockerfile.standalone`) sets `/data`, which is the path the `docker run` example mounts. Folder browsing and `POST /caption/folder` use whichever default that image set |

**Reaching lens from other machines.** By default the port is published on `127.0.0.1`, so only this host can call lens. To serve the LAN, put a TLS reverse proxy in front with a LAN host name (for example `https://lens.example.lan`) rather than publishing the bare port everywhere:

- Proxy on this host: keep the default; the proxy forwards to `127.0.0.1:${ARGUS_PORT}`.
- Proxy on another host: set `LENS_BIND_ADDRESS` to this host's LAN address, and if you can, firewall the port to the proxy's address (and argus-iris's, which calls `/admin/unload` on it).
- Either way, set `ARGUS_LENS_TRUSTED_HOSTS` to the proxy's host name, add the browser frontends' origins to `ARGUS_LENS_CORS_ORIGINS`, set `ARGUS_ADMIN_TOKEN` so iris can evict, and set `ARGUS_LENS_API_TOKEN`: without it every `POST` answers `503`, and anyone who reaches the port with it can write sidecars.

`LENS_BIND_ADDRESS=0.0.0.0` publishes on every interface, as before this default changed.

**Shared settings and sibling services.** Values that are the same for every Argus service on a host (`ARGUS_GPU_BROKER_URL`, `ARGUS_GPU_BROKER_TOKEN`, `CORTEX_*`, `HF_TOKEN`, `ARGUS_OCR_URL`, `ARGUS_PUPPET_URL`) can be written once in the suite settings file instead of in each repo's `.env`. argus-cortex reads the environment first and the file second, so a value set for lens still wins (a blank one, as compose's `${NAME:-}` produces, falls through to the file), and `argus-lens serve` copies the file's values into its environment at startup for the variables only lens reads. Containers read `/etc/argus/suite.env`, owned by root with group `argus` (gid 8120) and mode 640: `python -m argus_cortex.settings --container` prints the host steps, and `--as 0:8120` checks the file against the lens image's user (root). `docker-compose.yaml` mounts the directory `/etc/argus` read-only and adds group 8120 (ADR-0009, [argus-cortex#218](https://github.com/smk762/argus-cortex/issues/218)). A host without the directory still starts: Docker creates it empty. [`compose.suite.yaml`](../compose.suite.yaml) is no longer needed; it repeats the same mount so a `COMPOSE_FILE` that names it still works.

Reconcile's two sibling services are found by [`argus_cortex.peers`](https://github.com/smk762/argus-cortex): lens's own variable first, then the suite-wide one.

| Service | Lens's variable | Suite-wide |
|---|---|---|
| argus-retina OCR (`ocr`) | `ARGUS_LENS_OCR_URL` (or `--ocr-url`) | `ARGUS_OCR_URL` |
| argus-puppet (`puppet`) | `ARGUS_LENS_POSE_URL` | `ARGUS_PUPPET_URL` |

A blank value falls through to the next name, and `off` stops there: that service is not used by lens. A value that is not an absolute `http(s)` URL is refused with an error naming the variable, never read as "not configured". Lens itself is the peer `lens`: [`docker-compose.yaml`](../docker-compose.yaml) labels the container `argus.peer: lens`, `argus.service: argus-lens`, `argus.health: /health` and `argus.port: "8080"` for argus-iris's service directory.

## GPU prerequisites

```bash
# Verify NVIDIA driver
nvidia-smi

# Install container toolkit (if not already)
sudo apt install nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Model caching

The `docker-compose.yaml` bind-mounts `~/.cache/wd14_tagger`, `~/.cache/ram_plus` and `~/.cache/huggingface` from the host so models persist across container rebuilds. Models auto-download on first use if not already cached.
