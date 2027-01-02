"""The deployment files follow the suite-settings rollout (#178, argus-cortex ADR-0009)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from argus_lens.gpu.lock_dir import _chmod_mode, world_writable_setup

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent
LEGACY_GPU_VARS = ("ARGUS_GPU_COORDINATOR", "ARGUS_GPU_BROKER_FALLBACK", "ARGUS_GPU_TENANT_MANIFEST")


def _service(name: str) -> dict:
    """Return the argus-lens service from a compose file."""
    return yaml.safe_load((ROOT / name).read_text())["services"]["argus-lens"]


def _mount_target(volume: object) -> str:
    """The container path of a short-syntax volume (``src:dst[:mode]``) or a long-syntax one (``target:``)."""
    if isinstance(volume, dict):
        return str(volume.get("target", ""))
    parts = str(volume).split(":")
    return parts[1] if len(parts) > 1 else parts[0]


@pytest.mark.parametrize(
    "volume",
    [
        "/etc/argus/suite.env:/etc/argus/suite.env",
        "/etc/argus/suite.env:/etc/argus/suite.env:ro",
        {"type": "bind", "source": "/etc/argus/suite.env", "target": "/etc/argus/suite.env", "read_only": True},
    ],
)
def test_a_single_file_suite_mount_is_recognised_in_every_form(volume: object) -> None:
    """The negative check below must catch the old read-only file mount too, not only the bare form."""
    assert _mount_target(volume) == "/etc/argus/suite.env"


def test_compose_mounts_the_suite_directory_read_only_with_its_group() -> None:
    """The directory /etc/argus is mounted, not the file, and gid 8120 can read the mode-640 file."""
    from argus_cortex.settings import SUITE_GID

    service = _service("docker-compose.yaml")
    assert "/etc/argus:/etc/argus:ro" in service["volumes"]
    assert not any(_mount_target(v) == "/etc/argus/suite.env" for v in service["volumes"])
    assert service["group_add"] == [str(SUITE_GID)]


def test_compose_suite_overlay_repeats_only_the_mount() -> None:
    """The kept overlay mounts the same directory and adds no group (compose refuses a repeated group_add item)."""
    service = _service("compose.suite.yaml")
    assert service["volumes"] == ["/etc/argus:/etc/argus:ro"]
    assert "group_add" not in service


def _compose_env_keys(compose: dict) -> set[str]:
    """Every variable any service's ``environment`` sets, in the list (``- VAR=v``) or the mapping (``VAR: v``) form."""
    keys: set[str] = set()
    for service in (compose.get("services") or {}).values():
        env = (service or {}).get("environment") or {}
        if isinstance(env, dict):
            keys.update(str(k) for k in env)
        else:
            keys.update(str(item).split("=", 1)[0].strip() for item in env)
    return keys


def _dotenv_keys(text: str) -> set[str]:
    """The variables a .env-style file assigns (``VAR=``, ``export VAR=``), ignoring comment lines."""
    return set(re.findall(r"^[ \t]*(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=", text, re.MULTILINE))


@pytest.mark.parametrize(
    ("compose", "found"),
    [
        ({"services": {"a": {"environment": ["ARGUS_GPU_COORDINATOR=lease"]}}}, {"ARGUS_GPU_COORDINATOR"}),
        ({"services": {"a": {"environment": {"ARGUS_GPU_COORDINATOR": "1"}}}}, {"ARGUS_GPU_COORDINATOR"}),
        ({"services": {"a": {"environment": ["ARGUS_GPU_COORDINATOR"]}}}, {"ARGUS_GPU_COORDINATOR"}),  # passthrough
        ({"services": {"a": {}}}, set()),
    ],
)
def test_compose_env_keys_reads_every_form(compose: dict, found: set[str]) -> None:
    """The check below must see a variable set in the mapping form, not only ``VAR=`` in a list."""
    assert _compose_env_keys(compose) == found


def test_dotenv_keys_reads_assignments_not_comments() -> None:
    """``export VAR=`` counts; a documented ``# VAR=`` does not."""
    text = "export ARGUS_GPU_COORDINATOR=lease\n  ARGUS_GPU_BROKER_FALLBACK = none\n# ARGUS_GPU_TENANT_MANIFEST=x\n"
    assert _dotenv_keys(text) == {"ARGUS_GPU_COORDINATOR", "ARGUS_GPU_BROKER_FALLBACK"}


@pytest.mark.parametrize("name", ["docker-compose.yaml", "compose.suite.yaml", ".env.example"])
def test_legacy_gpu_variables_are_not_set(name: str) -> None:
    """The broker URL selects the coordinator (cortex 0.15+); lens's files don't carry the old knobs."""
    text = (ROOT / name).read_text()
    keys = _dotenv_keys(text) if name.startswith(".env") else _compose_env_keys(yaml.safe_load(text))
    assert not keys & set(LEGACY_GPU_VARS), f"{name} still sets {sorted(keys & set(LEGACY_GPU_VARS))}"


def _extras(text: str, pattern: str) -> set[str]:
    """The comma-separated extras *pattern* captures in a Dockerfile."""
    match = re.search(pattern, text)
    assert match, pattern
    return set(match.group(1).split(","))


def _instructions(dockerfile: str) -> list[str]:
    """The Dockerfile's instructions, each on one line.

    Comment lines are dropped first, as Docker drops them, also between the lines of a continued instruction.
    """
    lines = [line for line in dockerfile.splitlines() if not line.lstrip().startswith("#")]
    joined = re.sub(r"\\[ \t]*\n", " ", "\n".join(lines))
    return [line.strip() for line in joined.splitlines() if line.strip()]


def _copies_a_wheel(dockerfile: str) -> bool:
    """True when a ``COPY`` or ``ADD`` names dist/ or a wheel, on whichever line of the instruction."""
    for line in _instructions(dockerfile):
        match = re.match(r"(?:COPY|ADD)\b\s+(.*)", line, re.IGNORECASE)
        if not match:
            continue
        # The final non-option token is the destination; only source tokens can copy a wheel.
        sources = [token for token in match.group(1).split() if not token.startswith("--")]
        for source in sources[:-1]:
            if re.search(r"(?:^|/)dist/", source, re.IGNORECASE) or re.search(r"\.whl$", source, re.IGNORECASE):
                return True
    return False


def test_the_gpu_image_keeps_no_wheel_in_a_layer() -> None:
    """A copied wheel stays in its layer after a later ``rm``; the build mounts dist/ instead."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert not _copies_a_wheel(text)
    assert "--mount=type=bind,source=dist,target=/tmp/wheels" in text


@pytest.mark.parametrize(
    ("dockerfile", "copies"),
    [
        ("FROM a\nCOPY dist/ /tmp/wheels/\n", True),
        ("FROM a\nCOPY \\\n    dist/ /tmp/wheels/\n", True),
        ("FROM a\nadd --chown=1000 \\\n    # the wheel\n    lens.whl \\\n    /tmp/\n", True),
        ("FROM a\n# COPY dist/ /tmp/wheels/\nCOPY a.yaml /app/\nRUN ls dist\n", False),
        ("FROM a\nRUN --mount=type=bind,source=dist,target=/tmp/wheels \\\n    pip install /tmp/wheels/*.whl\n", False),
        ("FROM a\nCOPY --from=gcr.io/distroless/python3 /app /app\n", False),
        ("FROM a\nCOPY config/distro.yaml /etc/\n", False),
        ("FROM a\nADD distutils-patches/ /tmp/\n", False),
        ("FROM a\nCOPY --from=builder dist/app.whl /tmp/\n", True),
    ],
)
def test_a_wheel_copy_is_seen_across_continued_lines(dockerfile: str, copies: bool) -> None:
    """``COPY \\`` with ``dist/`` on the next line bakes the wheel in as a one-line ``COPY dist/`` does."""
    assert _copies_a_wheel(dockerfile) is copies


def test_images_run_on_python_313() -> None:
    """The suite runs images on 3.13; 3.12 is only the install floor (#295)."""
    standalone = (ROOT / "Dockerfile.standalone").read_text()
    gpu = (ROOT / "Dockerfile.gpu-base").read_text()
    assert "FROM python:3.13-slim" in standalone
    assert "uv python install 3.13" in gpu
    assert "python3.12" not in gpu
    assert "python3.11" not in gpu


def _uv_python_install_uses_native_tls(dockerfile: str) -> bool:
    """True when each stage that runs ``uv python install`` set ``UV_NATIVE_TLS=true`` in an ``ENV`` before it."""
    native, installs = False, 0
    for instruction in _instructions(dockerfile):
        keyword, _, rest = instruction.partition(" ")
        if keyword.upper() == "FROM":
            native = False  # ENV does not cross into another stage
        elif keyword.upper() == "ENV":
            for value in re.findall(r"(?:^|\s)UV_NATIVE_TLS=(\S*)", rest):
                native = value.strip("\"'") == "true"
        elif keyword.upper() == "RUN" and "uv python install" in rest:
            installs += 1
            if not native:
                return False
    return installs > 0


def test_gpu_base_uses_native_tls_for_uv() -> None:
    """uv must use the cleaned system trust store instead of its bundled webpki roots."""
    assert _uv_python_install_uses_native_tls((ROOT / "Dockerfile.gpu-base").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("dockerfile", "native"),
    [
        ("FROM a\nENV UV_NATIVE_TLS=true\nRUN uv python install 3.13\n", True),
        ("FROM a\nENV A=1 \\\n    # why\n    UV_NATIVE_TLS=true\nRUN x \\\n && uv python install 3.13\n", True),
        ("FROM a\n# UV_NATIVE_TLS=true\nRUN uv python install 3.13\n", False),
        ("FROM a\nENV A=1 \\\n    # UV_NATIVE_TLS=true \\\n    B=2\nRUN uv python install 3.13\n", False),
        ("FROM a\nARG UV_NATIVE_TLS=true\nRUN uv python install 3.13\n", False),
        ("FROM a\nENV UV_NATIVE_TLS=true\nFROM b\nRUN uv python install 3.13\n", False),
        ("FROM a\nRUN uv python install 3.13\nENV UV_NATIVE_TLS=true\n", False),
        ("FROM a\nENV UV_NATIVE_TLS=true\n", False),
    ],
)
def test_native_tls_counts_only_as_an_env_of_the_same_stage(dockerfile: str, native: bool) -> None:
    """A comment, an ``ARG``, another stage's ``ENV`` or one after the install leaves uv on its bundled roots."""
    assert _uv_python_install_uses_native_tls(dockerfile) is native


def test_server_docs_distinguish_url_fetch_cap_from_upload_limit() -> None:
    """docs/server.md clarifies that /caption/url's 50 MB cap is separate from ARGUS_LENS_MAX_UPLOAD_MB."""
    text = (ROOT / "docs/server.md").read_text(encoding="utf-8")
    url_line = next(line for line in text.splitlines() if line.startswith("- `POST /caption/url`"))
    assert "url_fetch.MAX_BYTES" in url_line and "ARGUS_LENS_MAX_UPLOAD_MB" in url_line


def test_standalone_docker_example_uses_env_file_not_inline_token() -> None:
    """docs/docker.md supplies ARGUS_LENS_API_TOKEN via --env-file instead of inline -e."""
    text = (ROOT / "docs/docker.md").read_text(encoding="utf-8")
    snippet = next(block for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL) if "docker run" in block)
    assert "--env-file" in snippet
    assert "-e ARGUS_LENS_API_TOKEN=" not in snippet
    assert "docker inspect" in text


def test_the_published_image_installs_the_same_extras_as_the_compose_build() -> None:
    """release.yml publishes Dockerfile.standalone; it lacked [lineage], so the GHCR image could not record (#199)."""
    compose_build = _extras((ROOT / "Dockerfile").read_text(), r'"\$1\[([a-z,-]+)\]"')
    standalone = _extras((ROOT / "Dockerfile.standalone").read_text(), r"ARG EXTRAS=([a-z,-]+)")
    assert standalone == compose_build
    assert "lineage" in standalone
    assert "local-gpu" in standalone  # CPU onnxruntime ran WD14 on the CPU beside an idle GPU (ADR 0025)
    assert "local" not in standalone  # onnxruntime and onnxruntime-gpu ship the same import
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text()
    assert "EXTRAS=" not in release  # the release takes the default; overriding it would bypass this check


def test_local_gpu_brings_the_cuda_libraries_torch_does_not() -> None:
    """Without ``[cuda,cudnn]`` the standalone image lacked libcurand, and WD14 fell back to the CPU (ADR 0025)."""
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert any(req.startswith("onnxruntime-gpu[cuda,cudnn]") for req in extras["local-gpu"])


def test_env_example_warns_that_reads_are_unauthenticated_off_loopback() -> None:
    """Binding past localhost exposes GET /folders and the Immich reads; the example has to say so."""
    text = (ROOT / ".env.example").read_text()
    assert "GET /folders" in text
    assert "GET /immich/albums" in text
    assert "without a token" in text
    assert "network layer" in text


def test_docker_docs_distinguish_the_standalone_source_path_from_compose() -> None:
    """The standalone image mounts and defaults to /data; compose's default is /data/images."""
    assert "ENV LENS_SOURCE_PATH=/data\n" in (ROOT / "Dockerfile.standalone").read_text()
    doc = (ROOT / "docs/docker.md").read_text()
    assert "standalone image's default is `/data`" in doc
    assert "compose default `/data/images`" in doc


def test_server_docs_name_the_unauthenticated_reads_on_a_lan_bind() -> None:
    """GET /folders and GET /immich/albums stay open; the server doc says a LAN bind exposes them."""
    text = (ROOT / "docs/server.md").read_text()
    assert "GET /folders" in text and "GET /immich/albums" in text
    assert "without a token" in text


def test_admin_unload_adr_says_loopback_is_not_the_current_decision() -> None:
    """ADR 0016 is superseded: a loopback bind is not treated as proof the admin route is unreachable."""
    text = (ROOT / "docs/adr/0016-close-admin-unload-without-a-token-unless-bound-to-loopback.md").read_text()
    assert "Unsafe, and not the current decision" in text
    assert "ADR 0019" in text
    assert "status: superseded" in text


def test_env_example_sets_cortex_pg_url_once() -> None:
    """A second blank CORTEX_PG_URL wins in a dotenv file and hides the value set above it."""
    text = (ROOT / ".env.example").read_text()
    assert len(re.findall(r"(?m)^#? ?CORTEX_PG_URL=", text)) == 1


def test_env_example_says_the_broker_token_should_not_cross_a_lan_in_clear_text() -> None:
    """The example's broker URL is plain http; the token it carries needs https or a trusted hop."""
    text = (ROOT / ".env.example").read_text()
    assert "ARGUS_PLAIN_HTTP_KEY_HOSTS" in text
    assert "clear text" in text


def test_ci_workflow_defaults_to_a_read_only_token() -> None:
    """The workflow token starts at contents: read; a job asks for more only when it writes."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert workflow["permissions"] == {"contents": "read"}


def test_gpu_sharing_docs_separate_the_fallback_default_from_the_coordinator_default() -> None:
    """Docker does not pass ARGUS_GPU_BROKER_FALLBACK from .env, so the container keeps lease."""
    text = (ROOT / "docs/gpu-sharing.md").read_text()
    assert "fallback default `lease`" in text
    assert "coordinator default `none`" in text


def test_immich_example_names_the_tagger_only_description() -> None:
    """The library example writes training_prose; a tagger-only backend must use identity instead."""
    text = (ROOT / "docs/immich.md").read_text()
    assert "tagger-only" in text
    assert "use identity instead" in text


def test_immich_example_rechecks_asset_state_before_writing() -> None:
    """The Python example re-checks asset_state after captioning and before sink.write, matching refresh mode."""
    text = (ROOT / "docs/immich.md").read_text(encoding="utf-8")
    match = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    assert match is not None
    snippet = match.group(1)
    caption_at = snippet.index("engine.caption(")
    write_at = snippet.index("sink.write(")
    assert snippet.index("source.asset_state(ref)") < caption_at
    assert "source.asset_state(ref)" in snippet[caption_at:write_at]


def test_compose_publishes_on_loopback_unless_told_otherwise() -> None:
    """The port is published on 127.0.0.1 by default; LENS_BIND_ADDRESS opts into the LAN."""
    ports = _service("docker-compose.yaml")["ports"]
    assert ports == ["${LENS_BIND_ADDRESS:-127.0.0.1}:${ARGUS_PORT:-8080}:8080"]


def test_compose_passes_the_wd14_digests_an_unpinned_repo_needs() -> None:
    """A WD14_MODEL_REPO outside the pinned set is refused without WD14_MODEL_SHA256 and WD14_TAGS_SHA256, which
    .env.example and docs/docker.md say to set: compose must hand them to the container, as it does the repo."""
    keys = _compose_env_keys({"services": {"argus-lens": _service("docker-compose.yaml")}})
    assert {"ARGUS_LENS_WD14_MODEL_REPO", "ARGUS_LENS_WD14_MODEL_SHA256", "ARGUS_LENS_WD14_TAGS_SHA256"} <= keys


@pytest.mark.parametrize("name", ["docker-compose.yaml", ".env.example", "docs/gpu-sharing.md"])
def test_the_gpu_lock_directory_is_never_set_up_world_writable(name: str) -> None:
    """The setup steps create /run/argus-gpu for the argus group (2770) by tmpfiles.d, never world-writable (ADR-0014)."""
    text = (ROOT / name).read_text()
    offending = world_writable_setup(text)
    assert offending is None, f"{name} still says to create it world-writable: {offending}"
    assert "d /run/argus-gpu 2770 root argus -" in text


@pytest.mark.parametrize(
    "snippet",
    [
        "install -d -m 1777 /run/argus-gpu",
        "install -d -m 0777 /run/argus-gpu",
        "install -d -m 777 /run/argus-gpu",
        "install -d -m1777 /run/argus-gpu",
        "install -dm1777 /run/argus-gpu",
        "install -d -m=1777 /run/argus-gpu",
        "install -d -m 01777 /run/argus-gpu",
        "install -d -g lens-members -m 1777 /run/argus-gpu",  # the "-m" inside a name is not the mode option
        "install -d --mode=1777 /run/argus-gpu",
        "sudo install -d -m 1777 /tmp/argus-gpu",
        "mkdir -m 1777 /run/argus-gpu",
        "mkdir -p --mode=0777 /run/argus-gpu",
        "chmod 1777 /run/argus-gpu",
        "chmod 0777 /run/argus-gpu",
        "chmod 777 /run/argus-gpu",
        "chmod -R 666 /run/argus-gpu",
        "chmod 0o666 /run/argus-gpu/argus-gpu.lock",
        "chmod a+rw /run/argus-gpu/argus-gpu.lock",
        "chmod o+w /run/argus-gpu",
        "chmod 707 /run/argus-gpu",
    ],
)
def test_world_writable_setup_spellings_are_caught(snippet: str) -> None:
    """Other spellings of 1777, and any mode with the other-write bit, are the same violation."""
    assert world_writable_setup(snippet), snippet


@pytest.mark.parametrize(
    "snippet",
    [
        "chmod -- 1777 /run/argus-gpu",
        "chmod -R -- 0777 /run/argus-gpu",
        "sudo chmod -- 666 /run/argus-gpu && ls /run",
    ],
)
def test_a_chmod_mode_after_the_end_of_options_marker_is_caught(snippet: str) -> None:
    """``--`` ends chmod's options and the next token is the mode, so a hardened script's spelling is the same
    violation (pack c5d53bbc59)."""
    assert world_writable_setup(snippet), snippet


@pytest.mark.parametrize(
    "snippet",
    [
        "chmod -- 2770 /run/argus-gpu",
        "chmod -R -- 755 /run/argus-gpu",
        "chmod -- -w /run/argus-gpu/1777",
        "chmod -- /run/argus-gpu 1777",
    ],
)
def test_a_group_only_or_symbolic_mode_after_the_marker_is_not_flagged(snippet: str) -> None:
    """After ``--`` only the next token is the mode: a group-only or symbolic one is no violation, and a later
    token that looks octal is a path (pack c5d53bbc59)."""
    assert world_writable_setup(snippet) is None


@pytest.mark.parametrize(
    "snippet",
    [
        "d /run/argus-gpu 2770 root argus -",
        "install -d -m 2770 /run/argus-gpu",
        "chmod 2770 /run/argus-gpu",
        "chmod g+w /run/argus-gpu",
        "chmod o-w /run/argus-gpu",
        "chmod 755 /run/argus-gpu",
        "chmod 640 /run/argus-gpu/argus-gpu.lock",
        "A world-writable directory (the old `/tmp/argus-gpu`, mode `1777`) is refused",
        "Not 1777: in a world-writable directory any local account could plant the lock",
    ],
)
def test_group_only_modes_and_prose_are_not_flagged_world_writable(snippet: str) -> None:
    """2770 and a prose mention of 1777 are not a world-writable setup command."""
    assert world_writable_setup(snippet) is None


@pytest.mark.parametrize(
    "snippet",
    [
        "chmod a+w,o-w /run/argus-gpu",
        "chmod o+w,o=r /run/argus-gpu",
        "chmod a+rw,o-w /run/argus-gpu",
        "chmod o+w,o-w /run/argus-gpu",
        "chmod a=w,o-w /run/argus-gpu",
        "chmod +w,o-w /run/argus-gpu",
        "chmod =rw,o=r /run/argus-gpu",
        "chmod a+w,o=rx /run/argus-gpu",
        "install -d -m a+w,o-w /run/argus-gpu",
        "mkdir -m o+w,o=r /run/argus-gpu",
    ],
)
def test_symbolic_revocation_does_not_leave_other_write(snippet: str) -> None:
    """A clause that mentions w is not world-writable once a later clause clears other-write.

    ``+`` sets, ``-`` clears, ``=`` replaces, left to right. ``a+w,o-w`` and ``o+w,o=r``
    do not grant other-write, so a safe lock-dir mode must not be flagged (pack 5026f98c9e).
    """
    assert world_writable_setup(snippet) is None


@pytest.mark.parametrize(
    "snippet",
    [
        "chmod o-w,o+w /run/argus-gpu",
        "chmod a-w,o+w /run/argus-gpu",
        "chmod o=r,o+w /run/argus-gpu",
        "chmod a=rx,o=w /run/argus-gpu",
        "chmod u+w,o+w /run/argus-gpu",
    ],
)
def test_a_later_symbolic_clause_that_sets_other_write_is_caught(snippet: str) -> None:
    """Revocation is not a blanket pass: a later clause can still set the other-write bit."""
    assert world_writable_setup(snippet), snippet


@pytest.mark.parametrize(
    "snippet",
    [
        "chmod -x,o+w /run/argus-gpu",
        "chmod -R -rwx,o+w /run/argus-gpu",
        "chmod u=,o+w /run/argus-gpu",
        "chmod go=,a+w /run/argus-gpu",
    ],
)
def test_a_mode_that_starts_by_removing_or_clearing_bits_is_still_read(snippet: str) -> None:
    """``-x,o+w`` is chmod's mode, not an option, and ``u=`` is a clause: neither may hide a later ``o+w``
    (packs 7ece661929 and c30093e66c)."""
    assert world_writable_setup(snippet), snippet


@pytest.mark.parametrize(
    "snippet",
    [
        "chmod -w /run/argus-gpu",
        "chmod -w 777",  # the mode is -w; 777 is a file
        "chmod -R -rwx /run/argus-gpu",
        "chmod go-w /run/argus-gpu",
        "chmod a-w /run/argus-gpu",
        "chmod u= /run/argus-gpu",
        "chmod a+w,o= /run/argus-gpu",
        "install -d -m a+w,o= /run/argus-gpu",
        "install -d -m a-w /run/argus-gpu",
    ],
)
def test_removing_or_clearing_bits_is_not_world_writable(snippet: str) -> None:
    """``-w`` and ``o=`` take write away, before a path that looks octal too (packs 7ece661929 and c30093e66c)."""
    assert world_writable_setup(snippet) is None


@pytest.mark.parametrize(
    ("rest", "mode"),
    [
        (" -w /run/argus-gpu", "-w"),
        (" -Rv --changes -rwx /run/argus-gpu", "-rwx"),
        (" -R -v -f -c 2770 /run/argus-gpu", "2770"),
        (" u= /run/argus-gpu", "u="),
        (' "" /run/argus-gpu', None),
        (" ,;: 1777", None),
    ],
)
def test_chmod_mode_is_the_first_token_that_is_no_option(rest: str, mode: str | None) -> None:
    """A token of punctuation alone is no mode: it used to come back as ``""`` (pack fdd24eed17)."""
    assert _chmod_mode(rest) == mode


def test_the_gpu_lock_directory_defaults_to_run() -> None:
    """Compose and .env.example name /run/argus-gpu, the directory argus-cortex keeps the lock in (ADR-0014)."""
    volumes = _service("docker-compose.yaml")["volumes"]
    assert "${ARGUS_GPU_LOCK_DIR:-/run/argus-gpu}:/run/argus-gpu" in volumes
    assert re.search(r"^# ARGUS_GPU_LOCK_DIR=/run/argus-gpu$", (ROOT / ".env.example").read_text(), re.M)


def test_changelog_superseded_notes_do_not_quote_a_world_writable_gpu_lock() -> None:
    """Copying the 0.18.0 or 0.11.0 note must not recreate a 1777 directory or a 0666 lock.

    Those notes are historical, but a backtick command is what an operator pastes. Each one says do not
    use a world-writable lock and names ``/run/argus-gpu`` ``root:argus`` ``2770`` beside that warning.
    """
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert world_writable_setup(text) is None
    assert not re.search(r"\b(?:0o)?0?666\b", text)

    def section(heading: str) -> str:
        start = text.index(heading)
        rest = text[start + len(heading) :]
        nxt = rest.find("\n## [")
        return rest if nxt == -1 else rest[:nxt]

    for heading in ("## [0.18.0]", "## [0.11.0]"):
        note = section(heading)
        assert "Do not use" in note, heading
        assert "/run/argus-gpu" in note, heading
        assert "root:argus" in note, heading
        assert "2770" in note, heading
        assert "d /run/argus-gpu 2770 root argus -" in note, heading
