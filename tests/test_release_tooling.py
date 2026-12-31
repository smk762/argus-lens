"""The release workflow and the local-stack Makefile targets keep their safe defaults."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent

_PRERELEASE_CASE = re.compile(r"case \"\$GITHUB_REF_NAME\" in (\S+)\) prerelease=true")
_GITHUB_RELEASE_CASE = re.compile(r"case \"\$tag\" in (\S+)\) prerelease=\"--prerelease\"")


def _release() -> dict:
    """The parsed release workflow."""
    return yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())


def _image_tags() -> list[str]:
    """The publish-image job's metadata-action tag rules, one per line."""
    steps = _release()["jobs"]["publish-image"]["steps"]
    meta = next(step for step in steps if step.get("id") == "meta")
    return [line.strip() for line in meta["with"]["tags"].splitlines() if line.strip()]


def test_a_prerelease_tag_moves_neither_latest_nor_major_minor() -> None:
    """A pushed pre-release tag (v1.3.0rc1) publishes only its exact version: `latest` and `1.3` are enabled only
    when release-tag classifies the tag as final (pack db3accd2f1)."""
    tags = _image_tags()
    floating = [t for t in tags if "value=latest" in t or "{{major}}.{{minor}}" in t]
    assert len(floating) == 2, tags
    for rule in floating:
        assert "enable=${{ needs.release-tag.outputs.prerelease != 'true' }}" in rule, rule
    step = _release()["jobs"]["release-tag"]
    assert step["outputs"]["prerelease"] == "${{ steps.tag.outputs.prerelease }}"


def _job_prerelease_patterns(job: str, case: re.Pattern[str]) -> list[str]:
    """Every prerelease ``case`` pattern in the ``run`` scripts of one release.yml job."""
    steps = _release()["jobs"][job]["steps"]
    return [m.group(1) for step in steps for m in case.finditer(step.get("run", ""))]


def test_release_tag_classifies_prereleases_like_github_release() -> None:
    """release-tag and github-release share one pattern, so the image and the GitHub Release agree (pack
    c8927fcf90): each job is read on its own, and every case statement in either must use the same pattern."""
    image = _job_prerelease_patterns("release-tag", _PRERELEASE_CASE)
    release = _job_prerelease_patterns("github-release", _GITHUB_RELEASE_CASE)
    assert image, "release-tag sets no prerelease output"
    assert release, "github-release does not classify pre-releases"
    assert set(image) | set(release) == {image[0]}, (image, release)
    text = (ROOT / ".github/workflows/release.yml").read_text()
    assert len(_PRERELEASE_CASE.findall(text)) == len(image)  # no divergent copy in another job
    assert len(_GITHUB_RELEASE_CASE.findall(text)) == len(release)


# The network variables, and an outer make's (under `make check` the nested one would print its directory).
_NETWORK_VARS = {
    "SUPABASE_NETWORK",
    "SUPABASE_PUBLISH_ALL",
    "SUPABASE_PUBLISH_ALL_ACK",
    "GNUMAKEFLAGS",  # make reads it like MAKEFLAGS, and a variable override in it would answer the publish guard
    "MAKEFLAGS",
    "MAKELEVEL",
    "MFLAGS",
}


def _make(
    *args: str,
    dry_run: bool = True,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """``make`` in the repo (``-n`` unless ``dry_run`` is false), network and outer-make variables cleared."""
    env = {k: v for k, v in os.environ.items() if k not in _NETWORK_VARS}
    if extra_env:
        env.update(extra_env)
    cmd = ["make", *(["-n"] if dry_run else []), *args]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("name", ["GNUMAKEFLAGS", "MAKEFLAGS", "MFLAGS"])
def test_make_helper_drops_an_outer_makes_flags(monkeypatch, name: str) -> None:
    """Flags the caller's environment carries for make never reach the make under test (pack 054be1dafe)."""
    monkeypatch.setenv(name, "-w")
    monkeypatch.setenv("MAKELEVEL", "1")
    ran = _make("help")
    assert ran.returncode == 0, ran.stderr
    assert "Entering directory" not in ran.stdout + ran.stderr


def test_smoke_target_cleans_up_temp_venv_on_failure() -> None:
    """The smoke target uses a shell EXIT trap so a failed install or import check cannot leak the temp venv."""
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    start = text.index("\nsmoke:")
    recipe = text[start:].split("\n\n", 1)[0]
    assert "$(eval TMPVENV" not in recipe
    assert "trap 'rm -rf" in recipe and "EXIT" in recipe


def test_ci_workflow_checks_branch_rules() -> None:
    """CI invokes the pinned argus-ci branch-rules reusable workflow."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    uses = workflow["jobs"]["branch-rules"]["uses"]
    prefix = "smk762/argus-ci/.github/workflows/branch-rules.yml@"
    assert uses.startswith(prefix), uses
    assert re.fullmatch(r"[0-9a-f]{40}", uses.removeprefix(prefix)), uses


# A publish command, not the bare word "supabase": the target name contains it, and make echoes recipe
# lines, so that substring both false-fails on a banner and misses a docker command (pack 412f719d50).
_PUBLISH_INVOCATION = re.compile(
    r"(?m)^[ \t]*(?:(?:sudo|command|exec)[ \t]+)*"
    r"(?:docker-compose|docker|podman-compose|podman|compose)(?:[ \t]|$)"
    r"|(?:&&|\|\||;|\|)[ \t]*(?:(?:sudo|command|exec)[ \t]+)*"
    r"(?:docker-compose|docker|podman-compose|podman|compose)\b"
    r"|npx[ \t]+-y[ \t]+supabase@"
)


def _publish_invocation(stdout: str) -> str | None:
    """The docker/compose or supabase-CLI invocation echoed in ``stdout``, if any."""
    found = _PUBLISH_INVOCATION.search(stdout)
    return found.group(0) if found else None


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("target", ["supabase-start", "supabase-start-mcp", "supabase-reset"])
def test_supabase_targets_refuse_to_publish_on_every_interface_by_default(target: str) -> None:
    """Without SUPABASE_NETWORK the stack would publish the stock postgres login on 0.0.0.0: the target stops
    before running anything, unless SUPABASE_PUBLISH_ALL=1 asks for it (pack 15d381e29b)."""
    refused = _make(target)
    assert refused.returncode != 0
    assert "SUPABASE_NETWORK is unset" in refused.stderr
    assert _publish_invocation(refused.stdout) is None, refused.stdout
    pinned = _make(target, "SUPABASE_NETWORK=lens-local")
    assert pinned.returncode == 0, pinned.stderr
    assert "--network-id lens-local" in pinned.stdout
    # The opt-in runs the same supabase command, with no network pin (pack c158e4972d).
    published = _make(target, "SUPABASE_PUBLISH_ALL=1", "SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan")
    assert published.returncode == 0, published.stderr
    command = pinned.stdout.replace(" --network-id lens-local", "").strip()
    assert command.startswith("npx -y supabase@")
    assert published.stdout.strip() == command
    # 0 is not the opt-in. With the ACK set and no network, the refusal must name that gate: the unset-network
    # error is what a missing PUBLISH_ALL already hits, so it cannot see a 0 treated as truthy.
    refused_zero = _make(target, "SUPABASE_PUBLISH_ALL=0", "SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan")
    assert refused_zero.returncode != 0
    assert "SUPABASE_PUBLISH_ALL=0 is not the opt-in" in refused_zero.stderr
    assert "supabase" not in refused_zero.stdout
    bare = _make(target, "SUPABASE_PUBLISH_ALL=1")
    assert bare.returncode != 0
    assert "SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan" in bare.stderr


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("target", ["supabase-start", "supabase-start-mcp", "supabase-reset"])
def test_publish_all_needs_a_named_acknowledgement_and_warns(target: str) -> None:
    """SUPABASE_PUBLISH_ALL=1 alone is refused: it takes SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan too, and
    then warns that the secret key and the stock postgres login are reachable (pack 750e410b87)."""
    bare = _make(target, "SUPABASE_PUBLISH_ALL=1")
    assert bare.returncode != 0
    assert "SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan" in bare.stderr
    assert _publish_invocation(bare.stdout) is None, bare.stdout
    wrong = _make(target, "SUPABASE_PUBLISH_ALL=1", "SUPABASE_PUBLISH_ALL_ACK=1")
    assert wrong.returncode != 0
    acked = _make(target, "SUPABASE_PUBLISH_ALL=1", "SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan")
    assert acked.returncode == 0, acked.stderr
    assert "WARNING" in acked.stderr
    assert "secret (service-role) key" in acked.stderr
    assert "stock postgres login" in acked.stderr
    pinned = _make(target, "SUPABASE_NETWORK=lens-local")
    assert pinned.returncode == 0, pinned.stderr
    assert "WARNING" not in pinned.stderr


def test_publish_invocation_marker_ignores_the_target_name_and_catches_docker() -> None:
    """A refusal signal is a docker/compose or CLI invocation, not the bare substring ``supabase``.

    The target name contains ``supabase``, so an echoed banner fails ``"supabase" not in stdout`` even
    though nothing ran, and a docker command that never says ``supabase`` would pass that check
    (pack 412f719d50).
    """
    banner = "make: nothing to be done for 'supabase-start'.\n"
    assert _publish_invocation(banner) is None
    assert "supabase" in banner  # the old substring check false-fails on the target name
    assert _publish_invocation("See the comment above supabase-start\n") is None
    assert _publish_invocation("/home/docker/argus-lens\n") is None
    docker = "docker compose up -d\n"
    assert _publish_invocation(docker) is not None
    assert "supabase" not in docker  # the old substring check false-passes on this command
    assert _publish_invocation("docker-compose up\n") is not None
    assert _publish_invocation("cd stack && docker compose up\n") is not None
    assert _publish_invocation("npx -y supabase@3.4.0 start -x imgproxy\n") is not None


def _logging_shell(directory: Path, log: Path) -> Path:
    """A ``SHELL`` that records the recipe it was given and exits 0, executing nothing.

    Make runs ``$(SHELL) -c <recipe>`` and does not take ``SHELL`` from the environment, so the
    logger is passed on the command line. A ``PATH`` stub is not enough: the runner's ``npx`` can
    be resolved first and then try to start the real stack (pack 412f719d50).
    """
    script = directory / "sh"
    script.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{log}'\nexit 0\n")
    script.chmod(0o755)
    return script


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("target", ["supabase-start", "supabase-start-mcp", "supabase-reset"])
def test_supabase_refusal_does_not_invoke_docker(tmp_path: Path, target: str) -> None:
    """A refused target never executes docker, compose, or the supabase CLI (pack 412f719d50).

    ``make -n`` never runs a command, so a dry-run stdout check cannot prove docker was not invoked.
    Run the target for real with a logging ``SHELL``: the guard must stop before that shell starts.
    """
    log = tmp_path / "invoked.log"
    shell = _logging_shell(tmp_path, log)
    allowed = _make(target, "SUPABASE_NETWORK=lens-local", f"SHELL={shell}", dry_run=False)
    assert allowed.returncode == 0, allowed.stderr
    recorded = log.read_text()
    assert "npx" in recorded and "supabase@" in recorded, recorded  # the logger really sees the recipe
    log.unlink()
    refused = _make(target, f"SHELL={shell}", dry_run=False)
    assert refused.returncode != 0
    assert "SUPABASE_NETWORK is unset" in refused.stderr
    assert not log.exists()


def _fake_supabase(tmp_path: Path, *lines: str) -> str:
    """A stand-in for the supabase CLI whose ``status -o env`` prints ``lines``."""
    script = tmp_path / "supabase"
    script.write_text("#!/bin/sh\n" + "".join(f"echo '{line}'\n" for line in lines))
    script.chmod(0o755)
    return str(script)


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize(
    ("target", "needed"),
    [
        ("test-supabase", ["API_URL", "SECRET_KEY", "ANON_KEY", "DB_URL"]),
        ("eval-agent-check", ["MCP_URL"]),
    ],
)
def test_stack_targets_stop_when_supabase_status_fails(tmp_path: Path, target: str, needed: list[str]) -> None:
    """A failed ``supabase status``, or one missing a variable, stops the recipe with a clear error instead of
    running the tests or scripts against empty connection variables (pack 88ed92a910)."""
    uv = "UV=echo RAN"  # stands in for uv: its output shows whether the recipe got that far
    down = _make(target, "SUPABASE=false", uv, dry_run=False)
    assert down.returncode != 0
    assert "'supabase status' failed" in down.stderr
    assert "RAN" not in down.stdout
    partial = _fake_supabase(tmp_path, *(f'{name}="x"' for name in needed[:-1]))
    missing = _make(target, f"SUPABASE={partial}", uv, dry_run=False)
    assert missing.returncode != 0
    assert f"reported no {needed[-1]}" in missing.stderr
    assert "RAN" not in missing.stdout
    full = _fake_supabase(tmp_path, *(f'{name}="x"' for name in needed))
    up = _make(target, f"SUPABASE={full}", uv, dry_run=False)
    assert up.returncode == 0, up.stderr
    assert "RAN" in up.stdout


def _changelog_entries(version: str, group: str) -> list[str]:
    """The bullets under one ``### group`` of one ``## [version]`` section, each on a single line."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    section = re.search(rf"^## \[{re.escape(version)}\].*?\n(.*?)(?=^## \[|\Z)", text, re.M | re.S)
    assert section, version
    body = re.search(rf"^### {re.escape(group)}\r?\n(.*?)(?=^### |\Z)", section.group(1), re.M | re.S)
    assert body, f"{version}: missing ### {group}"
    return [" ".join(entry.split()) for entry in re.split(r"^- ", body.group(1), flags=re.M)[1:]]


def test_changelog_entries_fails_on_missing_group_header() -> None:
    """A misspelled or absent ``### group`` header raises instead of returning an empty list silently."""
    with pytest.raises(AssertionError, match="missing ### NoSuchGroup"):
        _changelog_entries("0.20.0", "NoSuchGroup")


def test_the_0_20_0_verifier_key_leak_is_filed_under_security_with_rotation_advice() -> None:
    """0.20.0 sent the openai-compat key to any ``--verifier-url`` host. release.yml publishes a version's section as
    its release notes, so the leak must not read there as an ordinary change (pack 23b9a09c3d)."""
    key = "ARGUS_LENS_OPENAI_COMPAT_API_KEY"
    assert not [e for e in _changelog_entries("0.20.0", "Changed") if key in e]
    leaks = [e for e in _changelog_entries("0.20.0", "Security") if key in e]
    assert len(leaks) == 1, leaks
    assert "--verifier-url" in leaks[0]
    assert "rotate the key" in leaks[0]
