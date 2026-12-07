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
    "MAKEFLAGS",
    "MAKELEVEL",
    "MFLAGS",
}


def _make(*args: str, dry_run: bool = True) -> subprocess.CompletedProcess[str]:
    """``make -n`` (print, run nothing) in the repo, with the network and outer-make variables cleared."""
    env = {k: v for k, v in os.environ.items() if k not in _NETWORK_VARS}
    cmd = ["make", *(["-n"] if dry_run else []), *args]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("target", ["supabase-start", "supabase-start-mcp", "supabase-reset"])
def test_supabase_targets_refuse_to_publish_on_every_interface_by_default(target: str) -> None:
    """Without SUPABASE_NETWORK the stack would publish the stock postgres login on 0.0.0.0: the target stops
    before running anything, unless SUPABASE_PUBLISH_ALL=1 asks for it (pack 15d381e29b)."""
    refused = _make(target)
    assert refused.returncode != 0
    assert "SUPABASE_NETWORK is unset" in refused.stderr
    assert "supabase" not in refused.stdout  # nothing would have run
    pinned = _make(target, "SUPABASE_NETWORK=lens-local")
    assert pinned.returncode == 0, pinned.stderr
    assert "--network-id lens-local" in pinned.stdout
    # The opt-in runs the same supabase command, with no network pin (pack c158e4972d).
    published = _make(target, "SUPABASE_PUBLISH_ALL=1", "SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan")
    assert published.returncode == 0, published.stderr
    command = pinned.stdout.replace(" --network-id lens-local", "").strip()
    assert command.startswith("npx -y supabase@")
    assert published.stdout.strip() == command
    assert _make(target, "SUPABASE_PUBLISH_ALL=0").returncode != 0


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("target", ["supabase-start", "supabase-start-mcp", "supabase-reset"])
def test_publish_all_needs_a_named_acknowledgement_and_warns(target: str) -> None:
    """SUPABASE_PUBLISH_ALL=1 alone is refused: it takes SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan too, and
    then warns that the secret key and the stock postgres login are reachable (pack 750e410b87)."""
    bare = _make(target, "SUPABASE_PUBLISH_ALL=1")
    assert bare.returncode != 0
    assert "SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan" in bare.stderr
    assert "supabase" not in bare.stdout
    wrong = _make(target, "SUPABASE_PUBLISH_ALL=1", "SUPABASE_PUBLISH_ALL_ACK=1")
    assert wrong.returncode != 0
    acked = _make(target, "SUPABASE_PUBLISH_ALL=1", "SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan")
    assert acked.returncode == 0, acked.stderr
    assert "WARNING" in acked.stderr
    assert "secret (service-role) key" in acked.stderr
    assert "stock postgres login" in acked.stderr
    pinned = _make(target, "SUPABASE_NETWORK=lens-local")
    assert "WARNING" not in pinned.stderr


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
