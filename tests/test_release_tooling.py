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


def test_release_tag_classifies_prereleases_like_github_release() -> None:
    """release-tag and github-release share one pattern, so the image and the GitHub Release agree."""
    text = (ROOT / ".github/workflows/release.yml").read_text()
    image = _PRERELEASE_CASE.search(text)
    assert image, "release-tag sets no prerelease output"
    assert f'case "$tag" in {image.group(1)}) prerelease="--prerelease"' in text


def _make(*args: str) -> subprocess.CompletedProcess[str]:
    """``make -n`` (print, run nothing) in the repo, with the network variables cleared from the environment."""
    env = {k: v for k, v in os.environ.items() if k not in {"SUPABASE_NETWORK", "SUPABASE_PUBLISH_ALL"}}
    return subprocess.run(["make", "-n", *args], cwd=ROOT, env=env, capture_output=True, text=True, check=False)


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
    assert _make(target, "SUPABASE_PUBLISH_ALL=1").returncode == 0
    assert _make(target, "SUPABASE_PUBLISH_ALL=0").returncode != 0
