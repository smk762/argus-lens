"""The deployment files follow the suite-settings rollout (#178, argus-cortex ADR-0009)."""

from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent
LEGACY_GPU_VARS = ("ARGUS_GPU_COORDINATOR", "ARGUS_GPU_BROKER_FALLBACK", "ARGUS_GPU_TENANT_MANIFEST")


def _service(name: str) -> dict:
    """Return the argus-lens service from a compose file."""
    return yaml.safe_load((ROOT / name).read_text())["services"]["argus-lens"]


def test_compose_mounts_the_suite_directory_read_only_with_its_group() -> None:
    """The directory /etc/argus is mounted, not the file, and gid 8120 can read the mode-640 file."""
    from argus_cortex.settings import SUITE_GID

    service = _service("docker-compose.yaml")
    assert "/etc/argus:/etc/argus:ro" in service["volumes"]
    # The target, whatever the mode: "/etc/argus/suite.env:/etc/argus/suite.env:ro" pins the file's inode too.
    assert not any(str(v).split(":")[1:2] == ["/etc/argus/suite.env"] for v in service["volumes"])
    assert service["group_add"] == [str(SUITE_GID)]


def test_compose_suite_overlay_repeats_only_the_mount() -> None:
    """The kept overlay mounts the same directory and adds no group (compose refuses a repeated group_add item)."""
    service = _service("compose.suite.yaml")
    assert service["volumes"] == ["/etc/argus:/etc/argus:ro"]
    assert "group_add" not in service


@pytest.mark.parametrize("name", ["docker-compose.yaml", ".env.example"])
def test_legacy_gpu_variables_are_not_set(name: str) -> None:
    """The broker URL selects the coordinator (cortex 0.15+); lens's files don't carry the old knobs."""
    text = (ROOT / name).read_text()
    for var in LEGACY_GPU_VARS:
        assert f"{var}=" not in text, f"{name} still sets {var}"
