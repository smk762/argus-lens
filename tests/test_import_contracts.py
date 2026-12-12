"""The import-linter file stays aligned with the package layout.

``lint-imports`` itself runs in ``.github/workflows/import-contracts.yml``.
This module checks the part that does not need the tool: every library module
is on the entry-points contract, the sibling-package contract still has an
empty baseline, and the connector layers name the modules that exist.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "argus_lens"
CONTRACT_PATH = ROOT / ".importlinter"

# cli and server are the entry points. __main__ may import them too, when it exists.
ENTRY_POINTS = {"cli", "server", "__main__"}
# hatch-vcs writes this at build time; it is gitignored and is not a library module.
GENERATED = {"_version"}


def _sections(text: str) -> dict[str, list[str]]:
    """Non-comment lines of each INI section, in order."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections[current] = []
            continue
        if current is None:
            raise AssertionError(f"line outside a section: {line}")
        sections[current].append(line)
    return sections


def _values(lines: list[str], key: str) -> list[str]:
    """The value of ``key`` plus any following continuation lines."""
    values: list[str] = []
    capturing = False
    for line in lines:
        if line.startswith(f"{key} ") or line.startswith(f"{key}="):
            capturing = True
            rest = line.split("=", 1)[1].strip()
            if rest:
                values.append(rest)
            continue
        if capturing:
            if "=" in line:
                break
            values.append(line)
    return values


def _top_level_modules() -> set[str]:
    """Importable top-level modules under ``src/argus_lens``, as dotted names."""
    names: set[str] = set()
    for path in PKG.iterdir():
        if path.name.startswith(".") or path.name == "__pycache__":
            continue
        if path.is_dir() and (path / "__init__.py").is_file():
            stem = path.name
        elif path.suffix == ".py":
            stem = path.stem
        else:
            continue
        if stem in GENERATED or stem == "__init__":
            continue
        names.add(f"argus_lens.{stem}")
    return names


def test_contract_file_parses_and_names_the_three_boundaries() -> None:
    """The file keeps the three contracts, external packages, and an empty baseline."""
    sections = _sections(CONTRACT_PATH.read_text(encoding="utf-8"))
    root = sections["importlinter"]
    assert "root_package = argus_lens" in root
    assert "include_external_packages = True" in root
    assert "importlinter:contract:entrypoints-on-top" in sections
    assert "importlinter:contract:no-sibling-argus-packages" in sections
    assert "importlinter:contract:connectors-layers" in sections
    flat = "\n".join(line for lines in sections.values() for line in lines)
    assert "ignore_imports" not in flat


def test_entrypoints_contract_lists_every_library_module() -> None:
    """A new top-level module is added to the contract, or it could import cli or server unnoticed."""
    sections = _sections(CONTRACT_PATH.read_text(encoding="utf-8"))
    listed = set(_values(sections["importlinter:contract:entrypoints-on-top"], "source_modules"))
    library = {name for name in _top_level_modules() if name.rsplit(".", 1)[-1] not in ENTRY_POINTS}
    assert listed == library
    forbidden = _values(sections["importlinter:contract:entrypoints-on-top"], "forbidden_modules")
    assert forbidden == ["argus_lens.cli", "argus_lens.server"]


def test_sibling_contract_forbids_retina_and_puppet_and_allows_cortex() -> None:
    """Retina and puppet stay on the forbidden list; argus_cortex is the shared library and is not."""
    sections = _sections(CONTRACT_PATH.read_text(encoding="utf-8"))
    lines = sections["importlinter:contract:no-sibling-argus-packages"]
    forbidden = set(_values(lines, "forbidden_modules"))
    assert "argus_retina" in forbidden
    assert "argus_puppet" in forbidden
    assert "argus_cortex" not in forbidden
    assert _values(lines, "source_modules") == ["argus_lens"]


def test_connector_layers_match_the_package() -> None:
    """filesystem, immich and xmp are one independent layer over base, and each module exists."""
    sections = _sections(CONTRACT_PATH.read_text(encoding="utf-8"))
    layers = _values(sections["importlinter:contract:connectors-layers"], "layers")
    assert layers == [
        "argus_lens.connectors.filesystem | argus_lens.connectors.immich | argus_lens.connectors.xmp",
        "argus_lens.connectors.base",
    ]
    for module in ("filesystem", "immich", "xmp", "base"):
        assert (PKG / "connectors" / f"{module}.py").is_file()
