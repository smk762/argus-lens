"""Read the agent-query eval's committed fixture (#161): 200 public-domain photos and their lens captions.

``fixture/`` is written by ``caption_fixture.py``. Everything here is plain Python over those files, with no
database: the loader writes it to the stack, and the task ground truth is computed from it.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FIXTURE = Path(__file__).parent / "fixture"


@dataclass(frozen=True)
class Fixture:
    """The fixture as lists of row dicts, one list per dataset table, plus the photo records."""

    photos: list[dict[str, Any]]
    asset: list[dict[str, Any]]
    caption: list[dict[str, Any]]
    caption_variant: list[dict[str, Any]]
    caption_fragment: list[dict[str, Any]]
    caption_embedding: list[dict[str, Any]]  # asset_sha256, version, model, embedding (a list of floats)
    grouped: list[dict[str, list[dict[str, Any]]]]  # the same rows, one entry per caption, in file order


def read_npy(path: Path) -> list[list[float]]:
    """A 2-D little-endian float32 ``.npy`` array as lists of floats. Avoids needing numpy to load the fixture."""
    data = path.read_bytes()
    if data[:6] != b"\x93NUMPY":
        raise ValueError(f"Not a .npy file: {path}")
    header_len = struct.unpack("<H", data[8:10])[0]
    header = data[10 : 10 + header_len].decode("latin-1")
    if "'<f4'" not in header or "'fortran_order': False" not in header:
        raise ValueError(f"Expected C-order float32 in {path}: {header.strip()}")
    rows, columns = (int(part) for part in header.split("(")[1].split(")")[0].split(",")[:2])
    values = struct.unpack(f"<{rows * columns}f", data[10 + header_len :])
    return [list(values[row * columns : (row + 1) * columns]) for row in range(rows)]


def load(directory: Path = FIXTURE) -> Fixture:
    """Read the fixture in *directory*."""
    # Split on "\n" only: JSONL's row separator. str.splitlines() would also
    # split inside rows on U+2028/U+2029/U+0085, which JSON strings may contain raw.
    grouped = [json.loads(line) for line in (directory / "rows.jsonl").read_text().split("\n") if line]
    assets: dict[str, dict[str, Any]] = {}
    for group in grouped:
        assets.setdefault(group["asset"][0]["sha256"], group["asset"][0])
    index = json.loads((directory / "embeddings.json").read_text())
    vectors = read_npy(directory / "embeddings.npy")
    if len(vectors) != len(index["rows"]):
        raise ValueError("embeddings.npy and embeddings.json disagree on the number of rows")
    return Fixture(
        photos=json.loads((directory / "photos.json").read_text()),
        asset=list(assets.values()),
        caption=[group["caption"][0] for group in grouped],
        caption_variant=[row for group in grouped for row in group["caption_variant"]],
        caption_fragment=[row for group in grouped for row in group["caption_fragment"]],
        caption_embedding=[
            {**key, "model": index["model"], "embedding": vector}
            for key, vector in zip(index["rows"], vectors, strict=True)
        ],
        grouped=grouped,
    )
