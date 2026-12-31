"""Caption the agent-query eval's photos and write the fixture the eval loads (#161).

Run once, on a machine with a GPU, whenever the fixture should be rebuilt. The eval itself never runs this: it
loads the files this script writes, so anyone can repeat the eval without a GPU or the original photos.

Inputs:

* ``--selection``: the list of chosen PD12M photos (``fixture/selection.json``), grouped by topic.
* ``--quarry-db`` and ``--images``: argus-quarry's metadata database and image root, which say which fetched file
  is which selected photo.

Outputs, in ``--out``:

* ``photos.json``: one record per photo (PD12M id, source URL, licence, collection, topic, sha256, size).
* ``rows.jsonl``: one line per caption, the dataset rows ``result_to_rows`` builds for it.
* ``embeddings.npy`` and ``embeddings.json``: a CLIP ViT-L/14 text embedding of every final caption, and the
  ``(asset_sha256, version)`` each row of the array belongs to.

Every photo gets caption version 1 (SDXL budget, the topic's category). Every fifth photo also gets version 2
(Flux budget, ``setting``), so the dataset has assets with more than one caption.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from argus_cortex.fs import PathRefused, safe_join, safe_name
from PIL import ExifTags, Image

from argus_lens import ArgusLens
from argus_lens.exporters.dataset import ExportAsset, result_to_rows

EMBEDDING_MODEL = "openai/clip-vit-large-patch14"

#: quarry's fetch categories that are not lens caption categories.
_CATEGORY = {"concept": "identity"}

_FILENAME = re.compile(r"[^/\\\x00]+")

_EXIF_FIELDS = {
    "Make": "make",
    "Model": "camera",
    "LensModel": "lens",
    "DateTimeOriginal": "taken_at",
    "ISOSpeedRatings": "iso",
    "FNumber": "f_number",
    "ExposureTime": "exposure_time",
    "FocalLength": "focal_length",
    "Software": "software",
}


def _plain(value: Any) -> Any:
    """An EXIF value as JSON: text stripped of padding, a rational as a rounded float."""
    if isinstance(value, bytes):
        value = value.decode("latin-1", "replace")
    if isinstance(value, str):
        return value.replace("\x00", "").strip() or None
    if isinstance(value, int):
        return value
    try:
        return round(float(value), 6)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def read_exif(image: Image.Image) -> dict[str, Any]:
    """The few EXIF fields the dataset keeps. ``taken_at`` becomes ISO 8601; location is never read."""
    exif = image.getexif()
    merged = dict(exif) | dict(exif.get_ifd(ExifTags.IFD.Exif))
    named = {ExifTags.TAGS.get(tag, str(tag)): value for tag, value in merged.items()}
    kept = {ours: _plain(named[theirs]) for theirs, ours in _EXIF_FIELDS.items() if theirs in named}
    kept = {key: value for key, value in kept.items() if value is not None}
    taken = kept.get("taken_at")
    if isinstance(taken, str) and len(taken) >= 19 and taken[4] == ":" and taken[:4].isdigit() and taken[:4] > "1900":
        kept["taken_at"] = f"{taken[:4]}-{taken[5:7]}-{taken[8:10]}T{taken[11:19]}"
    else:
        kept.pop("taken_at", None)
    return kept


def load_photos(selection: Path, quarry_db: Path, images: Path) -> list[dict[str, Any]]:
    """The selected photos joined to their fetched files, sorted by sha256."""
    chosen = {
        item["url"]: {**item, "topic": group["topic"], "category": group["category"]}
        for group in json.loads(selection.read_text())
        for item in group["items"]
    }
    db = sqlite3.connect(f"file:{quarry_db}?mode=ro", uri=True)
    marks = ",".join("?" * len(chosen))
    rows = db.execute(
        "SELECT remote_url, filename, sha256, category FROM photographs "
        f"WHERE status = 'complete' AND remote_url IN ({marks})",
        list(chosen),
    ).fetchall()
    photos = []
    shas: dict[str, str] = {}
    for url, filename, sha256, category in rows:
        if url in shas:  # quarry can hold more than one complete row for a URL (a re-fetch)
            if shas[url] != sha256:
                raise SystemExit(f"{url} was fetched more than once with different contents")
            continue
        shas[url] = sha256
        # The category and filename are quarry's data: a "..", an absolute path, or a symlink out of
        # the images folder must never escape it.
        try:
            folder = safe_join(images, category, label=f"category of {url}")
            name = safe_name(Path(filename).name, pattern=_FILENAME, max_len=255, label=f"filename of {url}")
        except PathRefused as exc:
            raise SystemExit(str(exc)) from exc
        # Escaped: a name such as "portrait [1].jpg" is a file name, not a glob pattern.
        matches = list(folder.rglob(glob.escape(name)))
        if len(matches) != 1:
            raise SystemExit(f"Expected one file for {filename}, found {len(matches)}")
        try:
            resolved = safe_join(folder, matches[0], allow_absolute=True, label=f"file of {url}")
        except PathRefused as exc:
            raise SystemExit(str(exc)) from exc
        item = chosen[url]
        photos.append(
            {
                "sha256": sha256,
                "pd12m_id": item["id"],
                "url": url,
                "licence": item["licence"],
                "collection": item["collection"],
                "topic": item["topic"],
                "category": item["category"],
                "path": str(resolved),
            }
        )
    missing = set(chosen) - {photo["url"] for photo in photos}
    if missing:
        raise SystemExit(f"{len(missing)} selected photos were not fetched, e.g. {sorted(missing)[0]}")
    return sorted(photos, key=lambda photo: photo["sha256"])


def embed(texts: list[str], device: str) -> Any:
    """Unit-length CLIP ViT-L/14 text embeddings of *texts* (truncated at CLIP's 77 tokens), as float32."""
    import torch  # noqa: PLC0415 - only this step needs it
    from transformers import CLIPModel, CLIPTokenizer  # noqa: PLC0415

    tokenizer = CLIPTokenizer.from_pretrained(EMBEDDING_MODEL)
    model = CLIPModel.from_pretrained(EMBEDDING_MODEL).to(device).eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            batch = tokenizer(texts[start : start + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            output = model.text_model(**batch)
            vectors = model.text_projection(output.pooler_output)
            chunks.append(torch.nn.functional.normalize(vectors, dim=-1).float().cpu())
    return torch.cat(chunks).numpy()


def main() -> None:
    """Caption every photo, then write the fixture files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--quarry-db", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="hybrid:ram+florence2")
    parser.add_argument("--lens-version", required=True, help="what `git describe --tags --always` says")
    parser.add_argument("--limit", type=int, default=0, help="caption only the first N photos (a smoke test)")
    args = parser.parse_args()

    photos = load_photos(args.selection, args.quarry_db, args.images)
    if args.limit:
        photos = photos[: args.limit]
    assets = {}
    for photo in photos:
        path = Path(photo.pop("path"))
        with Image.open(path) as image:
            photo["width"], photo["height"], photo["format"] = image.width, image.height, image.format
            exif = read_exif(image)
        photo["name"] = f"{photo['topic']}-{photo['sha256'][:8]}{path.suffix}"
        assets[photo["sha256"]] = (
            path,
            ExportAsset(photo["sha256"], photo["name"], photo["url"], photo["width"], photo["height"], exif),
        )

    engine = ArgusLens(backend=args.backend)
    runs = [
        (1, "sdxl", None, photos),
        (2, "flux", "setting", photos[::5]),
    ]
    lines, texts, keys = [], [], []
    try:
        for version, target, category, batch in runs:
            for index, photo in enumerate(batch, 1):
                path, asset = assets[photo["sha256"]]
                profile = {
                    "target_style": "photo",
                    "target_category": category or _CATEGORY.get(photo["category"], photo["category"]),
                    "target_backend": target,
                }
                result = engine.caption(path, **profile)
                rows = result_to_rows(asset, result, version=version, lens_version=args.lens_version, profile=profile)
                lines.append(json.dumps(rows.as_dict(), sort_keys=True, ensure_ascii=False))
                texts.append(result.final_caption)
                keys.append({"asset_sha256": photo["sha256"], "version": version})
                print(f"v{version} {index}/{len(batch)} {photo['name']}: {result.final_caption[:90]}", flush=True)
    finally:
        engine.close()

    import numpy  # noqa: PLC0415 - comes with torch

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "photos.json").write_text(json.dumps(photos, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    (args.out / "rows.jsonl").write_text("\n".join(lines) + "\n")
    numpy.save(args.out / "embeddings.npy", embed(texts, "cuda"))
    (args.out / "embeddings.json").write_text(json.dumps({"model": EMBEDDING_MODEL, "rows": keys}, indent=1) + "\n")
    print(f"wrote {len(photos)} photos, {len(lines)} captions to {args.out}")


if __name__ == "__main__":
    main()
