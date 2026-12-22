"""Load the agent-query eval's fixture into the local Supabase stack (#161).

Writes through the same client classes an application would use: thumbnails to Storage, captions through
``SupabaseDatasetExporter``, embeddings into pgvector. Run it against a freshly reset database
(``make supabase-reset``), so that the change feed holds exactly one ``write`` per caption; it refuses a database
that already holds captions.

The thumbnails are made from the photos: from ``--images`` when the captioned files are there (matched by
sha256), otherwise from each photo's public URL, checked against its ``source_sha256``.

Needs the ``supabase`` extra. The stack's address and secret key come from ``--url`` / ``--key``, or from the
``API_URL`` / ``SECRET_KEY`` variables that ``supabase status -o env`` prints.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from argus_cortex.hashing import sha256_hex
from fixture import Fixture, load
from PIL import Image

from argus_lens.exporters.dataset import DatasetRows, embedding_row
from argus_lens.exporters.supabase import SupabaseDatasetExporter
from argus_lens.exporters.supabase_storage import SupabaseThumbnailStore
from supabase import create_client

THUMBNAIL_EDGE = 256

# An opener with no file:, ftp: or http: handler, so a redirect cannot switch the download off https.
_HTTPS_ONLY = urllib.request.OpenerDirector()
for _handler in (
    urllib.request.HTTPSHandler(),
    urllib.request.HTTPRedirectHandler(),
    urllib.request.HTTPDefaultErrorHandler(),
    urllib.request.HTTPErrorProcessor(),
    urllib.request.UnknownHandler(),
):
    _HTTPS_ONLY.add_handler(_handler)


def local_images(root: Path | None) -> dict[str, Path]:
    """Every file under *root* keyed by the sha256 of its bytes.

    Paths are sorted so duplicate content resolves deterministically, and each
    duplicate is reported on stderr.
    """
    if root is None or not root.is_dir():
        return {}
    by_hash: dict[str, Path] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest = sha256_hex(path.read_bytes())
        if digest in by_hash:
            print(
                f"warning: duplicate content for {digest[:12]}: keeping {by_hash[digest]}, ignoring {path}",
                file=sys.stderr,
            )
            continue
        by_hash[digest] = path
    return by_hash


def public_url(photo: dict) -> str:
    """The photo's public original URL, refused unless it is ``https``: urllib also opens ``file:`` and ``ftp:``."""
    url = str(photo.get("url") or "")
    if urllib.parse.urlsplit(url).scheme.lower() != "https" or not urllib.parse.urlsplit(url).netloc:
        raise SystemExit(f"{photo.get('id', photo.get('sha256'))}: the fixture's url {url!r} is not an https URL")
    return url


def original(photo: dict, local: dict[str, Path]) -> bytes:
    """Bytes to make the photo's thumbnail from: the captioned file when it is local, else the public original.

    ``sha256`` is the file that was captioned. For a large photo that is quarry's downscaled copy, which no URL
    serves, so a download is checked against ``source_sha256``, the hash of the public original.
    """
    if photo["sha256"] in local:
        return local[photo["sha256"]].read_bytes()
    url = public_url(photo)
    if urllib.parse.urlsplit(url).scheme.lower() != "https":
        raise SystemExit(f"{photo.get('id', photo.get('sha256'))}: the fixture's url {url!r} is not an https URL")
    with _HTTPS_ONLY.open(url, timeout=120) as response:  # noqa: S310 - https only, checked above
        data = response.read()
    if sha256_hex(data) != photo["source_sha256"]:
        raise SystemExit(f"{photo['url']} no longer matches the fixture's source_sha256")
    return data


def thumbnail(data: bytes) -> bytes:
    """A WebP thumbnail of *data*, at most ``THUMBNAIL_EDGE`` pixels on its long edge, with no metadata."""
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        image.thumbnail((THUMBNAIL_EDGE, THUMBNAIL_EDGE))
        out = io.BytesIO()
        image.save(out, "WEBP", quality=80)
    return out.getvalue()


def load_into(client, fixture: Fixture, images: Path | None) -> dict[str, int]:
    """Write *fixture* through *client*; return how many rows of each kind were written."""
    exporter = SupabaseDatasetExporter(client)
    if exporter.read_rows("caption"):
        raise SystemExit("The database already holds captions. Run `make supabase-reset` first.")
    store = SupabaseThumbnailStore(client)
    store.ensure_bucket()
    local = local_images(images)
    keys = {photo["sha256"]: store.put(thumbnail(original(photo, local)), "image/webp") for photo in fixture.photos}
    rows = [
        DatasetRows(
            asset={**group["asset"][0], "thumbnail_key": keys[group["asset"][0]["sha256"]]},
            caption=group["caption"][0],
            variants=group["caption_variant"],
            fragments=group["caption_fragment"],
        )
        for group in fixture.grouped
    ]
    captions = exporter.write_many(rows)
    embeddings = exporter.write_embeddings(
        embedding_row(row["asset_sha256"], row["version"], row["model"], row["embedding"])
        for row in fixture.caption_embedding
    )
    return {"thumbnails": len(set(keys.values())), "captions": captions, "embeddings": embeddings}


def main() -> None:
    """Parse the arguments and load the fixture."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("API_URL"))
    parser.add_argument("--key", default=os.environ.get("SECRET_KEY"))
    parser.add_argument("--images", type=Path, default=None, help="a directory holding the original photos")
    args = parser.parse_args()
    if not args.url or not args.key:
        raise SystemExit("Give --url and --key, or set API_URL and SECRET_KEY (see `supabase status -o env`).")
    print(load_into(create_client(args.url, args.key), load(), args.images))


if __name__ == "__main__":
    main()
