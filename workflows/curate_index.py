#!/usr/bin/env python3
"""Curate-index workflow: caption a people-photo library once, then group, query and export it.

Stages (each resumable; see workflows/README.md):

    inventory  walk SOURCE_ROOT/<name>/pics/<shoot_id>/*.jpg -> manifest.jsonl
    caption    one model pass per unique image            -> raw.jsonl (+ run.json)
    assemble   raw -> captions per target (sdxl, flux)    -> captions.<target>.jsonl, review_queue.csv
    index      captions -> long tag table + identity QA   -> index.csv, groups.csv, identity_*.csv
    query      AND/OR tag search over the index
    export     training dataset (image symlinks + .txt)   -> <dest>/<name>/...

Inference happens only in ``caption``. Everything downstream recomputes from
``raw.jsonl``, so changing the assembly, refinement, taxonomy or export
settings never re-runs the GPU stage.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TextIO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_LAYOUT = "{name}/pics/{shoot_id}/{file}"
# Settings that change what ``caption`` produces. A resumed run must match them.
CAPTION_KEYS = (
    "backend",
    "wd14_repo",
    "wd14_threshold",
    "model_id",
    "base_url",
    "prompt",
    "count_model",
    "count_url",
)
INDEX_CATEGORIES = ("identity", "wardrobe", "pose_composition", "setting", "lighting", "action")


# --------------------------------------------------------------------------- io helpers


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield rows of a JSONL file (nothing if it does not exist), skipping a torn last line."""
    if not path.exists():
        return
    with path.open("rb") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):  # a torn append can split a multi-byte char
                print(f"warning: skipping unreadable line in {path.name}", file=sys.stderr)
                continue
            if not isinstance(row, dict):  # valid JSON but not a row ("null", "3", a list): skip it the same way
                print(f"warning: skipping non-object line in {path.name}", file=sys.stderr)
                continue
            yield row


def trim_torn_tail(path: Path) -> None:
    """Cut a torn last line (no trailing newline) off *path* before appending to it.

    A kill mid-append leaves a partial row; ``read_jsonl`` skips it, but the next append would be glued onto it,
    making that new row unreadable too, so its image would be re-captioned on every run. The partial row was
    never readable, so dropping it loses nothing: its image is simply captioned again.
    """
    if not path.exists():
        return
    with path.open("r+b") as fh:
        end = fh.seek(0, os.SEEK_END)
        if not end:
            return  # empty: nothing torn (errors.jsonl of a run with no errors)
        pos = end
        while pos > 0:
            step = min(64 * 1024, pos)
            fh.seek(pos - step)
            chunk = fh.read(step)
            if pos == end and chunk.endswith(b"\n"):
                return  # the common case: the last row is whole
            newline = chunk.rfind(b"\n")
            if newline >= 0:
                fh.truncate(pos - step + newline + 1)
                break
            pos -= step
        else:
            fh.truncate(0)  # one torn row and nothing else
    print(f"warning: dropped a torn last line from {path.name}", file=sys.stderr)


def _durable(fh: Any) -> None:
    """Flush *fh* to disk before it is renamed over the real file.

    Without it a crash after the rename can keep the new directory entry but not the data (ext4 delayed
    allocation), replacing the last good file with an empty one: the loss the atomic write is meant to prevent.
    """
    fh.flush()
    os.fsync(fh.fileno())


@contextlib.contextmanager
def _atomic_open(path: Path, **open_kwargs: Any) -> Iterator[TextIO]:
    """Open a temp file beside *path* for writing; on success it replaces *path*, on error it is removed.

    The temp name is unique per writer (a fixed ``<name>.tmp`` let two concurrent writers of one file truncate
    and interleave each other's rows), and it sits in the same directory, so the replace is atomic.
    """
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8", **open_kwargs) as fh:
            yield fh
            _durable(fh)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Atomically write *rows* to *path*; return the row count."""
    count = 0
    with _atomic_open(path) as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_csv(path: Path, header: list[str], rows: Iterable[Iterable[Any]]) -> int:
    """Atomically write a CSV; return the row count."""
    count = 0
    with _atomic_open(path, newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes (the stable image id)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm_tag(tag: str) -> str:
    """Index form of a tag: lower-case, spaces not underscores (``red_dress`` -> ``red dress``)."""
    return re.sub(r"\s+", " ", tag.replace("_", " ")).strip().lower()


def layout_regex(layout: str) -> re.Pattern[str]:
    """Compile a ``{name}/pics/{shoot_id}/{file}`` layout into a relative-path matcher."""
    pattern = re.escape(layout)
    for field in ("name", "shoot_id", "file"):
        pattern = pattern.replace(re.escape("{" + field + "}"), f"(?P<{field}>[^/]+)")
    return re.compile(f"^{pattern}$")


# --------------------------------------------------------------------------- inventory


def cmd_inventory(args: argparse.Namespace) -> None:
    """Walk the source tree and write manifest.jsonl (one row per file, duplicates marked)."""
    root = Path(args.source_root).resolve()
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    matcher = layout_regex(args.layout)
    rows: list[dict[str, Any]] = []
    first_seen: dict[str, str] = {}
    skipped = 0
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    for i, path in enumerate(paths, 1):
        rel = path.relative_to(root).as_posix()
        match = matcher.match(rel)
        if not match:
            skipped += 1
            continue
        digest = sha256_file(path)
        row = {
            "image_id": digest[:16],
            "sha256": digest,
            "rel_path": rel,
            "name": match["name"],
            "shoot_id": match["shoot_id"],
            "bytes": path.stat().st_size,
        }
        if digest in first_seen:
            row["duplicate_of"] = first_seen[digest]
        else:
            first_seen[digest] = rel
        rows.append(row)
        if i % 500 == 0:
            print(f"  hashed {i}/{len(paths)}")
    write_jsonl(run / "manifest.jsonl", rows)
    meta = {"source_root": str(root), "layout": args.layout, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (run / "inventory.json").write_text(json.dumps(meta, indent=2))
    names = {r["name"] for r in rows}
    dupes = sum(1 for r in rows if "duplicate_of" in r)
    print(f"{len(rows)} images ({len(first_seen)} unique, {dupes} duplicates) across {len(names)} names")
    if skipped:
        print(f"{skipped} image files did not match layout {args.layout!r} and were skipped")


# --------------------------------------------------------------------------- caption


def _load_run_config(run: Path, wanted: dict[str, Any], force: bool) -> dict[str, Any]:
    """Create or check run.json so a resumed run cannot silently mix settings.

    ``caption`` always holds the settings the run was created with. A ``--force``
    resume with different settings is appended to ``forced_resumes`` (time, the
    settings now in effect, and the diffs), so run.json shows that ``raw.jsonl``
    mixes configurations. A key an older run.json never recorded is not compared.
    """
    path = run / "run.json"
    import argus_lens

    if path.exists():
        existing = json.loads(path.read_text())
        recorded = existing["caption"]
        diffs = {
            k: (recorded.get(k), wanted.get(k))
            for k in CAPTION_KEYS
            if k in recorded and recorded.get(k) != wanted.get(k)
        }
        if diffs and not force:
            raise SystemExit(
                f"run.json was created with different caption settings: {diffs}. "
                "Use a new run directory, or --force to continue anyway."
            )
        if diffs:
            existing.setdefault("forced_resumes", []).append(
                {
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "argus_lens_version": argus_lens.__version__,
                    "caption": wanted,
                    "diffs": {k: {"recorded": old, "now": new} for k, (old, new) in diffs.items()},
                }
            )
            path.write_text(json.dumps(existing, indent=2))
        return existing
    config = {
        "argus_lens_version": argus_lens.__version__,
        "python": sys.version.split()[0],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "caption": wanted,
    }
    path.write_text(json.dumps(config, indent=2))
    return config


_NO_PEOPLE = re.compile(
    r"\b(?:no[ -]one|nobody|no (?:people|persons?|humans?|faces?|subjects?|figures?|individuals?|men|women))\b",
    re.IGNORECASE,
)


# A run of digits with any inner "," or "." ("1,000", "1.5"), so a separator never splits one number in two.
_NUMBER = r"\d(?:[\d,.]*\d)?"
_THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})+")
# Spelled-out counts: 0-19 and the tens. "twenty-one" / "twenty one" is read as a tens word plus a unit.
_UNITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_TEENS = ("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMBER_WORDS = {w: i for i, w in enumerate(_UNITS + _TEENS)} | _TENS | {"none": 0}
# A word that scales or approximates a count ("a hundred", "dozens"): no number this reader can give.
_MAGNITUDE_WORDS = {"hundred", "hundreds", "thousand", "thousands", "million", "millions", "dozen", "dozens"}
# "2-3 people", "2 to 3", "two or three": a range, not a count. The second number may be digits or a word.
_RANGE_AFTER = re.compile(
    r"\s*(?:-|\u2013|to\b|or\b)\s*(?:\d|(?:" + "|".join(w for w in _NUMBER_WORDS if w != "none") + r")\b)"
)
_UNIT_AFTER = re.compile(r"[-\s]+(" + "|".join(_UNITS[1:]) + r")\b")
# The whole next word, however much space comes before it: a fixed-width slice cut it short ("hund").
_NEXT_WORD = re.compile(r"[^a-z]*([a-z]+)")


def _magnitude_after(text: str, end: int) -> bool:
    """Whether the word right after *end* scales the number before it ("hundred", "dozen")."""
    word = _NEXT_WORD.match(text, end)
    return word is not None and word.group(1) in _MAGNITUDE_WORDS


def _parse_count(text: str) -> int | None:
    """First count in a headcount answer ("2", "Two people." -> 2; "No one is visible." -> 0).

    Digits and number words are read in order, so a later number never overrides the
    headcount ("One person, around 30 years old" -> 1). A thousands-separated number is
    read whole ("1,000 people" -> 1000). An answer that leads with a decimal ("1.5") or
    a range ("2-3 people", "two or three") has no single count, so it is None, never a truncated value.
    Number words run from zero to ninety-nine; a count this can't read ("a hundred", "dozens") is None too,
    so a later number never stands in for it.
    """
    text = text.lower()
    # A negation counts as 0 where it appears, and its own words are skipped, or
    # "No one is visible" would match the word "one".
    negation = _NO_PEOPLE.search(text)
    for token in re.finditer(rf"{_NUMBER}|[a-z]+", text):
        if negation and token.start() >= negation.start():
            return 0
        value = token.group()
        if value[0].isdigit():
            if _RANGE_AFTER.match(text, token.end()):
                return None
            if _magnitude_after(text, token.end()):
                return None  # "3 dozen", "2 hundred people"
            if value.isdigit():
                return int(value)
            if _THOUSANDS.fullmatch(value):
                return int(value.replace(",", ""))
            return None
        if value in _MAGNITUDE_WORDS:
            return None
        if value in _NUMBER_WORDS:
            end, count = token.end(), _NUMBER_WORDS[value]
            if value in _TENS and (unit := _UNIT_AFTER.match(text, end)):
                end, count = unit.end(), count + _UNITS.index(unit.group(1))
            if _RANGE_AFTER.match(text, end):
                return None
            if _magnitude_after(text, end):
                return None  # "two hundred people", "three dozen"
            return count
    return 0 if negation else None


def cmd_caption(args: argparse.Namespace) -> None:
    """Run inference once per unique image, appending raw tags/prose to raw.jsonl."""
    from argus_lens import ArgusLens

    run = Path(args.run_dir)
    inventory = json.loads((run / "inventory.json").read_text())
    root = Path(inventory["source_root"])
    # Record the *effective* settings (flag, else the env var the backend would
    # read), so a run configured through .env is as reproducible as one via flags.
    env = os.environ.get
    wanted = {
        "backend": args.backend,
        "wd14_repo": args.wd14_repo or env("WD14_MODEL_REPO") or None,
        "wd14_threshold": args.wd14_threshold,
        "model_id": args.model_id or env("ARGUS_OPENAI_COMPAT_MODEL") or None,
        "base_url": args.base_url or env("ARGUS_OPENAI_COMPAT_BASE_URL") or None,
        "prompt": args.prompt or env("ARGUS_OPENAI_COMPAT_PROMPT") or None,
        "count_model": args.count_model,
        # The endpoint the counter actually calls (OpenAICompatBackend falls back to the env var).
        "count_url": (args.count_url or args.base_url or env("ARGUS_OPENAI_COMPAT_BASE_URL") or None)
        if args.count_model
        else None,
    }
    _load_run_config(run, wanted, args.force)

    kwargs: dict[str, Any] = {"threshold": args.wd14_threshold}
    for key, value in (
        ("model_repo", args.wd14_repo),
        ("model_id", args.model_id),
        ("base_url", args.base_url),
        ("prompt", args.prompt),
    ):
        if value:
            kwargs[key] = value
    engine = ArgusLens(backend=args.backend, **kwargs)

    counter = None
    if args.count_model:
        from argus_lens.backends.openai_compat import OpenAICompatBackend

        counter = OpenAICompatBackend(
            model_id=args.count_model,
            base_url=args.count_url or args.base_url,
            prompt="count",
            temperature=0.0,
            max_tokens=8,
        )

    raw_path = run / "raw.jsonl"
    # Trim before reading: a last row cut just short of its newline still parses, so read first and it would
    # count as done, then be cut from the file and never captioned.
    trim_torn_tail(raw_path)
    trim_torn_tail(run / "errors.jsonl")
    done = {r["sha256"] for r in read_jsonl(raw_path)}
    todo = [r for r in read_jsonl(run / "manifest.jsonl") if "duplicate_of" not in r and r["sha256"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(done)} already captioned, {len(todo)} to go")

    started = time.monotonic()
    with raw_path.open("a", encoding="utf-8") as out, (run / "errors.jsonl").open("a", encoding="utf-8") as err:
        for i, row in enumerate(todo, 1):
            path = root / row["rel_path"]
            try:
                result = engine.caption(path)
                record = {
                    "sha256": row["sha256"],
                    "rel_path": row["rel_path"],
                    "backend": result.backend_name,
                    "tags": result.raw_tags,
                    "prose": result.raw_prose,
                }
                if counter is not None:
                    # Its own try: a down or garbled count server must not throw away the caption already made.
                    try:
                        from PIL import Image

                        with Image.open(path) as img:
                            answer = counter.caption_image(img)
                        record["vlm_count"] = _parse_count(answer)
                    except Exception as exc:  # noqa: BLE001 - the caption stands; the count is null and logged
                        record["vlm_count"] = None
                        err.write(
                            json.dumps(
                                {"rel_path": row["rel_path"], "stage": "count", "error": f"{type(exc).__name__}: {exc}"}
                            )
                            + "\n"
                        )
                        err.flush()
                        print(f"  count error {row['rel_path']}: {exc}", file=sys.stderr)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
            except Exception as exc:  # noqa: BLE001 - record and keep going; rerun retries failures
                err.write(json.dumps({"rel_path": row["rel_path"], "error": f"{type(exc).__name__}: {exc}"}) + "\n")
                err.flush()
                print(f"  error {row['rel_path']}: {exc}", file=sys.stderr)
            if i % 25 == 0 or i == len(todo):
                rate = i / max(time.monotonic() - started, 1e-6)
                print(f"  [{i}/{len(todo)}] {rate:.2f} img/s, eta {(len(todo) - i) / max(rate, 1e-6) / 60:.0f} min")


# --------------------------------------------------------------------------- assemble


def _build_refiner(args: argparse.Namespace):
    """Return a Refiner when --refine-model is set, else None."""
    if not args.refine_model:
        return None
    from argus_lens.refine import OpenAICompatRewriter, Refiner, parse_variants

    return Refiner(
        OpenAICompatRewriter(base_url=args.refine_url, model_id=args.refine_model, api_key=args.refine_key),
        # Same parsing as the CLI: "all" (or an empty list) rewrites every variant, never none.
        variants=parse_variants(args.refine_variants),
    )


def _needs_review(subjects: dict[str, Any], vlm_count: int | None) -> list[str]:
    """Reasons an image should go to face identification / manual review."""
    reasons = []
    if subjects.get("multiple"):
        reasons.append("multiple_people")
    if subjects.get("agree") is False:
        reasons.append("tag_prose_count_disagree")
    if vlm_count is not None:
        if vlm_count >= 2 and not subjects.get("multiple"):
            reasons.append("vlm_sees_multiple")
        if subjects.get("count") is not None and vlm_count != subjects["count"]:
            reasons.append("vlm_count_disagrees")
    if subjects.get("count") == 0:
        reasons.append("no_people_detected")
    return reasons


def cmd_assemble(args: argparse.Namespace) -> None:
    """Compose captions for each target from raw.jsonl (no inference unless refining)."""
    from argus_lens.assembly.composer import compose_caption_result
    from argus_lens.types import resolve_target_profile

    run = Path(args.run_dir)
    manifest = {r["sha256"]: r for r in read_jsonl(run / "manifest.jsonl") if "duplicate_of" not in r}
    raw = sorted(read_jsonl(run / "raw.jsonl"), key=lambda r: r["rel_path"])
    refiner = _build_refiner(args)
    review: dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]] = {}
    for target in (t.strip() for t in args.targets.split(",") if t.strip()):
        profile = resolve_target_profile(target_backend=target, hybrid_preset=args.hybrid_preset)
        rows = []
        for idx, rec in enumerate(raw):
            result = compose_caption_result(
                trigger_word=args.trigger,
                tags=rec["tags"],
                prose=rec["prose"],
                target_profile=profile,
                image_index=idx,  # deterministic omission cycles across the dataset
                backend_name=rec.get("backend", ""),
            )
            if refiner is not None:
                result = refiner.refine(result, profile, trigger_word=args.trigger)
            item = manifest.get(rec["sha256"], {})
            rows.append(
                {
                    "image_id": rec["sha256"][:16],
                    "rel_path": rec["rel_path"],
                    "name": item.get("name"),
                    "shoot_id": item.get("shoot_id"),
                    "target": target,
                    "variants": result.caption_variants,
                    "buckets": result.metadata["buckets"],
                    "subjects": result.metadata["subjects"],
                    "vlm_count": rec.get("vlm_count"),
                    "refine": result.metadata.get("refine"),
                    "notes": result.compaction_notes,
                }
            )
            reasons = _needs_review(result.metadata["subjects"], rec.get("vlm_count"))
            if reasons:
                review[rec["sha256"]] = (rows[-1], result.metadata["subjects"], reasons)
        written = write_jsonl(run / f"captions.{target}.jsonl", rows)
        refined = sum(1 for r in rows if r["refine"] and r["refine"]["accepted"])
        print(f"{target}: {written} captions" + (f", {refined} refined" if refiner else ""))
    write_csv(
        run / "review_queue.csv",
        [
            "image_id",
            "rel_path",
            "name",
            "shoot_id",
            "count",
            "tag_count",
            "prose_count",
            "vlm_count",
            "reasons",
            "evidence",
        ],
        (
            [
                r["image_id"],
                r["rel_path"],
                r["name"],
                r["shoot_id"],
                s.get("count"),
                s.get("tag_count"),
                s.get("prose_count"),
                r["vlm_count"],
                ";".join(reasons),
                ";".join(s.get("evidence", [])),
            ]
            for r, s, reasons in sorted(review.values(), key=lambda v: v[0]["rel_path"])
        ),
    )
    print(f"review_queue.csv: {len(review)} images flagged (multi-person / count disagreements)")


# --------------------------------------------------------------------------- index


def _load_taxonomy(path: str | None):
    """Load a taxonomy JSON ({"synonyms": {...}, "parents": {...}}) or the package default."""
    from argus_lens.taxonomy import DEFAULT_TAXONOMY, Taxonomy

    if not path:
        return DEFAULT_TAXONOMY
    data = json.loads(Path(path).read_text())
    return Taxonomy(
        synonyms={norm_tag(k): norm_tag(v) for k, v in data.get("synonyms", {}).items()},
        parents={norm_tag(k): tuple(norm_tag(p) for p in v) for k, v in data.get("parents", {}).items()},
    )


def _refined_terms(caption: str, trigger: str) -> list[str]:
    """Split a refined category caption into terms, minus the trigger word."""
    terms = [t.strip() for t in caption.split(",") if t.strip()]
    return [t for t in terms if t != trigger]


def index_rows(
    captions: Iterable[dict[str, Any]], taxonomy, *, trigger: str = "", objects: bool = True
) -> Iterator[list[Any]]:
    """Yield ``[image_id, name, shoot_id, rel_path, category, tag, source]`` rows."""
    for row in captions:
        base = [row["image_id"], row["name"], row["shoot_id"], row["rel_path"]]
        seen: set[tuple[str, str]] = set()
        buckets = row["buckets"]["tags"]
        for category in (*INDEX_CATEGORIES, "unclassified"):
            if category == "unclassified" and not objects:
                continue
            label = "object" if category == "unclassified" else category
            for tag in buckets.get(category, []):
                for term in taxonomy.normalize([norm_tag(tag)]):
                    if (label, term) not in seen:
                        seen.add((label, term))
                        yield [*base, label, term, "tags"]
        accepted = (row.get("refine") or {}).get("accepted", [])
        for category in INDEX_CATEGORIES:
            if category in accepted:
                for term in taxonomy.normalize(
                    [norm_tag(t) for t in _refined_terms(row["variants"][category], trigger)]
                ):
                    if (category, term) not in seen:
                        seen.add((category, term))
                        yield [*base, category, term, "refine"]
        count = row["subjects"].get("count")
        people = "unknown" if count is None else ("multiple" if row["subjects"].get("multiple") else str(count))
        yield [*base, "people", people, "subjects"]


_COLOURS = r"(?:black|brown|blonde|red|orange|grey|gray|white|silver|pink|purple|blue|green|aqua|light brown|dark brown|auburn)"
_IDENTITY_SLOTS = {
    "hair colour": re.compile(rf"^{_COLOURS} hair$"),
    "eye colour": re.compile(rf"^{_COLOURS} eyes$"),
}


def identity_qa(index: list[list[Any]], min_share: float) -> tuple[list[list[Any]], list[list[Any]]]:
    """Per-name identity consensus, and images whose hair/eye colour contradicts it.

    Each ``name`` folder is one person, so its majority hair and eye colour is
    a strong prior. An image tagged with a *different* colour is often a
    second person, a wig/lighting change, or a misfiled photo — worth a look.
    """
    images_per_name: dict[str, set[str]] = defaultdict(set)
    tags_per_image: dict[str, set[str]] = defaultdict(set)
    where: dict[str, tuple[str, str]] = {}
    for image_id, name, _shoot, rel, category, tag, _src in index:
        images_per_name[name].add(image_id)
        where[image_id] = (name, rel)
        if category == "identity":
            tags_per_image[image_id].add(tag)
    consensus_rows, outlier_rows = [], []
    for name in sorted(images_per_name):
        ids = images_per_name[name]
        counts = Counter(tag for i in ids for tag in tags_per_image[i])
        for tag, n in counts.most_common():
            share = n / len(ids)
            if share >= min_share:
                consensus_rows.append([name, tag, n, len(ids), round(share, 3)])
        for slot, pattern in _IDENTITY_SLOTS.items():
            slot_counts = Counter({t: n for t, n in counts.items() if pattern.match(t)})
            if not slot_counts:
                continue
            majority, n = slot_counts.most_common(1)[0]
            if n / len(ids) < min_share:
                continue
            for image_id in sorted(ids):
                found = sorted(t for t in tags_per_image[image_id] if pattern.match(t))
                if found and majority not in found:
                    outlier_rows.append([image_id, name, where[image_id][1], slot, majority, ";".join(found)])
    return consensus_rows, outlier_rows


def cmd_index(args: argparse.Namespace) -> None:
    """Build index.csv (one row per image x category x tag), groups.csv and identity QA files."""
    run = Path(args.run_dir)
    captions = list(read_jsonl(run / f"captions.{args.target}.jsonl"))
    if not captions:
        raise SystemExit(f"no captions.{args.target}.jsonl - run 'assemble' first")
    taxonomy = _load_taxonomy(args.taxonomy)
    header = ["image_id", "name", "shoot_id", "rel_path", "category", "tag", "source"]
    rows = list(index_rows(captions, taxonomy, trigger=args.trigger, objects=not args.no_objects))
    write_csv(run / "index.csv", header, rows)

    groups = Counter((r[4], r[5]) for r in rows)
    names = defaultdict(set)
    for r in rows:
        names[(r[4], r[5])].add(r[1])
    write_csv(
        run / "groups.csv",
        ["category", "tag", "images", "names"],
        ([c, t, n, len(names[(c, t)])] for (c, t), n in sorted(groups.items(), key=lambda kv: (kv[0][0], -kv[1]))),
    )
    consensus, outliers = identity_qa(rows, args.min_share)
    write_csv(run / "identity_consensus.csv", ["name", "tag", "images", "total", "share"], consensus)
    write_csv(run / "identity_outliers.csv", ["image_id", "name", "rel_path", "slot", "expected", "found"], outliers)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table({h: [r[i] for r in rows] for i, h in enumerate(header)}), run / "index.parquet")
        print("index.parquet written (query with DuckDB: SELECT ... FROM 'index.parquet')")
    except ImportError:
        pass
    print(f"index.csv: {len(rows)} rows over {len(captions)} images; groups.csv: {len(groups)} groups")
    print(f"identity_outliers.csv: {len(outliers)} images contradict their name's hair/eye colour consensus")


# --------------------------------------------------------------------------- query


def _parse_terms(terms: list[str]) -> list[tuple[str | None, str]]:
    """``wardrobe:red dress`` -> ("wardrobe", "red dress"); bare terms match any category."""
    parsed = []
    for term in terms:
        category, _, tag = term.partition(":") if ":" in term else ("", "", term)
        parsed.append((category or None, norm_tag(tag)))
    return parsed


def cmd_query(args: argparse.Namespace) -> None:
    """Print images matching all --all terms, at least one --any term, and no --not term."""
    run = Path(args.run_dir)
    tags: dict[str, set[tuple[str, str]]] = defaultdict(set)
    info: dict[str, tuple[str, str]] = {}
    with (run / "index.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tags[row["image_id"]].add((row["category"], row["tag"]))
            info[row["image_id"]] = (row["name"], row["rel_path"])

    def hit(have: set[tuple[str, str]], term: tuple[str | None, str]) -> bool:
        category, tag = term
        return any(t == tag and (category is None or c == category) for c, t in have)

    all_terms, any_terms, not_terms = _parse_terms(args.all), _parse_terms(args.any), _parse_terms(args.exclude)
    matches = sorted(
        image_id
        for image_id, have in tags.items()
        if all(hit(have, t) for t in all_terms)
        and (not any_terms or any(hit(have, t) for t in any_terms))
        and not any(hit(have, t) for t in not_terms)
        and (not args.name or info[image_id][0] in args.name)
    )
    for image_id in matches[: args.limit or None]:
        name, rel = info[image_id]
        print(f"{image_id}\t{name}\t{rel}")
    by_name = Counter(info[i][0] for i in matches)
    print(f"# {len(matches)} images across {len(by_name)} names", file=sys.stderr)


# --------------------------------------------------------------------------- export


def _stale_copy(copy: Path, src: Path) -> bool:
    """Whether *copy*, a regular file an earlier ``--copy`` export made, no longer matches *src*.

    ``shutil.copy2`` keeps the source's mtime, so a size or mtime that differs means the source changed since,
    or the earlier copy was cut short.
    """
    if copy.is_symlink() or not copy.is_file():
        return False
    have, want = copy.stat(), src.stat()
    return (have.st_size, have.st_mtime_ns) != (want.st_size, want.st_mtime_ns)


def _one_path_part(value: object) -> bool:
    """Whether *value* is a string that names one directory entry: no separator, and not empty, ``.`` or ``..``."""
    separators = {"/", "\\", "\0", os.sep, os.altsep}
    return isinstance(value, str) and value not in ("", ".", "..") and not any(s in value for s in separators if s)


def _safe_export_row(row: dict[str, Any]) -> bool:
    """Whether the parts of *row* that name its exported files are each one path part.

    The folder is the name; the stem is ``<shoot_id>_<file stem>_<image_id[:8]>``. The file stem is a path's last
    part already; an image_id is a hex digest, and :data:`_EXPORT_STEM` prunes only that, so anything else (a
    separator, a ``..``) is refused here rather than joined under dest.
    """
    image_id = row.get("image_id")
    return (
        _one_path_part(row["name"])
        and _one_path_part(str(row["shoot_id"]))
        and isinstance(image_id, str)
        and re.fullmatch(r"[0-9a-f]{8}", image_id[:8]) is not None
    )


def cmd_export(args: argparse.Namespace) -> None:
    """Write a kohya-style dataset: image symlinks (or copies) with .txt captions."""
    import shutil

    run = Path(args.run_dir)
    # Absolute, so symlink targets do not resolve against the link's own directory.
    root = Path(json.loads((run / "inventory.json").read_text())["source_root"]).expanduser().resolve()
    dest = Path(args.dest)
    rows = list(read_jsonl(run / f"captions.{args.target}.jsonl"))
    # A person's name becomes a folder under dest that export writes to and prunes: one that is absolute or holds
    # a separator or ".." would put that folder, and the prune's deletes, outside dest.
    if bad := [n for n in args.name or [] if not _one_path_part(n)]:
        raise SystemExit(f"--name {bad[0]!r} is not a folder name: it must be one path part, not a path")
    if args.name:
        rows = [r for r in rows if r["name"] in args.name]
    unsafe = [r for r in rows if not _safe_export_row(r)]
    for row in unsafe:
        print(
            f"skipping {row['rel_path']!r}: name {row['name']!r} or shoot_id {row['shoot_id']!r} is not one path part,"
            f" or image_id {row['image_id']!r} does not start with 8 hex digits",
            file=sys.stderr,
        )
    rows = [r for r in rows if _safe_export_row(r)]
    # Before --ids and --single_person narrow the rows: a person they leave no image of is still in scope, so an
    # earlier export's files for them are pruned rather than left for kohya to train on.
    names_in_scope = set(args.name) if args.name else {r["name"] for r in rows}
    if args.ids:
        wanted = {line.split("\t", 1)[0].strip() for line in Path(args.ids).read_text().splitlines() if line.strip()}
        rows = [r for r in rows if r["image_id"] in wanted]
    if args.single_person:
        rows = [r for r in rows if not r["subjects"].get("multiple")]
    # Checked for every row before any is written: a row without the variant must not leave a half-written dataset
    # (and skip the prune) behind.
    for row in rows:
        if row["variants"].get(args.variant) is None:
            raise SystemExit(
                f"unknown variant {args.variant!r} for {row['rel_path']!r}; it has {sorted(row['variants'])}"
            )
    from argus_cortex.fs import PathRefused, safe_join, safe_name

    written = missing = outside = 0
    kept: dict[str, set[str]] = defaultdict(set)  # name -> stems this export wrote
    for row in rows:
        caption = row["variants"][args.variant]
        try:
            # Resolved, so a symlink under the root that points outside it is refused with the ".." paths.
            src = safe_join(root, row["rel_path"], label="source")
        except PathRefused:
            print(f"skipping {row['rel_path']!r}: not a path under the source root", file=sys.stderr)
            outside += 1
            continue
        if not src.is_file():
            # Moved or deleted since the inventory: a link to it would dangle (kohya fails or skips it) and its
            # caption would describe no image. Not kept, so an earlier export's pair for it is pruned below.
            print(f"skipping {row['rel_path']!r}: the source image is missing", file=sys.stderr)
            missing += 1
            continue
        try:
            # safe_name, not safe_join, for the file: the export image is a symlink to the source, and resolving
            # it would follow that link out of dest. Each segment is one name, so it cannot climb out.
            person = safe_name(str(row["name"]), pattern=_EXPORT_PART, max_len=255, label="person")
            stem = safe_name(
                f"{row['shoot_id']}_{Path(row['rel_path']).stem}_{row['image_id'][:8]}",
                pattern=_EXPORT_PART,
                max_len=250,
                label="stem",
            )
            # The suffix of the inventoried name, not of src: src is resolved, and a symlink's target may have none.
            suffix = Path(row["rel_path"]).suffix.lower()
            image_name = safe_name(f"{stem}{suffix}", pattern=_EXPORT_PART, max_len=255, label="export")
            caption_name = safe_name(f"{stem}.txt", pattern=_EXPORT_PART, max_len=255, label="caption")
            # The directory is resolved, so a person folder that is a symlink out of dest is refused.
            out_dir = safe_join(dest, person, label="person")
        except PathRefused:
            print(
                f"skipping {row['rel_path']!r}: export path for {row['name']!r} leaves the destination",
                file=sys.stderr,
            )
            outside += 1
            continue
        image_out = out_dir / image_name
        caption_out = out_dir / caption_name
        out_dir.mkdir(parents=True, exist_ok=True)
        # exists() follows links: drop a dangling or stale link, or a stale copy, from an earlier export so it is
        # made again. A symlink export also replaces any copy an earlier --copy export left, stale or not.
        stale_link = image_out.is_symlink() and (
            args.copy or not image_out.exists() or Path(os.readlink(image_out)) != src
        )
        old_copy = not image_out.is_symlink() and image_out.is_file()
        if stale_link or (old_copy and (not args.copy or _stale_copy(image_out, src))):
            image_out.unlink()
        if not image_out.exists():
            if args.copy:
                shutil.copy2(src, image_out)
            else:
                os.symlink(src, image_out)
        caption_out.write_text(caption, encoding="utf-8")
        kept[row["name"]].add(stem)
        written += 1
    pruned = _prune_export(dest, names_in_scope, kept)
    note = f", removed {pruned} files an earlier export left that this selection excludes" if pruned else ""
    if missing:
        note += f", skipped {missing} whose source image is missing"
    if outside:
        note += f", skipped {outside} whose path is outside the source root"
    if unsafe:
        note += f", skipped {len(unsafe)} whose name, shoot_id or image_id is not one path part"
    print(f"exported {written} images to {dest} ({args.target}/{args.variant}){note}")


# The stem export gives a file: <shoot_id>_<file stem>_<first 8 hex of the image_id>.
_EXPORT_STEM = re.compile(r"_[0-9a-f]{8}$")
# One export path segment. No separator, so safe_name refuses a segment that would leave the destination (it
# refuses "." and ".." itself). Anything else a file name may hold is allowed: brackets, apostrophes, accents
# stored as combining marks.
_EXPORT_PART = re.compile(r"[^/\\\x00]+")


def _prune_export(dest: Path, names: set[str], kept: dict[str, set[str]]) -> int:
    """Remove export's own image/.txt pairs under ``dest/<name>`` that this run did not write; return how many.

    Kohya trains on every file in the folder, so an image a narrower re-export (``--single-person``, a smaller
    ``--ids``) leaves out must go, not linger from the earlier run. Only files named the way export names them are
    touched; anything else in the folder is left alone.
    """
    from argus_cortex.fs import PathRefused, safe_join, safe_name

    removed = 0
    for name in names:
        try:
            # A person directory that is a symlink out of dest is not walked: pruning would delete files there.
            out_dir = safe_join(
                dest, safe_name(name, pattern=_EXPORT_PART, max_len=255, label="person"), label="person"
            )
        except PathRefused:
            continue
        if not out_dir.is_dir():
            continue
        for path in out_dir.iterdir():
            is_ours = path.suffix.lower() in IMAGE_EXTS | {".txt"} and _EXPORT_STEM.search(path.stem)
            if is_ours and path.stem not in kept.get(name, set()) and (path.is_file() or path.is_symlink()):
                path.unlink()
                removed += 1
    return removed


# --------------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for all stages."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inventory", help="walk the source tree into manifest.jsonl")
    p.add_argument("source_root")
    p.add_argument("run_dir")
    p.add_argument("--layout", default=DEFAULT_LAYOUT, help=f"relative path layout (default {DEFAULT_LAYOUT})")
    p.set_defaults(func=cmd_inventory)

    p = sub.add_parser("caption", help="run inference once per unique image")
    p.add_argument("run_dir")
    p.add_argument("--backend", default="hybrid", help="hybrid (WD14+Florence-2), hybrid:wd14+openai-compat, ...")
    p.add_argument("--wd14-repo", default=None, help="e.g. SmilingWolf/wd-eva02-large-tagger-v3")
    p.add_argument("--wd14-threshold", type=float, default=0.35)
    p.add_argument("--model-id", default=None, help="prose model for openai-compat (e.g. qwen3-vl:8b-instruct)")
    p.add_argument("--base-url", default=None, help="openai-compat endpoint (default Ollama localhost)")
    p.add_argument("--prompt", default=None, help="openai-compat prompt preset or text (e.g. straightforward)")
    p.add_argument("--count-model", default=None, help="vision model asked 'how many people?' as a third opinion")
    p.add_argument("--count-url", default=None, help="endpoint for --count-model (default: --base-url)")
    p.add_argument("--limit", type=int, default=0, help="caption at most N images (pilot runs)")
    p.add_argument("--force", action="store_true", help="resume even if settings differ from run.json")
    p.set_defaults(func=cmd_caption)

    p = sub.add_parser("assemble", help="compose captions per target from raw.jsonl")
    p.add_argument("run_dir")
    p.add_argument("--targets", default="sdxl,flux")
    p.add_argument("--trigger", default="", help="LoRA trigger word prepended to every caption")
    p.add_argument("--hybrid-preset", default="keywords", help="tags, keywords, balanced, descriptive, prose")
    p.add_argument("--refine-model", default=None, help="OpenAI-compatible chat model for validated rewrites")
    p.add_argument("--refine-url", default=None)
    p.add_argument("--refine-key", default=None)
    p.add_argument(
        "--refine-variants",
        default="training,training_prose",
        help="variants to rewrite; add identity,wardrobe,setting,action to refine the index vocabulary",
    )
    p.set_defaults(func=cmd_assemble)

    p = sub.add_parser("index", help="build the tag index, groups and identity QA")
    p.add_argument("run_dir")
    p.add_argument("--target", default="sdxl", help="which captions.<target>.jsonl to index")
    p.add_argument("--taxonomy", default=None, help="JSON with synonyms/parents (see taxonomy.example.json)")
    p.add_argument("--trigger", default="")
    p.add_argument("--min-share", type=float, default=0.6, help="share of a name's images for identity consensus")
    p.add_argument("--no-objects", action="store_true", help="leave unclassified tags out of the index")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("query", help="search the index")
    p.add_argument("run_dir")
    p.add_argument("--all", nargs="*", default=[], metavar="CAT:TAG", help="every term must match")
    p.add_argument("--any", nargs="*", default=[], metavar="CAT:TAG", help="at least one must match")
    p.add_argument("--not", dest="exclude", nargs="*", default=[], metavar="CAT:TAG", help="none may match")
    p.add_argument("--name", nargs="*", default=[], help="restrict to these name folders")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("export", help="write a training dataset (symlinks + .txt)")
    p.add_argument("run_dir")
    p.add_argument("dest")
    p.add_argument("--target", default="sdxl")
    p.add_argument("--variant", default=None, help="default: training (sdxl) / training_prose (flux)")
    p.add_argument("--name", nargs="*", default=[], help="only these name folders")
    p.add_argument("--ids", default=None, help="file of image_ids (e.g. saved 'query' output)")
    p.add_argument("--single-person", action="store_true", help="skip images flagged as multi-person")
    p.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    p.set_defaults(func=cmd_export)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    args = build_parser().parse_args(argv)
    if getattr(args, "command", None) == "export" and args.variant is None:
        args.variant = "training_prose" if args.target in ("flux", "sd3") else "training"
    args.func(args)


if __name__ == "__main__":
    main()
