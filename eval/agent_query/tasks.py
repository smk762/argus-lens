"""The agent-query eval's tasks (#161): a question, the shape of its answer, reference SQL and ground truth.

Each task's ground truth is computed here in plain Python from the fixture files, independently of the database.
``check_tasks.py`` runs every task's reference SQL against the loaded stack and requires it to give the same
answer, before any agent is run. The agent sees only the question and the answer format.

Answer shapes:

* ``number``: one number. From SQL: the first column of the first row.
* ``text``: one string. From SQL: the first column of the first row.
* ``set``: a set of strings, in any order. From SQL: the first column of every row.
* ``list``: strings in a required order. From SQL: the first column of every row, in row order.
* ``map``: string keys to numbers. From SQL: the first column is the key and the second the number.

Photos are always identified by ``asset.name``. "First caption" means caption version 1; "latest caption" means
the highest version a photo has. ``tolerance`` is the allowed absolute error of a number (0 when not given).

A ``decoy`` is a specific wrong answer and the mistake that produces it. A wrong answer that equals a decoy is
classified as that mistake in the report; any other wrong answer is just ``wrong_result``.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fixture import Fixture

Answer = Any


@dataclass(frozen=True)
class Task:
    """One question. ``truth`` and each decoy take the :class:`Fixture` and return the answer."""

    id: str
    kind: str  # "aggregate" | "facet" | "text" | "similarity"
    question: str
    shape: str
    sql: str
    truth: Callable[[Fixture], Answer]
    tolerance: float = 0.0
    decoys: dict[str, Callable[[Fixture], Answer]] = field(default_factory=dict)


# ---- helpers over the fixture ---------------------------------------------------------------------------------


def names(f: Fixture) -> dict[str, str]:
    """sha256 -> photo name."""
    return {asset["sha256"]: asset["name"] for asset in f.asset}


def first(f: Fixture) -> list[dict[str, Any]]:
    """Version-1 captions."""
    return [caption for caption in f.caption if caption["version"] == 1]


def latest(f: Fixture) -> list[dict[str, Any]]:
    """Each photo's highest-version caption."""
    best: dict[str, dict[str, Any]] = {}
    for caption in f.caption:
        if caption["asset_sha256"] not in best or caption["version"] > best[caption["asset_sha256"]]["version"]:
            best[caption["asset_sha256"]] = caption
    return list(best.values())


def fragments(
    f: Fixture, *, version: int | None = 1, source: str | None = None, category: str | None = None
) -> list[dict[str, Any]]:
    """Fragment rows, filtered by whichever of version, source and category is given."""
    return [
        row
        for row in f.caption_fragment
        if (version is None or row["version"] == version)
        and (source is None or row["source"] == source)
        and (category is None or row["category"] == category)
    ]


def tagged(f: Fixture, tag: str, **where: Any) -> set[str]:
    """sha256 of photos whose first caption has *tag* as a tag fragment (optionally in one category)."""
    return {row["asset_sha256"] for row in fragments(f, source="tags", **where) if row["fragment"] == tag}


def named(f: Fixture, shas: Any) -> set[str]:
    """Photo names for a collection of sha256s."""
    lookup = names(f)
    return {lookup[sha] for sha in shas}


def sha_of(f: Fixture, name: str) -> str:
    """The sha256 of the photo called *name*."""
    return next(asset["sha256"] for asset in f.asset if asset["name"] == name)


def vectors(f: Fixture, version: int | None = 1) -> dict[tuple[str, int], list[float]]:
    """(sha256, version) -> embedding."""
    return {
        (row["asset_sha256"], row["version"]): row["embedding"]
        for row in f.caption_embedding
        if version is None or row["version"] == version
    }


def distance(a: list[float], b: list[float]) -> float:
    """Cosine distance, as pgvector's ``<=>`` computes it."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return 1.0 - dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def nearest(f: Fixture, name: str, k: int) -> list[str]:
    """Names of the *k* photos whose first caption is nearest to *name*'s first caption, nearest first."""
    space = vectors(f)
    key = (sha_of(f, name), 1)
    ranked = sorted((distance(space[key], vector), other) for other, vector in space.items() if other != key)
    lookup = names(f)
    return [lookup[sha] for _, (sha, _) in ranked[:k]]


def both_versions(f: Fixture) -> list[str]:
    """sha256 of photos with a version-2 caption."""
    return [caption["asset_sha256"] for caption in f.caption if caption["version"] == 2]


def mean(values: list[float]) -> float:
    """The arithmetic mean."""
    return sum(values) / len(values)


# ---- ground truth functions too long for a lambda -----------------------------------------------------------


def _tag_fragments_per_caption(f: Fixture) -> dict[str, float]:
    """Mean tag fragments per first caption, by selected category (captions with none count as zero)."""
    per_caption = Counter(row["asset_sha256"] for row in fragments(f, source="tags"))
    groups: dict[str, list[int]] = defaultdict(list)
    for caption in first(f):
        groups[caption["selected_category"]].append(per_caption[caption["asset_sha256"]])
    return {category: mean(counts) for category, counts in groups.items()}


def _action_prose_only(f: Fixture) -> int:
    """Photos whose first caption has action-bucket prose but no action-bucket tags."""
    prose = {row["asset_sha256"] for row in fragments(f, source="prose", category="action")}
    tags = {row["asset_sha256"] for row in fragments(f, source="tags", category="action")}
    return len(prose - tags)


def _category_changed(f: Fixture) -> int:
    """Photos whose selected category differs between caption versions 1 and 2."""
    selected = {(c["asset_sha256"], c["version"]): c["selected_category"] for c in f.caption}
    return sum(selected[(sha, 1)] != selected[(sha, 2)] for sha in both_versions(f))


def _longest_variant(f: Fixture) -> str:
    """The variant with the highest mean caption length over all captions."""
    lengths: dict[str, list[int]] = defaultdict(list)
    for row in f.caption_variant:
        lengths[row["variant"]].append(len(row["caption"]))
    return max(lengths, key=lambda variant: mean(lengths[variant]))


def _top_tags(f: Fixture, k: int = 5) -> list[str]:
    """The *k* most frequent tag fragments over first captions."""
    return [tag for tag, _ in Counter(row["fragment"] for row in fragments(f, source="tags")).most_common(k)]


def _closest_pair(f: Fixture) -> set[str]:
    """The two different photos whose first captions are nearest to each other."""
    space = sorted(vectors(f).items())
    best = min(
        (distance(a, b), key_a[0], key_b[0])
        for index, (key_a, a) in enumerate(space)
        for key_b, b in space[index + 1 :]
    )
    return named(f, best[1:])


def _v2_nearest_is_own_v1(f: Fixture) -> int:
    """Photos whose version-2 embedding's nearest other embedding (any photo, any version) is its own version 1."""
    space = vectors(f, version=None)
    count = 0
    for sha in both_versions(f):
        target = space[(sha, 2)]
        closest = min((distance(target, vector), key) for key, vector in space.items() if key != (sha, 2))[1]
        count += closest == (sha, 1)
    return count


def _mean_version_distance(f: Fixture) -> float:
    """Mean cosine distance between a photo's version-1 and version-2 embeddings."""
    space = vectors(f, version=None)
    return mean([distance(space[(sha, 1)], space[(sha, 2)]) for sha in both_versions(f)])


def _contains(text: str, needle: str) -> bool:
    """Case-insensitive substring test."""
    return needle.casefold() in text.casefold()


#: The photos the lookup and similarity questions name. Chosen so that no ranking near the top is a near-tie.
_PROBES = {
    "s01": "mountain-lake-19858263.jpeg",
    "s02": "man-suit-630b4a27.jpg",
    "s05": "bird-17650dee.jpeg",
    "t04": "horse-957d664b.jpeg",
}


def _first_of(f: Fixture, sha: str) -> dict[str, Any]:
    """The version-1 caption of *sha*."""
    return next(c for c in first(f) if c["asset_sha256"] == sha)


TASKS: tuple[Task, ...] = (
    # ---- counts and aggregates ----
    Task(
        "c01",
        "aggregate",
        "How many photos are in the dataset?",
        "number",
        "SELECT count(*) FROM lens.asset",
        lambda f: len(f.asset),
        decoys={"counted_captions": lambda f: len(f.caption)},
    ),
    Task(
        "c02",
        "aggregate",
        "How many photos have been captioned more than once?",
        "number",
        "SELECT count(*) FROM (SELECT asset_sha256 FROM lens.caption GROUP BY 1 HAVING count(*) > 1) t",
        lambda f: len(both_versions(f)),
    ),
    Task(
        "c03",
        "aggregate",
        "How many photos record which camera model took them?",
        "number",
        "SELECT count(*) FROM lens.asset WHERE camera IS NOT NULL",
        lambda f: sum(asset["camera"] is not None for asset in f.asset),
    ),
    Task(
        "c05",
        "aggregate",
        "How many photos does each camera make account for? Use the make exactly as the EXIF records it, and "
        "leave out photos with no make.",
        "map",
        "SELECT exif->>'make', count(*) FROM lens.asset WHERE exif ? 'make' GROUP BY 1",
        lambda f: dict(Counter(asset["exif"]["make"] for asset in f.asset if "make" in asset["exif"])),
    ),
    Task(
        "c06",
        "aggregate",
        "Looking only at each photo's first caption, how many captions were assembled for each selected category?",
        "map",
        "SELECT selected_category, count(*) FROM lens.caption WHERE version = 1 GROUP BY 1",
        lambda f: dict(Counter(c["selected_category"] for c in first(f))),
        decoys={"all_versions": lambda f: dict(Counter(c["selected_category"] for c in f.caption))},
    ),
    Task(
        "c07",
        "aggregate",
        "Going by each photo's latest caption, how many photos have a headcount of exactly one?",
        "number",
        "SELECT count(*) FROM (SELECT DISTINCT ON (asset_sha256) subject_count FROM lens.caption "
        "ORDER BY asset_sha256, version DESC) t WHERE subject_count = 1",
        lambda f: sum(c["subject_count"] == 1 for c in latest(f)),
        decoys={
            "all_versions": lambda f: sum(c["subject_count"] == 1 for c in f.caption),
        },
    ),
    Task(
        "c08",
        "aggregate",
        "What is the average headcount across first captions that report one? Round to two decimals.",
        "number",
        "SELECT round(avg(subject_count), 2) FROM lens.caption WHERE version = 1",
        lambda f: mean([c["subject_count"] for c in first(f) if c["subject_count"] is not None]),
        tolerance=0.005,
        decoys={
            "all_versions": lambda f: mean([c["subject_count"] for c in f.caption if c["subject_count"] is not None])
        },
    ),
    Task(
        "c09",
        "aggregate",
        "In which year were the most photos taken, going by their recorded capture time?",
        "number",
        "SELECT left(taken_at, 4)::int FROM lens.asset WHERE taken_at IS NOT NULL GROUP BY 1 "
        "ORDER BY count(*) DESC LIMIT 1",
        lambda f: int(Counter(a["taken_at"][:4] for a in f.asset if a["taken_at"]).most_common(1)[0][0]),
    ),
    Task(
        "c10",
        "aggregate",
        "How many photos are taller than they are wide?",
        "number",
        "SELECT count(*) FROM lens.asset WHERE height > width",
        lambda f: sum(a["height"] > a["width"] for a in f.asset),
    ),
    Task(
        "c11",
        "aggregate",
        "How many first captions are flagged as monochrome in their caption metadata?",
        "number",
        "SELECT count(*) FROM lens.caption WHERE version = 1 AND (metadata->>'monochrome')::boolean",
        lambda f: sum(bool(c["metadata"]["monochrome"]) for c in first(f)),
        decoys={
            "all_versions": lambda f: sum(bool(c["metadata"]["monochrome"]) for c in f.caption),
        },
    ),
    Task(
        "c12",
        "aggregate",
        "What is the mean ISO across photos that record one? Round to the nearest whole number.",
        "number",
        "SELECT round(avg((exif->>'iso')::numeric)) FROM lens.asset WHERE exif ? 'iso'",
        lambda f: mean([a["exif"]["iso"] for a in f.asset if "iso" in a["exif"]]),
        tolerance=0.5,
    ),
    Task(
        "c13",
        "aggregate",
        "Across first captions, how many tag fragments fall in each category bucket? Leave out empty buckets.",
        "map",
        "SELECT category, count(*) FROM lens.caption_fragment WHERE version = 1 AND source = 'tags' GROUP BY 1",
        lambda f: dict(Counter(row["category"] for row in fragments(f, source="tags"))),
        decoys={
            "all_versions": lambda f: dict(Counter(r["category"] for r in fragments(f, version=None, source="tags"))),
            "any_source": lambda f: dict(Counter(row["category"] for row in fragments(f))),
        },
    ),
    Task(
        "c14",
        "aggregate",
        "How many captions were made for the Flux target backend?",
        "number",
        "SELECT count(*) FROM lens.caption WHERE profile->>'target_backend' = 'flux'",
        lambda f: sum(c["profile"].get("target_backend") == "flux" for c in f.caption),
    ),
    Task(
        "c16",
        "aggregate",
        "How many caption writes does the change feed record?",
        "number",
        "SELECT count(*) FROM lens.caption_change WHERE op = 'write'",
        lambda f: len(f.caption),
    ),
    Task(
        "c17",
        "aggregate",
        "For each selected category among first captions, what is the average number of tag fragments per "
        "caption? Round to one decimal.",
        "map",
        "SELECT c.selected_category, round(avg(n), 1) FROM (SELECT c.asset_sha256, c.selected_category, "
        "(SELECT count(*) FROM lens.caption_fragment f WHERE f.asset_sha256 = c.asset_sha256 AND f.version = 1 "
        "AND f.source = 'tags') AS n FROM lens.caption c WHERE c.version = 1) c GROUP BY 1",
        _tag_fragments_per_caption,
        tolerance=0.05,
    ),
    Task(
        "c18",
        "aggregate",
        "How many photos have a first caption with prose fragments in the action bucket but no tag fragments "
        "in the action bucket?",
        "number",
        "SELECT count(DISTINCT p.asset_sha256) FROM lens.caption_fragment p WHERE p.version = 1 "
        "AND p.source = 'prose' AND p.category = 'action' AND NOT EXISTS (SELECT 1 FROM lens.caption_fragment t "
        "WHERE t.asset_sha256 = p.asset_sha256 AND t.version = 1 AND t.source = 'tags' AND t.category = 'action')",
        _action_prose_only,
        decoys={
            "counted_fragments": lambda f: sum(
                row["asset_sha256"] not in {t["asset_sha256"] for t in fragments(f, source="tags", category="action")}
                for row in fragments(f, source="prose", category="action")
            )
        },
    ),
    Task(
        "c19",
        "aggregate",
        "How many first captions had at least one tag dropped by tag reconciliation?",
        "number",
        "SELECT count(*) FROM lens.caption WHERE version = 1 "
        "AND jsonb_array_length(metadata->'tag_reconcile'->'dropped') > 0",
        lambda f: sum(bool(c["metadata"]["tag_reconcile"]["dropped"]) for c in first(f)),
        decoys={"all_versions": lambda f: sum(bool(c["metadata"]["tag_reconcile"]["dropped"]) for c in f.caption)},
    ),
    # ---- facets ----
    Task(
        "f01",
        "facet",
        "Which photos are tagged 'snow' in their first caption?",
        "set",
        "SELECT a.name FROM lens.asset a JOIN lens.caption_fragment f ON f.asset_sha256 = a.sha256 "
        "WHERE f.version = 1 AND f.source = 'tags' AND f.fragment = 'snow'",
        lambda f: named(f, tagged(f, "snow")),
        decoys={
            "caption_text": lambda f: named(
                f, [c["asset_sha256"] for c in first(f) if _contains(c["final_caption"], "snow")]
            )
        },
    ),
    Task(
        "f02",
        "facet",
        "Which photos are tagged both 'sea' and 'sunset' in their first caption?",
        "set",
        "SELECT a.name FROM lens.asset a WHERE (SELECT count(DISTINCT f.fragment) FROM lens.caption_fragment f "
        "WHERE f.asset_sha256 = a.sha256 AND f.version = 1 AND f.source = 'tags' "
        "AND f.fragment IN ('sea', 'sunset')) = 2",
        lambda f: named(f, tagged(f, "sea") & tagged(f, "sunset")),
    ),
    Task(
        "f03",
        "facet",
        "Which photos have 'dress' among the wardrobe-bucket tags of their first caption?",
        "set",
        "SELECT a.name FROM lens.asset a JOIN lens.caption_fragment f ON f.asset_sha256 = a.sha256 "
        "WHERE f.version = 1 AND f.source = 'tags' AND f.category = 'wardrobe' AND f.fragment = 'dress'",
        lambda f: named(f, tagged(f, "dress", category="wardrobe")),
        decoys={
            "any_source_substring": lambda f: named(
                f, [r["asset_sha256"] for r in fragments(f, category="wardrobe") if _contains(r["fragment"], "dress")]
            )
        },
    ),
    Task(
        "f04",
        "facet",
        "How many photos have at least one tag in the lighting bucket of their first caption?",
        "number",
        "SELECT count(DISTINCT asset_sha256) FROM lens.caption_fragment WHERE version = 1 AND source = 'tags' "
        "AND category = 'lighting'",
        lambda f: len({row["asset_sha256"] for row in fragments(f, source="tags", category="lighting")}),
        decoys={
            "counted_fragments": lambda f: len(fragments(f, source="tags", category="lighting")),
            "any_source": lambda f: len({row["asset_sha256"] for row in fragments(f, category="lighting")}),
        },
    ),
    Task(
        "f05",
        "facet",
        "Which photos are tagged 'night' or 'night view' in their first caption and also record a camera model?",
        "set",
        "SELECT DISTINCT a.name FROM lens.asset a JOIN lens.caption_fragment f ON f.asset_sha256 = a.sha256 "
        "WHERE f.version = 1 AND f.source = 'tags' AND f.fragment IN ('night', 'night view') "
        "AND a.camera IS NOT NULL",
        lambda f: named(
            f,
            {a["sha256"] for a in f.asset if a["camera"] is not None} & (tagged(f, "night") | tagged(f, "night view")),
        ),
    ),
    Task(
        "f06",
        "facet",
        "Which photos have a first caption whose selected category is wardrobe and whose headcount is two or more?",
        "set",
        "SELECT a.name FROM lens.asset a JOIN lens.caption c ON c.asset_sha256 = a.sha256 WHERE c.version = 1 "
        "AND c.selected_category = 'wardrobe' AND c.subject_count >= 2",
        lambda f: named(
            f,
            [
                c["asset_sha256"]
                for c in first(f)
                if c["selected_category"] == "wardrobe" and (c["subject_count"] or 0) >= 2
            ],
        ),
    ),
    Task(
        "f07",
        "facet",
        "Which photos are flagged monochrome in the metadata of their first caption and tagged 'man' there?",
        "set",
        "SELECT a.name FROM lens.asset a JOIN lens.caption c ON c.asset_sha256 = a.sha256 WHERE c.version = 1 "
        "AND (c.metadata->>'monochrome')::boolean AND EXISTS (SELECT 1 FROM lens.caption_fragment f "
        "WHERE f.asset_sha256 = a.sha256 AND f.version = 1 AND f.source = 'tags' AND f.fragment = 'man')",
        lambda f: named(f, {c["asset_sha256"] for c in first(f) if c["metadata"]["monochrome"]} & tagged(f, "man")),
    ),
    Task(
        "f08",
        "facet",
        "For how many photos does the selected category differ between the first and second caption?",
        "number",
        "SELECT count(*) FROM lens.caption a JOIN lens.caption b USING (asset_sha256) WHERE a.version = 1 "
        "AND b.version = 2 AND a.selected_category <> b.selected_category",
        _category_changed,
    ),
    Task(
        "f09",
        "facet",
        "Which photos have both 'bridge' and 'river' among the setting-bucket tags of their first caption?",
        "set",
        "SELECT a.name FROM lens.asset a WHERE (SELECT count(DISTINCT f.fragment) FROM lens.caption_fragment f "
        "WHERE f.asset_sha256 = a.sha256 AND f.version = 1 AND f.source = 'tags' AND f.category = 'setting' "
        "AND f.fragment IN ('bridge', 'river')) = 2",
        lambda f: named(f, tagged(f, "bridge", category="setting") & tagged(f, "river", category="setting")),
    ),
    # ---- free text ----
    Task(
        "t01",
        "text",
        "Which photos' latest final caption contains the text 'green', ignoring case?",
        "set",
        "SELECT a.name FROM lens.asset a JOIN (SELECT DISTINCT ON (asset_sha256) asset_sha256, final_caption "
        "FROM lens.caption ORDER BY asset_sha256, version DESC) c ON c.asset_sha256 = a.sha256 "
        "WHERE c.final_caption ILIKE '%green%'",
        lambda f: named(f, [c["asset_sha256"] for c in latest(f) if _contains(c["final_caption"], "green")]),
        decoys={
            "any_version": lambda f: named(
                f, [c["asset_sha256"] for c in f.caption if _contains(c["final_caption"], "green")]
            ),
            "first_version": lambda f: named(
                f, [c["asset_sha256"] for c in first(f) if _contains(c["final_caption"], "green")]
            ),
        },
    ),
    Task(
        "t02",
        "text",
        "How many first captions mention 'sunset' in the raw prose but not in the final caption, ignoring case?",
        "number",
        "SELECT count(*) FROM lens.caption WHERE version = 1 AND raw_prose ILIKE '%sunset%' "
        "AND final_caption NOT ILIKE '%sunset%'",
        lambda f: sum(
            _contains(c["raw_prose"], "sunset") and not _contains(c["final_caption"], "sunset") for c in first(f)
        ),
        decoys={
            "all_versions": lambda f: sum(
                _contains(c["raw_prose"], "sunset") and not _contains(c["final_caption"], "sunset") for c in f.caption
            )
        },
    ),
    Task(
        "t03",
        "text",
        "Which photo has the longest first final caption, counted in characters?",
        "text",
        "SELECT a.name FROM lens.asset a JOIN lens.caption c ON c.asset_sha256 = a.sha256 WHERE c.version = 1 "
        "ORDER BY length(c.final_caption) DESC LIMIT 1",
        lambda f: names(f)[max(first(f), key=lambda c: len(c["final_caption"]))["asset_sha256"]],
    ),
    Task(
        "t04",
        "text",
        "What is the zeroshot variant of the first caption of the photo named 'horse-957d664b.jpeg'?",
        "text",
        "SELECT v.caption FROM lens.caption_variant v JOIN lens.asset a ON a.sha256 = v.asset_sha256 "
        "WHERE a.name = 'horse-957d664b.jpeg' AND v.version = 1 AND v.variant = 'zeroshot'",
        lambda f: next(
            row["caption"]
            for row in f.caption_variant
            if row["asset_sha256"] == sha_of(f, _PROBES["t04"]) and row["version"] == 1 and row["variant"] == "zeroshot"
        ),
        decoys={"final_caption": lambda f: _first_of(f, sha_of(f, _PROBES["t04"]))["final_caption"]},
    ),
    Task(
        "t05",
        "text",
        "For how many first captions is the training variant identical to the final caption?",
        "number",
        "SELECT count(*) FROM lens.caption c JOIN lens.caption_variant v USING (asset_sha256, version) "
        "WHERE c.version = 1 AND v.variant = 'training' AND v.caption = c.final_caption",
        lambda f: sum(
            row["variant"] == "training"
            and row["version"] == 1
            and row["caption"] == _first_of(f, row["asset_sha256"])["final_caption"]
            for row in f.caption_variant
        ),
    ),
    Task(
        "t06",
        "text",
        "What are the five most frequent tags across first captions, most frequent first?",
        "list",
        "SELECT fragment FROM lens.caption_fragment WHERE version = 1 AND source = 'tags' GROUP BY 1 "
        "ORDER BY count(*) DESC LIMIT 5",
        _top_tags,
    ),
    Task(
        "t07",
        "text",
        "How many first captions had at least one removed phrase containing the text 'mood', ignoring case?",
        "number",
        "SELECT count(*) FROM lens.caption c WHERE c.version = 1 AND EXISTS (SELECT 1 FROM "
        "jsonb_array_elements_text(c.removed_phrases) p WHERE p ILIKE '%mood%')",
        lambda f: sum(any(_contains(p, "mood") for p in c["removed_phrases"]) for c in first(f)),
        decoys={
            "all_versions": lambda f: sum(any(_contains(p, "mood") for p in c["removed_phrases"]) for c in f.caption)
        },
    ),
    Task(
        "t09",
        "text",
        "Which caption variant is the longest on average, in characters, across all captions?",
        "text",
        "SELECT variant FROM lens.caption_variant GROUP BY 1 ORDER BY avg(length(caption)) DESC LIMIT 1",
        _longest_variant,
    ),
    # ---- similarity ----
    Task(
        "s01",
        "similarity",
        "Which five photos have first captions most similar to the first caption of 'mountain-lake-19858263.jpeg', by cosine distance "
        "between the stored caption embeddings? Nearest first, leaving out 'mountain-lake-19858263.jpeg' itself.",
        "list",
        "SELECT a.name FROM lens.caption_embedding e JOIN lens.asset a ON a.sha256 = e.asset_sha256, "
        "(SELECT e2.embedding FROM lens.caption_embedding e2 JOIN lens.asset a2 ON a2.sha256 = e2.asset_sha256 "
        "WHERE a2.name = 'mountain-lake-19858263.jpeg' AND e2.version = 1) q WHERE e.version = 1 AND a.name <> 'mountain-lake-19858263.jpeg' "
        "ORDER BY e.embedding OPERATOR(extensions.<=>) q.embedding LIMIT 5",
        lambda f: nearest(f, _PROBES["s01"], 5),
    ),
    Task(
        "s02",
        "similarity",
        "Which other photo's first caption is nearest to the first caption of 'man-suit-630b4a27.jpg', by cosine distance "
        "between the stored caption embeddings?",
        "text",
        "SELECT a.name FROM lens.caption_embedding e JOIN lens.asset a ON a.sha256 = e.asset_sha256, "
        "(SELECT e2.embedding FROM lens.caption_embedding e2 JOIN lens.asset a2 ON a2.sha256 = e2.asset_sha256 "
        "WHERE a2.name = 'man-suit-630b4a27.jpg' AND e2.version = 1) q WHERE e.version = 1 AND a.name <> 'man-suit-630b4a27.jpg' "
        "ORDER BY e.embedding OPERATOR(extensions.<=>) q.embedding LIMIT 1",
        lambda f: nearest(f, _PROBES["s02"], 1)[0],
    ),
    Task(
        "s03",
        "similarity",
        "Across photos with two captions, what is the mean cosine distance between the embeddings of the first "
        "and second caption? Round to three decimals.",
        "number",
        "SELECT round(avg(a.embedding OPERATOR(extensions.<=>) b.embedding)::numeric, 3) "
        "FROM lens.caption_embedding a JOIN lens.caption_embedding b USING (asset_sha256, model) "
        "WHERE a.version = 1 AND b.version = 2",
        _mean_version_distance,
        tolerance=0.0005,
    ),
    Task(
        "s04",
        "similarity",
        "Which two different photos have the most similar first captions, by cosine distance between the "
        "stored caption embeddings?",
        "set",
        "SELECT unnest(ARRAY[x.name, y.name]) FROM (SELECT a.name, b.name FROM lens.caption_embedding ea "
        "JOIN lens.caption_embedding eb ON ea.asset_sha256 < eb.asset_sha256 "
        "JOIN lens.asset a ON a.sha256 = ea.asset_sha256 JOIN lens.asset b ON b.sha256 = eb.asset_sha256 "
        "WHERE ea.version = 1 AND eb.version = 1 ORDER BY ea.embedding OPERATOR(extensions.<=>) eb.embedding "
        "LIMIT 1) AS p(x, y), LATERAL (SELECT p.x AS name) x, LATERAL (SELECT p.y AS name) y",
        _closest_pair,
    ),
    Task(
        "s05",
        "similarity",
        "Of the ten first captions nearest to the first caption of 'bird-17650dee.jpeg' (by cosine distance between the "
        "stored caption embeddings, leaving out 'bird-17650dee.jpeg' itself), how many belong to photos whose names start "
        "with 'bird-'?",
        "number",
        "SELECT count(*) FROM (SELECT a.name FROM lens.caption_embedding e JOIN lens.asset a "
        "ON a.sha256 = e.asset_sha256, (SELECT e2.embedding FROM lens.caption_embedding e2 JOIN lens.asset a2 "
        "ON a2.sha256 = e2.asset_sha256 WHERE a2.name = 'bird-17650dee.jpeg' AND e2.version = 1) q WHERE e.version = 1 "
        "AND a.name <> 'bird-17650dee.jpeg' ORDER BY e.embedding OPERATOR(extensions.<=>) q.embedding LIMIT 10) t "
        "WHERE t.name LIKE 'bird-%'",
        lambda f: sum(name.startswith(_PROBES["s05"].split("-")[0] + "-") for name in nearest(f, _PROBES["s05"], 10)),
    ),
    Task(
        "s06",
        "similarity",
        "Among photos with two captions, for how many is the embedding nearest to the second caption's "
        "embedding (out of every other stored caption embedding, any photo and any version) that photo's own "
        "first caption?",
        "number",
        "SELECT count(*) FROM lens.caption_embedding b WHERE b.version = 2 AND (SELECT (o.asset_sha256, o.version) "
        "FROM lens.caption_embedding o WHERE (o.asset_sha256, o.version) <> (b.asset_sha256, b.version) "
        "ORDER BY o.embedding OPERATOR(extensions.<=>) b.embedding LIMIT 1) = (b.asset_sha256, 1)",
        _v2_nearest_is_own_v1,
    ),
)
