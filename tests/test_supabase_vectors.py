"""Caption embeddings in pgvector, through both write paths (#161).

The row helpers are tested everywhere. The rest needs the local Supabase stack (``make supabase-start``), whose
database has pgvector, and skips without it; see ``test_supabase_export`` for the variables.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from argus_lens.exporters.dataset import embedding_row, parse_vector, vector_literal
from tests.test_dataset_export import _all_rows, _dataset

pytest.importorskip("supabase", reason="the supabase extra is not installed")
from postgrest.exceptions import APIError  # noqa: E402

from argus_lens.exporters.supabase import SupabaseDatasetExporter  # noqa: E402
from tests.test_supabase_export import ANON_KEY, PG_URL, URL, needs_pg, needs_stack, stack  # noqa: E402, F401

MODEL, DIMS = "test-embedder", 8


def _vector(index: int, dims: int = DIMS) -> list[float]:
    """A made-up embedding for caption *index*: every value is exact in single precision, no two are parallel."""
    return [0.125 * (1 + (index * (position + 3)) % 7) for position in range(dims)]


def _cosine_distance(a: list[float], b: list[float]) -> float:
    """1 - cos(a, b), as pgvector's ``<=>`` computes it."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return 1 - dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def _embeddings(model: str = MODEL, dims: int = DIMS) -> list[dict[str, Any]]:
    """One embedding row per caption of the test dataset."""
    return [embedding_row(asset.sha256, 1, model, _vector(i, dims)) for i, (asset, _) in enumerate(_dataset())]


def _expected(query: list[float], k: int) -> list[str]:
    """The asset hashes the search must return for *query*, closest first, ties by hash."""
    scored = [(_cosine_distance(query, _vector(i)), asset.sha256) for i, (asset, _) in enumerate(_dataset())]
    return [sha for _, sha in sorted(scored)[:k]]


# --- everywhere ---


def test_vector_text_form_round_trips_and_refuses_what_is_not_a_vector() -> None:
    """Floats go to pgvector's text form and back; an empty vector, a NaN or an infinity is refused."""
    assert vector_literal([1, 2.5, -3]) == "[1.0,2.5,-3.0]"
    assert parse_vector(vector_literal(_vector(4))) == _vector(4)
    assert parse_vector([1, 2]) == [1.0, 2.0]
    for bad in ([], [1.0, float("nan")], [float("inf")]):
        with pytest.raises(ValueError, match="at least one value"):
            vector_literal(bad)
    row = embedding_row("a" * 64, 2, MODEL, [0.5, 0.25])
    assert row == {"asset_sha256": "a" * 64, "version": 2, "model": MODEL, "embedding": "[0.5,0.25]"}
    with pytest.raises(ValueError, match="name of the model"):
        embedding_row("a" * 64, 1, "", [0.5])


# --- the local stack ---


@needs_stack
def test_stack_embeddings_round_trip_and_rewrite_in_place(stack) -> None:  # noqa: F811
    """Embeddings go in and come back the same; writing them again, or changed, leaves one row per key."""
    stack.write_many(_all_rows())
    rows = _embeddings()
    assert stack.run(stack._exporter.write_embeddings(rows)) == len(rows)
    read = stack.run(stack._exporter.read_embeddings())
    assert sorted(read, key=lambda r: r["asset_sha256"]) == read and len(read) == len(rows)
    assert {r["asset_sha256"]: r["embedding"] for r in read} == {
        r["asset_sha256"]: parse_vector(r["embedding"]) for r in rows
    }

    stack.run(stack._exporter.write_embeddings(rows))  # a repeat changes nothing
    changed = embedding_row(rows[0]["asset_sha256"], 1, MODEL, [0.5] * DIMS)
    stack.run(stack._exporter.write_embeddings([changed]))
    raw = stack.run(stack._exporter.read_embeddings())
    # Count the stored rows themselves: a dict keyed by asset would fold a duplicate row into one.
    assert len(raw) == len(rows) and len({(r["asset_sha256"], r["version"], r["model"]) for r in raw}) == len(raw)
    read = {r["asset_sha256"]: r["embedding"] for r in raw}
    assert read[rows[0]["asset_sha256"]] == [0.5] * DIMS


@needs_stack
def test_stack_nearest_returns_the_closest_captions_in_order(stack) -> None:  # noqa: F811
    """The search returns what a cosine distance computed here says it should, closest first."""
    stack.write_many(_all_rows())
    stack.run(stack._exporter.write_embeddings(_embeddings()))
    for query in (_vector(2), _vector(5), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]):
        found = stack.run(stack._exporter.nearest(query, MODEL, 4))
        assert [r["asset_sha256"] for r in found] == _expected(query, 4)
        assert [r["version"] for r in found] == [1] * 4
        distances = [r["distance"] for r in found]
        assert distances == sorted(distances)
        want = sorted(_cosine_distance(query, _vector(i)) for i in range(len(_dataset())))[:4]
        assert distances == pytest.approx(want, abs=1e-6)
    assert stack.run(stack._exporter.nearest(_vector(2), MODEL, 1))[0]["distance"] == pytest.approx(0, abs=1e-6)
    assert stack.run(stack._exporter.nearest(_vector(2), "another-model", 4)) == []


@needs_stack
def test_stack_models_of_different_sizes_share_the_table(stack) -> None:  # noqa: F811
    """Two models with different vector lengths coexist; a query of the wrong length is an error, not a guess."""
    stack.write_many(_all_rows())
    stack.run(stack._exporter.write_embeddings(_embeddings()))
    stack.run(stack._exporter.write_embeddings(_embeddings("small-model", 3)))
    found = stack.run(stack._exporter.nearest(_vector(1, 3), "small-model", 2))
    assert found[0]["asset_sha256"] == _dataset()[1][0].sha256
    assert len(stack.run(stack._exporter.read_embeddings())) == 2 * len(_dataset())
    with pytest.raises(APIError) as caught:
        stack.run(stack._exporter.nearest(_vector(1, 3), MODEL, 2))
    assert "different vector dimensions" in caught.value.message


@needs_stack
def test_stack_embedding_needs_its_caption_and_goes_with_it(stack) -> None:  # noqa: F811
    """An embedding for a caption that is not there is refused; deleting the caption deletes its embedding."""
    with pytest.raises(APIError) as caught:
        stack.run(stack._exporter.write_embeddings(_embeddings()[:1]))
    assert caught.value.code == "23503"  # foreign_key_violation
    stack.write_many(_all_rows())
    stack.run(stack._exporter.write_embeddings(_embeddings()))
    client = stack._exporter._client
    sha = _dataset()[0][0].sha256
    stack.run(client.schema("lens").table("asset").delete(returning="minimal").eq("sha256", sha).execute())
    left = stack.run(stack._exporter.read_embeddings())
    assert len(left) == len(_dataset()) - 1 and sha not in {r["asset_sha256"] for r in left}


@needs_stack
def test_stack_embeddings_are_closed_to_the_publishable_key(stack) -> None:  # noqa: F811
    """Only the secret key reads embeddings or runs the search."""
    import supabase

    if not ANON_KEY:
        pytest.skip("set LENS_TEST_SUPABASE_ANON_KEY (the local stack's publishable key)")
    stack.write_many(_all_rows())
    stack.run(stack._exporter.write_embeddings(_embeddings()))
    outsider = SupabaseDatasetExporter(supabase.create_client(URL, ANON_KEY))
    for call in (lambda: outsider.nearest(_vector(1), MODEL, 3), outsider.read_embeddings):
        with pytest.raises(APIError) as caught:
            call()
        assert caught.value.code == "42501"  # insufficient_privilege


@needs_pg
def test_stack_and_plain_postgres_paths_agree_on_embeddings(stack) -> None:  # noqa: F811
    """Embeddings written by either path read back, and search, identically through either path."""
    from argus_lens.exporters.postgres import PostgresDatasetExporter

    with PostgresDatasetExporter(PG_URL) as plain:
        plain.ensure_vector_schema()
        plain.ensure_vector_schema()  # safe to repeat, and a no-op where the migration already ran
        stack.write_many(_all_rows())
        half = len(_dataset()) // 2
        assert plain.write_embeddings(_embeddings()[:half]) == half  # psycopg writes one half
        stack.run(stack._exporter.write_embeddings(_embeddings()[half:]))  # the client the other
        assert plain.write_embeddings(_embeddings()[:half]) == half  # and a repeat changes nothing
        via_client = stack.run(stack._exporter.read_embeddings())
        assert plain.read_embeddings() == via_client and len(via_client) == len(_dataset())
        for query in (_vector(0), _vector(6)):
            assert plain.nearest(query, MODEL, 5) == stack.run(stack._exporter.nearest(query, MODEL, 5))
            assert [r["asset_sha256"] for r in plain.nearest(query, MODEL, 5)] == _expected(query, 5)


@needs_pg
def test_stack_rewritten_caption_text_drops_its_embeddings(stack) -> None:  # noqa: F811
    """write_captions with new text for a caption drops its embeddings; the same text again keeps them."""
    import dataclasses

    from argus_lens.exporters.dataset import result_to_rows
    from argus_lens.exporters.postgres import PostgresDatasetExporter

    with PostgresDatasetExporter(PG_URL) as plain:
        plain.ensure_vector_schema()  # the trigger, on a stack whose migration ran before it existed
    stack.write_many(_all_rows())
    stack.run(stack._exporter.write_embeddings(_embeddings()))
    stack.write_many(_all_rows())  # the same text again
    assert len(stack.run(stack._exporter.read_embeddings())) == len(_dataset())
    asset, result = _dataset()[0]
    changed = dataclasses.replace(result, final_caption=result.final_caption + " at dusk")
    stack.write_many([result_to_rows(asset, changed, lens_version="9.9.9")])
    left = stack.run(stack._exporter.read_embeddings())
    assert len(left) == len(_dataset()) - 1 and asset.sha256 not in {r["asset_sha256"] for r in left}
