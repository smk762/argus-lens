"""``CaptionResult.metadata["backends"]`` records which models made a caption (#188)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from PIL import Image

from argus_lens.backends.hybrid import HybridPipeline
from argus_lens.backends.openai_compat import OpenAICompatBackend
from argus_lens.engine import ArgusLens
from tests.test_eval import _StubProse, _StubTag

_IMG = Image.new("RGB", (8, 8))
_KEYS = {"tag", "tag_model", "prose", "prose_model", "prompt_preset"}


class _ModelProse(_StubProse):
    """Prose stub served by a named model, like openai-compat."""

    name = "openai-compat"
    model_id = "qwen3-vl:8b-instruct"


def _hybrid(prose_backend: Any | None = None) -> ArgusLens:
    """A hybrid engine over the stubs (or *prose_backend* on the prose side)."""
    prose = prose_backend or _StubProse("A woman in a red dress.")
    return ArgusLens(backend=HybridPipeline(tag_backend=_StubTag("1girl, red_dress"), prose_backend=prose))


def test_a_hybrid_records_both_stages() -> None:
    """Both stages are named; a prose model with a ``model_id`` is recorded."""
    backends = _hybrid(_ModelProse("A woman.")).caption(_IMG).metadata["backends"]
    assert backends == {
        "tag": "stub-tag",
        "tag_model": None,
        "prose": "openai-compat",
        "prose_model": "qwen3-vl:8b-instruct",
        "prompt_preset": None,
    }


def test_a_prose_only_backend_has_no_tag_stage() -> None:
    """``tag`` is null when no tagger ran."""
    backends = ArgusLens(backend=_ModelProse("A woman.")).caption(_IMG).metadata["backends"]
    assert (backends["tag"], backends["prose"], backends["prose_model"]) == (
        None,
        "openai-compat",
        "qwen3-vl:8b-instruct",
    )


def test_a_tagger_alone_has_no_prose_stage() -> None:
    """A standalone tagger fills the tag side, as inference routes it, and ``prose`` is null."""
    backends = ArgusLens(backend=_StubTag("1girl")).caption(_IMG).metadata["backends"]
    assert backends == {"tag": "stub-tag", "tag_model": None, "prose": None, "prose_model": None, "prompt_preset": None}


@pytest.mark.parametrize(("prompt", "preset"), [("grounded", "grounded"), (None, "straightforward")])
def test_openai_compat_records_its_preset(prompt: str | None, preset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``PROMPT_PRESETS`` name is recorded, including the default."""
    monkeypatch.delenv("ARGUS_OPENAI_COMPAT_PROMPT", raising=False)
    backend = OpenAICompatBackend(model_id="qwen3-vl:8b-instruct", prompt=prompt)
    assert backend.prompt_preset == preset
    assert backend.model_name == "qwen3-vl:8b-instruct"


def test_metadata_never_carries_the_url_the_key_or_custom_prompt_text() -> None:
    """A base URL can name a private host, a key is a secret, and a custom prompt is the user's text."""
    backend = OpenAICompatBackend(
        model_id="qwen3-vl:8b-instruct",
        base_url="http://private-host.lan:11434/v1",
        api_key="sk-secret-key",
        prompt="Describe the secret project's photo.",
    )
    engine = ArgusLens(backend=HybridPipeline(tag_backend=_StubTag("1girl"), prose_backend=backend))
    backends = engine._backends_metadata()
    assert backends["prompt_preset"] == "custom"
    dumped = json.dumps(backends)
    assert not [s for s in ("private-host", "11434", "sk-secret", "secret project") if s in dumped]


def test_every_live_path_and_the_lineage_record_carry_it() -> None:
    """Single, batch and stream captions all record it, and the lineage recorder sees it."""
    recorded: list[dict] = []

    class _Recorder:
        def record(self, asset: Any, result: Any, **_: Any) -> None:
            recorded.append(result.metadata.get("backends"))

        def close(self) -> None:
            pass

    engine = _hybrid()
    engine._recorder = _Recorder()
    results = [engine.caption(_IMG)]
    results += list(engine.caption_batch([_IMG], names=["a"]).values())
    results += [result for _, result in engine.caption_stream([_IMG], names=["b"])]
    assert len(results) == 3
    assert all(set(r.metadata["backends"]) == _KEYS for r in results)
    assert len(recorded) == 3 and all(r is not None for r in recorded)
