"""Tests for the claim-level faithfulness metric (argus_lens.eval.faithfulness)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from argus_lens.eval.dataset import EvalItem, load_dataset
from argus_lens.eval.faithfulness import OpenAICompatJudge, faithfulness, parse_score, split_claims
from argus_lens.eval.metrics import compute_metrics
from argus_lens.eval.report import compare_to_baseline, format_scorecard
from argus_lens.eval.runner import judge_saved, run_eval
from argus_lens.reconcile.verifiers import openai_compat
from argus_lens.types import CaptionResult
from tests.test_eval import _stub_engine, _write_image

_IMAGE = Image.new("RGB", (8, 8), (10, 20, 30))


class _KeywordJudge:
    """Scores 5 for any claim mentioning a listed word, 95 otherwise; records every call."""

    name = "keyword"
    model_id = "keyword-judge"

    def __init__(self, false_words: tuple[str, ...] = ("dragon",), unparseable: tuple[str, ...] = ()) -> None:
        self.false_words = false_words
        self.unparseable = unparseable
        self.calls: list[list[str]] = []

    def score_claims(self, image: Image.Image, claims: list[str]) -> list[float | None]:  # noqa: D102
        self.calls.append(list(claims))
        out: list[float | None] = []
        for claim in claims:
            low = claim.lower()
            if any(w in low for w in self.unparseable):
                out.append(None)
            else:
                out.append(5.0 if any(w in low for w in self.false_words) else 95.0)
        return out


class _BrokenJudge:
    """A judge whose endpoint is down."""

    name = "broken"
    model_id = "broken-judge"

    def score_claims(self, image: Image.Image, claims: list[str]) -> list[float | None]:  # noqa: D102
        raise httpx.ConnectError("connection refused")


# --------------------------------------------------------------------------- #
# Parsing and splitting
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("85", 85.0),
        ("Score: 12.5", 12.5),
        ("<think>maybe 20, maybe 30</think>\n90", 90.0),
        ("<think>The image shows 2 people", None),  # cut off by max_tokens: scratch numbers are no score
        ("150", None),
        ("I cannot tell.", None),
        ("", None),
    ],
)
def test_parse_score(answer: str, expected: float | None) -> None:
    """The first 0–100 number outside a think block is the score."""
    assert parse_score(answer) == expected


def test_split_claims_drops_trigger_repeats_and_punctuation() -> None:
    """Underscores become spaces; the trigger, repeats and letterless fragments go."""
    text = "ohwx, red_dress, 1girl. A woman stands; Red dress, ...,  42 ,\nsmiling"
    assert split_claims(text, trigger_word="OHWX") == ["red dress", "1girl", "A woman stands", "smiling"]


# --------------------------------------------------------------------------- #
# Scoring one caption
# --------------------------------------------------------------------------- #


def test_faithfulness_scores_raw_and_final_and_judges_shared_claims_once() -> None:
    """Raw has a hallucinated dragon the final caption dropped; shared claims hit the judge once."""
    result = CaptionResult(
        final_caption="ohwx, a woman, red dress",
        raw_prose="A woman. A dragon overhead.",
        raw_tags="red_dress",
    )
    judge = _KeywordJudge()

    out = faithfulness(judge, _IMAGE, result, trigger_word="ohwx")

    assert len(judge.calls) == 1
    assert sorted(c.lower() for c in judge.calls[0]) == ["a dragon overhead", "a woman", "red dress"]
    assert out["raw"]["claims"] == 3
    assert out["raw"]["unsupported"] == 1
    assert out["raw"]["rate"] == pytest.approx(1 / 3)
    assert out["final"]["unsupported"] == 0
    assert out["final"]["rate"] == 0.0


def test_faithfulness_unparseable_scores_abstain_and_empty_text_is_none() -> None:
    """A claim the judge didn't score leaves the rate's denominator; no text means no side."""
    result = CaptionResult(final_caption="a cat, a hat")
    out = faithfulness(_KeywordJudge(false_words=("cat",), unparseable=("hat",)), _IMAGE, result)

    assert out["raw"] is None
    assert out["final"]["scored"] == 1
    assert out["final"]["rate"] == 1.0

    all_abstain = faithfulness(_KeywordJudge(unparseable=("cat", "hat")), _IMAGE, result)
    assert all_abstain["final"]["rate"] is None


def test_threshold_decides_unsupported() -> None:
    """A score below the threshold is unsupported; at or above it is not."""
    result = CaptionResult(final_caption="a dragon")
    assert faithfulness(_KeywordJudge(), _IMAGE, result, threshold=5.0)["final"]["unsupported"] == 0
    assert faithfulness(_KeywordJudge(), _IMAGE, result, threshold=5.1)["final"]["unsupported"] == 1


def test_judge_error_keeps_the_other_metrics() -> None:
    """An unreachable judge is recorded under faithfulness, not raised."""
    result = CaptionResult(final_caption="a cat", raw_tags="red_dress", raw_prose="a red dress")
    metrics = compute_metrics(EvalItem(image=Path("x.png")), result, image=_IMAGE, judge=_BrokenJudge())

    assert "ConnectError" in metrics["faithfulness"]["error"]
    assert metrics["contradiction"]["count"] == 0


def test_no_judge_means_no_faithfulness() -> None:
    """Without a judge the key is present and None."""
    metrics = compute_metrics(EvalItem(image=Path("x.png")), CaptionResult(final_caption="a cat"), image=_IMAGE)
    assert metrics["faithfulness"] is None


# --------------------------------------------------------------------------- #
# The OpenAI-compatible judge
# --------------------------------------------------------------------------- #


def _served(chat: openai_compat.VisionChat, handler) -> None:  # noqa: ANN001
    """Answer *chat*'s requests from *handler* (cortex's ``_http`` injection point), with no network."""
    chat._http = httpx.Client(base_url=chat.base_url, headers=chat.headers, transport=httpx.MockTransport(handler))


def test_openai_compat_judge_sends_one_request_per_claim_with_one_encoding(monkeypatch) -> None:
    """Each claim is one chat completion carrying the same image, the claim and the key."""
    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", "judge:8000")  # cortex 0.20: else the key isn't sent over http
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append({"url": str(request.url), "json": body, "auth": request.headers.get("authorization")})
        answer = "10" if "dragon" in body["messages"][0]["content"][0]["text"] else "90"
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    judge = OpenAICompatJudge(model_id="qwen-vl", base_url="http://judge:8000/v1/", api_key="sk-test")
    _served(judge._chat, handler)

    assert judge.score_claims(_IMAGE, ["a dragon", "a woman"]) == [10.0, 90.0]
    assert [r["url"] for r in requests] == ["http://judge:8000/v1/chat/completions"] * 2
    assert requests[0]["json"]["model"] == "qwen-vl"
    assert requests[0]["auth"] == "Bearer sk-test"
    images = {r["json"]["messages"][0]["content"][1]["image_url"]["url"] for r in requests}
    assert len(images) == 1
    assert images.pop().startswith("data:image/png;base64,")


def test_vision_chat_tolerates_empty_choices() -> None:
    """A server with no choices yields an empty answer, which parses to no score."""
    chat = openai_compat.VisionChat("http://j/v1")
    _served(chat, lambda request: httpx.Response(200, json={"choices": []}))
    assert chat.ask("m", "data:x", "q") == ""


def test_vision_chat_joins_list_content_parts() -> None:
    """List-form content parts have their string text fields joined; non-text parts are skipped."""
    parts = [
        {"type": "text", "text": "9"},
        {"type": "image", "text": None},
        {"type": "refusal"},
        {"type": "text", "text": "0"},
    ]
    chat = openai_compat.VisionChat("http://j/v1")
    _served(chat, lambda request: httpx.Response(200, json={"choices": [{"message": {"content": parts}}]}))
    assert chat.ask("m", "data:x", "q") == "90"

    _served(
        chat, lambda request: httpx.Response(200, json={"choices": [{"message": {"content": [{"type": "refusal"}]}}]})
    )
    assert chat.ask("m", "data:x", "q") == ""


@pytest.mark.parametrize("content", [{"score": 90}, 90, True])
def test_vision_chat_coerces_non_string_content_to_empty_string(content: object) -> None:
    """Non-string, non-list message content yields ``""`` instead of leaking a non-str value."""
    chat = openai_compat.VisionChat("http://j/v1")
    _served(chat, lambda request: httpx.Response(200, json={"choices": [{"message": {"content": content}}]}))
    result = chat.ask("m", "data:x", "q")
    assert result == ""
    assert isinstance(result, str)


def test_the_judge_and_the_verifier_call_through_cortex_remote_backend() -> None:
    """Both chat callers use one cortex ``RemoteBackend`` transport (#172)."""
    from argus_cortex.backends import RemoteBackend

    from argus_lens.reconcile.verifiers.openai_compat import OpenAICompatVQAVerifier

    assert isinstance(OpenAICompatJudge(model_id="m")._chat, RemoteBackend)
    assert isinstance(OpenAICompatVQAVerifier()._chat, RemoteBackend)


@pytest.mark.parametrize(
    "reply",
    [httpx.Response(500, text="boom"), httpx.Response(401), httpx.Response(200, content=b"<html>not json</html>")],
)
def test_a_bad_reply_is_a_backend_error_and_is_sent_once(reply: httpx.Response) -> None:
    """A bad status or body raises cortex's one error type, and the claim is never re-sent."""
    from argus_cortex.backends import BackendError

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return reply

    chat = openai_compat.VisionChat("http://j/v1")
    _served(chat, handler)
    with pytest.raises(BackendError):
        chat.ask("m", "data:x", "q")
    assert len(calls) == 1


def test_a_read_timeout_is_not_retried() -> None:
    """A timeout after the request was sent may have run the inference, so it is not sent again."""
    from argus_cortex.backends import BackendError

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ReadTimeout("slow", request=request)

    chat = openai_compat.VisionChat("http://j/v1")
    _served(chat, handler)
    with pytest.raises(BackendError):
        chat.ask("m", "data:x", "q")
    assert len(calls) == 1


def _unreachable(calls: list[httpx.Request]):  # noqa: ANN202
    """A handler that records each request and fails it before it reaches the server."""

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ConnectError("blackholed", request=request)

    return handler


def test_ask_retries_a_connect_error_up_to_its_attempts() -> None:
    """A request that never reached the server is re-sent, as many times as *attempts* allows."""
    from argus_cortex.backends import BackendError

    calls: list[httpx.Request] = []
    chat = openai_compat.VisionChat("http://j/v1")
    _served(chat, _unreachable(calls))
    with pytest.raises(BackendError):
        chat.ask("m", "data:x", "q", attempts=2)
    assert len(calls) == 2


def test_the_reconcile_verifier_tries_an_unreachable_host_once() -> None:
    """Mid-caption, a blackholed VQA host costs one connect timeout per dispute, not three (#184)."""
    from argus_cortex.backends import BackendError

    from argus_lens.reconcile.types import AttributeDispute
    from argus_lens.reconcile.verifiers.openai_compat import OpenAICompatVQAVerifier

    calls: list[httpx.Request] = []
    verifier = OpenAICompatVQAVerifier(base_url="http://vqa/v1")
    _served(verifier._chat, _unreachable(calls))
    dispute = AttributeDispute(kind="color", subject="dress", tags_say=("red",), prose_says=("blue",))
    with pytest.raises(BackendError):
        verifier.verify(_IMAGE, dispute)
    assert len(calls) == 1


# --------------------------------------------------------------------------- #
# Runner, report and gate
# --------------------------------------------------------------------------- #


def test_run_eval_aggregates_faithfulness(tmp_path: Path) -> None:
    """A judged run reports raw and final rates, the paired delta and the judge config."""
    _write_image(tmp_path / "one.png")
    _write_image(tmp_path / "two.png")
    engine = _stub_engine(tags="red_dress, 1girl", prose="A woman in a red dress. A dragon flies overhead.")

    scorecard = run_eval(engine, load_dataset(tmp_path), judge=_KeywordJudge(), judge_threshold=40.0)

    a = scorecard.aggregates
    first = scorecard.per_item[0].metrics["faithfulness"]
    assert a["unsupported_rate_raw_mean"] == pytest.approx(first["raw"]["rate"])
    assert a["unsupported_rate_raw_mean"] > 0
    assert a["unsupported_rate_final_mean"] == pytest.approx(first["final"]["rate"])
    assert a["assembly_unsupported_delta_mean"] == pytest.approx(first["final"]["rate"] - first["raw"]["rate"])
    assert a["faithfulness_errors"] == 0
    assert scorecard.config["judge_model"] == "keyword-judge"
    assert scorecard.config["judge_threshold"] == 40.0
    text = format_scorecard(scorecard)
    assert "unsupported claims: final" in text
    assert "judge: keyword-judge" in text


def test_run_eval_counts_judge_errors_and_omits_rows_without_a_judge(tmp_path: Path) -> None:
    """Judge errors are counted per image; an unjudged run has no faithfulness rows."""
    _write_image(tmp_path / "one.png")
    engine = _stub_engine(tags="red_dress", prose="a red dress")

    broken = run_eval(engine, load_dataset(tmp_path), judge=_BrokenJudge())
    assert broken.n_errors == 0
    assert broken.aggregates["faithfulness_errors"] == 1
    assert broken.aggregates["unsupported_rate_final_mean"] is None

    plain = run_eval(engine, load_dataset(tmp_path))
    assert plain.aggregates["faithfulness_errors"] is None
    assert plain.config["judge_model"] is None
    assert "unsupported claims" not in format_scorecard(plain)


def test_gate_flags_a_rise_in_final_unsupported_rate_only() -> None:
    """The final rate is gated; the raw rate and the delta are descriptive."""
    base = {"unsupported_rate_final_mean": 0.10, "unsupported_rate_raw_mean": 0.10}
    cur = {"unsupported_rate_final_mean": 0.20, "unsupported_rate_raw_mean": 0.50}
    comparison = compare_to_baseline(cur, base)
    assert comparison["regressions"] == ["unsupported_rate_final_mean"]


def test_split_claims_drops_a_trigger_with_underscores() -> None:
    """The trigger is normalised like the claims: ``sks_person`` is the fragment "sks person"."""
    assert split_claims("sks_person, red_dress. A woman stands", trigger_word="sks_person") == [
        "red dress",
        "A woman stands",
    ]
    assert split_claims("ohwx  style, a barn", trigger_word=" OHWX_style ") == ["a barn"]


# --------------------------------------------------------------------------- #
# Judging a saved scorecard
# --------------------------------------------------------------------------- #


def _two_images(root: Path) -> Path:
    root.mkdir()
    _write_image(root / "one.png")
    _write_image(root / "two.png", (10, 200, 10))
    return root


def test_judging_a_saved_run_matches_judging_it_live(tmp_path: Path) -> None:
    """A saved run, its images moved and renamed, gets the scorecard a live judge gives."""
    images = _two_images(tmp_path / "there")
    engine = _stub_engine(tags="red_dress, ohwx", prose="A woman in a red dress. A dragon flies overhead.")
    live = run_eval(engine, load_dataset(images), judge=_KeywordJudge(), judge_threshold=40.0, trigger_word="ohwx")
    # The live run with its verdicts removed, not a second run: training tag dropout varies between captionings.
    saved = json.loads(json.dumps(live.to_dict()))
    for row in saved["per_item"]:
        row["metrics"]["faithfulness"] = None
    here = tmp_path / "here"
    images.rename(here)
    (here / "one.png").rename(here / "zzz.png")

    judge = _KeywordJudge()
    later = judge_saved(saved, load_dataset(here), judge, judge_threshold=40.0)

    assert later.to_dict() == live.to_dict()
    assert later.aggregates["unsupported_rate_raw_mean"] > 0
    assert len(judge.calls) == 2


def test_judging_a_saved_run_keeps_its_errors_and_records_judge_failures(tmp_path: Path) -> None:
    """An image that failed to caption stays an error; a judge outage is counted, not raised."""
    images = _two_images(tmp_path / "set")
    (images / "bad.png").write_bytes(b"not an image")
    saved = run_eval(_stub_engine(tags="red_dress", prose="a red dress"), load_dataset(images)).to_dict()

    out = judge_saved(saved, load_dataset(images), _BrokenJudge())

    assert (out.n, out.n_errors, out.aggregates["faithfulness_errors"]) == (3, 1, 2)


def test_a_saved_run_that_cannot_be_judged_is_refused_before_any_judge_call(tmp_path: Path) -> None:
    """A changed image, a scorecard from before the option, or another JSON file raises ValueError."""
    images = _two_images(tmp_path / "set")
    saved = run_eval(_stub_engine(tags="red_dress", prose="a red dress"), load_dataset(images)).to_dict()
    old = json.loads(json.dumps(saved))
    for row in old["per_item"]:
        del row["image_sha256"]
    judge = _KeywordJudge()

    with pytest.raises(ValueError, match="predates"):
        judge_saved(old, load_dataset(images), judge)
    with pytest.raises(ValueError, match="not a scorecard"):
        judge_saved({"aggregates": {}}, load_dataset(images), judge)
    _write_image(images / "two.png", (0, 0, 0))
    with pytest.raises(ValueError, match="1 captioned image"):
        judge_saved(saved, load_dataset(images), judge)
    assert judge.calls == []


def test_cli_judges_a_saved_scorecard_without_building_a_captioner(tmp_path: Path, monkeypatch) -> None:
    """``eval --judge-saved`` writes a judged scorecard; bad option pairs exit 1."""
    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from argus_lens.cli import app

    images = _two_images(tmp_path / "set")
    report, out = tmp_path / "saved.json", tmp_path / "judged.json"
    engine = _stub_engine(tags="red_dress", prose="A red dress. A dragon.")
    report.write_text(json.dumps(run_eval(engine, load_dataset(images)).to_dict()), encoding="utf-8")
    monkeypatch.setattr(OpenAICompatJudge, "score_claims", lambda _self, _image, claims: [5.0] * len(claims))

    def _no_engine(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("captioner built")

    monkeypatch.setattr("argus_lens.ArgusLens", _no_engine)
    base = ["eval", str(images), "--judge-saved", str(report)]

    done = CliRunner().invoke(app, [*base, "--judge-model", "j", "-o", str(out)])
    assert done.exit_code == 0, done.output
    judged = json.loads(out.read_text(encoding="utf-8"))
    assert judged["config"]["judge_model"] == "j"
    assert judged["aggregates"]["unsupported_rate_final_mean"] == 1.0

    assert CliRunner().invoke(app, base).exit_code == 1
    assert CliRunner().invoke(app, [*base, "--judge-model", "j", "--clip"]).exit_code == 1
