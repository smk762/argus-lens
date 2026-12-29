"""CLI tests: single-image --output path and the serve bind address."""

import re
import sys
import types

import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner  # noqa: E402

import argus_lens  # noqa: E402
from argus_lens.cli import app  # noqa: E402
from argus_lens.types import CaptionResult  # noqa: E402


class _FakeEngine:
    """Stands in for ArgusLens: no model, a fixed caption."""

    def __init__(self, **_kwargs) -> None:
        """Accept and ignore the CLI's engine kwargs."""

    def caption(self, path, **_kwargs) -> CaptionResult:
        """Return a canned caption for any image."""
        return CaptionResult(final_caption="a cat")


def test_caption_output_writes_the_named_file(tmp_path, monkeypatch):
    """--output lands at exactly the given path, and the message names it."""
    monkeypatch.setattr(argus_lens, "ArgusLens", _FakeEngine)
    monkeypatch.setenv("ARGUS_REFINE", "off")
    image = tmp_path / "img.png"
    image.write_bytes(b"")
    out = tmp_path / "out" / "mine.json"
    res = CliRunner().invoke(app, ["caption", str(image), "-f", "json", "-o", str(out), "--no-refine"])
    assert res.exit_code == 0, res.output
    assert out.exists()
    assert not (out.parent / "captions.json").exists()
    assert f"Exported to {out}" in res.output


def test_caption_directory_input_with_output_is_refused_not_ignored(tmp_path, monkeypatch):
    """-o with a directory as the input was dropped while the command reported success: it is a usage error before any model."""

    def _no_engine(**_kwargs):
        raise AssertionError("no engine should be built")

    monkeypatch.setattr(argus_lens, "ArgusLens", _no_engine)
    monkeypatch.setenv("ARGUS_REFINE", "off")
    (tmp_path / "img.png").write_bytes(b"")
    out = tmp_path / "results.jsonl"
    res = CliRunner().invoke(app, ["caption", str(tmp_path), "-f", "jsonl", "-o", str(out), "--no-refine"])
    assert res.exit_code == 2  # click's usage error
    plain = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", res.output).replace("│", " ").split())  # CI renders rich colour
    assert "single image" in plain
    assert not out.exists()


def test_caption_output_naming_a_directory_is_refused(tmp_path, monkeypatch):
    """-o that names an existing directory is a usage error before any model, not a crash after one."""

    def _no_engine(**_kwargs):
        raise AssertionError("no engine should be built")

    monkeypatch.setattr(argus_lens, "ArgusLens", _no_engine)
    monkeypatch.setenv("ARGUS_REFINE", "off")
    image = tmp_path / "img.png"
    image.write_bytes(b"")
    outdir = tmp_path / "outdir"
    outdir.mkdir()
    res = CliRunner().invoke(app, ["caption", str(image), "-f", "jsonl", "-o", str(outdir), "--no-refine"])
    assert res.exit_code == 2  # click's usage error
    plain = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", res.output).replace("│", " ").split())
    assert "names a directory" in plain


def test_caption_output_refuses_to_overwrite_existing_file_without_flag(tmp_path, monkeypatch):
    """Single-image --output refuses to overwrite an existing file unless --overwrite is passed."""

    def _no_engine(**_kwargs):
        raise AssertionError("no engine should be built")

    monkeypatch.setattr(argus_lens, "ArgusLens", _no_engine)
    monkeypatch.setenv("ARGUS_REFINE", "off")
    image = tmp_path / "img.png"
    image.write_bytes(b"")
    out = tmp_path / "mine.json"
    out.write_text("keep me", encoding="utf-8")

    res = CliRunner().invoke(app, ["caption", str(image), "-f", "json", "-o", str(out), "--no-refine"])
    assert res.exit_code == 2  # click's usage error
    plain = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", res.output).replace("│", " ").split())
    assert "--overwrite" in plain
    assert out.read_text(encoding="utf-8") == "keep me"

    monkeypatch.setattr(argus_lens, "ArgusLens", _FakeEngine)
    res_ok = CliRunner().invoke(
        app, ["caption", str(image), "-f", "json", "-o", str(out), "--overwrite", "--no-refine"]
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert out.read_text(encoding="utf-8") != "keep me"


def test_caption_directory_exits_nonzero_on_replay_misses(tmp_path, monkeypatch):
    """A directory replay run finishes the batch, reports misses, and exits 1 instead of 0."""
    from argus_lens.backends.replay import ReplayMiss

    class _ReplayDirEngine(_FakeEngine):
        def caption_directory(self, directory, *, on_miss=None, **_kwargs):
            if on_miss is not None:
                on_miss("missing.png", ReplayMiss(uri="missing.png"))
            return {"good.png": CaptionResult(final_caption="a cat")}

    monkeypatch.setattr(argus_lens, "ArgusLens", _ReplayDirEngine)
    monkeypatch.setenv("ARGUS_REFINE", "off")
    (tmp_path / "good.png").write_bytes(b"")
    (tmp_path / "missing.png").write_bytes(b"")

    res = CliRunner().invoke(app, ["caption", str(tmp_path), "--backend", "replay", "--no-refine"])
    assert res.exit_code == 1
    assert "Captioned 1 images" in res.output
    assert "1 image(s) had no recorded caption (replay miss)" in res.output


def _capture_serve(monkeypatch, args):
    """Run `serve` with uvicorn/create_app stubbed; return the uvicorn.run kwargs."""
    seen = {}
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: seen.update(kw)))
    pytest.importorskip("fastapi")
    import argus_lens.server

    monkeypatch.setattr(argus_lens.server, "create_app", lambda **kw: object())
    res = CliRunner().invoke(app, ["serve", *args])
    assert res.exit_code == 0, res.output
    return seen


def test_serve_binds_loopback_by_default(monkeypatch):
    """A plain `serve` listens on 127.0.0.1 only."""
    assert _capture_serve(monkeypatch, [])["host"] == "127.0.0.1"


def test_serve_host_override(monkeypatch):
    """--host 0.0.0.0 still exposes the server (as the Docker images do)."""
    assert _capture_serve(monkeypatch, ["--host", "0.0.0.0"])["host"] == "0.0.0.0"


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost", "0.0.0.0", "192.168.1.5"])
def test_serve_closes_admin_unload_without_a_token_on_every_bind_address(monkeypatch, host):
    """Without ARGUS_ADMIN_TOKEN, the app `serve` builds answers /admin/unload with a 503 whatever it binds:
    loopback earns no exemption, since a same-host proxy makes every caller arrive from loopback (ADR 0019,
    pack 342b09dbd4)."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    built = {}
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda app, **kw: built.update(app=app)))
    monkeypatch.delenv("ARGUS_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("LENS_SOURCE_PATH", raising=False)
    res = CliRunner().invoke(app, ["serve", "--host", host])
    assert res.exit_code == 0, res.output
    client = TestClient(built["app"], client=("127.0.0.1", 50000))
    assert client.post("/admin/unload").status_code == 503


@pytest.mark.parametrize("kind", ["missing", "directory", "not_utf8"])
def test_eval_bad_baseline_fails_before_the_run(tmp_path, monkeypatch, kind):
    """An unreadable --baseline is a clean exit 1 before any captioning happens."""
    from PIL import Image

    import argus_lens.eval as lens_eval

    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (8, 8)).save(images / "a.png")
    baseline = tmp_path / "baseline.json"
    if kind == "directory":
        baseline.mkdir()
    elif kind == "not_utf8":
        baseline.write_bytes(b"\xff\xfe\x00bad")
    ran: list[bool] = []

    def _fake_run_eval(*_args, **_kwargs):
        """Record that the expensive eval run started."""
        ran.append(True)
        raise RuntimeError("eval ran")

    monkeypatch.setattr(argus_lens, "ArgusLens", _FakeEngine)
    monkeypatch.setattr(lens_eval, "run_eval", _fake_run_eval)
    result = CliRunner().invoke(app, ["eval", str(images), "--baseline", str(baseline)])
    assert result.exit_code == 1
    assert not ran
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Could not read baseline" in result.output


def test_ram_vocab_build_saves_partial_descriptions_on_ctrl_c(tmp_path, monkeypatch):
    """Ctrl-C mid-way through description writing still saves the completed tags."""
    import json

    from argus_lens.backends._ram import describe

    class _InterruptedWriter:
        """Writes one tag's descriptions, then the user hits Ctrl-C."""

        model_id = "fake"
        base_url = "http://fake"

        def __init__(self, **_kwargs) -> None:
            """Accept and ignore the endpoint settings."""

        def describe_all(self, tags, *, on_progress=None, into):
            """Fill the first tag, then interrupt."""
            into[tags[0]] = ["a description"]
            raise KeyboardInterrupt

        def close(self) -> None:
            """Nothing to close."""

    monkeypatch.setattr(describe, "DescriptionWriter", _InterruptedWriter)
    source = tmp_path / "tags.txt"
    source.write_text("dress\nhat\n", "utf-8")
    out = tmp_path / "pack"
    result = CliRunner().invoke(app, ["ram-vocab", "build", str(source), "--out", str(out), "--name", "x"])
    assert result.exit_code != 0
    saved = json.loads((out / "descriptions.partial.json").read_text("utf-8"))
    assert saved == {"dress": ["a description"], "hat": []}


def test_ram_vocab_build_failed_partial_write_keeps_the_earlier_partial_file(tmp_path, monkeypatch):
    """A write that fails while the partial file is being rewritten leaves the earlier one (paid for) intact."""
    import json

    from argus_lens import cli as cli_module
    from argus_lens.backends._ram import describe

    class _InterruptedWriter:
        """Fills the first tag, then the user hits Ctrl-C."""

        model_id = "fake"
        base_url = "http://fake"

        def __init__(self, **_kwargs) -> None:
            """Accept and ignore the endpoint settings."""

        def describe_all(self, tags, *, on_progress=None, into):
            """Fill the first tag, then interrupt."""
            into[tags[0]] = ["new description"]
            raise KeyboardInterrupt

        def close(self) -> None:
            """Nothing to close."""

    monkeypatch.setattr(describe, "DescriptionWriter", _InterruptedWriter)
    source = tmp_path / "tags.txt"
    source.write_text("dress\nhat\n", "utf-8")
    out = tmp_path / "pack"
    out.mkdir()
    earlier = {"dress": ["paid for earlier"], "hat": []}
    (out / "descriptions.partial.json").write_text(json.dumps(earlier), "utf-8")
    # The write of the new partial file fails once the file is open (a lone surrogate cannot be encoded as UTF-8).
    monkeypatch.setattr(cli_module.json, "dumps", lambda *_a, **_k: "\ud800")
    result = CliRunner().invoke(app, ["ram-vocab", "build", str(source), "--out", str(out), "--name", "x"])
    assert result.exit_code != 0
    assert json.loads((out / "descriptions.partial.json").read_text("utf-8")) == earlier
    assert sorted(p.name for p in out.iterdir()) == ["descriptions.partial.json"]


def test_caption_reads_api_keys_from_files(tmp_path, monkeypatch):
    """--api-key-file, --verifier-key-file, and --refine-key-file pass trimmed secrets without putting them in argv."""
    from argus_lens import cli as cli_module
    from argus_lens import refine as refine_mod

    seen: dict[str, object] = {}

    class _CaptureEngine(_FakeEngine):
        def __init__(self, **kwargs) -> None:
            seen["engine"] = kwargs

    class _CaptureRewriter:
        def __init__(self, **kwargs) -> None:
            seen["refiner"] = kwargs

    monkeypatch.setattr(argus_lens, "ArgusLens", _CaptureEngine)
    monkeypatch.setattr(
        cli_module,
        "_make_verifier",
        lambda _rec, _url, _mod, key, *_rest: seen.update(verifier_key=key) or None,
    )
    monkeypatch.setattr(refine_mod, "OpenAICompatRewriter", _CaptureRewriter)
    monkeypatch.setattr(refine_mod, "Refiner", lambda rw, **_kw: rw)
    monkeypatch.delenv("ARGUS_REFINE", raising=False)
    monkeypatch.delenv("ARGUS_LENS_REFINE", raising=False)

    image = tmp_path / "img.png"
    image.write_bytes(b"")
    api_f = tmp_path / "api.key"
    ver_f = tmp_path / "ver.key"
    ref_f = tmp_path / "ref.key"
    api_f.write_text("sk-cloud-123\n", encoding="utf-8")
    ver_f.write_text("  sk-ver-456\n", encoding="utf-8")
    ref_f.write_text("sk-ref-789\r\n", encoding="utf-8")

    res = CliRunner().invoke(
        app,
        [
            "caption",
            str(image),
            "--api-key-file",
            str(api_f),
            "--verifier-key-file",
            str(ver_f),
            "--refine-key-file",
            str(ref_f),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["engine"]["api_key"] == "sk-cloud-123"
    assert seen["verifier_key"] == "sk-ver-456"
    assert seen["refiner"]["api_key"] == "sk-ref-789"


def test_caption_rejects_both_key_flag_and_key_file(tmp_path, monkeypatch):
    """Passing both --api-key and --api-key-file is refused with exit code 2 before building an engine."""

    def _no_engine(**_kwargs):
        raise AssertionError("no engine should be built")

    monkeypatch.setattr(argus_lens, "ArgusLens", _no_engine)
    monkeypatch.setenv("ARGUS_REFINE", "off")
    image = tmp_path / "img.png"
    image.write_bytes(b"")
    key_f = tmp_path / "api.key"
    key_f.write_text("sk-file\n", encoding="utf-8")

    res = CliRunner().invoke(
        app, ["caption", str(image), "--api-key", "sk-arg", "--api-key-file", str(key_f), "--no-refine"]
    )
    assert res.exit_code == 2
    plain = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", res.output).replace("│", " ").split())
    assert "not both" in plain


def _run_reconcile(tmp_path, monkeypatch, *args: str, base_url: str | None):
    """Run ``caption --reconcile openai-compat`` with the backend's key in the env; return the result and engine kwargs."""
    seen: dict[str, object] = {}

    class _CaptureEngine(_FakeEngine):
        def __init__(self, **kwargs) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(argus_lens, "ArgusLens", _CaptureEngine)
    for name in ("ARGUS_OPENAI_COMPAT_BASE_URL", "ARGUS_LENS_OPENAI_COMPAT_BASE_URL", "ARGUS_LENS_POSE_URL"):
        monkeypatch.delenv(name, raising=False)
    if base_url:
        monkeypatch.setenv("ARGUS_LENS_OPENAI_COMPAT_BASE_URL", base_url)
    monkeypatch.setenv("ARGUS_LENS_OPENAI_COMPAT_API_KEY", "sk-env-verifier")
    image = tmp_path / "img.png"
    image.write_bytes(b"")
    argv = ["caption", str(image), "--no-refine", "--reconcile", "openai-compat", *args]
    return CliRunner().invoke(app, argv), seen


@pytest.mark.parametrize(
    ("base_url", "verifier_url"),
    [
        ("https://vlm.example/v1", "https://VLM.example:443/other"),
        (None, "http://localhost:11434/v1"),
        (None, None),
    ],
)
def test_caption_verifier_key_falls_back_to_env(tmp_path, monkeypatch, base_url, verifier_url):
    """With no verifier key, the backend's key goes to a verifier on the backend's own endpoint."""
    args = ["--verifier-url", verifier_url] if verifier_url else []
    res, seen = _run_reconcile(tmp_path, monkeypatch, *args, base_url=base_url)
    assert res.exit_code == 0, res.output
    assert seen["verifier"].api_key == "sk-env-verifier"


@pytest.mark.parametrize(
    "verifier_url",
    [
        "https://evil.example/v1",
        "http://vlm.example/v1",
        "https://vlm.example:8443/v1",
        "https://vlm.example@evil.example/v1",
    ],
)
def test_caption_refuses_to_send_the_backend_key_to_another_verifier_host(tmp_path, monkeypatch, verifier_url):
    """Another scheme, host or port needs its own key: the run stops before an engine, and the key is not printed."""
    args = ["--verifier-url", verifier_url]
    res, seen = _run_reconcile(tmp_path, monkeypatch, *args, base_url="https://vlm.example/v1")
    assert res.exit_code == 2, res.output
    assert not seen
    assert "sk-env-verifier" not in res.output

    args += ["--verifier-key", "sk-own"]
    res, seen = _run_reconcile(tmp_path, monkeypatch, *args, base_url="https://vlm.example/v1")
    assert res.exit_code == 0, res.output
    assert seen["verifier"].api_key == "sk-own"


def test_caption_default_verifier_gets_no_key_configured_for_another_host(tmp_path, monkeypatch):
    """With no --verifier-url, the local default verifier runs without the key of a backend hosted elsewhere."""
    res, seen = _run_reconcile(tmp_path, monkeypatch, base_url="https://vlm.example/v1")
    assert res.exit_code == 0, res.output
    assert not seen["verifier"].api_key
