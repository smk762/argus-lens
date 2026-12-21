"""End-to-end test of workflows/curate_index.py with stub backends (no models, no network)."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

import argus_lens
from argus_lens.backends.base import CaptionBackend
from argus_lens.backends.hybrid import HybridPipeline

_SCRIPT = Path(__file__).resolve().parents[1] / "workflows" / "curate_index.py"
_spec = importlib.util.spec_from_file_location("curate_index", _SCRIPT)
curate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(curate)

# Per-image outputs keyed by the image's solid colour.
OUTPUTS = {
    (200, 0, 0): (
        "1girl, solo, brown_hair, red_dress, kitchen, cooking",
        "A woman cooks in a kitchen, wearing a red dress.",
    ),
    (0, 200, 0): ("1girl, solo, brown_hair, jeans, park, walking", "A woman walks through a park."),
    (0, 0, 200): ("2girls, multiple_girls, blonde_hair, red_dress, kitchen", "Two women stand in a kitchen."),
    (9, 9, 9): ("1girl, solo, brown_hair, red_dress, beach", "A woman in a red dress on a beach."),
}


class _ColourStub(CaptionBackend):
    """Backend whose output depends on the image's top-left pixel."""

    def __init__(self, index: int) -> None:
        self.name = f"stub{index}"
        self._index = index

    def load(self, device: str = "auto") -> None:
        """No-op."""

    def caption_image(self, image) -> str:
        """Look the output up by nearest pixel colour (JPEG shifts values slightly)."""
        px = image.convert("RGB").getpixel((0, 0))
        key = min(OUTPUTS, key=lambda c: sum((a - b) ** 2 for a, b in zip(c, px, strict=True)))
        return OUTPUTS[key][self._index]

    def unload(self) -> None:
        """No-op."""


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A two-person library with colliding filenames, a duplicate, and a stubbed engine."""
    src = tmp_path / "src"
    layout = {
        "alice/pics/s1/IMG_1.jpg": (200, 0, 0),
        "alice/pics/s2/IMG_1.jpg": (0, 200, 0),
        "alice/pics/s2/IMG_2.jpg": (0, 0, 200),
        "alice/pics/s3/IMG_9.jpg": (9, 9, 9),
        "bob/pics/s1/IMG_1.jpg": (200, 0, 0),  # byte-identical to alice/s1/IMG_1 -> duplicate
        "bob/notes/readme.jpg": (0, 200, 0),  # outside the layout -> skipped
    }
    for rel, colour in layout.items():
        path = src / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), colour).save(path, quality=100)

    real = argus_lens.ArgusLens
    monkeypatch.setattr(
        argus_lens, "ArgusLens", lambda **kw: real(backend=HybridPipeline(_ColourStub(0), _ColourStub(1)))
    )
    return src, tmp_path / "run"


def _csv(path: Path) -> list[dict]:
    """Read a CSV into dicts."""
    with path.open() as fh:
        return list(csv.DictReader(fh))


def test_end_to_end(library, tmp_path, capsys) -> None:
    """inventory -> caption -> assemble -> index -> query -> export."""
    src, run = library
    curate.main(["inventory", str(src), str(run)])
    manifest = [json.loads(line) for line in (run / "manifest.jsonl").read_text().splitlines()]
    assert len(manifest) == 5 and sum("duplicate_of" in r for r in manifest) == 1
    assert {r["name"] for r in manifest} == {"alice", "bob"}

    curate.main(["caption", str(run)])
    assert len((run / "raw.jsonl").read_text().splitlines()) == 4  # duplicate captioned once
    curate.main(["caption", str(run)])  # resume: nothing left to do
    assert len((run / "raw.jsonl").read_text().splitlines()) == 4
    with pytest.raises(SystemExit, match="different caption settings"):
        curate.main(["caption", str(run), "--wd14-threshold", "0.5"])

    curate.main(["assemble", str(run), "--trigger", "sks"])
    for target in ("sdxl", "flux"):
        rows = [json.loads(line) for line in (run / f"captions.{target}.jsonl").read_text().splitlines()]
        assert all(r["variants"]["training"].startswith("sks") for r in rows)
    review = _csv(run / "review_queue.csv")
    assert [r["rel_path"] for r in review] == ["alice/pics/s2/IMG_2.jpg"]
    assert "multiple_people" in review[0]["reasons"]

    curate.main(["index", str(run), "--taxonomy", str(_SCRIPT.parent / "taxonomy.example.json")])
    index = _csv(run / "index.csv")
    assert {"category": "wardrobe", "tag": "dress"} in [{k: r[k] for k in ("category", "tag")} for r in index]
    assert any(r["category"] == "setting" and r["tag"] == "home" for r in index)  # kitchen -> home
    assert any(r["category"] == "people" and r["tag"] == "multiple" for r in index)
    outliers = _csv(run / "identity_outliers.csv")
    assert [o["rel_path"] for o in outliers] == ["alice/pics/s2/IMG_2.jpg"]  # blonde vs alice's brown
    assert outliers[0]["expected"] == "brown hair"

    capsys.readouterr()
    curate.main(["query", str(run), "--all", "wardrobe:red dress", "setting:kitchen", "--not", "people:multiple"])
    out = capsys.readouterr().out.strip().splitlines()
    assert [line.split("\t")[2] for line in out] == ["alice/pics/s1/IMG_1.jpg"]

    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(out))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest), "--target", "flux", "--ids", str(ids)])
    txts = list(dest.rglob("*.txt"))
    assert len(txts) == 1 and txts[0].read_text().startswith("sks, A woman cooks in a kitchen")
    assert next(dest.rglob("*.jpg")).is_symlink()

    curate.main(["export", str(run), str(tmp_path / "solo"), "--single-person"])
    assert len(list((tmp_path / "solo").rglob("*.txt"))) == 3


def test_parse_count() -> None:
    """VLM headcount answers parse from digits or number words."""
    assert curate._parse_count("2") == 2
    assert curate._parse_count("Two people.") == 2
    assert curate._parse_count("none") == 0
    assert curate._parse_count("unclear") is None


@pytest.mark.parametrize(
    ("answer", "count"),
    [("One person, around 30 years old.", 1), ("Two people, one in their 20s.", 2), ("3 people, two seated", 3)],
)
def test_parse_count_takes_the_first_count(answer: str, count: int) -> None:
    """A later number (an age, a decade) must not override a spelled-out headcount."""
    assert curate._parse_count(answer) == count


@pytest.mark.parametrize(
    ("answer", "count"),
    [
        ("Seven people, two of them children.", 7),
        ("Eight people, one holding a camera.", 8),
        ("Nine.", 9),
        ("Eleven people, three seated.", 11),
        ("Nineteen", 19),
        ("Twenty people, one on stage.", 20),
        ("Twenty-one people, two dancing.", 21),
        ("thirty two people, one waving", 32),
    ],
)
def test_parse_count_reads_every_number_word_up_to_ninety_nine(answer: str, count: int) -> None:
    """A spelled-out headcount above six is read, not skipped so a later number becomes the count."""
    assert curate._parse_count(answer) == count


@pytest.mark.parametrize(
    "answer", ["A hundred people, two of them children.", "Two hundred people.", "Dozens of people, one waving."]
)
def test_parse_count_a_count_it_cannot_read_is_none(answer: str) -> None:
    """A count past the number words is unknown (None), never replaced by a later, smaller number."""
    assert curate._parse_count(answer) is None


@pytest.mark.parametrize("answer", ["3 dozen people.", "2 hundred people, one waving.", "5 thousand fans"])
def test_parse_count_a_digit_count_with_a_magnitude_is_none(answer: str) -> None:
    """A digit scaled by a magnitude word is no headcount this can read, never the bare digit (pack 97242a5a19)."""
    assert curate._parse_count(answer) is None


@pytest.mark.parametrize(
    ("answer", "count"),
    [
        ("3          dozen people.", None),
        ("two\n\n\n\n\n\n\n\n\nhundred people", None),
        ("2     hundredweight of sacks", 2),
    ],
)
def test_parse_count_reads_the_whole_word_after_a_number(answer: str, count: int | None) -> None:
    """The magnitude check reads the whole next word, whatever the gap before it, and never a prefix of a longer word."""
    assert curate._parse_count(answer) == count


@pytest.mark.parametrize("answer", ["No one is visible in the image.", "Nobody.", "no people", "No person is shown."])
def test_parse_count_negations_are_zero(answer: str) -> None:
    """'No one' must not parse as 1 via the word 'one'."""
    assert curate._parse_count(answer) == 0


@pytest.mark.parametrize(
    ("answer", "count"),
    [("1,000 people", 1000), ("12,500 spectators in the stands.", 12500), ("2, maybe more", 2)],
)
def test_parse_count_reads_a_thousands_separated_number_whole(answer: str, count: int) -> None:
    """A thousands separator must not cut the count to its first group ("1,000" -> 1000, not 1)."""
    assert curate._parse_count(answer) == count


@pytest.mark.parametrize(
    "answer",
    [
        "1.5 people",
        "2-3 people",
        "2 to 3 people",
        "2 or 3 people",
        "1,5 people",
        "Two or three people.",
        "two-three people",
        "two to 3 people",
        "one or two people",
    ],
)
def test_parse_count_decimals_and_ranges_are_none(answer: str) -> None:
    """A decimal or a range has no single headcount: None, not the truncated first number."""
    assert curate._parse_count(answer) is None


def test_parse_count_number_after_a_negation_is_zero() -> None:
    """'No people, 3 animals' is a people count of 0: the negation comes first."""
    assert curate._parse_count("No people, 3 animals are visible.") == 0


@pytest.mark.parametrize("line", ["null", "3", '"text"', "[1, 2]", "true"])
def test_read_jsonl_skips_valid_json_that_is_not_an_object(tmp_path, capsys, line: str) -> None:
    """Only dict rows are yielded; a non-object line is skipped with a warning, never handed to a caller."""
    path = tmp_path / "raw.jsonl"
    path.write_text(f'{{"a": 1}}\n{line}\n{{"b": 2}}\n')
    assert list(curate.read_jsonl(path)) == [{"a": 1}, {"b": 2}]
    assert "skipping non-object line" in capsys.readouterr().err


def test_read_jsonl_skips_line_torn_mid_utf8(tmp_path, capsys) -> None:
    """A trailing append cut inside a multi-byte character is skipped, not fatal."""
    path = tmp_path / "raw.jsonl"
    good = json.dumps({"caption": "café"}, ensure_ascii=False).encode()
    torn = json.dumps({"caption": "naïve"}, ensure_ascii=False).encode()
    path.write_bytes(good + b"\n" + torn[: torn.index("ï".encode()) + 1])
    assert list(curate.read_jsonl(path)) == [{"caption": "café"}]
    assert "skipping unreadable line" in capsys.readouterr().err


def _export_run(tmp_path: Path, source_root: str) -> tuple[Path, Path]:
    """A minimal run dir (inventory + sdxl captions) for one image under *source_root*."""
    image = tmp_path / "src" / "alice" / "pics" / "s1" / "IMG_1.jpg"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(image)
    run = tmp_path / "run"
    run.mkdir()
    (run / "inventory.json").write_text(json.dumps({"source_root": source_root}))
    row = {
        "image_id": "abcdef0123456789",
        "name": "alice",
        "shoot_id": "s1",
        "rel_path": "alice/pics/s1/IMG_1.jpg",
        "subjects": {},
        "variants": {"training": "sks, woman"},
    }
    (run / "captions.sdxl.jsonl").write_text(json.dumps(row) + "\n")
    return run, image


def test_export_symlinks_absolute_with_relative_source_root(tmp_path, monkeypatch) -> None:
    """A relative source_root still yields links that resolve (not relative to the link's dir)."""
    monkeypatch.chdir(tmp_path)
    run, image = _export_run(tmp_path, "src")
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    link = next(dest.rglob("*.jpg"))
    assert link.is_symlink() and link.exists()
    assert link.resolve() == image.resolve()


def test_export_replaces_dangling_symlink(tmp_path) -> None:
    """Re-export over a link whose old target vanished recreates it instead of crashing."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    link = next(dest.rglob("*.jpg"))
    link.unlink()
    link.symlink_to(tmp_path / "gone.jpg")  # dangling, as if the library moved
    curate.main(["export", str(run), str(dest)])
    assert link.is_symlink() and link.resolve() == image.resolve()
    curate.main(["export", str(run), str(dest), "--copy"])  # copy mode replaces the link with a real file
    assert not link.is_symlink() and link.read_bytes() == image.read_bytes()


def test_export_skips_a_missing_source_and_prunes_its_old_pair(tmp_path, capsys) -> None:
    """A source image gone since the inventory gets no link and no caption, an earlier export's pair for it is
    removed, and the summary says so (pack fbe8136117)."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    assert len(list(dest.rglob("*"))) == 3  # alice/, the link, the caption
    image.unlink()
    for copy in (False, True):
        curate.main(["export", str(run), str(dest), *(["--copy"] if copy else [])])
        assert [p.name for p in dest.rglob("*")] == ["alice"]  # no dangling link, no orphan caption
        assert "skipped 1 whose source image is missing" in capsys.readouterr().out


def test_a_symlink_export_replaces_an_earlier_copy(tmp_path) -> None:
    """A symlink export over an earlier --copy export's file makes the link asked for, so a source changed since
    the copy is what gets trained on (pack 50517822e6)."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest), "--copy"])
    out = next(dest.rglob("*.jpg"))
    Image.new("RGB", (16, 16)).save(image)  # the source changes after the copy
    curate.main(["export", str(run), str(dest)])
    assert out.is_symlink() and out.resolve() == image.resolve()


def test_export_does_not_follow_a_person_folder_symlinked_out_of_the_destination(tmp_path, capsys) -> None:
    """A person folder that is a symlink to a directory outside dest is not written through, and not pruned."""
    run, _image = _export_run(tmp_path, str(tmp_path / "src"))
    outside = tmp_path / "outside"
    outside.mkdir()
    leftover = outside / "s1_IMG_1_abcdef01.jpg"
    Image.new("RGB", (8, 8)).save(leftover)
    (outside / "s1_IMG_1_abcdef01.txt").write_text("keep", encoding="utf-8")
    dest = tmp_path / "dataset"
    dest.mkdir()
    (dest / "alice").symlink_to(outside)
    curate.main(["export", str(run), str(dest)])
    assert leftover.read_bytes()
    assert (outside / "s1_IMG_1_abcdef01.txt").read_text() == "keep"
    assert "leaves the destination" in capsys.readouterr().err


def test_export_does_not_follow_a_symlink_outside_the_source_root(tmp_path, capsys) -> None:
    """A path under the root that is a symlink to a file outside it is not linked or copied."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    outside = tmp_path / "secret.jpg"
    Image.new("RGB", (8, 8), "red").save(outside)
    image.unlink()
    image.symlink_to(outside)
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    assert not [p for p in dest.rglob("*") if p.is_file() or p.is_symlink()]
    assert "outside the source root" in capsys.readouterr().out


@pytest.mark.parametrize("rel_path", ["/etc/hostname", "../outside.jpg", "alice/../../outside.jpg"])
def test_export_never_links_outside_the_source_root(tmp_path, rel_path: str, capsys) -> None:
    """A rel_path that is absolute or climbs out with .. is skipped, never linked (pack 057a7d7508)."""
    run, _ = _export_run(tmp_path, str(tmp_path / "src"))
    Image.new("RGB", (8, 8)).save(tmp_path / "outside.jpg")
    path = run / "captions.sdxl.jsonl"
    path.write_text(path.read_text().replace('"alice/pics/s1/IMG_1.jpg"', json.dumps(rel_path)))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    assert not [p for p in dest.rglob("*") if p.is_file() or p.is_symlink()]
    assert "skipped 1 whose path is outside the source root" in capsys.readouterr().out


@pytest.mark.parametrize("stem", ["portrait [1]", "Mum's 60th", "cat & dog #2", "cafe\u0301", "_DSC0001"])
def test_export_takes_an_ordinary_file_name(tmp_path, stem: str) -> None:
    """Brackets, apostrophes and accents stored as combining marks are file names, not paths."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    image.rename(image.with_name(f"{stem}.jpg"))
    path = run / "captions.sdxl.jsonl"
    path.write_text(path.read_text().replace("IMG_1.jpg", json.dumps(f"{stem}.jpg")[1:-1]))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    assert (dest / "alice" / f"s1_{stem}_abcdef01.jpg").is_symlink()
    assert (dest / "alice" / f"s1_{stem}_abcdef01.txt").read_text() == "sks, woman"


def test_export_keeps_the_suffix_of_a_symlinked_source(tmp_path) -> None:
    """A source that links to a suffix-less file under the root still exports as an image kohya will pick up."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    blob = tmp_path / "src" / "blobs" / "0a1b2c"
    blob.parent.mkdir()
    image.rename(blob)
    image.symlink_to(blob)
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    assert (dest / "alice" / "s1_IMG_1_abcdef01.jpg").resolve() == blob.resolve()


def test_a_copy_export_refreshes_a_copy_whose_source_changed(tmp_path) -> None:
    """--copy must re-copy an earlier copy that no longer matches its source, not keep it because it exists."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest), "--copy"])
    copy = next(dest.rglob("*.jpg"))
    Image.new("RGB", (16, 16), "red").save(image)  # the source was replaced since
    curate.main(["export", str(run), str(dest), "--copy"])
    assert copy.read_bytes() == image.read_bytes()
    copy.write_bytes(image.read_bytes()[:10])  # an earlier copy cut short
    curate.main(["export", str(run), str(dest), "--copy"])
    assert copy.read_bytes() == image.read_bytes()


def test_concurrent_writers_of_one_file_each_use_their_own_temp(tmp_path) -> None:
    """Two writers of one path at once: each publishes whole rows, and neither loses its temp file to the other."""
    path = tmp_path / "captions.jsonl"

    def outer():
        yield {"writer": "a", "n": 1}
        assert curate.write_jsonl(path, [{"writer": "b", "n": 1}]) == 1  # the other writer runs and finishes
        yield {"writer": "a", "n": 2}

    assert curate.write_jsonl(path, outer()) == 2
    assert list(curate.read_jsonl(path)) == [{"writer": "a", "n": 1}, {"writer": "a", "n": 2}]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["captions.jsonl"]


def test_a_failed_write_leaves_the_old_file_and_no_temp(tmp_path) -> None:
    """A writer that fails mid-way publishes nothing and cleans up its temp file."""
    path = tmp_path / "index.csv"
    curate.write_csv(path, ["a"], [[1]])

    def rows():
        yield [2]
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        curate.write_csv(path, ["a"], rows())
    assert path.read_bytes() == b"a\r\n1\r\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["index.csv"]


def test_run_json_records_env_configured_settings(library, monkeypatch) -> None:
    """Settings supplied via env vars land in run.json, not as nulls."""
    src, run = library
    monkeypatch.setenv("ARGUS_OPENAI_COMPAT_MODEL", "qwen3-vl:8b")
    monkeypatch.setenv("ARGUS_OPENAI_COMPAT_BASE_URL", "http://ollama.lan:11434/v1")
    curate.main(["inventory", str(src), str(run)])
    curate.main(["caption", str(run), "--limit", "1"])
    caption = json.loads((run / "run.json").read_text())["caption"]
    assert caption["model_id"] == "qwen3-vl:8b"
    assert caption["base_url"] == "http://ollama.lan:11434/v1"
    monkeypatch.setenv("ARGUS_OPENAI_COMPAT_MODEL", "llava")
    with pytest.raises(SystemExit, match="different caption settings"):
        curate.main(["caption", str(run)])


def test_run_json_records_count_url_and_refuses_a_different_one(library, monkeypatch) -> None:
    """The counter's endpoint is a caption setting: a resume against another one is refused."""
    from argus_lens.backends.openai_compat import OpenAICompatBackend

    monkeypatch.setattr(OpenAICompatBackend, "caption_image", lambda self, image: "1")
    src, run = library
    curate.main(["inventory", str(src), str(run)])
    curate.main(["caption", str(run), "--limit", "1", "--count-model", "m", "--count-url", "http://a:1/v1"])
    assert json.loads((run / "run.json").read_text())["caption"]["count_url"] == "http://a:1/v1"
    with pytest.raises(SystemExit, match="count_url"):
        curate.main(["caption", str(run), "--count-model", "m", "--count-url", "http://b:1/v1"])


def test_a_count_server_failure_keeps_the_caption(library, monkeypatch) -> None:
    """The count server down: the caption is still written, with vlm_count null and the count error logged on
    its own, so an outage never costs the primary inference (audit pack-argus-lens-50c2894ca8)."""
    from argus_lens.backends.openai_compat import OpenAICompatBackend

    def _down(self, image):
        raise ConnectionError("count server down")

    monkeypatch.setattr(OpenAICompatBackend, "caption_image", _down)
    src, run = library
    curate.main(["inventory", str(src), str(run)])
    curate.main(["caption", str(run), "--limit", "1", "--count-model", "m", "--count-url", "http://a:1/v1"])
    raw = list(curate.read_jsonl(run / "raw.jsonl"))
    assert len(raw) == 1 and raw[0]["tags"] and raw[0]["vlm_count"] is None
    errors = list(curate.read_jsonl(run / "errors.jsonl"))
    assert [e["stage"] for e in errors] == ["count"] and "count server down" in errors[0]["error"]


def test_forced_resume_is_recorded_in_run_json(library) -> None:
    """--force with different settings keeps the original ones and logs the forced mix."""
    src, run = library
    curate.main(["inventory", str(src), str(run)])
    curate.main(["caption", str(run), "--limit", "1"])
    curate.main(["caption", str(run), "--limit", "1", "--wd14-threshold", "0.5", "--force"])
    config = json.loads((run / "run.json").read_text())
    assert config["caption"]["wd14_threshold"] != 0.5
    (forced,) = config["forced_resumes"]
    assert forced["caption"]["wd14_threshold"] == 0.5
    assert forced["diffs"]["wd14_threshold"]["now"] == 0.5


def test_resume_after_a_torn_append_recaptions_it_and_keeps_raw_jsonl_readable(library) -> None:
    """A kill mid-append leaves a partial last row: resume drops it and captions that image again, rather than
    gluing the next row onto it so both are unreadable (audit pack-argus-lens-8a321af269)."""
    src, run = library
    curate.main(["inventory", str(src), str(run)])
    curate.main(["caption", str(run)])
    raw = run / "raw.jsonl"
    lines = raw.read_text().splitlines()
    raw.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][: len(lines[-1]) // 2])  # torn mid-row
    curate.main(["caption", str(run)])
    rows = [json.loads(line) for line in raw.read_text().splitlines()]  # every line parses
    assert len(rows) == 4 and len({r["sha256"] for r in rows}) == 4
    assert raw.read_text().endswith("\n")


def test_trim_torn_tail(tmp_path) -> None:
    """Whole files are left alone; a torn tail goes back to the last newline, a lone torn row to empty."""
    path = tmp_path / "raw.jsonl"
    path.write_bytes(b'{"a": 1}\n')
    curate.trim_torn_tail(path)
    assert path.read_bytes() == b'{"a": 1}\n'
    path.write_bytes(b'{"a": 1}\n{"b": ')
    curate.trim_torn_tail(path)
    assert path.read_bytes() == b'{"a": 1}\n'
    path.write_bytes(b'{"b": ')
    curate.trim_torn_tail(path)
    assert path.read_bytes() == b""
    curate.trim_torn_tail(tmp_path / "missing.jsonl")  # nothing to trim


def test_trim_torn_tail_is_silent_on_an_empty_file(tmp_path, capsys) -> None:
    """An empty errors.jsonl (a run with no errors) has no torn line to report."""
    path = tmp_path / "errors.jsonl"
    path.touch()
    curate.trim_torn_tail(path)
    assert path.read_bytes() == b""
    assert "torn" not in capsys.readouterr().err


def test_resume_recaptions_a_whole_row_that_lost_only_its_newline(library) -> None:
    """A last row cut just before its newline still parses. Resume trims it, so it must not also count as done:
    the image would be gone from raw.jsonl and never captioned again (audit pack-argus-lens-a971097ff9)."""
    src, run = library
    curate.main(["inventory", str(src), str(run)])
    curate.main(["caption", str(run)])
    raw = run / "raw.jsonl"
    raw.write_text(raw.read_text().rstrip("\n"))  # the last row is whole JSON, without its newline
    curate.main(["caption", str(run)])
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    assert len(rows) == 4 and len({r["sha256"] for r in rows}) == 4


def test_a_narrower_re_export_removes_what_it_now_excludes(tmp_path) -> None:
    """Kohya trains on the whole folder, so a pair the new filters drop must not linger from the last export."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    solo = json.loads((run / "captions.sdxl.jsonl").read_text())
    group = {
        **solo,
        "image_id": "1234567890abcdef",
        "rel_path": "alice/pics/s1/IMG_2.jpg",
        "subjects": {"multiple": True},
    }
    Image.new("RGB", (8, 8)).save(image.parent / "IMG_2.jpg")
    (run / "captions.sdxl.jsonl").write_text(json.dumps(solo) + "\n" + json.dumps(group) + "\n")
    dest = tmp_path / "dataset"
    keep = dest / "alice" / "notes.txt"  # not export's: left alone
    curate.main(["export", str(run), str(dest)])
    keep.write_text("mine")
    assert len(list(dest.rglob("*.txt"))) == 3
    curate.main(["export", str(run), str(dest), "--single-person"])
    assert sorted(p.name for p in (dest / "alice").iterdir()) == [
        "notes.txt", "s1_IMG_1_abcdef01.jpg", "s1_IMG_1_abcdef01.txt"
    ]  # fmt: skip


def test_an_ids_re_export_prunes_a_person_it_leaves_no_image_of(tmp_path) -> None:
    """An --ids selection that drops every image of a person still removes that person's earlier export."""
    run, image = _export_run(tmp_path, str(tmp_path / "src"))
    alice = json.loads((run / "captions.sdxl.jsonl").read_text())
    bob = {**alice, "image_id": "fedcba9876543210", "name": "bob", "rel_path": "bob/pics/s1/IMG_1.jpg"}
    bob_image = tmp_path / "src" / "bob" / "pics" / "s1" / "IMG_1.jpg"
    bob_image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(bob_image)
    (run / "captions.sdxl.jsonl").write_text(json.dumps(alice) + "\n" + json.dumps(bob) + "\n")
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    assert len(list((dest / "bob").iterdir())) == 2
    ids = tmp_path / "ids.txt"
    ids.write_text(alice["image_id"] + "\n")
    curate.main(["export", str(run), str(dest), "--ids", str(ids)])
    assert list((dest / "bob").iterdir()) == []
    assert len(list((dest / "alice").iterdir())) == 2


@pytest.mark.parametrize("writer", ["jsonl", "csv"])
def test_an_atomic_write_is_fsynced_before_it_replaces_the_file(tmp_path, monkeypatch, writer: str) -> None:
    """The temp file reaches the disk before the rename, so a crash cannot swap the last good file for an empty one."""
    events: list[str] = []
    real_fsync, real_replace = curate.os.fsync, Path.replace
    monkeypatch.setattr(curate.os, "fsync", lambda fd: (events.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(Path, "replace", lambda self, target: (events.append("replace"), real_replace(self, target))[1])
    path = tmp_path / f"out.{writer}"
    if writer == "jsonl":
        curate.write_jsonl(path, [{"a": 1}])
    else:
        curate.write_csv(path, ["a"], [[1]])
    assert events == ["fsync", "replace"] and path.read_text()


@pytest.mark.parametrize("name", ["ABSOLUTE", "../outside", "..", "alice/../../outside", ""])
def test_export_never_writes_or_prunes_outside_the_destination(tmp_path, name: str, capsys) -> None:
    """A row whose name is not one folder name (absolute, with a separator, or ``..``) is skipped: nothing is
    written outside dest, and the prune leaves an export-named file out there alone (pack a51900c53e)."""
    run, _ = _export_run(tmp_path, str(tmp_path / "src"))
    outside = tmp_path / "outside"
    outside.mkdir()
    bystander = outside / "s0_IMG_0_0123abcd.txt"  # named the way export names its own files
    bystander.write_text("not this run's")
    name = str(outside) if name == "ABSOLUTE" else name
    path = run / "captions.sdxl.jsonl"
    path.write_text(path.read_text().replace('"name": "alice"', f'"name": {json.dumps(name)}'))
    dest = tmp_path / "data" / "set"
    dest.mkdir(parents=True)
    before = sorted(p for p in tmp_path.rglob("*") if dest not in p.parents)

    curate.main(["export", str(run), str(dest)])

    assert bystander.read_text() == "not this run's"
    assert sorted(p for p in tmp_path.rglob("*") if dest not in p.parents) == before
    assert not list(dest.iterdir())
    assert "skipped 1 whose name, shoot_id or image_id is not one path part" in capsys.readouterr().out


def test_export_skips_a_shoot_id_that_is_a_path(tmp_path, capsys) -> None:
    """A shoot_id with a separator would nest the file under a folder that does not exist: the row is skipped
    instead of crashing the export (pack a51900c53e)."""
    run, _ = _export_run(tmp_path, str(tmp_path / "src"))
    path = run / "captions.sdxl.jsonl"
    path.write_text(path.read_text().replace('"shoot_id": "s1"', '"shoot_id": "../s1"'))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    assert not [p for p in tmp_path.rglob("*.txt")]
    assert "skipped 1 whose name, shoot_id or image_id is not one path part" in capsys.readouterr().out


@pytest.mark.parametrize("image_id", ["ab/../../x", "/etc/passwd", "..", "NOTHEX12"])
def test_export_skips_an_image_id_that_would_not_name_one_file(tmp_path, image_id: str, capsys) -> None:
    """The image_id's first 8 characters end every exported stem: a separator in them would nest the file under a
    folder that does not exist, and anything but hex is never pruned, so the row is skipped (pack d37e88bf2b)."""
    run, _ = _export_run(tmp_path, str(tmp_path / "src"))
    path = run / "captions.sdxl.jsonl"
    path.write_text(path.read_text().replace('"image_id": "abcdef0123456789"', f'"image_id": {json.dumps(image_id)}'))
    dest = tmp_path / "dataset"
    curate.main(["export", str(run), str(dest)])
    assert not [p for p in tmp_path.rglob("*.txt")]
    assert "skipped 1 whose name, shoot_id or image_id is not one path part" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["ABSOLUTE", "../outside", ".."])
def test_export_refuses_a_name_argument_that_is_a_path(tmp_path, name: str) -> None:
    """``--name`` picks the folders the prune works in, so a path there is refused before anything is deleted
    (pack a51900c53e)."""
    run, _ = _export_run(tmp_path, str(tmp_path / "src"))
    outside = tmp_path / "outside"
    outside.mkdir()
    bystander = outside / "s0_IMG_0_0123abcd.txt"
    bystander.write_text("not this run's")
    dest = tmp_path / "data" / "set"
    dest.mkdir(parents=True)
    with pytest.raises(SystemExit, match="not a folder name"):
        curate.main(["export", str(run), str(dest), "--name", str(outside) if name == "ABSOLUTE" else name])
    assert bystander.read_text() == "not this run's"


def test_unknown_variant_fails_before_any_file_is_written(tmp_path) -> None:
    """A row without the requested variant, after one that has it, aborts the export before the first row is
    written: no half-written dataset and no skipped prune (pack-argus-lens-606a3374a9)."""
    run, _ = _export_run(tmp_path, str(tmp_path / "src"))
    row = {
        "image_id": "1111222233334444",
        "name": "bob",
        "shoot_id": "s2",
        "rel_path": "bob/pics/s2/IMG_2.jpg",
        "subjects": {},
        "variants": {"identity": "bob"},
    }
    with (run / "captions.sdxl.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    dest = tmp_path / "dataset"
    with pytest.raises(SystemExit, match="unknown variant"):
        curate.main(["export", str(run), str(dest)])
    assert not dest.exists() or not any(dest.rglob("*"))
