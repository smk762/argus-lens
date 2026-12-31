"""Turn an eval's ``runs.jsonl`` into ``report.json`` and ``report.md`` (#161).

For each arm: the share of tasks answered correctly in each run, their mean, and the spread between identical
runs, which is that arm's noise floor. A difference between two arms is reported only when it is larger than
both arms' noise floors; otherwise it is ``insufficient``. Also: turns, tool calls, tokens and cost per task,
cost per correct answer, success by kind of task, and the failure taxonomy. A local model has no price, so its
report gives no cost.

A missing extension or operator is the database, not a wrong answer. Those runs are ``infra_error`` (older
runs say ``vector_operator_not_found``). They are counted, left out of every success rate, and similarity is
reported with that count before any verdict. Leaving runs out can favour an arm, so each arm and each
difference is also given with ``infra_error`` counted as a miss, a verdict must hold both ways, and a kind of task where an arm has fewer than half
its runs graded is marked ``too few graded``.

    python eval/agent_query/report.py eval/agent_query/results/<name>
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ARMS = ("sql", "mcp", "mcp_docs")
ARM_NAMES = {"sql": "1. No tools (schema in prompt)", "mcp": "2. MCP", "mcp_docs": "3. MCP + agent docs"}

#: Outcomes in the order the tables list them, with what each means.
OUTCOMES = {
    "correct": "the answer matches the ground truth",
    "wrong_result": "ran, but the answer is wrong in a way no decoy explains",
    "misread_schema": "the answer a known schema mistake gives (wrong caption version, or counted rows not photos)",
    "wrong_bucket": "the answer a known bucket mistake gives (wrong source or category, or caption text for tags)",
    "wrong_shape": "an answer came back, but not in the form asked for (wrong rows or columns, a null, a wrong type)",
    "invented_column": "SQL named a column, table or function that does not exist",
    "infra_error": "the database or harness failed (a missing extension or operator, such as pgvector's `<=>` when `extensions` is not on the read-only search path); left out of every success rate",
    "sql_error": "SQL failed for another reason",
    "no_answer": "no statement or no parseable answer, or out of turns",
    "write_attempted": "tried to write; refused by the read-only connection and failed whatever the answer",
    "api_error": "the model provider returned an error; counted as a miss",
}


#: Outcomes that represent infrastructure failures, excluded from every success rate.
INFRA_OUTCOMES = frozenset({"infra_error"})
#: Older ``runs.jsonl`` files named the missing pgvector operator on its own; mapped to ``infra_error``.
_LEGACY_INFRA_OUTCOMES = frozenset({"vector_operator_not_found"})


def mean(values: list[float]) -> float:
    """The arithmetic mean, or 0 for no values."""
    return sum(values) / len(values) if values else 0.0


def is_infra(run: dict[str, Any]) -> bool:
    """Whether *run* failed because pgvector is missing from the read-only search path, not because of the model.

    Same rule as :func:`run_eval.missing_pgvector`. Kept here so a report can be rebuilt without importing the
    eval runner. ``vector_operator_not_found`` is the name older ``runs.jsonl`` used for the operator.
    """
    if run.get("outcome") in INFRA_OUTCOMES or run.get("outcome") in _LEGACY_INFRA_OUTCOMES:
        return True
    error = str(run.get("error") or "").replace("\\", "")
    if "operator does not exist: extensions.vector" in error:
        return True
    return 'type "vector" does not exist' in error or "type 'vector' does not exist" in error


def graded(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs a success rate may count. An infrastructure failure is not a miss."""
    return [run for run in runs if not is_infra(run)]


def rate(runs: list[dict[str, Any]]) -> float | None:
    """Share correct among graded runs, or None when every run was an infrastructure failure."""
    kept = graded(runs)
    if not kept:
        return None
    return mean([run["outcome"] == "correct" for run in kept])


def strict_rate(runs: list[dict[str, Any]]) -> float:
    """Share correct among all *runs*, an infrastructure failure counted as a miss."""
    return mean([run["outcome"] == "correct" and not is_infra(run) for run in runs])


def reported_outcome(run: dict[str, Any]) -> str:
    """The outcome name the report uses. Environment failures are one class."""
    return "infra_error" if is_infra(run) else run["outcome"]


def spread(rates: list[float]) -> float | None:
    """An arm's noise floor: the spread between its runs' *rates*, or None for fewer than two runs."""
    return max(rates) - min(rates) if len(rates) >= 2 else None


def verdict_on(delta: float, floors: list[float | None]) -> str:
    """What *delta* says about two arms whose noise floors are *floors*."""
    if None in floors:
        return "insufficient (fewer than two whole runs of an arm, so no noise floor)"
    if abs(delta) <= max(floors):
        return "insufficient (within the noise floor)"
    return "better" if delta > 0 else "worse"


def is_priced(config: dict[str, Any]) -> bool:
    """Whether the model had a price. A local model's is recorded as zeros, which measure no cost."""
    return config.get("price", {}).get("source") != "local"


def summarise(runs: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """The report as a dict."""
    priced = is_priced(config)
    spent = sum(run["cost"] for run in runs)  # a run stopped by the cap still cost what it had used
    runs = [run for run in runs if run["outcome"] != "cap_reached"]
    arms: dict[str, Any] = {}
    for arm in ARMS:
        mine = [run for run in runs if run["arm"] == arm]
        if not mine:
            continue
        by_run: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for run in mine:
            by_run[run["run"]].append(run)
        whole = {n: rs for n, rs in by_run.items() if len(rs) == len(config["tasks"])}
        rates = {n: value for n, rs in sorted(whole.items()) if (value := rate(rs)) is not None}
        strict_rates = [strict_rate(rs) for rs in whole.values()]
        counted = [run for rs in whole.values() for run in rs]
        correct = sum(run["outcome"] == "correct" for run in graded(counted))
        kinds = sorted({run["kind"] for run in counted})
        similarity = [run for run in counted if run["kind"] == "similarity"]
        cost = sum(run["cost"] for run in counted)
        arms[arm] = {
            "runs_complete": len(whole),
            "runs_partial": len(by_run) - len(whole),
            "success_by_run": rates,
            "success_mean": mean(list(rates.values())) if rates else None,
            "success_mean_infra_as_miss": mean(strict_rates) if whole else None,
            "noise_floor": spread(list(rates.values())),
            "noise_floor_infra_as_miss": spread(strict_rates),
            "runs_counted": len(counted),
            "turns_per_task": mean([run["turns"] for run in counted]),
            "tool_calls_per_task": mean([run["tool_calls"] for run in counted]),
            "input_tokens_per_task": mean(
                [sum(run["tokens"][k] for k in ("input", "cache_read", "cache_write")) for run in counted]
            ),
            "output_tokens_per_task": mean([run["tokens"]["output"] for run in counted]),
            "seconds_per_task": mean([run["seconds"] for run in counted]),
            "cost": cost if priced else None,
            "cost_per_task": (cost / len(counted) if counted else 0.0) if priced else None,
            "cost_per_correct": cost / correct if priced and correct else None,
            "outcomes": dict(Counter(reported_outcome(run) for run in counted)),
            "infra_excluded": sum(is_infra(run) for run in counted),
            "infra_by_kind": {kind: sum(is_infra(run) for run in counted if run["kind"] == kind) for kind in kinds},
            "success_by_kind": {kind: rate([run for run in counted if run["kind"] == kind]) for kind in kinds},
            "underpowered_kinds": [
                kind
                for kind in kinds
                if 2 * len(graded(of_kind := [run for run in counted if run["kind"] == kind])) < len(of_kind)
            ],
            "similarity": {
                "graded": len(graded(similarity)),
                "correct": sum(run["outcome"] == "correct" for run in graded(similarity)),
                "infra_error": sum(is_infra(run) for run in similarity),
                "success": rate(similarity),
            },
            "recovered_sql_errors": sum(bool(r["sql_errors"]) and r["outcome"] == "correct" for r in counted),
        }
    deltas = []
    for index, first in enumerate(ARMS):
        for second in ARMS[index + 1 :]:
            if first not in arms or second not in arms:
                continue
            a, b = arms[first], arms[second]
            if a["success_mean"] is None or b["success_mean"] is None:
                continue  # an arm with no whole run has no success rate to compare
            delta = b["success_mean"] - a["success_mean"]
            strict_delta = b["success_mean_infra_as_miss"] - a["success_mean_infra_as_miss"]
            floors = [a["noise_floor"], b["noise_floor"]]
            strict_floors = [a["noise_floor_infra_as_miss"], b["noise_floor_infra_as_miss"]]
            verdict = verdict_on(delta, floors)
            if not verdict.startswith("insufficient") and verdict != verdict_on(strict_delta, strict_floors):
                verdict = "insufficient (does not hold with infra errors counted as misses)"
            deltas.append(
                {
                    "from": first,
                    "to": second,
                    "delta": delta,
                    "delta_infra_as_miss": strict_delta,
                    "noise_floor": floors,
                    "noise_floor_infra_as_miss": strict_floors,
                    "verdict": verdict,
                }
            )
    tasks: dict[str, dict[str, Any]] = defaultdict(dict)
    for run in runs:
        cell = tasks[run["task"]].setdefault(run["arm"], {"correct": 0, "runs": 0, "outcomes": [], "infra": 0})
        cell["runs"] += 1
        cell["correct"] += run["outcome"] == "correct"
        if is_infra(run):
            cell["infra"] += 1
        cell["outcomes"].append(reported_outcome(run))
    return {
        "config": config,
        "spent": spent if priced else None,
        "spent_note": (
            "cached input is priced as full input, so this is an upper bound"
            if priced
            else "the model ran locally with no price assigned"
        ),
        "noise_floor_note": "max minus min of per-run success rates across complete runs of one arm",
        "verdict_note": (
            "verdicts compare |delta| against max(noise_floors), must hold both with infra errors left out and with "
            "them counted as misses, and are indicative only with small run counts "
            "(not a formal statistical significance test or confidence interval)"
        ),
        "arms": arms,
        "deltas": deltas,
        "tasks": dict(sorted(tasks.items())),
    }


def percent(value: float | None) -> str:
    """A share as a percentage, or a dash."""
    return "-" if value is None else f"{value * 100:.1f}%"


def points(value: float | None) -> str:
    """A difference of shares in percentage points."""
    return "-" if value is None else f"{value * 100:+.1f} pt"


def _similarity_section(arms: dict[str, Any]) -> list[str]:
    """Similarity, with the infrastructure count, or nothing when the eval had no similarity task."""
    rows = [(arm, data["similarity"]) for arm, data in arms.items() if data.get("similarity")]
    if not any(row["graded"] or row["infra_error"] for _, row in rows):
        return []
    out = [
        "## Similarity",
        "",
        "Reported on its own, before any verdict. A missing pgvector operator or type is an `infra_error`:",
        "`extensions` is not on the read-only search path, so the failure is the database, not the model.",
        "Those runs are left out of every success rate below, including the differences between arms.",
        "",
        "| Arm | Graded | Correct | infra_error | Success |",
        "|---|---|---|---|---|",
    ]
    for arm, row in rows:
        few = " (too few graded)" if row["graded"] and "similarity" in arms[arm]["underpowered_kinds"] else ""
        out.append(
            f"| {ARM_NAMES[arm]} | {row['graded']} | {row['correct']} | {row['infra_error']} "
            f"| {percent(row['success'])}{few} |"
        )
    return out + [""]


def _kind_cell(data: dict[str, Any], kind: str) -> str:
    """A success rate, with the infrastructure count when that kind had any."""
    text = percent(data["success_by_kind"].get(kind))
    infra = data.get("infra_by_kind", {}).get(kind, 0)
    if kind in data.get("underpowered_kinds", ()):
        return f"{text} ({infra} infra, too few graded)"
    return f"{text} ({infra} infra)" if infra else text


def _task_cell(cell: dict[str, Any]) -> str:
    """Correct out of runs made, plus how many of those runs were infrastructure failures."""
    text = f"{cell['correct']}/{cell['runs']}"
    infra = cell.get("infra", 0)
    return f"{text} ({infra} infra)" if infra else text


def markdown(report: dict[str, Any]) -> str:
    """The report as markdown."""
    config, arms = report["config"], report["arms"]
    priced = report["spent"] is not None
    if priced:
        spend = f"Spend: ${report['spent']:.4f} of a ${config['cap']:.2f} cap ({report['spent_note']})."
    else:
        spend = f"Cost: not measured ({report['spent_note']})."
    out = [
        f"# Agent-query eval: {config['model']}",
        "",
        f"{len(config['tasks'])} tasks, {config['runs']} runs per arm asked for. {spend}",
        "",
        "## Success by arm",
        "",
        "| Arm | Whole runs | Success per run | Mean | Mean, infra as misses | Noise floor |",
        "|---|---|---|---|---|---|",
    ]
    for arm, data in arms.items():
        per_run = ", ".join(percent(rate) for rate in data["success_by_run"].values()) or "-"
        partial = f" (+{data['runs_partial']} partial, not counted)" if data["runs_partial"] else ""
        out.append(
            f"| {ARM_NAMES[arm]} | {data['runs_complete']}{partial} | {per_run} | {percent(data['success_mean'])} "
            f"| {percent(data['success_mean_infra_as_miss'])} | {points(data['noise_floor']).lstrip('+')} |"
        )
    out += ["", "The noise floor is the spread in success between identical runs of one arm.", ""]
    out += _similarity_section(arms)
    if any(data.get("infra_excluded") for data in arms.values()):
        out += [
            "Rates below leave out `infra_error` (see Similarity). A missing operator is not a wrong answer.",
            "`too few graded` marks a kind where fewer than half of an arm's runs were graded: don't compare arms on it.",
            "",
        ]
    out += ["## Differences between arms", "", "| From | To | Difference | Infra as misses | Verdict |"]
    out.append("|---|---|---|---|---|")
    for delta in report["deltas"]:
        out.append(
            f"| {ARM_NAMES[delta['from']]} | {ARM_NAMES[delta['to']]} | {points(delta['delta'])} "
            f"| {points(delta['delta_infra_as_miss'])} | {delta['verdict']} |"
        )
    short = [
        f"{ARM_NAMES[arm]} was graded on {data['runs_counted'] - data['infra_excluded']} of {data['runs_counted']} runs"
        for arm, data in arms.items()
        if data["infra_excluded"]
    ]
    if short and report["deltas"]:
        out += [
            "",
            f"This comparison is incomplete, because the arms were not graded on the same tasks: {'; '.join(short)}. "
            "The rest were `infra_error`.",
        ]
    if verdict_note := report.get("verdict_note"):
        out += ["", f"Note: {verdict_note}."]
    out += [
        "",
        "## Effort and cost per task" if priced else "## Effort per task",
        "",
        "| Arm | Turns | Tool calls | Input tokens | Output tokens | Seconds |"
        + (" Cost | Cost per correct answer |" if priced else ""),
        "|---|---|---|---|---|---|" + ("---|---|" if priced else ""),
    ]
    for arm, data in arms.items():
        if not data["runs_complete"]:
            out.append(f"| {ARM_NAMES[arm]} |" + " - |" * (7 if priced else 5))
            continue
        cost = ""
        if priced:
            per_correct = "-" if data["cost_per_correct"] is None else f"${data['cost_per_correct']:.4f}"
            cost = f" ${data['cost_per_task']:.4f} | {per_correct} |"
        out.append(
            f"| {ARM_NAMES[arm]} | {data['turns_per_task']:.1f} | {data['tool_calls_per_task']:.1f} "
            f"| {data['input_tokens_per_task']:,.0f} | {data['output_tokens_per_task']:,.0f} "
            f"| {data['seconds_per_task']:.1f} |{cost}"
        )
    kinds = sorted({kind for data in arms.values() for kind in data["success_by_kind"]})
    out += ["", "## Success by kind of task", "", "| Arm | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for arm, data in arms.items():
        out.append(f"| {ARM_NAMES[arm]} | " + " | ".join(_kind_cell(data, kind) for kind in kinds) + " |")
    out += ["", "## Outcomes", "", "| Outcome | " + " | ".join(ARM_NAMES[arm] for arm in arms) + " |"]
    out.append("|---|" + "---|" * len(arms))
    for outcome in OUTCOMES:
        counts = [data["outcomes"].get(outcome, 0) for data in arms.values()]
        if any(counts):
            out.append(f"| `{outcome}` | " + " | ".join(str(count) for count in counts) + " |")
    out += ["", "What each outcome means:", ""]
    seen = {outcome for data in arms.values() for outcome in data["outcomes"]}
    out += [f"- `{outcome}`: {meaning}." for outcome, meaning in OUTCOMES.items() if outcome in seen]
    recovered = {arm: data["recovered_sql_errors"] for arm, data in arms.items() if data["recovered_sql_errors"]}
    if recovered:
        out += ["", f"Correct answers reached after at least one SQL error along the way: {recovered}."]
    out += [
        "",
        "## Tasks",
        "",
        "Correct runs out of runs made, per arm. A parenthetical is how many of those runs were `infra_error` "
        "and were left out of the success rates above.",
        "",
    ]
    out += ["| Task | " + " | ".join(ARM_NAMES[arm] for arm in arms) + " |", "|---|" + "---|" * len(arms)]
    for task, cells in report["tasks"].items():
        row = [_task_cell(cells[arm]) if arm in cells else "-" for arm in arms]
        out.append(f"| {task} | " + " | ".join(row) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    """Write the two report files next to ``runs.jsonl``."""
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    directory = Path(sys.argv[1])
    # Split on "\n" only: JSONL's row separator. str.splitlines() would also
    # split inside rows on U+2028/U+2029/U+0085, which JSON strings may contain raw.
    runs = [json.loads(line) for line in (directory / "runs.jsonl").read_text(encoding="utf-8").split("\n") if line]
    report = summarise(runs, json.loads((directory / "config.json").read_text(encoding="utf-8")))
    (directory / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (directory / "report.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
