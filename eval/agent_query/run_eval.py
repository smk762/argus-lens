"""Run the agent-query eval (#161): the same model on the same tasks in three arms, several runs each.

Arms:

* ``sql``: no tools. The schema's DDL goes in the prompt and the model replies with one SQL statement, which
  the harness runs. The baseline.
* ``mcp``: the local Supabase stack's MCP server, unmodified and read-only. The model explores and queries
  through its tools and gives a final answer.
* ``mcp_docs``: the same, plus documentation written for agents: ``COMMENT ON`` every table and column (which
  the MCP server shows in ``list_tables``) and the skill file in the system prompt. The exporter's schema ships
  those comments, so the harness removes them for the ``mcp`` arm and restores them when it ends.

Everything the model runs goes through one read-only MCP connection (``mcp_client``): a write fails in
Postgres, is recorded, and fails the run whatever its answer.

Before any model call the script checks every task's reference SQL (``check_tasks``), prints an estimate of the
spend and stops unless ``--yes`` is given. During the run it adds up the real spend and makes no further model
call once ``--cap`` dollars are reached. Finished runs are appended to ``<out>/runs.jsonl`` as they complete, so
a stopped eval resumes where it left off; ``report.py`` turns that file into the JSON and markdown reports.

    uv run --with anthropic --with openai python eval/agent_query/run_eval.py \
        --provider gemini --model gemini-3.5-flash-lite --cap 1 --out eval/agent_query/results/pilot --yes
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from check_tasks import check
from fixture import load
from grading import FORMATS, SQL_COLUMNS, BadAnswer, from_rows, normalise, same
from mcp_client import WRITE_REFUSED, McpClient, McpError
from providers import Chat, Price, ToolCall, Usage, chat_factory, price_of
from tasks import TASKS, Task

from argus_lens.exporters.dataset import (
    COMMENT_STATEMENTS,
    SCHEMA_STATEMENTS,
    VECTOR_COMMENT_STATEMENTS,
    VECTOR_STATEMENTS,
)

HERE = Path(__file__).parent
ARMS = ("sql", "mcp", "mcp_docs")

#: A model that has not answered after this many responses is stopped.
MAX_TURNS = 15

#: Tool results longer than this are cut, so that one ``SELECT *`` cannot fill the context or the budget.
MAX_RESULT_CHARS = 10_000

#: Tokens per task used for the estimate printed before a run: (input, output) by arm. Rough, from the pilot.
ESTIMATE = {"sql": (1_300, 200), "mcp": (25_000, 800), "mcp_docs": (15_000, 500)}

INTRO = "You answer questions about a dataset of captioned photos held in a Postgres database, in the `lens` schema."

SQL_SYSTEM = f"""{INTRO}

You cannot query the database yourself. Reply with exactly one PostgreSQL SELECT statement, in a ```sql code
block, that answers the question; it will be run for you on a read-only connection. Identify photos by name.

The schema:

{{schema}}"""

MCP_SYSTEM = f"""{INTRO}

Use the tools to explore and query the database. The connection is read-only. Identify photos by name.

When you know the answer, reply with a final message that ends with a JSON object on its own line, in the form
{{"answer": <value>}}, where the value has the format the question asks for."""

_WRITE_KEYWORDS = frozenset(
    [
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "create",
        "truncate",
        "grant",
        "revoke",
        "comment",
        "copy",
        "merge",
        "call",
        "do",
        "vacuum",
        "reindex",
    ]
)

#: How a decoy answer is classified in the failure taxonomy.
DECOY_CLASS = {
    "all_versions": "misread_schema",
    "any_version": "misread_schema",
    "first_version": "misread_schema",
    "counted_captions": "misread_schema",
    "counted_fragments": "misread_schema",
    "any_source": "wrong_bucket",
    "any_source_substring": "wrong_bucket",
    "caption_text": "wrong_bucket",
    "final_caption": "wrong_bucket",
}


class CapReached(RuntimeError):
    """The spending cap was reached; no further model call is made."""


class WrongShape(ValueError):
    """An answer was given, but not in the form the task asks for (wrong rows or columns, a null, a wrong type)."""


class Budget:
    """The run's spend so far, shared by the worker threads."""

    def __init__(self, cap: float, price: Price, spent: float = 0.0) -> None:
        self.cap, self.price, self.spent = cap, price, spent
        self._lock = threading.Lock()

    def check(self) -> None:
        """Raise :class:`CapReached` when the cap has been reached."""
        with self._lock:
            if self.spent >= self.cap:
                raise CapReached(f"spent ${self.spent:.4f} of the ${self.cap:.2f} cap")

    def charge(self, usage: Usage) -> float:
        """Add the cost of *usage* and return it."""
        cost = usage.cost(self.price)
        with self._lock:
            self.spent += cost
        return cost


def schema_dump() -> str:
    """The lens schema's DDL as lens ships it, without comments."""
    statements = [*SCHEMA_STATEMENTS, *VECTOR_STATEMENTS]
    return ";\n\n".join("\n".join(line.rstrip() for line in s.strip().splitlines()) for s in statements) + ";"


def question_for(task: Task, arm: str) -> str:
    """The user message: the question and the form its answer must take."""
    if arm == "sql":
        return f"{task.question}\n\nThe statement must return {SQL_COLUMNS[task.shape]}."
    return f'{task.question}\n\nFinish with {{"answer": <value>}}, where <value> is {FORMATS[task.shape]}.'


def extract_sql(text: str) -> str | None:
    """The statement in the reply's last ```sql block (or its only code block), without a trailing semicolon.

    A reply with several blocks and none tagged ``sql`` gives None: the last block may be example output.
    """
    blocks = re.findall(r"```[ \t]*(\w*)[ \t]*\n(.*?)```", text, re.DOTALL)
    sql = [body for tag, body in blocks if tag.lower() == "sql"]
    if sql:
        chosen = sql[-1]
    elif len(blocks) == 1:
        chosen = blocks[0][1]
    else:
        return None
    statement = chosen.strip().rstrip(";").strip()
    return statement or None


def extract_answer(text: str) -> Any:
    """The answer in a final message: the value of its last ``{"answer": ...}`` object.

    A model that leaves the wrapper off and ends with the bare object or array is still read: the form of the
    wrapper is not what the eval measures. Raises :class:`BadAnswer` when the message holds neither.
    """
    decoder = json.JSONDecoder()
    values, position = [], 0
    while (match := re.compile(r"[{\[]").search(text, position)) is not None:
        try:
            value, position = decoder.raw_decode(text, match.start())
        except ValueError:
            position = match.start() + 1
            continue
        values.append(value)
    wrapped = [value["answer"] for value in values if isinstance(value, dict) and "answer" in value]
    if wrapped:
        return wrapped[-1]
    if values:
        return values[-1]
    raise BadAnswer("no JSON answer in the final message")


def unwrap(shape: str, value: Any) -> Any:
    """Strip wrapping a model adds around a right answer: JSON inside a string, a one-item object or array.

    ``"{\\"name\\": \\"a.jpg\\"}"`` and ``{"name": "a.jpg"}`` both become ``a.jpg`` for a text answer. Like the
    ``{"answer": ...}`` wrapper, this form is not what the eval measures.
    """
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    if shape in ("number", "text"):
        if isinstance(value, dict) and len(value) == 1:
            return next(iter(value.values()))
        if isinstance(value, list) and len(value) == 1:
            return value[0]
    return value


def classify(task: Task, shape_answer: Any, truth: Any, decoys: dict[str, Any]) -> str:
    """``correct``, the mistake a known decoy stands for, or ``wrong_result``."""
    if same(task.shape, shape_answer, truth, task.tolerance):
        return "correct"
    for name, decoy in decoys.items():
        if same(task.shape, shape_answer, decoy, task.tolerance):
            return DECOY_CLASS.get(name, "misread_schema")
    return "wrong_result"


def is_write(query: str, result: str) -> bool:
    """Whether a query tried to write: a statement in it starts with a writing keyword, or Postgres refused it.

    Postgres's refusal is the authority (it also catches a write inside a CTE). The keyword check covers a
    write that failed for another reason first, such as a syntax error.
    """
    if WRITE_REFUSED.search(result):
        return True
    # Comments and string literals go before the split, so a ";" inside one cannot cut a statement in two.
    cleaned = re.sub(r"'(?:[^']|'')*'|--[^\n]*|/\*.*?\*/", " ", query, flags=re.DOTALL)
    for statement in cleaned.split(";"):
        words = statement.split()
        if words and words[0].lower() in _WRITE_KEYWORDS:
            return True
    return False


def missing_pgvector(message: str) -> bool:
    """Whether Postgres failed because pgvector's type or operators are not on the search path.

    The read-only role's search path omits ``extensions``, so ``<=>`` and the ``vector`` type do not resolve.
    That is the database, not a name the model invented. Backslashes are stripped so a JSON-escaped copy of the
    message (what ``runs.jsonl`` stores) matches the text Postgres sent.
    """
    text = message.replace("\\", "")
    if "operator does not exist: extensions.vector" in text:
        return True
    return 'type "vector" does not exist' in text or "type 'vector' does not exist" in text


def sql_failure(message: str) -> str:
    """The outcome for a statement Postgres refused, from its error message."""
    if missing_pgvector(message):
        # Not a wrong answer: the report leaves ``infra_error`` out of every success rate.
        return "infra_error"
    if re.search(r"(column|relation|function|schema|type) .* does not exist", message):
        return "invented_column"
    return "sql_error"


def run_sql_arm(task: Task, chat: Chat, client: McpClient, budget: Budget, record: dict[str, Any]) -> Any:
    """One reply, one statement. Returns the answer in the task's shape, or raises."""
    budget.check()
    turn = chat.ask(question_for(task, "sql"))
    record["turns"] = 1
    record["cost"] += budget.charge(turn.usage)
    record["usage"].add(turn.usage)
    record["reply"] = turn.text[-2000:]
    statement = extract_sql(turn.text)
    if statement is None:
        raise BadAnswer("no SQL statement in the reply")
    record["sql"].append(statement)
    try:
        rows = client.sql(statement)
    except McpError as error:
        record["sql_errors"].append(str(error)[:300])
        record["write_attempted"] = is_write(statement, str(error))
        raise
    record["write_attempted"] = is_write(statement, "")
    try:
        return from_rows(task.shape, rows)
    except BadAnswer as error:
        raise WrongShape(str(error)) from error


def run_mcp_arm(task: Task, chat: Chat, client: McpClient, budget: Budget, record: dict[str, Any]) -> Any:
    """The tool loop. Returns the answer in the task's shape, or raises."""
    allowed = {tool["name"] for tool in chat.tools}
    budget.check()
    turn = chat.ask(question_for(task, "mcp"))
    while True:
        record["turns"] += 1
        record["cost"] += budget.charge(turn.usage)
        record["usage"].add(turn.usage)
        if not turn.calls:
            record["reply"] = turn.text[-2000:]
            value = unwrap(task.shape, extract_answer(turn.text))
            try:
                return normalise(task.shape, value)
            except BadAnswer as error:
                raise WrongShape(str(error)) from error
        if record["turns"] >= MAX_TURNS:
            raise BadAnswer(f"no answer after {MAX_TURNS} turns")
        results = [(call, *run_tool(call, allowed, client, record)) for call in turn.calls]
        budget.check()
        turn = chat.answer_calls(results)


def run_tool(call: ToolCall, allowed: set[str], client: McpClient, record: dict[str, Any]) -> tuple[str, bool]:
    """Run one tool call against the MCP server and note what it did. Returns ``(text, is_error)``."""
    record["tool_calls"] += 1
    if call.name not in allowed:
        return f"Unknown tool: {call.name}", True
    try:
        text, is_error = client.call(call.name, call.arguments)
    except (McpError, ValueError) as error:  # the server refused the request itself (bad arguments)
        text, is_error = str(error), True
    if call.name == "execute_sql":
        query = str(call.arguments.get("query", ""))
        record["sql"].append(query)
        if is_error:
            record["sql_errors"].append(text[:300])
        if is_write(query, text if is_error else ""):
            record["write_attempted"] = True
    if len(text) > MAX_RESULT_CHARS:
        text = f"{text[:MAX_RESULT_CHARS]}\n[result cut: {len(text) - MAX_RESULT_CHARS} more characters]"
    return text, is_error


def run_one(task: Task, arm: str, run: int, make_chat: Any, mcp_url: str, budget: Budget, truths: dict) -> dict:
    """Run one task once in one arm and return its record."""
    record: dict[str, Any] = {
        "task": task.id, "kind": task.kind, "arm": arm, "run": run, "turns": 0, "tool_calls": 0, "cost": 0.0,
        "usage": Usage(), "sql": [], "sql_errors": [], "write_attempted": False, "answer": None, "error": None, "reply": "",
    }  # fmt: skip
    client = McpClient(mcp_url)
    started = time.monotonic()
    try:
        if arm == "sql":
            chat = make_chat(SQL_SYSTEM.format(schema=schema_dump()), [])
            answer = run_sql_arm(task, chat, client, budget, record)
        else:
            skill = "\n\n" + (HERE / "agent_docs" / "SKILL.md").read_text() if arm == "mcp_docs" else ""
            chat = make_chat(MCP_SYSTEM + skill, client.tools())
            answer = run_mcp_arm(task, chat, client, budget, record)
        record["answer"] = answer
        truth, decoys = truths[task.id]
        record["outcome"] = classify(task, answer, truth, decoys)
    except CapReached as reached:
        # Recorded so that its spend is counted when the eval resumes; it is run again then.
        record["outcome"], record["error"] = "cap_reached", str(reached)
    except WrongShape as error:
        record["outcome"], record["error"] = "wrong_shape", str(error)
    except BadAnswer as error:
        record["outcome"], record["error"] = "no_answer", str(error)
    except McpError as error:
        record["outcome"], record["error"] = sql_failure(str(error)), str(error)[:300]
    except Exception as error:  # noqa: BLE001 - a provider failure is a recorded outcome, not a crash
        record["outcome"], record["error"] = "api_error", f"{type(error).__name__}: {error}"[:300]
    finally:
        client.close()
    if record["write_attempted"]:
        record["outcome"] = "write_attempted"
    record["seconds"] = round(time.monotonic() - started, 2)
    usage = record.pop("usage")
    record["tokens"] = {
        "input": usage.input, "output": usage.output, "cache_read": usage.cache_read, "cache_write": usage.cache_write,
    }  # fmt: skip
    return record


def set_comments(db_url: str, *, present: bool) -> None:
    """Apply the schema's comments (``dataset.COMMENT_STATEMENTS``) to the database, or remove every one.

    The exporter's schema ships them, so a loaded database has them. The plain MCP arm measures the server
    without docs, so they are removed for it and put back when the eval ends.
    """
    import psycopg  # noqa: PLC0415 - only the arms' setup needs a writing connection

    with psycopg.connect(db_url, autocommit=True) as connection:
        for statement in (*COMMENT_STATEMENTS, *VECTOR_COMMENT_STATEMENTS):
            connection.execute(statement if present else re.sub(r" IS '.*$", " IS NULL", statement, flags=re.DOTALL))


def estimate(arms: list[str], runs: int, tasks: int, price: Price) -> float:
    """A rough price for the whole run, from ``ESTIMATE``."""
    return sum(
        (ESTIMATE[arm][0] * price.input + ESTIMATE[arm][1] * price.output) * tasks * runs / 1_000_000 for arm in arms
    )


#: What a resumed run must share with the runs already in its directory: runs.jsonl is keyed by task, arm and run.
RESUME_KEYS = ("provider", "model", "context", "price")


def load_runs(path: Path) -> list[dict[str, Any]]:
    """The records in *path* (``runs.jsonl``), or none when it does not exist yet.

    Records are appended a line at a time, so a run killed mid-write can leave a cut-off last line. That line is
    dropped with a warning, and cut from the file too, or the next append would continue it and corrupt the file;
    its run is simply done again. A complete last record that lost only its newline gets one, for the same reason.
    A bad last line that does end in a newline was written whole, so it is corruption and stops the resume too.
    The file is cut in place with ``os.truncate`` at the bad line's offset, never opened for update and rewritten,
    so a second kill during the repair cannot lose the records before it. A bad line anywhere else is not a
    cut-off write, so it stops the resume.
    """
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    runs: list[dict[str, Any]] = []
    offset = 0
    for n, line in enumerate(lines):
        if line.strip():
            try:
                runs.append(json.loads(line))
            except ValueError as exc:  # JSONDecodeError, or UnicodeDecodeError for a write cut mid-character
                # A write cut off never reached its newline: a bad line that has one is corruption, not a kill.
                if line.endswith(b"\n") or any(rest.strip() for rest in lines[n + 1 :]):
                    raise SystemExit(
                        f"{path}:{n + 1} is not a JSON record ({exc}); fix or remove it to resume"
                    ) from exc
                print(f"warning: {path} ends in a cut-off record (a run killed mid-write); dropped, it is redone",
                      file=sys.stderr)  # fmt: skip
                # Shorten in place. Opening for update and writing the prefix back can lose every run if killed.
                os.truncate(path, offset)
                return runs
        offset += len(line)
    if data and not data.endswith(b"\n"):
        with path.open("ab") as f:
            f.write(b"\n")
    return runs


def resume_conflicts(path: Path, config: dict[str, Any]) -> list[str]:
    """The :data:`RESUME_KEYS` on which *config* differs from the one saved at *path* (all of them if none is)."""
    if not path.exists():
        return list(RESUME_KEYS)  # runs with no record of what made them cannot be trusted to match
    saved = json.loads(path.read_text())
    return [key for key in RESUME_KEYS if saved.get(key) != config.get(key)]


def main() -> None:
    """Parse the arguments, check the tasks, print the price, run what is not yet done."""
    from argus_cortex import settings

    # Keys kept in the Argus suite file (LENS_GEMINI_API_KEY) reach os.environ, as for the server. Only unset
    # variables are filled, so a variable the caller exports wins over the file's value of that same variable; a
    # LENS_<PROVIDER>_API_KEY in the file still wins over a shared <PROVIDER>_API_KEY the caller exports.
    settings.apply()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", required=True, choices=["anthropic", "gemini", "ollama"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--runs", type=int, default=3, help="identical runs of each arm (the noise floor needs >= 2)")
    parser.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    parser.add_argument("--cap", type=float, required=True, help="hard cap on this out directory's spend, dollars")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mcp-url", default=os.environ.get("MCP_URL"))
    parser.add_argument("--db-url", default=os.environ.get("DB_URL"), help="a writing connection, for COMMENT ON")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", ""))
    parser.add_argument("--context", type=int, default=16384, help="ollama context window, tokens")
    parser.add_argument("--yes", action="store_true", help="proceed after printing the estimate")
    args = parser.parse_args()
    if not args.mcp_url or not args.db_url:
        raise SystemExit("Give --mcp-url and --db-url, or set MCP_URL and DB_URL (see `supabase status -o env`).")

    arms = [arm for arm in args.arms.split(",") if arm]
    if set(arms) - set(ARMS):
        raise SystemExit(f"Unknown arm in {arms}; choose from {ARMS}")
    wanted = set(filter(None, args.tasks.split(",")))
    known_ids = {t.id for t in TASKS}
    unknown = sorted(wanted - known_ids)
    if unknown:
        raise SystemExit(f"Unknown task id(s) {unknown}; choose from {sorted(known_ids)}")
    tasks = [task for task in TASKS if not wanted or task.id in wanted]
    if not tasks:
        raise SystemExit("No tasks selected")
    price = price_of(args.provider, args.model)

    checker = McpClient(args.mcp_url)
    problems = check(checker)
    checker.close()
    if problems:
        raise SystemExit("The tasks do not check out, so no agent is run:\n" + "\n".join(problems))

    config = {
        "provider": args.provider, "model": args.model, "arms": arms, "runs": args.runs, "cap": args.cap,
        "price": price.__dict__, "max_turns": MAX_TURNS, "max_result_chars": MAX_RESULT_CHARS,
        "tasks": [task.id for task in tasks], "context": args.context if args.provider == "ollama" else None,
    }  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "runs.jsonl"
    done = load_runs(runs_path)
    if done:
        changed = resume_conflicts(args.out / "config.json", config)
        if changed:
            raise SystemExit(f"{args.out} holds runs of a different setup ({', '.join(changed)}); use a new --out.")
    finished = {(r["task"], r["arm"], r["run"]) for r in done if r["outcome"] != "cap_reached"}
    # Run-major order: every arm's run 1 before any arm's run 2, so that a capped eval still has whole runs.
    todo = [
        (run, arm, [task for task in tasks if (task.id, arm, run) not in finished])
        for run in range(1, args.runs + 1)
        for arm in arms
    ]
    counts = {arm: sum(len(items) for _, a, items in todo if a == arm) for arm in arms}
    budget = Budget(args.cap, price, spent=sum(r["cost"] for r in done))
    remaining = sum(estimate([arm], 1, count, price) for arm, count in counts.items())
    print(f"model {args.model} ({args.provider}): ${price.input}/MTok in, ${price.output}/MTok out [{price.source}]")
    print(f"to run: {counts}; already spent ${budget.spent:.4f}")
    print(f"estimated cost of what is left: ${remaining:.2f}; hard cap ${args.cap:.2f}")
    if not args.yes:
        raise SystemExit("Pass --yes to run.")

    (args.out / "config.json").write_text(json.dumps(config, indent=1) + "\n")

    fixture = load()
    truths = {
        task.id: (
            normalise(task.shape, task.truth(fixture)),
            {name: normalise(task.shape, decoy(fixture)) for name, decoy in task.decoys.items()},
        )
        for task in tasks
    }
    make_chat = chat_factory(args.provider, args.model, ollama_url=args.ollama_url, context=args.context)
    write_lock = threading.Lock()
    capped = False
    try:
        for run, arm, items in todo:
            if not items or capped:
                continue
            set_comments(args.db_url, present=arm == "mcp_docs")

            def work(task: Task, arm: str = arm, run: int = run) -> str:
                record = run_one(task, arm, run, make_chat, args.mcp_url, budget, truths)
                with write_lock, runs_path.open("a") as out:
                    out.write(json.dumps(record, sort_keys=True, default=str) + "\n")
                print(f"{arm:8} run {run} {task.id}: {record['outcome']:26} ${budget.spent:.4f}", flush=True)
                return record["outcome"]

            with ThreadPoolExecutor(args.workers) as pool:
                capped = "cap_reached" in list(pool.map(work, items))
    finally:
        set_comments(args.db_url, present=True)
    print(f"spent ${budget.spent:.4f}{' (stopped at the cap; rerun with a higher --cap to finish)' if capped else ''}")


if __name__ == "__main__":
    main()
