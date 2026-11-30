"""Check every task before any agent runs: its reference SQL must reproduce its ground truth (#161).

The ground truth is computed in Python from the fixture files. The reference SQL is run through the same
read-only MCP connection the agents use, against the stack ``load_fixture.py`` filled. Exits non-zero when any
task disagrees, when a decoy equals the truth (it would mislabel a correct answer's neighbours), or when the
database is not the loaded fixture.
"""

from __future__ import annotations

import argparse
import os
import sys

from fixture import load
from grading import BadAnswer, from_rows, normalise, same
from mcp_client import McpClient, McpError
from tasks import TASKS


def check(client: McpClient) -> list[str]:
    """Run every check; return one line per problem found."""
    fixture = load()
    problems = []
    counts = client.sql("SELECT (SELECT count(*) FROM lens.asset) a, (SELECT count(*) FROM lens.caption) c")[0]
    if (counts["a"], counts["c"]) != (len(fixture.asset), len(fixture.caption)):
        return [f"the database holds {counts}, not the fixture: run `make supabase-reset` and load_fixture.py"]
    if len({task.id for task in TASKS}) != len(TASKS):
        problems.append("duplicate task ids")
    for task in TASKS:
        truth = normalise(task.shape, task.truth(fixture))
        if truth in ([], {}, ""):
            problems.append(f"{task.id}: the ground truth is empty")
        try:
            answer = from_rows(task.shape, client.sql(task.sql))
        except (McpError, BadAnswer) as error:
            problems.append(f"{task.id}: reference SQL failed: {error}")
            continue
        if not same(task.shape, answer, truth, task.tolerance):
            problems.append(f"{task.id}: reference SQL gives {answer!r}, ground truth is {truth!r}")
        for name, decoy in task.decoys.items():
            if same(task.shape, normalise(task.shape, decoy(fixture)), truth, task.tolerance):
                problems.append(f"{task.id}: decoy {name} equals the ground truth")
    return problems


def main() -> None:
    """Check the tasks against the stack at ``--mcp-url`` (default: the ``MCP_URL`` variable)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mcp-url", default=os.environ.get("MCP_URL"))
    args = parser.parse_args()
    if not args.mcp_url:
        raise SystemExit("Give --mcp-url or set MCP_URL (see `supabase status -o env`).")
    client = McpClient(args.mcp_url)
    try:
        problems = check(client)
    finally:
        client.close()
    for problem in problems:
        print(problem)
    print(f"{len(TASKS)} tasks, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
