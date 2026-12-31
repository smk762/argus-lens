# Agent-query eval

Can an agent answer plain-language questions about a captioned dataset in Postgres, and do a schema and docs
written for agents help? This eval runs one model on 40 questions in three arms and compares them (#161).

| Arm | What the model gets |
|---|---|
| `sql` | The schema's DDL in the prompt. It replies with one SQL statement, which the harness runs. No tools. |
| `mcp` | The local Supabase stack's MCP server, unmodified and read-only. It explores, queries, and answers. |
| `mcp_docs` | The same, plus docs for agents: `COMMENT ON` every table and column (the exporter's schema ships these; the harness removes them for the `mcp` arm), and [a skill file](agent_docs/SKILL.md). |

Everything runs against the local stack. Nothing here needs a hosted Supabase project.

## The data

[fixture/](fixture/) holds 200 photos and 240 lens captions of them, as the dataset rows the exporter writes.

- The photos are CC0, from [PD12M](https://huggingface.co/datasets/Spawning/PD12M), found through argus-quarry by
  caption terms: 20 subjects, 10 photos each. [fixture/photos.json](fixture/photos.json) lists each photo's
  PD12M id, URL, licence, collection and sha256. The images themselves are not in the repo.
- `sha256` is the file that was captioned. quarry downscales large photos when it fetches them, so for 86 of the
  200 that file is not the one the URL serves; `source_sha256` is the hash of the public original. The loader
  makes thumbnails from either.
- The captions were made by lens's `hybrid:ram+florence2` backend. Every photo has caption version 1; every fifth
  also has a version 2 made for a different target, so some photos have two captions.
- [fixture/embeddings.npy](fixture/embeddings.npy) is a CLIP ViT-L/14 text embedding of each final caption.
- EXIF location is never read. 56 photos record a camera model.

To rebuild it (GPU needed): fetch the photos in `fixture/selection.json` with quarry, then run
[caption_fixture.py](caption_fixture.py).

## The tasks

[tasks.py](tasks.py) holds 40 tasks: 17 counts and aggregates, 9 facets, 8 free text, 6 similarity. Each has a
question, the shape of its answer, reference SQL, and a ground truth computed in Python from the fixture files,
without the database. Some also name decoys: the specific wrong answer a known mistake gives (counting every
caption version, reading the caption text for a tag), so a wrong answer can be classified.

The model sees only the question and the answer format.

## Running it

```console
$ make supabase-start-mcp                 # the stack with Studio, which serves the MCP endpoint
$ make eval-agent-load                    # reset the database and load the fixture (downloads the photos once,
                                          # for thumbnails; or EVAL_AGENT_IMAGES=<dir> to use local copies)
$ make eval-agent-check                   # every task's reference SQL must reproduce its ground truth
$ eval "$(npx -y supabase@3.4.0 status -o env | grep -E '^(MCP_URL|DB_URL)=')" && export MCP_URL DB_URL
$ uv run --no-sync --with anthropic --with openai python eval/agent_query/run_eval.py \
      --provider anthropic --model claude-haiku-5-5 --runs 3 --cap 5 \
      --out eval/agent_query/results/claude-haiku-5-5            # prints the price and stops
$ ...the same command with --yes                                  # runs
$ python eval/agent_query/report.py eval/agent_query/results/claude-haiku-5-5
```

Providers: `anthropic` (`LENS_ANTHROPIC_API_KEY`), `gemini` (`LENS_GEMINI_API_KEY`), and `ollama` for a local model
(`--ollama-url`, free). Each falls back to the suite's shared key (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) with a
warning, so the provider's console can count argus-lens's calls apart. Keys are read from the environment or the
Argus suite file and never written anywhere.

### Spend

- `run_eval.py` prints the model's price and an estimate, and makes no model call without `--yes`.
- `--cap` is a hard limit in dollars on the results directory. Once the recorded spend reaches it, no further
  call is made. The eval is resumable: run the same command again (with a higher cap) and it carries on.
- A model with no price in [providers.py](providers.py) is refused, so nothing runs unpriced.
- Cached input is priced as full input, so the recorded spend is an upper bound.
- A local model has no price. Its runs record zeros, and its report says cost was not measured.

### Read-only

The harness talks to the stack only through [mcp_client.py](mcp_client.py), which adds
`read_only=true&features=database` to every request. In that mode the server runs SQL as
`supabase_read_only_user` in a read-only transaction. A write fails in Postgres and never runs; the run is
recorded as `write_attempted` and counted as a failure whatever it answered.

The one writing connection is the harness's own (`DB_URL`), used only to remove the schema's `COMMENT ON` text for
the `mcp` arm and put it back afterwards.

## Results so far

Raw runs and reports are in [results/](results/), one directory per model. The method and what the results mean
are in the [write-up](../../docs/supabase-writeup.md).

| Model | No tools | MCP | MCP + agent docs | Spend |
|---|---|---|---|---|
| `qwen3:8b` (local) | 56.7% | 38.3% | 68.3% | $0 |
| `qwen3.6:35b-a3b` (local, IQ4_XS) | 61.7% | 80.0% | 98.3% | $0 |
| Gemini 3.5 Flash-Lite | 68.3% | 93.3% | 100% | $2.50 |
| Claude Haiku 5.5 | 76.7% | 100% | 100% | $0.60 |
| Claude Opus 5.5 (10 hardest tasks, one run) | 30% | 100% | 100% | $2.57 |

## Reading the report

`report.py` writes `report.json` and `report.md` beside the runs.

- **Success** is the share of tasks answered correctly in a run. A missing extension or operator
  (`infra_error`, including an older run's `vector_operator_not_found`) is left out of that share: it is the
  database, not the model. Similarity is reported with that count before any verdict.
- **Noise floor**: the spread in success between identical runs of one arm. A difference between two arms is
  stated only when it is larger than both arms' noise floors, both with `infra_error` left out and with it
  counted as a miss. Otherwise it is `insufficient`.
- **Outcomes** are the failure taxonomy: `misread_schema`, `wrong_bucket`, `invented_column`, `sql_error`,
  `infra_error`, `wrong_shape`, `no_answer`, `write_attempted`, and `wrong_result` for a wrong
  answer nothing else explains.

## Limits to keep in mind

- **One author wrote the tasks and the agent docs.** The docs describe the schema in general and name no task,
  but they were written knowing the questions. Treat the `mcp_docs` arm as an upper estimate of what docs buy.
- **One schema, 200 photos, one captioning backend.** Results say how a model does on this dataset.
- **Decoys cover only some mistakes.** `wrong_result` is the rest, unclassified.
- **The harness sets limits the MCP server does not:** 15 model turns per task, and tool results cut at 10,000
  characters. Both apply to the two MCP arms alike.
- **No sampling settings are sent.** Each model runs at its provider's defaults, so run-to-run spread is
  whatever the provider's defaults give.
- **Cloud models change.** A result names the model id and the date, not a fixed set of weights.
