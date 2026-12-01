# A captioned dataset in Supabase from Python, and an agent asked about it

Write-up for issue [#161](https://github.com/smk762/argus-lens/issues/161). Two parts:

1. What it took to put lens's structured captions into Supabase through the Python client.
2. Whether an agent can then answer questions about them, and whether docs written for agents help.

Everything ran against a local stack (`supabase start`, CLI 3.4.0, `supabase` 2.34.1 for Python). No hosted
project was used.

## Part 1: the exporter

### What was built

Lens captions are structured: a final caption, nine variants, fragments sorted into category buckets, the raw
model output and provenance. The exporter writes them as a small relational dataset in a `lens` schema.

| Piece | What it does | Reference |
|---|---|---|
| Two write paths, one schema | Plain Postgres (psycopg) and Supabase (`supabase-py`, sync and async) write the same rows, and a re-read through either rebuilds every caption exactly | [dataset-export.md](dataset-export.md) |
| Idempotent writes | One `rpc()` call writes a batch in one transaction. Sending it twice changes nothing | "Through Supabase" |
| Storage | Thumbnails in a private bucket, keyed by the sha256 of their bytes | "Thumbnails" |
| Realtime | A subscriber that yields every caption change once, in order, across a dropped connection | "Changes as they happen" |
| Vectors | Caption embeddings in pgvector, with exact cosine search | "Embeddings" |

Lens itself does not depend on Supabase: the `supabase` extra is optional and the plain-Postgres path stands
alone.

### What the client made easy

- **One call chain for sync and async.** The PostgREST request builders are the same in both clients and only
  `execute()` is awaited, so one function builds each request for both.
- **A short config.** Fourteen lines replaced the 498 that `supabase init` writes.
- **Errors carry the database's own code** (`23503`, `42501`), which is enough to act on.
- **Storage refuses a duplicate key with a 409**, which makes content-addressed uploads safe to repeat with no
  extra work.
- **pgvector works through the API** once vectors are sent as text (`"[1.0,2.5]"`).

### What it made hard

Each of these changed the design. The full list, with what was tried and what happened, is the
[friction log](supabase-friction-log.md) (39 entries).

| Problem | What it cost | What the exporter does |
|---|---|---|
| A multi-table write through `upsert()` is not atomic: each request is its own transaction (entry 12) | A failure on the last table left a caption without its fragments | One SQL function called through `rpc()`. Also one round trip per batch where there were six or more per caption |
| An unpaged `select` is cut at 1,000 rows with no sign (6) | A re-read looked complete and was not | Reads are paged by primary key |
| Writes are never retried by the client (7) | A dropped connection fails the write | The exporter retries, which is safe only because every write is idempotent |
| Realtime reports `SUBSCRIBED` before changes flow, and replays nothing after a reconnect (25, 26) | Rows written in the first 2.7 s of a cold subscription were never delivered | A change-feed table with a commit-ordered sequence. The socket only says "look now" |
| The sync client has no Realtime (27) | The subscriber is async only | Stated, not worked around |
| `upsert: True` on an upload raises `AttributeError`; an upload with no content type is stored as `text/plain` (17, 18) | A crash, and images refused or served as text | The store never upserts and always sends a checked content type |
| `vecs` fails on its own quickstart with current SQLAlchemy, and keeps vectors in its own schema (30, 31) | It could not hold embeddings that belong to caption rows | Plain SQL on a `vector` column |
| The CLI publishes the database on every network interface with a stock password, and Docker bypasses the host firewall (23) | The database was reachable from the LAN | The stack can be pinned to one address; `make supabase-reset` keeps it there (24) |

### Reported upstream

| Report | Status |
|---|---|
| [supabase/cli#7857](https://github.com/supabase/cli/issues/7857): the experimental stack cannot start behind `ufw`, and reports an unrelated error | Filed, with the cause confirmed from the kernel log and by a test |
| [supabase/postgres#2741](https://github.com/supabase/postgres/pull/2741): the read-only role has no `search_path`, so pgvector's operators fail on a read-only MCP connection (found in part 2) | Fix proposed: one migration |
| [supabase/vecs#123](https://github.com/supabase/vecs/pull/123): the quickstart fails with SQLAlchemy 2.1 | Fix proposed, with tests |

The friction log says, entry by entry, what else is a candidate, what was already reported by others and what
is already fixed on the client's `main` branch.

## Part 2: an agent asked about the data

### The question

A dataset in Postgres is only useful to an agent if the agent can query it correctly. Two things were tested:

1. Does giving the agent Supabase's MCP server beat pasting the schema into the prompt?
2. Do docs written for the agent (a comment on every table and column, and a short skill file) help on top?

### Method

The harness, tasks and raw results are in [eval/agent_query](../eval/agent_query/README.md).

- **Data.** 200 public-domain photos (CC0, from PD12M) with 240 lens captions, loaded through the exporter
  from part 1, with thumbnails in Storage and a CLIP embedding per caption.
- **Tasks.** 40 questions in plain language: 17 counts and aggregates, 9 facets, 8 free text, 6 similarity.
  Each has a ground truth computed in Python from the fixture files, and reference SQL. Before any model runs,
  a check confirms that every reference query reproduces its ground truth through the same read-only
  connection the agents use.
- **Arms.**

  | Arm | What the model gets |
  |---|---|
  | 1. No tools | The schema's DDL in the prompt. It writes one SQL statement and the harness runs it. One attempt |
  | 2. MCP | The local stack's MCP server, unmodified, read-only. Up to 15 turns |
  | 3. MCP + agent docs | Arm 2, plus `COMMENT ON` for every table and column and a short skill file |

- **Safety.** The MCP connection is always read-only: the client adds `read_only=true` itself. A write attempt
  would be logged as a failure and never run. No model attempted one in 1,110 task runs.
- **Noise.** Each arm ran three times per model. The spread between identical runs is the noise floor, and a
  difference between arms counts only if it is larger.
- **Spend.** The harness prints a price before a run and stops at a hard cap.

### Results

Share of the 40 questions answered correctly, mean of three runs (noise floor in brackets):

| Model | 1. No tools | 2. MCP | 3. MCP + docs |
|---|---|---|---|
| `qwen3:8b` (local, 8B) | 56.7% (10.0) | 38.3% (10.0) | 68.3% (10.0) |
| Gemini 3.5 Flash-Lite | 68.3% (2.5) | 93.3% (5.0) | 100% (0) |
| Claude Haiku 5.5 | 76.7% (2.5) | 100% (0) | 100% (0) |

Cost per correct answer, and turns per question:

| Model | 1. No tools | 2. MCP | 3. MCP + docs |
|---|---|---|---|
| Gemini 3.5 Flash-Lite | $0.0009, 1 turn | $0.0161, 7.8 turns | $0.0033, 3.0 turns |
| Claude Haiku 5.5 | $0.0007, 1 turn | $0.0032, 4.6 turns | $0.0013, 2.4 turns |
| `qwen3:8b` | free, 1 turn | free, 4.3 turns | free, 2.4 turns |

What the numbers say:

- **MCP beats a pasted schema for the cloud models,** by 23 to 25 points, well outside the noise. The agent can
  look at the data, and can try again after an error.
- **MCP made the small local model worse,** by 18 points. This is the arm that hurt. Left to explore alone,
  `qwen3:8b` often settled on a plausible wrong query and answered 0 or an unchecked list, where the one-shot
  arm at least had the full schema in front of it.
- **Agent docs helped every model, in different ways.** They took the local model from 38% to 68%, above its
  no-tools score. They took Gemini from 93% to 100%. Haiku was already at 100%, so its difference is
  `insufficient`; for it the docs cut the cost per answer by 60% and the turns by half.
- **The docs' main effect on capable models is cost, not accuracy.** Gemini used 44,000 input tokens per
  question with plain MCP and 8,600 with docs. Exploring a schema is expensive; being told it is cheap.

### Where it failed

| Outcome | Where it showed |
|---|---|
| The vector operator did not resolve | Every similarity question in arm 1, for Gemini and Haiku (18 of 18 each) |
| Wrong result with valid SQL | Three aggregate questions failed arm 1 on every model |
| Wrong shape, invented column, SQL error | Mostly `qwen3:8b`, and Gemini in arm 1 |
| No answer within 15 turns | Gemini in arm 2, mostly on similarity questions (5 of 18 lost) |
| Write attempted | Never |

- **Similarity in arm 1 scored 0% for every model, and the cause is the platform, not the models.** In
  read-only mode pgvector's `<=>` fails with `operator does not exist`, because the read-only role's search
  path omits the `extensions` schema (friction entry 37, with a fix proposed upstream). With tools, Haiku hit the same error on all 18
  similarity runs and recovered every time, at 6.4 turns against 4.2 for its other questions. Gemini recovered
  on 13 of 18. The skill file names the fix, and with it no run hit the error.
- **A second cause is ours.** Opus avoided the operator by calling the schema's own search function,
  `lens.match_captions`, which the read-only role could not execute: the exporter granted it to the service
  role only. That grant has since been added.
- **Three questions cannot be answered from the schema alone.** How the EXIF make is spelled, how a caption's
  target is stored, and where reconciliation records a dropped tag are facts about the data. Every model failed
  them in arm 1 and the cloud models got them right once they could look.

### Ceiling check

Claude Opus 5.5 ran the ten hardest questions once per arm: 3 of 10 with no tools, 10 of 10 in both MCP arms.
One run gives no noise floor, so these differences are `insufficient` by the eval's own rule. It shows that a
stronger model does not rescue arm 1. Of its seven failures, four were the function grant above and three
were the questions that need a look at the data.

### Spend

| Model | Runs | Spend |
|---|---|---|
| `qwen3:8b` | 3 per arm | $0 (local GPU, about 1.5 hours) |
| Gemini 3.5 Flash-Lite | 3 per arm | $2.92, including smoke tests, a discarded pilot and one superseded run |
| Claude Haiku 5.5 | 3 per arm | $0.61 |
| Claude Opus 5.5 | 10 questions, 1 per arm | $2.57 |

Cached input is priced as full input, so each figure is an upper bound. A repeat of the Haiku run costs about
$0.60.

### Limits

- **The tasks sit at the ceiling for capable models with tools.** Arms 2 and 3 cannot be told apart on accuracy
  for Haiku. Harder questions would be needed to measure what the docs add there.
- **One author wrote the tasks, the docs and the schema.** The skill file was written knowing the questions'
  subject matter, though not tuned against results, with one exception: an early version recommended
  `lens.match_captions`, which is not callable read-only, and was corrected before the runs reported here.
- **Arm 1 has one attempt and arm 2 has fifteen turns.** Part of the gap is the retry, not the tools.
- **One fixture, 200 photos.** Nothing here tests scale.
- **The Gemini pilot found three harness bugs** (a misread code fence and two cases of a right answer scored
  wrong). They were fixed and tested before the reported runs.
- **Local stack only.** The read-only role's behaviour on a hosted project was not tested.

### What to do with it

- **Done:** the table and column comments now ship with the exporter's schema, on both write paths. They cost
  nothing and reach any MCP client through `list_tables`. The eval removes them for its plain MCP arm.
- **Done:** Supabase's read-only role may now execute `lens.match_captions`. The skill file used in the runs
  above is unchanged, so it still tells the agent to qualify the operator.
- For a small local model, do not hand over MCP without docs.
