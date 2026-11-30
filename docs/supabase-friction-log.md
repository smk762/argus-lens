# Supabase friction log

Kept while building the dataset exporter's Supabase path (issue
[#161](https://github.com/smk762/argus-lens/issues/161)). Each entry is what was tried, what happened and what was
expected. Entries are added as the work goes on.

Versions: Supabase CLI 3.4.0 (through `npx`), `supabase` 2.34.1 (with `postgrest`, `realtime`, `storage3` at the
same version), Postgres 17.12 in the local stack, Python 3.14, Linux.

Entries are numbered in the order they were found, not the order they appear.

"Upstream" says whether an entry looks worth reporting, and links the report once it is made. Each needs a
search of the open issues first.

## CLI and local stack

### 1. `supabase start` fails when an exposed schema does not exist yet

- **Tried:** added `"lens"` to `api.schemas` in the config, then `supabase start`, before any migration existed.
- **Happened:** the start ran for 90 seconds, printed `HealthCheckTimeoutError: supabase_rest_argus-lens
  unexpected status 503`, and stopped every container. The cause was only in the PostgREST log dumped above it:
  `schema "lens" does not exist`, repeated on each reconnect.
- **Expected:** an error naming the schema and the config key, or a check of `api.schemas` against the migrations
  before waiting on the health check.
- **Fix here:** the schema is created by a migration, which runs before the API starts.
- **Upstream:** candidate (CLI), as a clearer error.

### 2. `supabase init` writes `config.jsonc`, not `config.toml`

- **Tried:** `supabase init`, then looked for `supabase/config.toml` as the guides describe.
- **Happened:** CLI 3.4.0 wrote `supabase/config.jsonc` (498 lines, JSON with comments).
- **Expected:** nothing wrong with the format, but material that names `config.toml` no longer matches a fresh
  project.
- **Upstream:** candidate (docs), where the Python and local-development pages still name `config.toml`. Not yet
  checked page by page.

### 3. A short config works

- **Tried:** replaced the generated 498-line config with 14 lines: the project id, `api.schemas`, and four
  services switched off.
- **Happened:** it started. Everything not listed kept its default.
- **Expected:** this. Worth knowing, since the generated file suggests every key is needed.

### 4. Dropping and recreating a schema leaves the API with a stale cache

- **Tried:** a test dropped the `lens` schema and recreated it through a direct database connection.
- **Happened:** API requests failed until `NOTIFY pgrst, 'reload schema'` was sent. The grants also went with
  the schema.
- **Expected:** this is documented PostgREST behaviour. The tests now empty the tables and leave the schema.

### 5. Two key formats, both accepted

- **Tried:** `supabase status -o env`, then `create_client` with each key.
- **Happened:** the output has `SECRET_KEY` (`sb_secret_...`) and `PUBLISHABLE_KEY` beside the older JWT
  `SERVICE_ROLE_KEY` and `ANON_KEY`. Both secret forms could write; the anon key got `42501 permission denied for
  schema lens`, as intended.
- **Expected:** this. Nothing in the client needed changing for the new format.

### 15. The experimental stack (`experimental.stack`) did not start here

`supabase start` prints an invitation to "the new local stack", so it was tried once, through the
`SUPABASE_EXPERIMENTAL_STACK=1` switch, beside the default stack and without changing `config.jsonc`.

- **Tried:** `SUPABASE_EXPERIMENTAL_STACK=1 supabase start -x functions,studio,mail,analytics,pooler` (Docker
  runtime, Ubuntu host with `ufw` active).
- **Happened:** after 55 seconds it failed with `ExperimentalStackStartError: realtime.initialize exited with
  code 1`. The Realtime container could not reach the database: `tcp connect (host.supabase.internal:24297):
  timeout`. The error printed is Ecto's generic "Could not create schema migrations table" advice (run
  `mix ecto.create`), with the connection timeout several lines below it.
- **Cause:** the host firewall, confirmed from the kernel log. In the Docker runtime the service containers sit
  on Docker's default bridge and reach the database through a port the `supabase` CLI process itself listens on
  (`0.0.0.0:<port>` on the host), at the bridge gateway address. That is traffic into a host process, so the
  host's INPUT policy applies, unlike a Docker-published port. `ufw` here has `DEFAULT_INPUT_POLICY="DROP"` and
  logged each attempt: `[UFW BLOCK] IN=docker0 SRC=172.17.0.5 DST=172.17.0.1 ... DPT=24297 ... SYN`, the port in
  the error, at the second of the failure. A second run gave the same result on its new port. Three containers
  were blocked each time; only Realtime's failure is reported. The default stack is unaffected because its
  containers talk over a Docker network.
- **Fix confirmed:** with one temporary rule, `ufw allow in on docker0 from 172.17.0.0/16 to 172.17.0.1 port
  20000:32767 proto tcp`, the same command reached `Stack is ready` in 34 seconds and `ufw` logged no blocked
  packet on `docker0`. The rule was removed afterwards.
- **Expected:** a start that works on a stock Ubuntu host, or a message that names the unreachable host port and
  the likely firewall cause. The guide for the new stack does not mention firewalls.
- **Upstream:** reported as [supabase/cli#7857](https://github.com/supabase/cli/issues/7857), with entry 16.

### 16. The experimental stack writes into the repo on start

- **Happened:** the start created `supabase/supabase.lock` (pinned image digests for every service), which it
  announces with one line, `Created supabase/supabase.lock.` It also appended four entries to
  `supabase/.gitignore`, which it does not mention. `stack destroy` then left `supabase/.supabase.lock.lease`
  behind, one of the names it had just ignored. After the failed start the stack stays registered
  (`stack list` shows it) with no containers running.
- **Expected:** the lock file is a reasonable thing to commit, but an edit to a tracked file should be
  announced. The default stack writes only under `supabase/.temp`.

### 23. The stack's ports are published on every interface, with no setting to change it

- **Happened:** `supabase start` publishes the API and the database on `0.0.0.0` (`0.0.0.0:54322->5432/tcp`).
  The database has the stock `postgres` login. Docker's published ports bypass `ufw`, so a host firewall that
  denies incoming traffic does not cover them: the stack is reachable from every network the host is on.
- **Tried:** looked for a bind address in `supabase start --help` and the config reference; there is none.
  `SUPABASE_SERVICES_HOSTNAME` changes only the host name in the URLs the CLI reports.
- **Expected:** a local development stack to listen on `127.0.0.1` unless told otherwise, or a config key for
  the address.
- **Fix here:** a Docker network whose published ports bind to one address
  (`-o com.docker.network.bridge.host_binding_ipv4=<address>`), passed with `--network-id`, and
  `SUPABASE_SERVICES_HOSTNAME` set to the same address so the CLI's own URLs still work. `make supabase-start`
  takes it as `SUPABASE_NETWORK`. Checked: the other addresses then refuse the connection and the tests pass.
- **Upstream:** known. [supabase/cli#1397](https://github.com/supabase/cli/issues/1397) was closed in 2024 with
  the custom-network workaround used here; later comments there say it does not work on Docker Desktop. To be
  raised again with entry 35.

### 24. `db reset` does not keep the stack's network

- **Tried:** `supabase db reset` on a stack that was started with `--network-id` (entry 23).
- **Happened:** the database container was recreated on the CLI's own generated network. Its port went back
  to `0.0.0.0`, and auth, realtime, storage and the API could no longer resolve its host name: they restarted
  in a loop (`Failed to detect IP version for DB_HOST: nxdomain`, `getaddrinfo EAI_AGAIN`). The reset itself
  printed only `WARNING: PostgREST may not serve the reset schema yet`.
- **Expected:** a reset to recreate the container where the running stack is, or to refuse.
- **Fix here:** `make supabase-reset` passes the flag. A stop and start with the flag repaired it.
- **Upstream:** known. [supabase/cli#4644](https://github.com/supabase/cli/issues/4644) describes it and was
  closed for inactivity, not fixed.
  [Reported again there](https://github.com/supabase/cli/issues/4644#issuecomment-7272162085) with a repro on
  CLI 3.4.0.

## Python client: PostgREST

### 6. An unpaged select is cut at 1000 rows without any sign

- **Tried:** inserted 1500 rows, then `table.select("position").execute()`.
- **Happened:** `len(response.data) == 1000` and `response.count is None`. Nothing in the response says rows are
  missing. With `count="exact"` the count is 1500 beside 1000 rows, which is the only way to notice.
- **Expected:** the cap is the server's `max_rows` setting and is documented, but a caller reading a table for
  the first time gets a short result that looks complete.
- **Fix here:** `read_rows` pages with `.range()`, ordered by primary key.
- **Upstream:** candidate (docs for `select`), or a warning in the client when a response has exactly `max_rows`
  rows.

### 7. Retries: reads only, and on by default

- **Tried:** read `postgrest`'s `send_with_retry`, since a replayed write is what
  [supabase-py#2143](https://github.com/supabase/supabase-py/issues/2143) is about.
- **Happened:** in 2.34.1 the default (`postgrest_client_retry=True`) retries only `GET` and `HEAD`, on a 503,
  a 520 or a network error, and never a timeout. A write that fails in transport raises `httpx.TransportError`
  on the first failure.
- **Expected:** this is the safe default. It does mean a caller with idempotent writes must add its own retry,
  and nothing in the client lets a request be marked idempotent.
- **Fix here:** the exporter retries transport failures itself. Every request it sends is an upsert on the
  primary key or a delete, so a replay is harmless. A test delivers each write, drops the response and checks the
  row counts after the replay.

### 8. `APIError` carries the database code but not the HTTP status

- **Tried:** caught errors for a missing table, a foreign key violation, a check violation and a permission
  failure.
- **Happened:** each is `postgrest.exceptions.APIError` with `code` (`PGRST205`, `23503`, `23514`, `42501`),
  `message`, `details` and `hint`. There is no status code, and `str(error)` is the `repr` of a dict.
- **Expected:** the codes are enough to act on. The status would help tell a client mistake from a server
  failure when the body has no code, and the string form reads badly in a log line.
- **Upstream:** candidate (small): a readable `__str__`.

### 9. Sync and async: the same call chain

- **Tried:** ran every exporter test against `create_client` and `acreate_client`.
- **Happened:** no difference in behaviour. The request builders have the same methods, and only `execute()` is
  awaited, so one function builds the request for both. The two differ in set-up: `acreate_client` is awaited,
  the options class is `AsyncClientOptions`, and `httpx_client` must be an `httpx.AsyncClient`.
- **Expected:** this.

### 10. Default timeouts

- **Tried:** printed the default `ClientOptions`.
- **Happened:** PostgREST requests time out after 120 seconds, storage after 20, functions after 5.
- **Expected:** nothing wrong; recorded because the three differ.

### 12. No transaction across requests, so a multi-table write needs a database function

- **Tried:** writing one caption (four tables) through `table().upsert()` and `table().delete()`.
- **Happened:** each request is its own transaction. A constraint failure on the last table left the asset, the
  caption and its variants written, with no fragments. The client has no way to group requests.
- **Expected:** this is how PostgREST works and the docs do point to database functions. But the Python
  reference shows `upsert` for every write and never says that a parent-and-children write through it is not
  atomic.
- **Fix here:** a SQL function, `lens.write_captions(datasets jsonb)`, called once through `rpc()`. It is also
  fewer round trips: one per batch in place of six or more per caption.
- **Upstream:** candidate (docs: a note on `upsert`/`insert` pointing at `rpc` for multi-table writes).

### 13. A new function is callable by every role until it is revoked

- **Tried:** created the function in the `lens` schema and granted `EXECUTE` to `service_role` only.
- **Happened:** nothing wrong in the end, but the grant alone does not restrict anything: Postgres gives
  `EXECUTE` on a new function to `PUBLIC`. The migration has to `REVOKE ... FROM PUBLIC` first. Here the
  publishable key was already stopped by the missing schema `USAGE` and by row level security, and a test
  confirms it gets `42501`.
- **Expected:** standard Postgres. Recorded because row level security does not cover functions, and a
  `SECURITY DEFINER` function in an exposed schema would bypass it.

### 14. `rpc()` on a schema: `client.schema("lens").rpc(...)`

- **Tried:** `client.rpc("write_captions", ...)` reaches only the default schema; the function lives in `lens`.
- **Happened:** `client.schema("lens").rpc("write_captions", {...})` works, the same in sync and async.
- **Expected:** nothing wrong. The reference page for `rpc` does not show the schema form.

## Python client: Storage

### 17. `upsert: True` crashes with an `AttributeError`

- **Tried:** `bucket.upload(key, data, {"content-type": "image/webp", "upsert": True})`.
- **Happened:** `AttributeError: 'bool' object has no attribute 'encode'`, raised inside httpx. The option is
  copied straight into the `x-upsert` header, so it has to be the string `"true"`.
- **Expected:** a bool to work, as it does in the JavaScript client, or an error that names the option. The type
  hint says `str`, so a type checker would catch it; at run time nothing does.
- **Fix here:** not needed. The store never upserts: an object's key is the hash of its bytes, so a repeat upload
  is answered `409 Duplicate` and treated as success.
- **Upstream:** already fixed on `main`, not yet released
  ([supabase/supabase-py#1996](https://github.com/supabase/supabase-py/issues/1996)): `upsert` is a checked bool
  there.

### 18. An upload without a content type is stored as `text/plain`

- **Tried:** `bucket.upload(key, image_bytes)` into a bucket that allows only image types.
- **Happened:** `415 invalid_mime_type: mime type text/plain is not supported`. The client's default content
  type is `text/plain;charset=UTF-8` and nothing is inferred from the bytes or the name. In a bucket with no
  type list the upload succeeds and the image is served as text.
- **Expected:** `application/octet-stream` as the default, or a required argument.
- **Fix here:** `put` takes the content type and checks it against the bucket's list before sending.
- **Upstream:** not reported. The default is deliberate: the storage README on `main` states it, the
  JavaScript client does the same, and supabase/storage-py#144 (2023) was closed as a docs fix.

### 19. `StorageApiError`: `code` is a name, `status` is the HTTP code, and both vary in type

- **Happened:** a duplicate gives `status=409, code="Duplicate"`; a missing object `status=404,
  code="not_found"`; a refused type `status=415, code="invalid_mime_type"`; too large `status=413,
  code="Payload too large"`. `status` is typed `int | str` and the client's own `exists()` compares
  `str(exc.status) == "404"`. PostgREST's `APIError` (entry 8) has a `code` but no status at all.
- **Expected:** one error shape across the client's packages, or at least `status` always an `int`.
- **Fix here:** compare `str(error.status)`.

### 20. Sync and async differ: `get_public_url` is a coroutine in the async client

- **Tried:** `bucket.get_public_url(key)` on both clients.
- **Happened:** the sync client returns the URL. The async client returns a coroutine, though the method only
  builds a string and makes no request. Passed to `httpx.get` unawaited it fails with `Invalid type for url`.
  `storage.from_()` is a plain call in both. Every other storage method tried behaved the same in both.
- **Expected:** methods that do no I/O to be plain in both, as the PostgREST builders are (entry 9).
- **Upstream:** already fixed on `main`, not yet released: `get_public_url` is a plain method for both clients
  there.

### 21. `empty_bucket` says "may take up to an hour"

- **Happened:** `empty_bucket` answers `Empty bucket has been queued. Completion may take up to an hour.`
  `delete_bucket` right after it succeeded here, with one object in the bucket.
- **Expected:** fine, but a caller cannot tell when the bucket is empty. The tests remove the listed objects
  and then delete the bucket.

### 22. A private object answers 404, not 403, to a key that may not read it

- **Happened:** downloading from the private bucket with the publishable key gives `404 not_found`, the same as
  a missing object. An upload with that key gives `403 Unauthorized: new row violates row-level security policy`.
- **Expected:** this is deliberate (it does not reveal that the object exists). Recorded because the two
  operations report the same cause differently.

## Python client: Realtime

### 25. `SUBSCRIBED` arrives before Postgres changes are flowing, and what is written in between is lost

- **Tried:** subscribed to inserts on a table, and wrote rows as soon as the subscribe callback reported
  `SUBSCRIBED`.
- **Happened:** `SUBSCRIBED` came after 0.03 s. The system message `Subscribed to PostgreSQL` came at 2.71 s.
  Three rows written at 0.1, 0.4 and 1.1 s were never delivered; the first event received was for a row
  written at 3.1 s. On a second connection straight after, the system message came at 0.02 s and nothing was
  lost, so the gap shows on a cold start.
- **Expected:** `SUBSCRIBED` to mean changes will be delivered from now on, or the docs to say that the
  `system` message is the real signal. `on_system` exists but the Postgres changes guide does not mention it.
- **Fix here:** the subscriber never relies on the socket for completeness (entry 26).
- **Upstream:** being addressed. `main` (not yet released) has a `replication_ready` channel option that asks
  the server for a `system` message once changes can flow. Not reported.

### 26. Nothing is replayed after a reconnect

- **Tried:** cut the socket, wrote rows, let the client reconnect.
- **Happened:** the client reconnects and rejoins the channel by itself, and delivers changes made from then
  on. Rows written while it was away are not delivered. This is by design: Realtime keeps nothing per client.
- **Expected:** this, but the guide does not say it, and "auto reconnect" suggests more than it gives.
- **Fix here:** a change feed table with a `seq` that follows commit order, written by a trigger. The
  subscriber keeps the last `seq` and reads the table after it on every join, on the Postgres confirmation, on
  any event that is not the next `seq`, and on a timer. The socket only says "look now".

### 27. The sync client has no Realtime

- **Tried:** `create_client(...).channel("x")`.
- **Happened:** `NotImplementedError: This feature isn't available in the sync client.` The class and its
  docstrings are all there.
- **Expected:** fine, and the message is clear. Recorded because the issue asks for sync and async for every
  part, and this part can only be async.

### 28. After five failed reconnects the client stops for good, silently (read in the source, not observed)

- **Read:** `AsyncRealtimeClient.connect()` retries `max_retries` times (default 5, backoff from 1 s), then
  raises. On a reconnect that raise happens inside the client's own listen task, so no caller sees it and no
  callback fires after the earlier `CHANNEL_ERROR`.
- **Expected:** a state callback such as `CLOSED`, or endless retries with a capped backoff.
- **Fix here:** the subscriber's timer read keeps delivering without a socket.
- **Upstream:** candidate, after reproducing it.

### 29. Events arrive about 0.4 s after the commit

- **Happened:** each event arrived 0.3 to 0.45 s after its row was written, and four rows written in one
  transaction arrived together. The default stack polls the replication slot on an interval.
- **Expected:** nothing wrong; recorded for anyone timing a test.

## Vectors: pgvector by SQL, and `vecs`

### 30. `vecs` fails on its own quickstart with a current SQLAlchemy

- **Tried:** `pip install vecs` (0.4.5) in a clean Python 3.12 environment, then
  `vecs.create_client("postgresql://...")` with the local stack's database URL, as the README shows.
- **Happened:** `ModuleNotFoundError: No module named 'psycopg'`. `vecs` depends on `psycopg2-binary` and on
  `sqlalchemy==2.*`, which now resolves to 2.1.9, where a bare `postgresql://` URL selects the psycopg 3 driver.
- **Expected:** the quickstart to run after a plain install.
- **Workaround:** write the URL as `postgresql+psycopg2://...`. Everything below was run that way.
- **Upstream:** fix proposed in [supabase/vecs#123](https://github.com/supabase/vecs/pull/123), which names the
  driver for a URL that names none.

### 31. What `vecs` is, next to this dataset

Tried against the stack: create a collection, upsert, query, filter on metadata, build an index. It worked, and
`create_index()` (HNSW) and the "no covering index" warning are useful. Why the exporter does not use it:

- **Its own schema and shape.** Collections are tables in a `vecs` schema with `id`, `vec` and a `metadata`
  jsonb. An embedding could not reference its caption, be deleted with it, or sit under the same grants.
- **Sync only**, and through a direct database connection with SQLAlchemy and psycopg2. Nothing goes through the
  Supabase client or its key, so there would be no async path and a second database driver in lens.
- **One dimension per collection.** Reasonable, and it gives a clear error for a wrong length.

So it suits a stand-alone collection, and plain SQL suits rows that belong to an existing schema.

### 32. pgvector through the API: vectors travel as text

- **Tried:** upserting rows with an `embedding` column of type `vector` through `table().upsert()`, and passing
  a query vector to a function through `rpc()`.
- **Happened:** it works when the vector is a string in pgvector's form, `"[1.0,2.5]"`, both ways. A select
  returns the same string, which the caller parses. The function takes `text` and casts it.
- **Expected:** fine, but nothing in the Python reference says which form to send, and the result of a select
  is a string where a list might be expected.

### 33. The extension's schema decides how SQL must be written

- **Happened:** on Supabase the convention is `CREATE EXTENSION vector WITH SCHEMA extensions`, and that schema
  is on the `postgres` role's search path (though not the MCP read-only role's: entry 37), so `vector` and `<=>`
  resolve in a migration. Inside a function with an empty
  `search_path` (the hardening the linter asks for) they do not: the function needs
  `SET search_path = extensions, public`, or `OPERATOR(extensions.<=>)` on every use.
- **Expected:** this follows from Postgres, but the pgvector guide's examples use bare names and do not show a
  function with a pinned search path.
- **Fix here:** the search function pins `extensions, public`, which also covers a plain Postgres where the
  extension is in `public`.

## MCP: the local stack's server, read-only

Used by the agent-query eval ([eval/agent_query](../eval/agent_query/README.md)).

### 34. The local MCP endpoint is served by Studio, and nothing says so

- **Tried:** `POST <API_URL>/mcp` on a stack started without Studio (`-x studio,postgres-meta`, as the exporter's
  tests run it).
- **Happened:** `503 {"message":"name resolution failed"}`. The gateway has the route but its upstream is the
  Studio container. `supabase status` simply leaves `MCP_URL` out. With Studio and postgres-meta running, the
  endpoint answers and `status` prints `MCP_URL`.
- **Expected:** a message naming the missing service, or a line in `start --help` beside `-x studio`.
- **Fix here:** `make supabase-start-mcp` starts the stack with both.

### 35. The local MCP endpoint has no authentication and defaults to read-write as `postgres`

- **Happened:** an `initialize`, `tools/list` and `tools/call execute_sql` with no key or token all succeed, and
  SQL runs as `postgres`. Together with entry 23 (ports published on every interface) anyone who can reach the
  API port can run SQL as the database owner without a password.
- **Expected:** local development convenience, but it deserves a line in the CLI's output, as the stock database
  password has.
- **Good:** a browser cannot use it cross-site. A request with a foreign `Origin` is answered
  `403 Cross-origin request blocked`.
- **Upstream:** candidate, to report with entry 23.

### 36. Read-only is the caller's choice, in the URL

- **Tried:** `<MCP_URL>?read_only=true`, and `?read_only=true&features=database`.
- **Happened:** it works on the local stack as the hosted docs describe. `apply_migration` disappears from the
  tool list, and `execute_sql` runs as `supabase_read_only_user` in a read-only transaction: a `CREATE TABLE`
  answers `cannot execute CREATE TABLE in a read-only transaction` and nothing is created. `features=database`
  narrows the tools to `list_tables`, `list_extensions`, `list_migrations` and `execute_sql`.
- **Note:** the same URL without the parameter is read-write, and a probe sent that way did create a table. The
  eval's client adds the parameter itself on every request, so no caller can leave it off.

### 37. In read-only mode pgvector's operators do not resolve

- **Tried:** `SELECT a.embedding <=> b.embedding ...` through `execute_sql` with `read_only=true`.
- **Happened:** `operator does not exist: extensions.vector <=> extensions.vector`. The same statement works
  without `read_only`. The `postgres` role is configured with `search_path = "$user", public, extensions`;
  `supabase_read_only_user` has no `search_path` setting, so it gets `"$user", public` and cannot see the
  operators in `extensions`. `OPERATOR(extensions.<=>)` or `extensions.cosine_distance()` works.
- **Expected:** the read-only role to see the same names as the role it stands in for. The error is misleading
  too: it names exactly the types the operator is defined for.
- **Cost in the eval:** the no-tools arm writes the documented `<=>` and has no second try, so it failed every
  similarity question on the cloud models. With tools, the models hit the error and then qualified the operator.
  See the [write-up](supabase-writeup.md).
- **Upstream:** fix proposed in [supabase/postgres#2741](https://github.com/supabase/postgres/pull/2741), which
  gives `supabase_read_only_user` the same `search_path` as `postgres`.

### 38. `list_tables` looks only in `public` unless told otherwise

- **Happened:** `list_tables` with no arguments returns `{"tables":[]}` for a database whose tables are all in
  another schema. The tool's description does say so, and `schemas: []` lists every schema.
- **Good:** `COMMENT ON` text for tables and columns comes back in the listing (table comments even in the
  compact form), so documentation written into the database reaches an agent with no extra work.

### 39. `execute_sql` wraps its rows in a notice

- **Happened:** the result is a JSON string holding prose, then the rows as JSON between
  `<untrusted-data-<uuid>>` tags, then more prose. The opening tag also appears once inside the first sentence,
  so a parser has to take the tag that starts a line.
- **Expected:** fine for a model, and a sensible defence. For a program, a `structuredContent` field with the
  rows would save the parsing.

## Not Supabase

### 11. psycopg leaves a transaction open after a read

Found by the test that writes through one path and reads through the other. `PostgresDatasetExporter.read_rows`
ran a bare `SELECT`, which starts psycopg's implicit transaction. A later `write()` on the same connection was
then a savepoint inside it and was never committed. Reads now run in their own transaction block. This was a bug
in lens's plain-Postgres path, not in Supabase.
