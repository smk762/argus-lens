# Supabase friction log

Kept while building the dataset exporter's Supabase path (issue
[#161](https://github.com/smk762/argus-lens/issues/161)). Each entry is what was tried, what happened and what was
expected. Entries are added as the work goes on; the realtime and vector parts are not started yet.

Versions: Supabase CLI 3.4.0 (through `npx`), `supabase` 2.34.1 (with `postgrest`, `realtime`, `storage3` at the
same version), Postgres 17.12 in the local stack, Python 3.14, Linux.

Entries are numbered in the order they were found, not the order they appear.

"Upstream" says whether an entry looks worth reporting. None has been reported yet; each needs a search of the
open issues first.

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
- **Cause:** the host firewall, by the evidence, though not proven by a packet trace. The new stack has
  containers reach each other through a port on the host (`host.supabase.internal`), where the default stack
  uses a Docker network. This host's `ufw` rules are an allow-list of named ports from LAN subnets; none admits
  traffic from a Docker bridge to a port in the stack's 20000 to 32767 range, so the connection is dropped,
  which is a timeout and not a refusal. The default stack on the same machine is unaffected.
- **Expected:** a start that works on a stock Ubuntu host, or a message that names the unreachable host port and
  the likely firewall cause. The guide for the new stack does not mention firewalls.
- **Upstream:** candidate. No open issue found for `host.supabase.internal`.

### 16. The experimental stack writes into the repo on start

- **Happened:** the failed start created `supabase/supabase.lock` (pinned image digests for every service) and
  appended four entries to `supabase/.gitignore`. `stack destroy` then left `supabase/.supabase.lock.lease`
  behind, one of the names it had just ignored.
- **Expected:** the lock file is a reasonable thing to commit, but nothing on the terminal said the working tree
  had changed. The default stack writes only under `supabase/.temp`.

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
- **Upstream:** candidate. No open issue found.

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
- **Upstream:** candidate (accept a bool, or validate).

### 18. An upload without a content type is stored as `text/plain`

- **Tried:** `bucket.upload(key, image_bytes)` into a bucket that allows only image types.
- **Happened:** `415 invalid_mime_type: mime type text/plain is not supported`. The client's default content
  type is `text/plain;charset=UTF-8` and nothing is inferred from the bytes or the name. In a bucket with no
  type list the upload succeeds and the image is served as text.
- **Expected:** `application/octet-stream` as the default, or a required argument.
- **Fix here:** `put` takes the content type and checks it against the bucket's list before sending.
- **Upstream:** candidate (docs at least).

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
- **Upstream:** candidate.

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

## Not Supabase

### 11. psycopg leaves a transaction open after a read

Found by the test that writes through one path and reads through the other. `PostgresDatasetExporter.read_rows`
ran a bare `SELECT`, which starts psycopg's implicit transaction. A later `write()` on the same connection was
then a savepoint inside it and was never committed. Reads now run in their own transaction block. This was a bug
in lens's plain-Postgres path, not in Supabase.
