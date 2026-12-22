"""The caption change subscriber over Supabase Realtime (#161). Async only: the sync client has no Realtime.

The delivery rules (exactly once, in order, whatever the socket does) are tested everywhere against a fake
client. The rest needs the local Supabase stack (``make supabase-start``) and skips without it; see
``test_supabase_export`` for the variables. The stack tests reach the API through a small TCP proxy in this
file, so a test can cut every connection the client holds and refuse new ones for a while.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

import pytest

from argus_lens.exporters.dataset import result_to_rows
from tests.test_dataset_export import _dataset

pytest.importorskip("supabase", reason="the supabase extra is not installed")
import httpx  # noqa: E402

from argus_lens.exporters.supabase import AsyncSupabaseDatasetExporter  # noqa: E402
from argus_lens.exporters.supabase_realtime import CaptionChange, CaptionChangeSubscriber  # noqa: E402
from tests.test_supabase_export import KEY, URL, needs_stack  # noqa: E402

# --- everywhere: a fake client whose feed table and socket the test drives ---


def _row(seq: int, op: str = "write") -> dict[str, Any]:
    """A feed row."""
    return {"seq": seq, "asset_sha256": f"{seq:064x}", "version": 1, "op": op}


class _FakeQuery:
    """The feed table's query builder: records ``gt``/``order``/``limit`` and answers from ``client.rows``."""

    def __init__(self, client: _FakeClient) -> None:
        self.client, self.after, self.size, self.desc = client, 0, 10**6, False

    def select(self, _columns: str) -> _FakeQuery:
        """Any column list."""
        return self

    def gt(self, _column: str, value: int) -> _FakeQuery:
        """Rows after *value*."""
        self.after = value
        return self

    def order(self, _column: str, desc: bool = False) -> _FakeQuery:
        """Ascending unless *desc*."""
        self.desc = desc
        return self

    def limit(self, size: int) -> _FakeQuery:
        """At most *size* rows."""
        self.size = size
        return self

    async def execute(self) -> Any:
        """Answer from the fake table, or fail in transport while the client is "down"."""
        self.client.reads += 1
        if isinstance(self.client.down, BaseException):
            raise self.client.down
        if self.client.down:
            raise httpx.ConnectError("the API is unreachable")
        rows = sorted((r for r in self.client.rows if r["seq"] > self.after), key=lambda r: r["seq"], reverse=self.desc)
        return type("Response", (), {"data": rows[: self.size]})()


class _FakeChannel:
    """Stands in for a Realtime channel: keeps the callbacks so the test can fire them."""

    def __init__(self) -> None:
        self.on_event: Any = None
        self.on_system_callback: Any = None
        self.on_state: Any = None

    def on_postgres_changes(self, event: str, *, schema: str, table: str, callback: Any) -> _FakeChannel:
        """Only inserts into the feed table are listened for."""
        assert (event, schema, table) == ("INSERT", "lens", "caption_change")
        self.on_event = callback
        return self

    def on_system(self, callback: Any) -> _FakeChannel:
        """Keep the system-message callback."""
        self.on_system_callback = callback
        return self

    async def subscribe(self, callback: Any) -> _FakeChannel:
        """Keep the state callback. Nothing is announced until the test says so."""
        self.on_state = callback
        return self

    def event(self, seq: int, op: str = "write") -> None:
        """Deliver an insert event for feed row *seq*."""
        self.on_event({"data": {"record": _row(seq, op)}})


class _FakeClient:
    """Stands in for ``supabase.AsyncClient``: a feed table, one channel, and a read counter."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows or []
        self.reads, self.removed = 0, []
        self.down: bool | BaseException = False  # True: a transport failure; an exception: raised as the answer
        self.the_channel = _FakeChannel()

    def schema(self, name: str) -> _FakeClient:
        """Only the lens schema."""
        assert name == "lens"
        return self

    def table(self, name: str) -> _FakeQuery:
        """Only the feed table."""
        assert name == "caption_change"
        return _FakeQuery(self)

    def channel(self, _name: str) -> _FakeChannel:
        """The one channel."""
        return self.the_channel

    async def remove_channel(self, channel: _FakeChannel) -> None:
        """Record that the channel was removed."""
        self.removed.append(channel)


async def _no_sleep(_seconds: float) -> None:
    """A retry delay that does not wait."""


class _Collector:
    """Runs a subscriber in a task and collects what it yields."""

    def __init__(self, subscriber: CaptionChangeSubscriber) -> None:
        self.subscriber, self.seen = subscriber, []
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        async with contextlib.aclosing(self.subscriber.changes()) as changes:
            async for change in changes:
                self.seen.append(change)

    async def until(self, count: int, timeout: float = 5.0) -> list[CaptionChange]:
        """Wait until *count* changes were collected; fail with what was seen if they never arrive."""
        try:
            async with asyncio.timeout(timeout):
                while len(self.seen) < count:
                    if self.task.done():
                        self.task.result()
                    await asyncio.sleep(0.01)
        except TimeoutError:
            pytest.fail(f"expected {count} changes, saw {[c.seq for c in self.seen]}")
        return self.seen

    async def settle(self, seconds: float = 0.05) -> list[int]:
        """Let the subscriber run a little; return the seqs seen so far."""
        await asyncio.sleep(seconds)
        return [change.seq for change in self.seen]

    async def stop(self) -> None:
        """Cancel the task and wait for the generator's clean-up."""
        self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.task


def _subscriber(client: Any, **kwargs: Any) -> CaptionChangeSubscriber:
    """A subscriber with no retry waits and, unless overridden, a poll too long to matter in a test."""
    kwargs.setdefault("poll_interval", 60)
    return CaptionChangeSubscriber(client, sleep=_no_sleep, base_delay=0.01, **kwargs)


def test_events_in_sequence_come_straight_from_the_socket() -> None:
    """The next seq is yielded as it arrives, with no read of the table; an old or repeated one is dropped."""

    async def scenario() -> None:
        client = _FakeClient([_row(1), _row(2)])
        collector = _Collector(_subscriber(client))
        await collector.settle()
        assert client.reads == 1 and collector.subscriber.cursor == 2  # it started at the end of the feed
        for seq in (3, 4, 4, 2, 5):
            client.the_channel.event(seq)
        assert [c.seq for c in await collector.until(3)] == [3, 4, 5]
        assert await collector.settle() == [3, 4, 5] and client.reads == 1
        assert collector.seen[0] == CaptionChange(3, f"{3:064x}", 1, "write")
        await collector.stop()
        assert client.removed == [client.the_channel]

    asyncio.run(scenario())


def test_a_gap_in_the_socket_is_filled_from_the_table_in_order() -> None:
    """An event that is not the next seq means rows were missed: they are read from the table, once, in order."""

    async def scenario() -> None:
        client = _FakeClient([_row(1)])
        collector = _Collector(_subscriber(client))
        await collector.settle()
        client.rows += [_row(2), _row(3, "delete"), _row(4), _row(7)]  # 5 and 6 rolled back: never in the table
        client.the_channel.event(4)  # 2 and 3 were never delivered
        assert [(c.seq, c.op) for c in await collector.until(4)] == [
            (2, "write"),
            (3, "delete"),
            (4, "write"),
            (7, "write"),
        ]
        client.the_channel.event(7)  # the socket catches up with what the table already gave
        client.the_channel.on_event({"data": {"unexpected": True}})  # unreadable: read the table, find nothing new
        assert await collector.settle() == [2, 3, 4, 7]
        await collector.stop()

    asyncio.run(scenario())


def test_joining_and_the_postgres_confirmation_each_read_what_was_missed() -> None:
    """Rows written before the server was really sending are picked up when it says it is, with no duplicates."""

    async def scenario() -> None:
        client = _FakeClient([_row(1)])
        collector = _Collector(_subscriber(client))
        await collector.settle()
        client.rows.append(_row(2))
        client.the_channel.on_state("SUBSCRIBED", None)
        assert [c.seq for c in await collector.until(1)] == [2]
        client.rows.append(_row(3))  # written after SUBSCRIBED, before the server was sending: never delivered
        client.the_channel.on_system_callback(object())
        assert [c.seq for c in await collector.until(2)] == [2, 3]
        client.the_channel.on_state("CHANNEL_ERROR", RuntimeError("socket dropped"))
        client.the_channel.on_state("SUBSCRIBED", None)
        assert await collector.settle() == [2, 3]
        await collector.stop()

    asyncio.run(scenario())


def test_a_silent_socket_is_covered_by_the_poll_and_pages_are_read_whole() -> None:
    """With no event at all, the poll still delivers every row; a page smaller than the backlog is no limit."""

    async def scenario() -> None:
        client = _FakeClient()
        collector = _Collector(_subscriber(client, after=0, poll_interval=0.02, page=3))
        client.rows += [_row(seq) for seq in range(1, 9)]
        assert [c.seq for c in await collector.until(8)] == list(range(1, 9))
        client.rows.append(_row(9))
        assert [c.seq for c in await collector.until(9)][-1] == 9
        await collector.stop()

    asyncio.run(scenario())


def test_an_unreachable_api_loses_nothing_and_the_subscriber_keeps_going() -> None:
    """A failed read leaves the cursor where it was; the rows are yielded once the API answers again."""

    async def scenario() -> None:
        client = _FakeClient([_row(1)])
        collector = _Collector(_subscriber(client, poll_interval=0.05))
        await collector.settle()
        client.down = True
        client.rows += [_row(2), _row(3)]
        client.the_channel.on_state("CHANNEL_ERROR", RuntimeError("socket dropped"))
        assert await collector.settle(0.1) == [] and not collector.task.done()
        assert client.reads > 3  # it kept trying
        client.down = False
        assert [c.seq for c in await collector.until(2)] == [2, 3]
        await collector.stop()

    asyncio.run(scenario())


def _api_error(code: str) -> Exception:
    """A postgrest APIError as a non-JSON gateway answer (or a PostgREST code) produces it."""
    from postgrest.exceptions import APIError

    return APIError({"message": "error", "code": code, "hint": None, "details": None})


@pytest.mark.parametrize("code", ["502", "503", "504", "429", "PGRST001"])
def test_a_gateway_error_is_retried_like_an_outage(code: str) -> None:
    """A 5xx/429 from the gateway (an APIError, not a transport error) keeps the subscriber going."""

    async def scenario() -> None:
        client = _FakeClient([_row(1)])
        collector = _Collector(_subscriber(client, poll_interval=0.05))
        await collector.settle()
        client.down = _api_error(code)
        client.rows += [_row(2), _row(3)]
        client.the_channel.on_state("CHANNEL_ERROR", RuntimeError("socket dropped"))
        assert await collector.settle(0.1) == [] and not collector.task.done()
        client.down = False
        assert [c.seq for c in await collector.until(2)] == [2, 3]
        await collector.stop()

    asyncio.run(scenario())


def test_a_gateway_error_on_the_first_read_is_retried() -> None:
    """latest_seq replays a 503 instead of raising it, then reads the answer."""

    async def scenario() -> None:
        client = _FakeClient([_row(4)])
        client.down = _api_error("503")

        async def recover(_seconds: float) -> None:
            """The retry wait, during which the gateway comes back."""
            client.down = False

        subscriber = CaptionChangeSubscriber(client, sleep=recover, base_delay=0.01, poll_interval=60)
        assert await subscriber.latest_seq() == 4
        assert client.reads == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("code", ["PGRST301", "42501", "401", "404"])
def test_an_auth_or_schema_error_still_ends_the_subscriber(code: str) -> None:
    """A 4xx-class PostgREST error won't clear by waiting: it propagates and the channel is removed."""
    from postgrest.exceptions import APIError

    async def scenario() -> None:
        client = _FakeClient([_row(1)])
        collector = _Collector(_subscriber(client, poll_interval=0.05))
        await collector.settle()
        client.down = _api_error(code)
        client.the_channel.on_state("CHANNEL_ERROR", RuntimeError("socket dropped"))
        await asyncio.sleep(0.1)
        assert collector.task.done()
        with pytest.raises(APIError):
            collector.task.result()
        assert client.removed == [client.the_channel]

    asyncio.run(scenario())


def test_a_failed_subscribe_still_removes_the_channel() -> None:
    """A subscribe that raises leaves no channel registered on the shared client."""

    async def refuse(_callback: Any) -> None:
        raise ConnectionError("the socket would not open")

    async def scenario() -> None:
        client = _FakeClient([_row(1)])
        client.the_channel.subscribe = refuse  # type: ignore[method-assign]
        with pytest.raises(ConnectionError):
            async with contextlib.aclosing(_subscriber(client).changes()) as changes:
                async for _change in changes:
                    pass
        assert client.removed == [client.the_channel]

    asyncio.run(scenario())


def test_resume_from_a_saved_cursor_and_bad_settings() -> None:
    """``after`` picks the starting point; a saved cursor resumes without repeating or skipping."""

    async def scenario() -> None:
        client = _FakeClient([_row(seq) for seq in range(1, 6)])
        first = _Collector(_subscriber(client, after=0, poll_interval=0.02))
        await first.until(5)
        await first.stop()
        saved = first.subscriber.cursor
        assert saved == 5
        client.rows += [_row(6), _row(7)]
        second = _Collector(_subscriber(client, after=saved, poll_interval=0.02))
        assert [c.seq for c in await second.until(2)] == [6, 7]
        await second.stop()

    asyncio.run(scenario())
    for bad, name in (({"poll_interval": 0}, "poll_interval"), ({"page": 0}, "page"), ({"attempts": 0}, "attempts")):
        with pytest.raises(ValueError, match=rf"^{name} must"):  # each bad setting is named for itself
            CaptionChangeSubscriber(object(), **bad)


# --- the local stack, through a proxy that can cut the connection ---


class _Proxy:
    """A TCP proxy to the stack's API. ``cut()`` aborts every open connection and refuses new ones until ``restore()``."""

    def __init__(self, target: str) -> None:
        parts = urlsplit(target)
        self.host, self.port = parts.hostname, parts.port
        self.accepting = True
        self.writers: set[asyncio.StreamWriter] = set()
        self.server: asyncio.Server | None = None
        self.websockets = 0
        # One list per client connection: sizes returned by read(), not how much the client wrote.
        self.client_read_sizes: list[list[int]] = []

    async def start(self) -> str:
        """Listen on a free local port; return the URL to give the client."""
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if not self.accepting:
            writer.transport.abort()
            return
        self.writers.add(writer)  # before the upstream dial, so a cut() while it is pending aborts this one too
        try:
            up_reader, up_writer = await asyncio.open_connection(self.host, self.port)
        except OSError:
            self.writers.discard(writer)
            writer.transport.abort()
            return
        if not self.accepting or writer.transport.is_closing():
            self.writers.discard(writer)
            writer.transport.abort()
            up_writer.transport.abort()
            return
        self.writers.add(up_writer)
        read_sizes: list[int] = []
        self.client_read_sizes.append(read_sizes)

        async def pump(source: asyncio.StreamReader, sink: asyncio.StreamWriter, count: bool) -> None:
            # Header names are case-insensitive, and read() can split the upgrade line across chunks.
            needle = b"upgrade: websocket"
            pending = b""
            try:
                while data := await source.read(65536):
                    if count:
                        read_sizes.append(len(data))
                        pending += data
                        if needle in pending.lower():
                            self.websockets += 1
                        pending = pending[-(len(needle) - 1) :]
                    sink.write(data)
                    await sink.drain()
            except OSError:
                pass
            finally:
                sink.transport.abort()

        try:
            await asyncio.gather(pump(reader, up_writer, True), pump(up_reader, writer, False))
        finally:
            self.writers -= {writer, up_writer}
            writer.transport.abort()
            up_writer.transport.abort()

    def cut(self) -> None:
        """Drop every connection now (a reset, not a clean close) and refuse new ones."""
        self.accepting = False
        for writer in list(self.writers):
            writer.transport.abort()

    def restore(self) -> None:
        """Accept connections again."""
        self.accepting = True

    async def close(self) -> None:
        """Stop listening and drop what is open."""
        self.cut()
        self.server.close()
        await self.server.wait_closed()


async def test_proxy_cut_drops_a_connection_still_dialing_upstream(monkeypatch) -> None:
    """A connection whose upstream dial is pending when cut() runs must not come up proxied once the dial lands."""

    async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while data := await reader.read(100):
            writer.write(data)
            await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    proxy = _Proxy(f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = int((await proxy.start()).rsplit(":", 1)[1])
    real_open = asyncio.open_connection
    dialing, go = asyncio.Event(), asyncio.Event()

    async def slow_dial(*args: Any, **kwargs: Any) -> Any:
        dialing.set()
        await go.wait()
        return await real_open(*args, **kwargs)

    monkeypatch.setattr(asyncio, "open_connection", slow_dial)
    reader, writer = await real_open("127.0.0.1", port)
    try:
        await asyncio.wait_for(dialing.wait(), 5)
        proxy.cut()
        go.set()
        try:
            writer.write(b"ping")
            await writer.drain()
            data = await asyncio.wait_for(reader.read(100), 5)
        except ConnectionError:
            data = b""
        assert data == b"", "the connection was proxied after cut()"
    finally:
        go.set()
        writer.transport.abort()
        await proxy.close()
        upstream.close()
        await upstream.wait_closed()


async def test_proxy_cut_dial_test_releases_gate_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the dial-cut test fails before setting ``go``, teardown still releases the pending dial."""
    before = asyncio.all_tasks()
    real_wait_for = asyncio.wait_for

    async def fail_after_dialing(awaitable: Any, timeout: float | None) -> Any:
        await real_wait_for(awaitable, timeout)
        raise TimeoutError("simulated failure before go.set()")

    with monkeypatch.context() as inner:
        inner.setattr(asyncio, "wait_for", fail_after_dialing)
        with pytest.raises(TimeoutError, match="simulated failure"):
            await test_proxy_cut_drops_a_connection_still_dialing_upstream(inner)

    leaked = [t for t in asyncio.all_tasks() - before if not t.done()]
    try:
        await asyncio.wait_for(asyncio.gather(*leaked), 1)
    except TimeoutError:
        for task in leaked:
            task.cancel()
        await asyncio.gather(*leaked, return_exceptions=True)
        pytest.fail("pending dial task remained blocked on `go` after teardown")


async def test_proxy_forgets_connections_when_a_pump_raises_a_non_os_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pump that fails with a non-OSError must not leave its connections in ``writers``."""

    async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while data := await reader.read(100):
            writer.write(data)
            await writer.drain()
        writer.close()

    upstream = await asyncio.start_server(echo, "127.0.0.1", 0)
    proxy = _Proxy(f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = int((await proxy.start()).rsplit(":", 1)[1])
    real_open = asyncio.open_connection

    async def broken_upstream(*args: Any, **kwargs: Any) -> Any:
        up_reader, up_writer = await real_open(*args, **kwargs)

        async def failing_drain() -> None:
            raise RuntimeError("simulated sink failure")

        up_writer.drain = failing_drain  # type: ignore[method-assign]
        return up_reader, up_writer

    monkeypatch.setattr(asyncio, "open_connection", broken_upstream)
    reader, writer = await real_open("127.0.0.1", port)
    try:
        writer.write(b"ping")
        await writer.drain()
        with contextlib.suppress(ConnectionError, TimeoutError):
            await asyncio.wait_for(reader.read(100), 5)
        for _ in range(100):
            if not proxy.writers:
                break
            await asyncio.sleep(0.05)
        assert not proxy.writers, "a pump's non-OSError failure left connections in proxy.writers"
    finally:
        writer.transport.abort()
        await proxy.close()
        upstream.close()
        await upstream.wait_closed()


def _upgrade_read_boundaries(read_sizes: list[int], payload: bytes) -> list[int]:
    """Offsets where a proxy read ended inside the upgrade header.

    The length of a client write is not one of these: loopback TCP may split it, so only sizes ``read()``
    actually returned count.
    """
    needle = b"upgrade: websocket"
    start = payload.lower().find(needle)
    if start < 0:
        return []
    end = start + len(needle)
    offset = 0
    found: list[int] = []
    for size in read_sizes:
        offset += size
        if start < offset < end:
            found.append(offset)
        elif offset >= end:
            break
    return found


def test_upgrade_read_boundary_is_not_the_client_write_length() -> None:
    """A 65536-byte client write is not a read boundary unless a proxy read actually ended there."""
    payload = b"x" * 65529 + b"upgrade: websocket" + b"\r\n\r\n"
    assert _upgrade_read_boundaries([len(payload)], payload) == []
    assert _upgrade_read_boundaries([65536, len(payload) - 65536], payload) == [65536]
    # A short read can end inside the header and still leave the read-size offset as its own boundary.
    assert _upgrade_read_boundaries([65530, 6, len(payload) - 65536], payload) == [65530, 65536]


async def test_proxy_counts_a_websocket_upgrade_despite_case_and_split_reads() -> None:
    """An upgrade is counted when its header is any case or split across reads.

    Detection used to require the exact bytes ``Upgrade: websocket`` inside one ``read(65536)`` chunk, so a
    lowercase header (what many clients send) or one straddling a read never incremented ``websockets``.
    One client write is not one proxy read: the read-size case checks the sizes the proxy recorded.
    """
    forwarded: asyncio.Queue[tuple[bytearray, asyncio.Condition]] = asyncio.Queue()

    async def capture(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        buf, cond = bytearray(), asyncio.Condition()
        await forwarded.put((buf, cond))
        try:
            while data := await reader.read(65536):
                async with cond:
                    buf.extend(data)
                    cond.notify_all()
        finally:
            writer.close()

    upstream = await asyncio.start_server(capture, "127.0.0.1", 0)
    proxy = _Proxy(f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}")
    port = int((await proxy.start()).rsplit(":", 1)[1])

    async def send(*parts: bytes) -> bytes:
        """Send *parts* only after the previous part was forwarded, so each part is its own read."""
        _reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            buf, cond = await asyncio.wait_for(forwarded.get(), 5)
            sent = 0
            for part in parts:
                writer.write(part)
                await writer.drain()
                sent += len(part)
                async with cond:
                    await asyncio.wait_for(cond.wait_for(lambda n=sent: len(buf) >= n), 5)
            return bytes(buf)
        finally:
            writer.transport.abort()

    try:
        await send(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
        assert proxy.websockets == 0

        header = b"upgrade: websocket"
        assert await send(b"GET / HTTP/1.1\r\n" + header + b"\r\n\r\n") == b"GET / HTTP/1.1\r\n" + header + b"\r\n\r\n"
        assert proxy.websockets == 1  # lowercase, in a single read

        mixed = b"UpGrAdE: WebSocket"
        split = await send(b"GET / HTTP/1.1\r\n" + mixed[:8], mixed[8:] + b"\r\n\r\n")
        assert split == b"GET / HTTP/1.1\r\n" + mixed + b"\r\n\r\n"
        assert proxy.websockets == 2  # mixed case, split across two reads

        split_at = 7
        prefix = b"GET / HTTP/1.1\r\n" + b"x" * (65536 - split_at - len(b"GET / HTTP/1.1\r\n"))
        first, second = prefix + mixed[:split_at], mixed[split_at:] + b"\r\n\r\n"
        assert len(first) == 65536  # how much the client wrote, not how much one proxy read returned
        body = await send(first, second)
        assert body == first + second
        # send() forwards each part before the next write, so a read ends at len(first) even when
        # read(65536) returns short. That recorded offset — not the write length — is the boundary.
        assert 65536 in _upgrade_read_boundaries(proxy.client_read_sizes[-1], body)
        assert proxy.websockets == 3
    finally:
        await proxy.close()
        upstream.close()
        await upstream.wait_closed()


def _dataset_shas() -> list[str]:
    """The assets the test dataset writes: a stack test deletes these alone, never the rest of the stack's data."""
    return [asset.sha256 for asset, _ in _dataset()]


async def _write(exporter: AsyncSupabaseDatasetExporter, indexes: list[int], version: int = 1) -> None:
    """Write the captions at *indexes* of the test dataset, one request each."""
    dataset = _dataset()
    for index in indexes:
        await exporter.write(result_to_rows(*dataset[index], version=version))


async def _cleanup(*steps: Callable[[], Awaitable[Any]]) -> None:
    """Run every cleanup step, then re-raise what they raised.

    A failure in ``collector.stop`` or ``realtime.close`` must not skip the asset delete or
    ``proxy.close()``: those leave the proxy listening and dataset rows in the shared lens schema.
    """
    errors: list[BaseException] = []
    for step in steps:
        try:
            await step()
        except BaseException as error:  # noqa: BLE001 - CancelledError is a BaseException; it must not skip the rest
            errors.append(error)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup("cleanup failed", errors)


def test_a_failing_cleanup_step_does_not_skip_the_rest() -> None:
    """Later cleanup steps still run when an earlier one raises, and that error is not swallowed."""

    async def scenario() -> None:
        ran: list[str] = []

        async def record(name: str, *, fail: bool = False) -> None:
            """Note that *name* ran, then fail if asked."""
            ran.append(name)
            if fail:
                raise RuntimeError(name)

        with pytest.raises(RuntimeError, match="^stop$"):
            await _cleanup(
                lambda: record("stop", fail=True),
                lambda: record("close"),
                lambda: record("delete"),
                lambda: record("proxy"),
            )
        assert ran == ["stop", "close", "delete", "proxy"]

        # A later failure must not hide that every step, including the last, still ran.
        ran.clear()
        with pytest.raises(ExceptionGroup) as raised:
            await _cleanup(
                lambda: record("stop", fail=True),
                lambda: record("close", fail=True),
                lambda: record("delete"),
                lambda: record("proxy", fail=True),
            )
        assert ran == ["stop", "close", "delete", "proxy"]
        assert [error.args[0] for error in raised.value.exceptions] == ["stop", "close", "proxy"]

    asyncio.run(scenario())


def test_a_cancelled_cleanup_step_does_not_skip_the_rest() -> None:
    """CancelledError is a BaseException: it must not skip the proxy close or the row delete."""

    async def scenario() -> None:
        ran: list[str] = []

        async def record(name: str, *, cancel: bool = False) -> None:
            ran.append(name)
            if cancel:
                raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await _cleanup(lambda: record("stop", cancel=True), lambda: record("proxy"))
        assert ran == ["stop", "proxy"]

    asyncio.run(scenario())


def test_cleanup_groups_cancelled_error_with_other_failures() -> None:
    """Two cleanup failures, one of them CancelledError, must raise BaseExceptionGroup.

    ExceptionGroup cannot wrap BaseException, so the old wrapper raised TypeError and hid both
    the cancellation and the other error (audit pack-argus-lens-dce446c872).
    """

    async def scenario() -> None:
        ran: list[str] = []

        async def record(name: str, *, cancel: bool = False, fail: bool = False) -> None:
            ran.append(name)
            if cancel:
                raise asyncio.CancelledError()
            if fail:
                raise RuntimeError(name)

        with pytest.raises(BaseExceptionGroup) as raised:
            await _cleanup(
                lambda: record("stop", cancel=True),
                lambda: record("close", fail=True),
                lambda: record("proxy"),
            )
        assert ran == ["stop", "close", "proxy"]
        assert [type(error) for error in raised.value.exceptions] == [
            asyncio.CancelledError,
            RuntimeError,
        ]

    asyncio.run(scenario())


@needs_stack
def test_stack_every_change_arrives_once_across_a_dropped_connection() -> None:
    """Connect, lose the socket while captions are written, reconnect: every change once, in order, none missed.

    The poll interval is far longer than the test, so recovery can only come from the client reconnecting and
    the subscriber reading the feed when the channel rejoins.
    """
    import supabase

    async def scenario() -> None:
        proxy = _Proxy(URL)
        direct = await supabase.acreate_client(URL, KEY)  # writes never go through the proxy
        through = await supabase.acreate_client(
            await proxy.start(), KEY, options=supabase.AsyncClientOptions(realtime={"initial_backoff": 0.2})
        )
        exporter = AsyncSupabaseDatasetExporter(direct)
        start = await CaptionChangeSubscriber(direct).latest_seq()
        subscriber = CaptionChangeSubscriber(through, after=start, poll_interval=600, channel="lens-test-reconnect")
        collector = _Collector(subscriber)
        try:
            await _write(exporter, [0, 1, 2])
            await collector.until(3, timeout=20)  # connected and delivering
            sockets_before = proxy.websockets

            proxy.cut()
            await _write(exporter, [3, 4, 5, 6])  # written while the subscriber has no connection at all
            await _write(exporter, [0], version=2)
            # Only the test's own caption: an unscoped version-2 delete would remove every version 2 on the stack.
            await (
                direct.schema("lens")
                .table("caption")
                .delete()
                .eq("version", 2)
                .eq("asset_sha256", _dataset_shas()[0])
                .execute()
            )
            assert await collector.settle(1.0) == [c.seq for c in collector.seen[:3]]  # nothing can arrive
            proxy.restore()

            await collector.until(9, timeout=30)
            assert proxy.websockets > sockets_before  # the client opened a new socket
            await _write(exporter, [7, 8])  # and the stream is live again afterwards
            await collector.until(11, timeout=20)
            await collector.settle(1.5)  # leave time for a late duplicate from the socket

            feed = (
                await direct.schema("lens").table("caption_change").select("*").gt("seq", start).order("seq").execute()
            ).data
            assert [dataclass_row(c) for c in collector.seen] == feed  # exactly the feed: once each, in order
            assert [c.op for c in collector.seen].count("delete") == 1
            assert subscriber.cursor == feed[-1]["seq"]
        finally:
            await _cleanup(
                collector.stop,
                through.realtime.close,
                lambda: (
                    direct.schema("lens")
                    .table("asset")
                    .delete(returning="minimal")
                    .in_("sha256", _dataset_shas())
                    .execute()
                ),
                proxy.close,
            )

    asyncio.run(scenario())


def dataclass_row(change: CaptionChange) -> dict[str, Any]:
    """A change as the feed row it came from."""
    return {"seq": change.seq, "asset_sha256": change.asset_sha256, "version": change.version, "op": change.op}


@needs_stack
def test_stack_a_write_before_the_server_is_sending_is_not_lost() -> None:
    """Captions written the instant the channel reports SUBSCRIBED still arrive (the socket alone drops them)."""
    import supabase

    async def scenario() -> None:
        client = await supabase.acreate_client(URL, KEY)
        exporter = AsyncSupabaseDatasetExporter(client)
        start = await CaptionChangeSubscriber(client).latest_seq()
        collector = _Collector(
            CaptionChangeSubscriber(client, after=start, poll_interval=600, channel="lens-test-early")
        )
        try:
            await _write(exporter, [0, 1, 2])  # no waiting for the subscription at all
            seen = await collector.until(3, timeout=20)
            assert [c.seq for c in seen] == sorted({c.seq for c in seen})
            assert await collector.settle(1.5) == [c.seq for c in seen[:3]]
        finally:
            await collector.stop()
            await client.realtime.close()
            await (
                client.schema("lens")
                .table("asset")
                .delete(returning="minimal")
                .in_("sha256", _dataset_shas())
                .execute()
            )

    asyncio.run(scenario())


@needs_stack
def test_stack_plain_postgres_writes_reach_the_feed_in_commit_order() -> None:
    """The trigger records the plain path's writes too, and concurrent writers get seqs in commit order."""
    import os

    import supabase

    pg_url = os.environ.get("LENS_TEST_PG_URL")
    if not pg_url:
        pytest.skip("also set LENS_TEST_PG_URL (the stack's database)")
    import psycopg

    from argus_lens.exporters.postgres import PostgresDatasetExporter

    async def scenario() -> None:
        client = await supabase.acreate_client(URL, KEY)
        start = await CaptionChangeSubscriber(client).latest_seq()
        collector = _Collector(
            CaptionChangeSubscriber(client, after=start, poll_interval=600, channel="lens-test-plain")
        )
        try:
            with PostgresDatasetExporter(pg_url) as plain:
                plain.write_many(result_to_rows(*item) for item in _dataset()[:3])
            # Writer A takes seq first and commits last. B must wait for A: it can never commit a higher seq
            # while a lower one is still uncommitted, which is what lets a reader trust "everything after N".
            # B updates only rows A has not locked, so the one thing it can wait on is the advisory lock the
            # feed trigger takes. Timed out, B's transaction rolls back and adds no feed row.
            with psycopg.connect(pg_url, autocommit=True) as a, psycopg.connect(pg_url, autocommit=True) as b:
                sha = _dataset()[0][0].sha256
                a.execute("BEGIN")
                a.execute("UPDATE lens.caption SET raw_tags = raw_tags WHERE asset_sha256 = %s", (sha,))
                b.execute("SET lock_timeout = '300ms'")
                with pytest.raises(psycopg.errors.LockNotAvailable):
                    b.execute("UPDATE lens.caption SET raw_tags = raw_tags WHERE asset_sha256 <> %s", (sha,))
                a.execute("COMMIT")
            await collector.until(4, timeout=20)  # the three plain writes, then A's
            await collector.settle(1.5)  # leave time for a late or extra event
            feed = (
                await client.schema("lens").table("caption_change").select("*").gt("seq", start).order("seq").execute()
            ).data
            assert [dataclass_row(c) for c in collector.seen] == feed  # exactly the feed: once each, in order
            assert len(feed) == 4 and feed[-1]["asset_sha256"] == sha  # A's write, committed last, is last
        finally:
            await collector.stop()
            await client.realtime.close()
            await (
                client.schema("lens")
                .table("asset")
                .delete(returning="minimal")
                .in_("sha256", _dataset_shas())
                .execute()
            )

    asyncio.run(scenario())
