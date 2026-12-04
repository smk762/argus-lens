"""Follow the caption dataset's change feed through Supabase Realtime (#161).

Every caption write or delete appends a row to ``lens.caption_change`` (a trigger in ``exporters.dataset``), with
a ``seq`` that follows commit order. :class:`CaptionChangeSubscriber` yields each of those rows exactly once, in
``seq`` order, and keeps doing so across a dropped connection.

**The table is the source of truth; the socket is only the wake-up.** Realtime delivers a change to whoever is
connected at that moment and keeps nothing for a client that was away, so a subscriber that trusted the socket
would lose every change made while it was reconnecting. It would lose more at the start: the client reports
``SUBSCRIBED`` before the server is actually sending Postgres changes, and anything written in between is never
delivered. So the subscriber remembers the last ``seq`` it yielded and, whenever something may have been missed,
asks the table for the rows after it:

* when the channel is joined, and again when the server confirms the Postgres subscription;
* when an event arrives whose ``seq`` is not the next one (rows were skipped, or a transaction rolled back);
* every ``poll_interval`` seconds, which also covers a client that has stopped reconnecting.

An event whose ``seq`` is the next one is yielded straight from the socket. Anything at or below the last ``seq``
is dropped. Nothing is yielded twice or out of order whatever the socket does.

There is no synchronous version: ``supabase-py``'s sync client does not implement Realtime. Needs the
``supabase`` extra and a client holding the secret (service-role) key.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import structlog

from argus_lens.exporters.dataset import CHANGE_TABLE, SCHEMA
from argus_lens.exporters.supabase import DEFAULT_CHUNK, _delay

try:
    import httpx
    from postgrest.exceptions import APIError
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("The Supabase change subscriber requires: pip install argus-lens[supabase]") from exc

logger = structlog.get_logger(__name__)

DEFAULT_CHANNEL = "lens-caption-changes"

#: Seconds between safety reads of the feed when the socket is silent.
DEFAULT_POLL_INTERVAL = 30.0

_CATCH_UP = object()
_SKIP = object()

# PostgREST answers that mean "try again later", not "this request is wrong": an HTTP status a gateway or
# rate limiter sends (postgrest puts it in ``code`` when the body isn't PostgREST JSON), and PostgREST's own
# "can't reach the database" codes. Any other APIError (auth, schema, a bad query) stays fatal.
_TRANSIENT_API_CODES = frozenset({"429", "500", "502", "503", "504", "PGRST000", "PGRST001", "PGRST002"})


def _transient(error: BaseException) -> bool:
    """Whether a failed read is worth replaying: a transport failure, or a transient PostgREST answer."""
    if isinstance(error, httpx.TransportError):
        return True
    return isinstance(error, APIError) and str(error.code) in _TRANSIENT_API_CODES


@dataclass(frozen=True)
class CaptionChange:
    """One row of the change feed: caption ``(asset_sha256, version)`` was written or deleted."""

    seq: int
    asset_sha256: str
    version: int
    op: str  # "write" | "delete"


def _change(row: dict[str, Any]) -> CaptionChange:
    """A feed row (from the table or from a Realtime event) as a :class:`CaptionChange`."""
    return CaptionChange(int(row["seq"]), row["asset_sha256"], int(row["version"]), row["op"])


class CaptionChangeSubscriber:
    """Yield every change to the caption dataset exactly once, in order, across reconnects.

    *client* is a ``supabase.AsyncClient``. *after* is the ``seq`` to start after: ``None`` (the default) starts
    at the end of the feed, so only changes made from now on are yielded; ``0`` replays the whole feed; a saved
    :attr:`cursor` resumes where an earlier subscriber stopped.
    """

    def __init__(
        self,
        client: Any,
        *,
        after: int | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        page: int = DEFAULT_CHUNK,
        attempts: int = 3,
        base_delay: float = 0.5,
        channel: str = DEFAULT_CHANNEL,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be > 0, not {poll_interval}")
        for name, value in (("page", page), ("attempts", attempts)):
            if value < 1:
                raise ValueError(f"{name} must be >= 1, not {value}")
        self._client = client
        self._cursor = after
        self._poll_interval = poll_interval
        self._page = page
        self._attempts = attempts
        self._base_delay = base_delay
        self._channel_name = channel
        self._sleep = sleep

    @property
    def cursor(self) -> int | None:
        """The ``seq`` of the last change yielded (or the starting point). Save it to resume later."""
        return self._cursor

    async def _send(self, query: Any) -> list[dict[str, Any]]:
        """Run a read, replaying it after a transport failure or a transient (5xx, 429) answer; return its rows."""
        for attempt in range(self._attempts):
            try:
                return (await query().execute()).data
            except (httpx.TransportError, APIError) as error:
                if not _transient(error) or attempt == self._attempts - 1:
                    raise
                await self._sleep(_delay(attempt, self._base_delay))
        raise AssertionError("unreachable")  # pragma: no cover

    def _feed(self) -> Any:
        """A query builder on the change feed table."""
        return self._client.schema(SCHEMA).table(CHANGE_TABLE)

    async def latest_seq(self) -> int:
        """The highest ``seq`` in the feed, or 0 when it is empty."""
        rows = await self._send(lambda: self._feed().select("seq").order("seq", desc=True).limit(1))
        return int(rows[0]["seq"]) if rows else 0

    async def _after_cursor(self) -> AsyncIterator[CaptionChange]:
        """Every feed row after the cursor, in order, read a page at a time. Advances the cursor as it yields."""
        while True:
            rows = await self._send(
                lambda cursor=self._cursor: self._feed().select("*").gt("seq", cursor).order("seq").limit(self._page)
            )
            for row in rows:
                change = _change(row)
                self._cursor = change.seq
                yield change
            if len(rows) < self._page:
                return

    def _next_from_socket(self, item: Any) -> Any:
        """What a wake-up means: a change to yield as is, ``_SKIP`` (already yielded), or None (read the table)."""
        if item is _CATCH_UP:
            return None
        try:
            change = _change(item["data"]["record"])
        except (KeyError, TypeError, ValueError):
            return None  # an event we cannot read still means "something changed"
        if change.seq <= self._cursor:
            return _SKIP
        return change if change.seq == self._cursor + 1 else None

    async def changes(self) -> AsyncIterator[CaptionChange]:
        """Yield changes as they happen, until the caller stops iterating. See the module note for the rules."""
        if self._cursor is None:
            self._cursor = await self.latest_seq()
        wake: asyncio.Queue[Any] = asyncio.Queue()

        def on_event(payload: dict[str, Any]) -> None:
            wake.put_nowait(payload)

        def on_system(payload: Any) -> None:
            # "Subscribed to PostgreSQL": only now is the server sending changes. Read what was written before it.
            wake.put_nowait(_CATCH_UP)

        def on_state(state: Any, error: Exception | None) -> None:
            logger.debug("lens.realtime.state", state=str(getattr(state, "value", state)), error=str(error or ""))
            wake.put_nowait(_CATCH_UP)  # joined, rejoined or errored: in each case something may have been missed

        channel = self._client.channel(self._channel_name)
        channel.on_postgres_changes("INSERT", schema=SCHEMA, table=CHANGE_TABLE, callback=on_event)
        channel.on_system(on_system)
        failures = 0
        try:
            await channel.subscribe(on_state)  # inside the try: a failed subscribe still removes the channel
            while True:
                # After a failed read, try again soon rather than waiting out the whole poll interval.
                retry = _delay(failures - 1, self._base_delay) if failures else self._poll_interval
                try:
                    item = await asyncio.wait_for(wake.get(), min(self._poll_interval, retry))
                except TimeoutError:
                    item = _CATCH_UP
                change = self._next_from_socket(item)
                if change is _SKIP:
                    continue
                if change is not None:
                    self._cursor = change.seq
                    yield change
                    continue
                try:
                    async for change in self._after_cursor():
                        yield change
                    failures = 0
                except (httpx.TransportError, APIError) as error:
                    # The API is unreachable or answering 5xx/429 (often the same outage that dropped the socket).
                    # The cursor has not moved past anything unread, so the next wake-up or poll reads from the
                    # same place. Any other API error (auth, schema) is not going to clear, so it ends the stream.
                    if not _transient(error):
                        raise
                    failures += 1
                    logger.warning("lens.realtime.catch_up_failed", error=str(error), failures=failures)
        finally:
            await self._client.remove_channel(channel)
