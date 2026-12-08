"""SQLite persistence. The reason a 40-minute crawl survives dying at minute 38.

Everything here is in service of one property: **a crawl is resumable**. That
needs three things that are easy to get wrong:

* Every completed URL is durable *before* we move on, so ``seen_urls()`` after a
  restart is the truth and we do not refetch thousands of pages (or, worse,
  re-emit thousands of duplicate records).
* The frontier lives in the database, not only in memory, so "what was left to
  do" survives the process.
* URLs that were mid-flight when the process died are reset to ``pending`` on
  reopen. They are the one class of URL that is *certainly* incomplete: they
  were handed to a worker and never came back. Leaving them ``in_flight``
  silently drops them from the crawl forever -- a slow leak that only shows up
  as a mysteriously short run.

Concurrency: the connection is opened with ``check_same_thread=False`` and every
public method takes a re-entrant lock, so this is safe to call from async tasks
(and from a thread pool). Calls are short and synchronous -- SQLite writes to a
local file in WAL mode are microseconds, so blocking the event loop briefly is
cheaper than the machinery needed to avoid it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

from .contracts import FetchError, Page, Record

__all__ = ["SqliteStore", "FRONTIER_STATES"]

FRONTIER_STATES = ("pending", "in_flight", "done")

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    url          TEXT PRIMARY KEY,
    final_url    TEXT NOT NULL,
    status       INTEGER NOT NULL,
    fetched_at   TEXT NOT NULL,
    elapsed_ms   INTEGER NOT NULL DEFAULT 0,
    content_type TEXT,
    encoding     TEXT,
    depth        INTEGER NOT NULL DEFAULT 0,
    simhash      INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS records (
    url          TEXT PRIMARY KEY,
    host         TEXT NOT NULL,
    template     TEXT NOT NULL DEFAULT 'unknown',
    source       TEXT NOT NULL DEFAULT 'dom',
    extracted_at TEXT,
    simhash      INTEGER NOT NULL DEFAULT 0,
    fields       TEXT NOT NULL DEFAULT '{}',
    flags        TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS errors (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    url         TEXT NOT NULL,
    kind        TEXT NOT NULL,
    detail      TEXT NOT NULL DEFAULT '',
    attempts    INTEGER NOT NULL DEFAULT 1,
    depth       INTEGER NOT NULL DEFAULT 0,
    occurred_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frontier (
    url      TEXT PRIMARY KEY,
    priority INTEGER NOT NULL DEFAULT 0,
    depth    INTEGER NOT NULL DEFAULT 0,
    host     TEXT NOT NULL DEFAULT '',
    state    TEXT NOT NULL DEFAULT 'pending'
             CHECK (state IN ('pending', 'in_flight', 'done')),
    added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    config      TEXT NOT NULL DEFAULT '{}',
    stats       TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_records_host    ON records (host);
CREATE INDEX IF NOT EXISTS idx_frontier_state  ON frontier (state, priority DESC, added_at);
CREATE INDEX IF NOT EXISTS idx_pages_simhash   ON pages (simhash);
CREATE INDEX IF NOT EXISTS idx_errors_url      ON errors (url);
"""


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset, tuple)):
        return sorted(obj) if isinstance(obj, (set, frozenset)) else list(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    return str(obj)


def _dumps(obj: Any) -> str:
    """JSON-encode permissively.

    Config objects carry ``frozenset``/``tuple`` fields and records carry
    whatever an extractor produced, so a strict encoder would turn a successful
    crawl into a crash at save time. Unknown objects degrade to ``str`` instead.
    """
    return json.dumps(obj, default=_json_default, ensure_ascii=False, sort_keys=True)


def _loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


def _host_of(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _parse_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


def _to_signed64(u: int) -> int:
    """Reinterpret an unsigned 64-bit value as SQLite's signed 64-bit INTEGER.

    SimHash fingerprints are unsigned 64-bit; SQLite's INTEGER is *signed*
    64-bit, so roughly half of all fingerprints (anything with the top bit set,
    i.e. >= 2**63) raise ``OverflowError: Python int too large to convert to
    SQLite INTEGER`` on insert. That is why this only shows up in integration:
    a store test with small ints and a dedupe test that never touches SQLite
    both pass happily.

    Two's complement reinterpretation is lossless and preserves bitwise
    equality, which is all Hamming-distance comparison needs -- the number is a
    *bit pattern*, not a magnitude, so its sign is meaningless. The conversion
    belongs here, at the SQLite boundary, rather than leaking a storage detail
    into the dedupe or orchestration code.
    """
    u &= (1 << 64) - 1
    return u - (1 << 64) if u >= (1 << 63) else u


def _from_signed64(s: int) -> int:
    """Inverse of :func:`_to_signed64`, so callers always read back what they wrote."""
    return s + (1 << 64) if s < 0 else s


def _clamp_int64(value: int) -> int:
    """Saturate a counter-like integer into SQLite's INTEGER range.

    Audited columns: ``pages.simhash`` and ``records.simhash`` are the only
    bit-pattern columns and use the two's-complement pair above. Everything else
    integral here (``status``, ``elapsed_ms``, ``depth``, ``priority``,
    ``attempts``, ``errors.id``) is a magnitude where a value near 2**63 is
    already nonsense, so saturating keeps one absurd input from killing a long
    crawl instead of raising mid-run. JSON columns (``fields``, ``flags``,
    ``config``, ``stats``) are text and have no such limit, so a fingerprint
    stashed inside an extracted field is safe as-is.
    """
    return max(INT64_MIN, min(INT64_MAX, int(value)))


def _is_missing(value: Any) -> bool:
    """A field counts as missing if it is absent, null, or empty-after-strip."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0
    return False


# --------------------------------------------------------------------------
# store
# --------------------------------------------------------------------------


class SqliteStore:
    """``Store`` implementation on SQLite, tuned for a crawler's write pattern."""

    def __init__(self, path: str = "crawl.db", *, reset_in_flight: bool = True) -> None:
        self.path = path
        self._lock = threading.RLock()
        # check_same_thread=False: asyncio may run our short synchronous calls
        # from a different thread than the one that opened the connection; the
        # lock, not sqlite3's thread check, is what keeps that safe.
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._conn.executescript(SCHEMA)
        self.reset_count = self.reset_in_flight() if reset_in_flight else 0
        self._closed = False

    # -- setup ------------------------------------------------------------

    def _configure(self) -> None:
        """Pragmas, with the reasoning:

        * ``journal_mode=WAL`` -- readers never block the writer. A crawler is
          one writer plus ad-hoc readers (progress queries, the validation
          tier), which is exactly WAL's case. It also survives a process kill
          far better than the rollback journal.
        * ``synchronous=NORMAL`` -- in WAL this risks losing only the last
          transactions on an OS crash (not corruption), and in exchange we stop
          paying an fsync per page. A crawl can refetch a page; it cannot
          refetch an hour.
        * ``foreign_keys=ON`` -- SQLite defaults it off per connection, so any
          referential constraint is decoration unless you ask.
        * ``busy_timeout`` -- wait rather than instantly raising "database is
          locked" if another process holds the write lock.
        """
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.execute("PRAGMA temp_store=MEMORY")
        cur.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Lock + one explicit transaction (``isolation_level=None`` means we own them)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchall()

    # -- Store protocol ---------------------------------------------------

    def save_record(self, record: Record) -> None:
        """Upsert one extracted record (idempotent in ``url``).

        ON CONFLICT DO UPDATE rather than INSERT: a resumed crawl, a redirect
        that lands on an already-seen URL, or a re-extraction all legitimately
        write the same URL twice, and duplicate rows would quietly corrupt every
        downstream count (null rates, per-host totals, dedupe).
        """
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO records (url, host, template, source, extracted_at, simhash, fields, flags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    host=excluded.host,
                    template=excluded.template,
                    source=excluded.source,
                    extracted_at=excluded.extracted_at,
                    simhash=excluded.simhash,
                    fields=excluded.fields,
                    flags=excluded.flags
                """,
                (
                    record.url,
                    record.host or _host_of(record.url),
                    record.template,
                    record.source,
                    (record.extracted_at or datetime.now(timezone.utc)).isoformat(),
                    _to_signed64(record.simhash),
                    _dumps(record.fields),
                    _dumps(record.flags),
                ),
            )

    def save_records(self, records: Iterable[Record]) -> int:
        """Batch form of :meth:`save_record` in a single transaction."""
        rows = [
            (
                r.url,
                r.host or _host_of(r.url),
                r.template,
                r.source,
                (r.extracted_at or datetime.now(timezone.utc)).isoformat(),
                _to_signed64(r.simhash),
                _dumps(r.fields),
                _dumps(r.flags),
            )
            for r in records
        ]
        if not rows:
            return 0
        with self._tx() as conn:
            conn.executemany(
                """
                INSERT INTO records (url, host, template, source, extracted_at, simhash, fields, flags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    host=excluded.host, template=excluded.template, source=excluded.source,
                    extracted_at=excluded.extracted_at, simhash=excluded.simhash,
                    fields=excluded.fields, flags=excluded.flags
                """,
                rows,
            )
        return len(rows)

    def save_error(self, error: FetchError) -> None:
        """Append a fetch failure. Append-only on purpose: the *sequence* of
        failures for a URL (3 timeouts then a refusal) is the diagnostic."""
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO errors (url, kind, detail, attempts, depth, occurred_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    error.url,
                    error.kind,
                    error.detail,
                    _clamp_int64(error.attempts),
                    _clamp_int64(error.depth),
                    _now(),
                ),
            )

    def seen_urls(self) -> set[str]:
        """Completed URLs: anything with a stored response, plus ``done`` frontier rows.

        Deliberately does *not* include ``in_flight`` or ``pending`` rows -- those
        are work remaining, and treating them as seen is how a resumed crawl
        silently skips the pages it had not finished.
        """
        rows = self._query(
            "SELECT url FROM pages UNION SELECT url FROM frontier WHERE state = 'done'"
        )
        return {row["url"] for row in rows}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:  # pragma: no cover - best effort
                pass
            self._conn.close()

    def __enter__(self) -> SqliteStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- pages ------------------------------------------------------------

    def save_page(self, page: Page, *, simhash: int = 0) -> None:
        """Upsert the response metadata for one page.

        ``simhash`` is a parameter rather than read off ``Page`` because the
        contract has no room for it there: it is computed by the dedupe stage
        after extraction, not by the fetcher.
        """
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO pages
                    (url, final_url, status, fetched_at, elapsed_ms, content_type, encoding, depth, simhash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    final_url=excluded.final_url, status=excluded.status,
                    fetched_at=excluded.fetched_at, elapsed_ms=excluded.elapsed_ms,
                    content_type=excluded.content_type, encoding=excluded.encoding,
                    depth=excluded.depth, simhash=excluded.simhash
                """,
                (
                    page.url,
                    page.final_url,
                    _clamp_int64(page.status),
                    page.fetched_at.isoformat(),
                    _clamp_int64(page.elapsed_ms),
                    page.content_type,
                    page.encoding,
                    _clamp_int64(page.depth),
                    _to_signed64(simhash),
                ),
            )

    def set_page_simhash(self, url: str, simhash: int) -> None:
        with self._tx() as conn:
            conn.execute(
                "UPDATE pages SET simhash = ? WHERE url = ?", (_to_signed64(simhash), url)
            )

    def page_count(self) -> int:
        return int(self._query("SELECT COUNT(*) AS n FROM pages")[0]["n"])

    def pages_with_simhash(self, simhash: int) -> list[str]:
        """Exact-simhash lookup (the index makes this the cheap pre-filter for
        near-duplicate search; Hamming-distance work happens in the dedupe stage)."""
        return [
            r["url"]
            for r in self._query(
                "SELECT url FROM pages WHERE simhash = ?", (_to_signed64(simhash),)
            )
        ]

    def page_simhash(self, url: str) -> int | None:
        """Stored fingerprint for ``url``, as the *unsigned* value that was written."""
        rows = self._query("SELECT simhash FROM pages WHERE url = ?", (url,))
        if not rows:
            return None
        return _from_signed64(int(rows[0]["simhash"] or 0))

    def page_simhashes(self) -> dict[str, int]:
        """``{url: unsigned fingerprint}``, the input to a near-duplicate scan."""
        return {
            row["url"]: _from_signed64(int(row["simhash"] or 0))
            for row in self._query("SELECT url, simhash FROM pages")
        }

    # -- frontier ---------------------------------------------------------

    def upsert_frontier(
        self,
        url: str,
        priority: int = 0,
        depth: int = 0,
        host: str | None = None,
    ) -> None:
        """Add or refresh a frontier entry without ever resurrecting finished work.

        The conflict clause keeps the *best* (lowest) depth and the *highest*
        priority but never changes ``state``: re-discovering a link to a page we
        already crawled must not push it back into ``pending``, or a
        cross-linked site becomes an infinite loop.
        """
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO frontier (url, priority, depth, host, state, added_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                ON CONFLICT(url) DO UPDATE SET
                    priority = MAX(frontier.priority, excluded.priority),
                    depth    = MIN(frontier.depth, excluded.depth),
                    host     = excluded.host
                """,
                (
                    url,
                    _clamp_int64(priority),
                    _clamp_int64(depth),
                    (host or _host_of(url)),
                    _now(),
                ),
            )

    def upsert_frontier_many(self, items: Iterable[tuple[str, int, int]]) -> int:
        """Batch ``(url, priority, depth)`` inserts in one transaction.

        Worth it: a single page can yield hundreds of links, and one transaction
        per link turns link extraction into the slowest part of the crawl.
        """
        rows = [
            (url, _clamp_int64(priority), _clamp_int64(depth), _host_of(url), _now())
            for url, priority, depth in items
        ]
        if not rows:
            return 0
        with self._tx() as conn:
            conn.executemany(
                """
                INSERT INTO frontier (url, priority, depth, host, state, added_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                ON CONFLICT(url) DO UPDATE SET
                    priority = MAX(frontier.priority, excluded.priority),
                    depth    = MIN(frontier.depth, excluded.depth)
                """,
                rows,
            )
        return len(rows)

    def claim_frontier(self, limit: int = 1) -> list[tuple[str, int]]:
        """Atomically move up to ``limit`` ``pending`` rows to ``in_flight``.

        Returns ``(url, depth)`` pairs, highest priority first then FIFO. The
        claim and the state change share one transaction so two workers (or two
        processes) can never be handed the same URL.
        """
        if limit <= 0:
            return []
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT url, depth FROM frontier WHERE state = 'pending'"
                " ORDER BY priority DESC, added_at ASC, url ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
            if rows:
                conn.executemany(
                    "UPDATE frontier SET state = 'in_flight' WHERE url = ?",
                    [(row["url"],) for row in rows],
                )
            return [(row["url"], int(row["depth"])) for row in rows]

    def mark_done(self, url: str) -> None:
        """Mark a URL finished. Inserts the row if it was never in the frontier
        (seeds and sitemap URLs sometimes are not), so ``seen_urls()`` is complete."""
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO frontier (url, priority, depth, host, state, added_at)
                VALUES (?, 0, 0, ?, 'done', ?)
                ON CONFLICT(url) DO UPDATE SET state = 'done'
                """,
                (url, _host_of(url), _now()),
            )

    def mark_pending(self, url: str) -> None:
        """Push a URL back to ``pending`` (used when a worker gives it up)."""
        with self._tx() as conn:
            conn.execute("UPDATE frontier SET state = 'pending' WHERE url = ?", (url,))

    def pending_frontier(self) -> list[tuple[str, int]]:
        """All ``pending`` ``(url, depth)`` pairs in claim order."""
        rows = self._query(
            "SELECT url, depth FROM frontier WHERE state = 'pending'"
            " ORDER BY priority DESC, added_at ASC, url ASC"
        )
        return [(row["url"], int(row["depth"])) for row in rows]

    def frontier_counts(self) -> dict[str, int]:
        """``{state: n}`` for every state, zeros included (handy for progress output)."""
        rows = self._query("SELECT state, COUNT(*) AS n FROM frontier GROUP BY state")
        counts = {state: 0 for state in FRONTIER_STATES}
        counts.update({row["state"]: int(row["n"]) for row in rows})
        return counts

    def reset_in_flight(self) -> int:
        """Reset ``in_flight`` -> ``pending``; returns how many were rescued.

        Called automatically on open. An ``in_flight`` row means "a worker took
        this URL and the process died before it reported back" -- the single
        case where we know the work did not complete. Anything else (retry it?
        drop it?) is a guess; retrying is the only choice that cannot lose data,
        and fetches are idempotent so the cost of a double fetch is one request.
        """
        with self._tx() as conn:
            cur = conn.execute("UPDATE frontier SET state = 'pending' WHERE state = 'in_flight'")
            return int(cur.rowcount or 0)

    # -- runs -------------------------------------------------------------

    def start_run(self, config: Any, *, run_id: str | None = None) -> str:
        """Open a run row and return its id. ``config`` may be a CrawlConfig or dict."""
        rid = run_id or uuid.uuid4().hex[:16]
        payload = asdict(config) if is_dataclass(config) and not isinstance(config, type) else config
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO runs (run_id, started_at, finished_at, config, stats)"
                " VALUES (?, ?, NULL, ?, '{}')"
                " ON CONFLICT(run_id) DO UPDATE SET started_at=excluded.started_at,"
                " config=excluded.config",
                (rid, _now(), _dumps(payload)),
            )
        return rid

    def finish_run(self, run_id: str, stats: Any) -> None:
        """Close a run and store its final counters."""
        with self._tx() as conn:
            conn.execute(
                "UPDATE runs SET finished_at = ?, stats = ? WHERE run_id = ?",
                (_now(), _dumps(stats), run_id),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        rows = self._query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        if not rows:
            return None
        row = rows[0]
        return {
            "run_id": row["run_id"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "config": _loads(row["config"], {}),
            "stats": _loads(row["stats"], {}),
        }

    def runs(self) -> list[dict[str, Any]]:
        return [
            r
            for r in (self.get_run(row["run_id"]) for row in self._query("SELECT run_id FROM runs ORDER BY started_at"))
            if r is not None
        ]

    # -- reads for the validation tier ------------------------------------

    def records_for_run(self, run_id: str | None = None) -> list[Record]:
        """Rehydrate stored records.

        ``run_id`` is accepted for call-site symmetry but is not a filter: the
        schema the contract implies has no run column on ``records``, and one
        database file is one crawl's output, so "this run" and "this file" are
        the same set. Filtering by time would be a guess.
        """
        rows = self._query(
            "SELECT url, host, template, source, extracted_at, simhash, fields, flags"
            " FROM records ORDER BY host, url"
        )
        out: list[Record] = []
        for row in rows:
            fields = _loads(row["fields"], {})
            flags = _loads(row["flags"], [])
            out.append(
                Record(
                    url=row["url"],
                    host=row["host"],
                    fields=fields if isinstance(fields, dict) else {},
                    flags=list(flags) if isinstance(flags, list) else [],
                    simhash=_from_signed64(int(row["simhash"] or 0)),
                    template=row["template"],
                    extracted_at=_parse_dt(row["extracted_at"]),
                    source=row["source"],
                )
            )
        return out

    def record_count(self) -> int:
        return int(self._query("SELECT COUNT(*) AS n FROM records")[0]["n"])

    def errors(self, kind: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT url, kind, detail, attempts, depth, occurred_at FROM errors"
        params: tuple[Any, ...] = ()
        if kind is not None:
            sql += " WHERE kind = ?"
            params = (kind,)
        return [dict(row) for row in self._query(sql + " ORDER BY id", params)]

    def error_counts(self) -> dict[str, int]:
        rows = self._query("SELECT kind, COUNT(*) AS n FROM errors GROUP BY kind ORDER BY kind")
        return {row["kind"]: int(row["n"]) for row in rows}

    def null_rate_by_host(self) -> dict[str, float]:
        """Fraction of expected field values that came back empty, per host.

        "Expected" is the union of field names seen for that host, so a record
        that *dropped* a field counts as a null rather than vanishing from the
        denominator -- which is the whole point: a site template change shows up
        as fields going missing, and that must move the number that triggers the
        repair tier (``repair_null_rate``).
        """
        by_host: dict[str, list[dict[str, Any]]] = {}
        for row in self._query("SELECT host, fields FROM records"):
            fields = _loads(row["fields"], {})
            by_host.setdefault(row["host"], []).append(fields if isinstance(fields, dict) else {})

        rates: dict[str, float] = {}
        for host, records in by_host.items():
            expected = sorted({key for rec in records for key in rec})
            if not expected:
                # No fields at all anywhere for this host: everything is null.
                rates[host] = 1.0 if records else 0.0
                continue
            total = len(records) * len(expected)
            missing = sum(
                1 for rec in records for key in expected if _is_missing(rec.get(key))
            )
            rates[host] = missing / total if total else 0.0
        return rates

    # -- diagnostics ------------------------------------------------------

    def journal_mode(self) -> str:
        return str(self._query("PRAGMA journal_mode")[0][0]).lower()

    def summary(self) -> dict[str, Any]:
        return {
            "pages": self.page_count(),
            "records": self.record_count(),
            "errors": self.error_counts(),
            "frontier": self.frontier_counts(),
            "journal_mode": self.journal_mode(),
            "in_flight_reset_on_open": self.reset_count,
        }
