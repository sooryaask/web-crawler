"""Tests for crawler.store.

The load-bearing test here is ``test_in_flight_rows_reset_to_pending_on_reopen``:
it is the property that lets a crawl die at minute 38 of 40 and resume without
losing the URLs that were mid-flight.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from crawler.contracts import CrawlConfig, FetchError, Page, Record, Store
from crawler.store import SqliteStore, _from_signed64, _to_signed64


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


@pytest.fixture
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "crawl.db")


@pytest.fixture
def store(db_path: str):
    s = SqliteStore(db_path)
    try:
        yield s
    finally:
        s.close()


def make_page(url: str = "http://example.com/a", **overrides: Any) -> Page:
    base: dict[str, Any] = {
        "url": url,
        "final_url": url,
        "status": 200,
        "text": "<h1>hi</h1>",
        "headers": {"content-type": "text/html"},
        "fetched_at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        "elapsed_ms": 42,
        "content_type": "text/html",
        "encoding": "utf-8",
        "depth": 1,
    }
    base.update(overrides)
    return Page(**base)


def make_record(url: str = "http://example.com/a", **overrides: Any) -> Record:
    base: dict[str, Any] = {
        "url": url,
        "host": "example.com",
        "fields": {"title": "Hello", "price": "9.99"},
        "flags": [],
        "simhash": 123,
        "template": "product",
        "extracted_at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        "source": "json-ld",
    }
    base.update(overrides)
    return Record(**base)


# --------------------------------------------------------------------------
# schema / pragmas
# --------------------------------------------------------------------------


def test_satisfies_store_protocol(store: SqliteStore) -> None:
    assert isinstance(store, Store)


def test_wal_mode_is_enabled(store: SqliteStore, db_path: str) -> None:
    """WAL lets readers (progress queries, the validation tier) run while the
    crawler writes, and survives a kill far better than a rollback journal."""
    assert store.journal_mode() == "wal"
    # Confirm it from an independent connection: WAL is a property of the
    # database file, not of our connection's wishful thinking.
    other = sqlite3.connect(db_path)
    try:
        assert other.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        other.close()


def test_pragmas(store: SqliteStore) -> None:
    conn = store._conn  # noqa: SLF001 - the pragma values are the contract here
    assert int(conn.execute("PRAGMA synchronous").fetchone()[0]) == 1  # NORMAL
    assert int(conn.execute("PRAGMA foreign_keys").fetchone()[0]) == 1


def test_tables_and_indexes_exist(store: SqliteStore) -> None:
    names = {
        row["name"]
        for row in store._query("SELECT name FROM sqlite_master WHERE type IN ('table','index')")
    }
    assert {"pages", "records", "errors", "frontier", "runs"} <= names
    assert {"idx_records_host", "idx_frontier_state", "idx_pages_simhash"} <= names


def test_reopening_an_existing_db_is_safe(db_path: str) -> None:
    first = SqliteStore(db_path)
    first.save_page(make_page())
    first.close()
    second = SqliteStore(db_path)
    try:
        assert second.page_count() == 1
    finally:
        second.close()


# --------------------------------------------------------------------------
# round-trips
# --------------------------------------------------------------------------


def test_page_round_trip(store: SqliteStore) -> None:
    page = make_page()
    store.save_page(page, simhash=7)
    rows = store._query("SELECT * FROM pages")
    assert len(rows) == 1
    row = rows[0]
    assert row["url"] == page.url
    assert row["final_url"] == page.final_url
    assert row["status"] == 200
    assert row["elapsed_ms"] == 42
    assert row["content_type"] == "text/html"
    assert row["encoding"] == "utf-8"
    assert row["depth"] == 1
    assert row["simhash"] == 7
    assert row["fetched_at"] == page.fetched_at.isoformat()


def test_record_round_trip(store: SqliteStore) -> None:
    record = make_record(flags=["null_price"], fields={"title": "T", "tags": ["a", "b"]})
    store.save_record(record)

    (restored,) = store.records_for_run()
    assert restored.url == record.url
    assert restored.host == "example.com"
    assert restored.template == "product"
    assert restored.source == "json-ld"
    assert restored.fields == {"title": "T", "tags": ["a", "b"]}
    assert restored.flags == ["null_price"]
    assert restored.simhash == 123
    assert restored.extracted_at == record.extracted_at
    assert not restored.clean


def test_record_host_is_derived_when_missing(store: SqliteStore) -> None:
    store.save_record(make_record(url="http://Other.example.org/x", host=""))
    (restored,) = store.records_for_run()
    assert restored.host == "other.example.org"


def test_error_round_trip(store: SqliteStore) -> None:
    store.save_error(FetchError(url="http://example.com/x", kind="timeout", detail="read timed out", attempts=3, depth=2))
    store.save_error(FetchError(url="http://example.com/y", kind="too_large", detail="12 MB", attempts=1))
    errors = store.errors()
    assert [e["kind"] for e in errors] == ["timeout", "too_large"]
    assert errors[0]["attempts"] == 3 and errors[0]["depth"] == 2
    assert store.error_counts() == {"timeout": 1, "too_large": 1}
    assert [e["url"] for e in store.errors(kind="timeout")] == ["http://example.com/x"]


def test_errors_are_append_only(store: SqliteStore) -> None:
    """The *sequence* of failures for one URL is the diagnostic, so repeated
    failures must accumulate rather than overwrite."""
    for _ in range(3):
        store.save_error(FetchError(url="http://example.com/x", kind="timeout", detail="again"))
    assert store.error_counts() == {"timeout": 3}


def test_runs_round_trip_with_a_real_crawlconfig(store: SqliteStore) -> None:
    """CrawlConfig carries frozensets and tuples, which a strict JSON encoder
    would reject -- turning the end of a successful crawl into a crash."""
    config = CrawlConfig(seeds=("http://example.com/",), allowed_hosts=frozenset({"example.com"}))
    run_id = store.start_run(config)
    assert store.get_run(run_id)["finished_at"] is None

    store.finish_run(run_id, {"pages": 10, "errors": {"timeout": 1}})
    run = store.get_run(run_id)
    assert run["finished_at"] is not None
    assert run["stats"] == {"pages": 10, "errors": {"timeout": 1}}
    assert run["config"]["seeds"] == ["http://example.com/"]
    assert run["config"]["allowed_hosts"] == ["example.com"]
    assert run["config"]["max_depth"] == 5
    assert len(store.runs()) == 1


# --------------------------------------------------------------------------
# idempotency
# --------------------------------------------------------------------------


def test_save_record_upsert_does_not_duplicate(store: SqliteStore) -> None:
    store.save_record(make_record(fields={"title": "first"}))
    store.save_record(make_record(fields={"title": "second"}, flags=["changed"]))

    records = store.records_for_run()
    assert len(records) == 1, "ON CONFLICT DO UPDATE, not a second row"
    assert records[0].fields == {"title": "second"}
    assert records[0].flags == ["changed"]


def test_save_page_upsert_does_not_duplicate(store: SqliteStore) -> None:
    store.save_page(make_page(status=500), simhash=1)
    store.save_page(make_page(status=200, elapsed_ms=7), simhash=2)

    rows = store._query("SELECT status, elapsed_ms, simhash FROM pages")
    assert len(rows) == 1
    assert (rows[0]["status"], rows[0]["elapsed_ms"], rows[0]["simhash"]) == (200, 7, 2)


def test_batch_save_records_is_idempotent(store: SqliteStore) -> None:
    batch = [make_record(url=f"http://example.com/{i}") for i in range(50)]
    assert store.save_records(batch) == 50
    store.save_records(batch)
    assert store.record_count() == 50


def test_upsert_frontier_is_idempotent_and_keeps_best_metadata(store: SqliteStore) -> None:
    url = "http://example.com/p"
    store.upsert_frontier(url, priority=1, depth=4)
    store.upsert_frontier(url, priority=9, depth=2)
    rows = store._query("SELECT url, priority, depth FROM frontier")
    assert len(rows) == 1
    assert rows[0]["priority"] == 9, "keep the highest priority seen"
    assert rows[0]["depth"] == 2, "keep the shallowest depth seen"


def test_upsert_frontier_does_not_resurrect_done_urls(store: SqliteStore) -> None:
    """Re-discovering a link to an already-crawled page must not re-queue it,
    or any cross-linked site becomes an infinite loop."""
    url = "http://example.com/p"
    store.upsert_frontier(url)
    store.mark_done(url)
    store.upsert_frontier(url, priority=5, depth=0)

    assert store.frontier_counts() == {"pending": 0, "in_flight": 0, "done": 1}
    assert store.pending_frontier() == []


# --------------------------------------------------------------------------
# frontier lifecycle + the resumability property
# --------------------------------------------------------------------------


def test_claim_frontier_moves_pending_to_in_flight(store: SqliteStore) -> None:
    for i in range(5):
        store.upsert_frontier(f"http://example.com/{i}", priority=i, depth=i)

    claimed = store.claim_frontier(2)
    assert claimed == [("http://example.com/4", 4), ("http://example.com/3", 3)], "priority first"
    assert store.frontier_counts() == {"pending": 3, "in_flight": 2, "done": 0}

    # A claimed URL is not handed out twice.
    again = store.claim_frontier(5)
    assert set(u for u, _ in again).isdisjoint(u for u, _ in claimed)


def test_claim_frontier_limit_zero_and_empty(store: SqliteStore) -> None:
    assert store.claim_frontier(0) == []
    assert store.claim_frontier(3) == []


def test_mark_done_and_seen_urls(store: SqliteStore) -> None:
    store.upsert_frontier("http://example.com/a")
    store.upsert_frontier("http://example.com/b")
    store.claim_frontier(2)
    store.mark_done("http://example.com/a")
    store.save_page(make_page("http://example.com/c"))

    seen = store.seen_urls()
    assert seen == {"http://example.com/a", "http://example.com/c"}
    assert "http://example.com/b" not in seen, "in_flight is work remaining, not work done"


def test_mark_done_inserts_unknown_urls(store: SqliteStore) -> None:
    """Seeds and sitemap URLs are sometimes finished without ever being queued."""
    store.mark_done("http://example.com/seed")
    assert store.seen_urls() == {"http://example.com/seed"}


def test_in_flight_rows_reset_to_pending_on_reopen(db_path: str) -> None:
    """THE resumability test.

    Simulates a crash: two URLs are claimed (in_flight), one completes, then the
    process dies. On reopen the interrupted URL must be pending again -- it was
    handed to a worker that never reported back, so it is the one class of URL
    we know is incomplete. Leaving it in_flight drops it from the crawl forever.
    """
    first = SqliteStore(db_path)
    for url in ("http://example.com/done", "http://example.com/interrupted"):
        first.upsert_frontier(url, priority=3, depth=2)
    claimed = first.claim_frontier(2)
    assert len(claimed) == 2
    first.mark_done("http://example.com/done")
    first.save_page(make_page("http://example.com/done"))
    assert first.frontier_counts() == {"pending": 0, "in_flight": 1, "done": 1}
    first.close()  # <- the crash

    resumed = SqliteStore(db_path)
    try:
        assert resumed.reset_count == 1, "the interrupted row was rescued on open"
        assert resumed.frontier_counts() == {"pending": 1, "in_flight": 0, "done": 1}
        assert resumed.pending_frontier() == [("http://example.com/interrupted", 2)]
        assert resumed.seen_urls() == {"http://example.com/done"}
        # ...and it is claimable again, with its priority/depth intact.
        assert resumed.claim_frontier(1) == [("http://example.com/interrupted", 2)]
    finally:
        resumed.close()


def test_reset_in_flight_can_be_disabled(db_path: str) -> None:
    """Opt-out exists for inspection tools that must not mutate a live crawl's DB."""
    first = SqliteStore(db_path)
    first.upsert_frontier("http://example.com/x")
    first.claim_frontier(1)
    first.close()

    peek = SqliteStore(db_path, reset_in_flight=False)
    try:
        assert peek.frontier_counts()["in_flight"] == 1
        assert peek.reset_count == 0
    finally:
        peek.close()


def test_pending_frontier_order_is_priority_then_fifo(store: SqliteStore) -> None:
    store.upsert_frontier("http://example.com/low", priority=0, depth=1)
    store.upsert_frontier("http://example.com/high", priority=10, depth=1)
    store.upsert_frontier("http://example.com/mid", priority=5, depth=1)
    assert [u for u, _ in store.pending_frontier()] == [
        "http://example.com/high",
        "http://example.com/mid",
        "http://example.com/low",
    ]


def test_frontier_state_check_constraint(store: SqliteStore) -> None:
    """A typo'd state would silently make rows invisible to every query, so the
    column is constrained rather than trusted."""
    with pytest.raises(sqlite3.IntegrityError):
        store._conn.execute(
            "INSERT INTO frontier (url, state, added_at) VALUES ('http://x/', 'nonsense', '2026-01-01')"
        )


# --------------------------------------------------------------------------
# simhash signedness (integration regression)
# --------------------------------------------------------------------------


def test_signed64_helpers_round_trip() -> None:
    for value in (0, 1, 2**62, 2**63 - 1, 2**63, 2**63 + 1, 2**64 - 1):
        signed = _to_signed64(value)
        assert -(2**63) <= signed <= 2**63 - 1, "must fit SQLite's signed INTEGER"
        assert _from_signed64(signed) == value


def test_unsigned_64bit_simhash_round_trips_bit_identically(store: SqliteStore) -> None:
    """Regression: SimHash is unsigned 64-bit, SQLite INTEGER is signed 64-bit.

    Roughly half of all fingerprints have the top bit set, and inserting one
    raises ``OverflowError: Python int too large to convert to SQLite INTEGER``.
    Store tests with small ints and dedupe tests that never touch SQLite both
    pass while the pair is broken, so this is the test that has to exist.
    """
    hostile = [
        2**64 - 1,  # all bits set
        2**63,  # exactly the sign bit
        2**63 + 1,
        12823865647399079272,  # == 0xB1F785DCD08E8D68, from the live books.toscrape.com failure
        0xFEDCBA9876543210,
        2**63 - 1,  # largest value that was already fine
        0,
    ]
    for i, value in enumerate(hostile):
        url = f"http://example.com/p{i}"
        store.save_page(make_page(url), simhash=value)
        store.save_record(make_record(url=url, simhash=value))

        assert store.page_simhash(url) == value, f"page simhash for {value:#x} came back wrong"
        assert store.pages_with_simhash(value) == [url], "lookup by fingerprint must still match"

    assert store.page_simhashes() == {
        f"http://example.com/p{i}": v for i, v in enumerate(hostile)
    }
    assert sorted(r.simhash for r in store.records_for_run()) == sorted(hostile)

    # set_page_simhash takes the same path (it is used after dedupe runs).
    store.set_page_simhash("http://example.com/p0", 2**64 - 2)
    assert store.page_simhash("http://example.com/p0") == 2**64 - 2


def test_real_simhash_values_round_trip(store: SqliteStore) -> None:
    """Same property, driven by the actual fingerprint function.

    Skipped rather than failed if dedupe is unavailable: this module owns the
    store, not the hash.
    """
    dedupe = pytest.importorskip("crawler.dedupe", reason="dedupe.py not available")
    simhash = getattr(dedupe, "simhash", None)
    if simhash is None:
        pytest.skip("crawler.dedupe has no simhash()")

    texts = [f"Mystery category page {i} " + "lorem ipsum dolor sit amet " * 30 for i in range(40)]
    values = {}
    for i, text in enumerate(texts):
        url = f"http://books.example.com/p{i}"
        value = simhash(text)
        assert value >= 0, "simhash is expected to be unsigned"
        values[url] = value
        store.save_page(make_page(url), simhash=value)

    assert store.page_simhashes() == values
    big = [v for v in values.values() if v >= 2**63]
    assert big, "expected at least one fingerprint with the top bit set"


def test_counter_columns_saturate_instead_of_raising(store: SqliteStore) -> None:
    """Magnitude columns are clamped, not wrapped: one absurd value must not
    abort a long crawl, but it must also not silently become negative."""
    store.upsert_frontier("http://example.com/p", priority=2**70, depth=0)
    row = store._query("SELECT priority FROM frontier")[0]
    assert row["priority"] == 2**63 - 1
    store.save_error(FetchError(url="http://example.com/p", kind="other", detail="d", attempts=2**70))
    assert store.errors()[0]["attempts"] == 2**63 - 1


# --------------------------------------------------------------------------
# validation-tier reads
# --------------------------------------------------------------------------


def test_null_rate_by_host(store: SqliteStore) -> None:
    # host a: 4 records x 2 expected fields; 3 values missing (None, "", absent)
    store.save_record(make_record(url="http://a/1", host="a", fields={"title": "x", "price": "1"}))
    store.save_record(make_record(url="http://a/2", host="a", fields={"title": None, "price": "2"}))
    store.save_record(make_record(url="http://a/3", host="a", fields={"title": "  ", "price": "3"}))
    store.save_record(make_record(url="http://a/4", host="a", fields={"price": "4"}))
    # host b: everything present
    store.save_record(make_record(url="http://b/1", host="b", fields={"title": "y"}))

    rates = store.null_rate_by_host()
    assert rates["a"] == pytest.approx(3 / 8)
    assert rates["b"] == 0.0


def test_null_rate_counts_dropped_fields(store: SqliteStore) -> None:
    """A template change shows up as fields *disappearing*, so a record that
    omits a field must count as a null rather than shrinking the denominator."""
    store.save_record(make_record(url="http://c/1", host="c", fields={"title": "x", "price": "1"}))
    store.save_record(make_record(url="http://c/2", host="c", fields={}))
    assert store.null_rate_by_host()["c"] == pytest.approx(0.5)


def test_null_rate_handles_empty_collections(store: SqliteStore) -> None:
    store.save_record(make_record(url="http://d/1", host="d", fields={"tags": [], "title": "x"}))
    assert store.null_rate_by_host()["d"] == pytest.approx(0.5)


def test_null_rate_of_empty_store(store: SqliteStore) -> None:
    assert store.null_rate_by_host() == {}


def test_records_for_run_is_sorted_and_complete(store: SqliteStore) -> None:
    store.save_record(make_record(url="http://b/1", host="b"))
    store.save_record(make_record(url="http://a/2", host="a"))
    store.save_record(make_record(url="http://a/1", host="a"))
    assert [r.url for r in store.records_for_run()] == ["http://a/1", "http://a/2", "http://b/1"]
    assert store.records_for_run("any-run-id") == store.records_for_run()


def test_summary(store: SqliteStore) -> None:
    store.save_page(make_page())
    store.save_record(make_record())
    store.save_error(FetchError(url="http://x/", kind="dns", detail="nope"))
    summary = store.summary()
    assert summary["pages"] == 1
    assert summary["records"] == 1
    assert summary["errors"] == {"dns": 1}
    assert summary["journal_mode"] == "wal"


# --------------------------------------------------------------------------
# concurrency
# --------------------------------------------------------------------------


def test_concurrent_writers_do_not_lose_rows(store: SqliteStore) -> None:
    """check_same_thread=False plus an explicit lock: safe to call from async
    tasks and from threads, which is how the orchestrator will use it."""
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        try:
            for i in range(25):
                url = f"http://example.com/w{worker_id}/{i}"
                store.upsert_frontier(url, priority=i, depth=1)
                store.save_page(make_page(url), simhash=2**63 + i)
                store.save_record(make_record(url=url, host=f"h{worker_id}"))
                store.mark_done(url)
        except BaseException as exc:  # pragma: no cover - surfaced via assert
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    assert store.page_count() == 200
    assert store.record_count() == 200
    assert len(store.seen_urls()) == 200
    assert store.frontier_counts()["done"] == 200


def test_close_is_idempotent(db_path: str) -> None:
    s = SqliteStore(db_path)
    s.close()
    s.close()


def test_context_manager(db_path: str) -> None:
    with SqliteStore(db_path) as s:
        s.save_page(make_page())
    with SqliteStore(db_path) as s:
        assert s.page_count() == 1
