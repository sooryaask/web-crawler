"""Tests for crawler.frontier -- InMemoryFrontier and MercatorFrontier.

Entirely offline. Timing-sensitive tests use millisecond host intervals, and
every test that could in principle hang is wrapped in `asyncio.wait_for` so a
hang fails the test instead of stalling the suite.
"""

from __future__ import annotations

import asyncio
import random
import time

import pytest

from crawler import frontier as frontier_mod
from crawler.contracts import CrawlConfig, Frontier
from crawler.frontier import InMemoryFrontier, MercatorFrontier

# --------------------------------------------------------------------------
# fixtures / helpers
# --------------------------------------------------------------------------


def _stub_host_of(url: str) -> str:
    """Local stand-in for `urls.host_of`.

    The frontier prefers `crawler.urls.host_of` when it is importable, but that
    module is written by another agent. Pinning a local stub keeps these tests
    deterministic and independent of it -- and documents the only thing the
    frontier actually needs from it: URL in, lowercase host out.
    """
    rest = url.split("://", 1)[-1]
    host = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0].lower()
    for default in (":80", ":443"):
        if host.endswith(default):
            host = host[: -len(default)]
    return host


@pytest.fixture(autouse=True)
def _pin_host_of(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(frontier_mod, "_host_of", _stub_host_of)


def cfg(**kw) -> CrawlConfig:
    """CrawlConfig with test-friendly defaults: generous budgets, fast clocks."""
    base = dict(
        max_pages=10_000,
        max_depth=5,
        max_pages_per_host=10_000,
        min_host_interval=0.0,
        concurrency=4,
    )
    base.update(kw)
    return CrawlConfig(**base)


def url(host: str, path: str = "/") -> str:
    return f"https://{host}{path}"


async def drain(f, *, limit: int = 1000, timeout: float = 5.0) -> list[tuple[str, int]]:
    """Single-worker drain loop: next -> record -> done, until None."""

    async def _run() -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        while len(out) < limit:
            item = await f.next()
            if item is None:
                return out
            out.append(item)
            f.done(item[0])
        return out

    return await asyncio.wait_for(_run(), timeout)


# --------------------------------------------------------------------------
# Protocol conformance
# --------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [InMemoryFrontier, MercatorFrontier])
def test_satisfies_the_frontier_protocol(cls) -> None:
    f = cls(cfg())
    assert isinstance(f, Frontier)
    assert f.pending() == 0
    assert f.in_flight() == 0


# --------------------------------------------------------------------------
# A1 -- InMemoryFrontier
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inmemory_is_breadth_first() -> None:
    """Every depth-1 URL comes out before any depth-2 URL.

    Built as a real crawl loop -- pull a URL, "parse" it, enqueue its children
    -- because that is the only way the ordering is observable: children are
    discovered *while* draining, so a depth-first queue (a stack) would dive
    into /a's subtree before touching /b.
    """
    tree = {
        "/": ["/a", "/b", "/c"],
        "/a": ["/a/1", "/a/2"],
        "/b": ["/b/1", "/b/2"],
        "/c": ["/c/1", "/c/2"],
    }
    f = InMemoryFrontier(cfg(max_depth=2), poll_interval=0.001)
    assert f.add(url("a.test", "/"), depth=0) is True

    order: list[tuple[str, int]] = []
    while True:
        item = await asyncio.wait_for(f.next(), 1.0)
        if item is None:
            break
        got_url, depth = item
        order.append((got_url, depth))
        path = got_url.removeprefix("https://a.test")
        for child in tree.get(path, []):
            f.add(url("a.test", child), depth=depth + 1)
        f.done(got_url)

    depths = [d for _, d in order]
    assert depths == [0, 1, 1, 1, 2, 2, 2, 2, 2, 2]
    # The load-bearing assertion, stated directly:
    last_depth_1 = max(i for i, d in enumerate(depths) if d == 1)
    first_depth_2 = min(i for i, d in enumerate(depths) if d == 2)
    assert last_depth_1 < first_depth_2

    # FIFO within a level, too: siblings keep discovery order.
    assert [u for u, d in order if d == 1] == [
        url("a.test", "/a"),
        url("a.test", "/b"),
        url("a.test", "/c"),
    ]


def test_inmemory_rejects_duplicates() -> None:
    f = InMemoryFrontier(cfg())
    assert f.add(url("a.test", "/p")) is True
    assert f.add(url("a.test", "/p")) is False
    assert f.add(url("a.test", "/p"), depth=3, priority=2) is False
    assert f.pending() == 1
    assert f.admitted == 1


def test_inmemory_enforces_max_depth() -> None:
    f = InMemoryFrontier(cfg(max_depth=2))
    assert f.add(url("a.test", "/at-limit"), depth=2) is True
    assert f.add(url("a.test", "/over"), depth=3) is False
    assert f.add(url("a.test", "/negative"), depth=-1) is False
    assert f.pending() == 1


def test_max_pages_does_not_gate_admission() -> None:
    """`max_pages` caps FETCHES, not admissions -- deliberately.

    Coupling the two collapsed prioritisation: `add()` is called in document
    order, so a small budget admitted only whatever a page linked first (on
    books.toscrape.com, a 50-link category sidebar sitting above the product
    grid). Priority can only reorder what was admitted, so the crawl fetched 23
    category pages and zero product pages. The orchestrator enforces the page
    budget; the frontier admits widely so priority has something to choose from.
    """
    f = InMemoryFrontier(cfg(max_pages=3))
    results = [f.add(url("a.test", f"/p{i}")) for i in range(6)]
    assert results == [True] * 6, "a small page budget must not starve the frontier"
    assert f.pending() == 6
    assert f.admitted == 6


def test_frontier_capacity_is_still_bounded() -> None:
    """Admission is generous, not unlimited -- memory still has to be bounded."""
    f = InMemoryFrontier(cfg(max_pages=3, max_frontier=4))
    results = [f.add(url("a.test", f"/p{i}")) for i in range(6)]
    assert results == [True, True, True, True, False, False]
    assert f.admitted == 4


def test_frontier_capacity_default_scales_with_budget() -> None:
    small = InMemoryFrontier(cfg(max_pages=10))
    big = InMemoryFrontier(cfg(max_pages=100_000))
    assert small._max_admitted >= 20_000       # generous floor
    assert big._max_admitted > small._max_admitted


def test_inmemory_enforces_max_pages_per_host() -> None:
    f = InMemoryFrontier(cfg(max_pages_per_host=2))
    assert [f.add(url("a.test", f"/p{i}")) for i in range(3)] == [True, True, False]
    # A different host has its own budget.
    assert [f.add(url("b.test", f"/p{i}")) for i in range(3)] == [True, True, False]
    assert f.per_host() == {"a.test": 2, "b.test": 2}


def test_scope_uses_allowed_hosts_then_seeds() -> None:
    f = InMemoryFrontier(cfg(allowed_hosts=frozenset({"a.test"})))
    assert f.add(url("a.test", "/x")) is True
    assert f.add(url("b.test", "/x")) is False

    g = InMemoryFrontier(cfg(seeds=(url("a.test", "/"),), same_host_only=True))
    assert g.add(url("a.test", "/x")) is True
    assert g.add(url("b.test", "/x")) is False

    # Non-HTTP schemes never enter the frontier.
    h = InMemoryFrontier(cfg())
    assert h.add("mailto:someone@example.test") is False
    assert h.add("javascript:void(0)") is False
    assert h.add("ftp://a.test/file") is False
    assert h.add("") is False
    assert h.add("https://a.test/" + "x" * 3000) is False


def test_injected_in_scope_predicate_wins() -> None:
    calls: list[str] = []

    def only_even(u: str) -> bool:
        calls.append(u)
        return u.endswith(("0", "2", "4", "6", "8"))

    f = InMemoryFrontier(cfg(), in_scope=only_even)
    assert f.add(url("anything.test", "/p2")) is True
    assert f.add(url("anything.test", "/p3")) is False
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_inmemory_waits_while_work_is_in_flight() -> None:
    f = InMemoryFrontier(cfg(), poll_interval=0.001)
    f.add(url("a.test", "/one"))

    item = await asyncio.wait_for(f.next(), 1.0)
    assert item == (url("a.test", "/one"), 0)
    assert f.pending() == 0 and f.in_flight() == 1

    # Queue empty but work outstanding: must NOT report "drained".
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(f.next(), 0.05)

    f.done(item[0])
    assert await asyncio.wait_for(f.next(), 1.0) is None


# --------------------------------------------------------------------------
# A2 -- MercatorFrontier: politeness
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mercator_same_host_urls_are_spaced_by_the_host_interval() -> None:
    """THE politeness property: consecutive fetches of one host are >= interval apart."""
    interval = 0.05
    f = MercatorFrontier(
        cfg(min_host_interval=interval), workers=4, poll_interval=0.002, rng=random.Random(0)
    )
    for i in range(4):
        assert f.add(url("slow.test", f"/p{i}")) is True

    stamps: list[float] = []
    for _ in range(4):
        item = await asyncio.wait_for(f.next(), 2.0)
        assert item is not None
        stamps.append(time.monotonic())
        f.done(item[0])

    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert len(gaps) == 3
    # 0.9x tolerance only for the measurement itself: the timestamp is taken
    # after next() returns, so it drifts slightly later than the instant the
    # frontier used for its own gate.
    assert all(g >= interval * 0.9 for g in gaps), gaps
    assert await asyncio.wait_for(f.next(), 1.0) is None


@pytest.mark.asyncio
async def test_mercator_politeness_survives_back_queue_reassignment() -> None:
    """A host whose back queue drains and is later re-bound keeps its timer.

    Easy bug: release the host on empty, then re-bind it from a front queue
    with `ready = now`, granting an immediate second fetch. The per-host
    next-allowed time has to outlive the back-queue binding.
    """
    interval = 0.05
    f = MercatorFrontier(
        cfg(min_host_interval=interval),
        workers=1,
        back_queues=1,
        poll_interval=0.002,
        rng=random.Random(0),
    )
    f.add(url("a.test", "/first"))

    first = await asyncio.wait_for(f.next(), 1.0)
    assert first is not None
    t0 = time.monotonic()
    # Back queue is now empty and the host released.
    assert f.back_sizes() == [0]
    assert f.assigned_hosts() == {}

    f.add(url("a.test", "/second"))  # same host, fresh binding
    f.done(first[0])

    second = await asyncio.wait_for(f.next(), 2.0)
    assert second is not None
    assert time.monotonic() - t0 >= interval * 0.9


@pytest.mark.asyncio
async def test_mercator_different_hosts_do_not_block_each_other() -> None:
    """THE throughput property: one slow host must not stall the others.

    Eight URLs over four hosts with a 50 ms interval. If politeness were
    enforced globally (or if back queues serialised), this takes >= 0.35 s.
    Decoupled, the four hosts proceed in parallel and the whole thing costs
    about one interval.
    """
    interval = 0.05
    f = MercatorFrontier(
        cfg(min_host_interval=interval),
        workers=4,
        back_queues=8,
        poll_interval=0.002,
        rng=random.Random(1),
    )
    hosts = [f"h{i}.test" for i in range(4)]
    for host in hosts:
        for j in range(2):
            assert f.add(url(host, f"/p{j}")) is True

    got: list[tuple[str, int]] = []

    async def worker() -> None:
        while True:
            item = await f.next()
            if item is None:
                return
            got.append(item)
            f.done(item[0])

    start = time.monotonic()
    await asyncio.wait_for(asyncio.gather(*(worker() for _ in range(4))), 3.0)
    elapsed = time.monotonic() - start

    assert len(got) == 8
    assert len({u for u, _ in got}) == 8
    assert elapsed < interval * 3, f"hosts appear to be serialised ({elapsed:.3f}s)"

    # And the per-host spacing still held for every host individually.
    assert elapsed >= interval * 0.9


@pytest.mark.asyncio
async def test_mercator_uses_injected_per_host_interval() -> None:
    """robots.txt Crawl-delay raises one host's interval without touching others."""
    intervals = {"fast.test": 0.0, "slow.test": 0.08}
    f = MercatorFrontier(
        cfg(min_host_interval=0.0),
        workers=2,
        poll_interval=0.002,
        rng=random.Random(2),
        host_interval=lambda host: intervals.get(host, 0.0),
    )
    for i in range(3):
        f.add(url("fast.test", f"/p{i}"))
        f.add(url("slow.test", f"/p{i}"))

    stamps: dict[str, list[float]] = {"fast.test": [], "slow.test": []}

    async def worker() -> None:
        while True:
            item = await f.next()
            if item is None:
                return
            stamps[_stub_host_of(item[0])].append(time.monotonic())
            f.done(item[0])

    await asyncio.wait_for(asyncio.gather(worker(), worker()), 3.0)

    assert len(stamps["fast.test"]) == 3
    assert len(stamps["slow.test"]) == 3
    slow_gaps = [b - a for a, b in zip(stamps["slow.test"], stamps["slow.test"][1:])]
    assert all(g >= 0.08 * 0.9 for g in slow_gaps), slow_gaps
    fast_span = stamps["fast.test"][-1] - stamps["fast.test"][0]
    assert fast_span < 0.08, f"zero-delay host was throttled ({fast_span:.3f}s)"


# --------------------------------------------------------------------------
# A2 -- MercatorFrontier: priority
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mercator_prefers_high_priority_without_starving_low() -> None:
    """Weighted front-queue choice: mostly high priority, but the tail drains.

    Each URL gets its own host so back-queue assignment never constrains the
    order -- what we are measuring is purely the front-queue draw.
    """
    f = MercatorFrontier(
        cfg(min_host_interval=0.0),
        workers=1,
        front_queues=4,
        back_queues=2,
        poll_interval=0.001,
        rng=random.Random(20251206),
    )
    n = 30
    for i in range(n):
        assert f.add(url(f"hi{i}.test", "/"), priority=0) is True
        assert f.add(url(f"lo{i}.test", "/"), priority=3) is True

    order = await drain(f, timeout=5.0)
    assert len(order) == 2 * n

    kinds = ["hi" if u.startswith("https://hi") else "lo" for u, _ in order]

    # Preference: the high-priority band dominates the first half.
    first_half = kinds[: len(kinds) // 2]
    assert first_half.count("hi") > first_half.count("lo")
    assert first_half.count("hi") >= 2 * first_half.count("lo")

    # No starvation, two ways. (a) everything eventually comes out:
    assert kinds.count("hi") == n and kinds.count("lo") == n
    # (b) low priority is not merely appended at the end -- some low-priority
    # work completes before the high-priority band is exhausted, which strict
    # priority ordering could never produce.
    last_hi = max(i for i, k in enumerate(kinds) if k == "hi")
    first_lo = min(i for i, k in enumerate(kinds) if k == "lo")
    assert first_lo < last_hi


def test_mercator_clamps_priority_into_the_front_queue_range() -> None:
    f = MercatorFrontier(cfg(), front_queues=3)
    f.add(url("a.test", "/p0"), priority=0)
    f.add(url("a.test", "/neg"), priority=-5)
    f.add(url("a.test", "/mid"), priority=1)
    f.add(url("a.test", "/huge"), priority=999)
    assert f.front_sizes() == [2, 1, 1]
    assert f.pending() == 4


def test_mercator_back_queue_count_defaults_to_four_times_workers() -> None:
    assert MercatorFrontier(cfg(), workers=8).num_back_queues == 32
    assert MercatorFrontier(cfg(concurrency=5)).num_back_queues == 20
    assert MercatorFrontier(cfg(), workers=8, back_queues=3).num_back_queues == 3
    assert MercatorFrontier(cfg()).num_front_queues == 4


@pytest.mark.asyncio
async def test_mercator_holds_one_host_per_back_queue() -> None:
    """The invariant that makes politeness schedulable: no host is in two back
    queues at once, and no back queue mixes hosts."""
    f = MercatorFrontier(
        cfg(min_host_interval=0.0), workers=2, back_queues=4, poll_interval=0.001,
        rng=random.Random(3),
    )
    for host in ("a.test", "b.test", "c.test"):
        for j in range(5):
            f.add(url(host, f"/p{j}"))

    seen_hosts: list[str] = []
    for _ in range(6):
        item = await asyncio.wait_for(f.next(), 2.0)
        assert item is not None
        seen_hosts.append(_stub_host_of(item[0]))

        # (a) No host is bound to two back queues at once.
        assigned = f.assigned_hosts()
        assert len(set(assigned.values())) == len(assigned)

        # (b) No back queue mixes hosts, and its binding matches its contents.
        # Reaching into internals deliberately: this is a structural invariant
        # with no public projection, and it is the one politeness rests on.
        for bid, queued in enumerate(f._back):  # noqa: SLF001
            bound = f._back_host[bid]
            if queued:
                assert bound is not None
                assert {_stub_host_of(u) for u, _ in queued} == {bound}
                assert assigned[bound] == bid
            else:
                assert bound is None, "an empty back queue must release its host"

        f.done(item[0])

    assert set(seen_hosts) == {"a.test", "b.test", "c.test"}


# --------------------------------------------------------------------------
# A13 -- termination
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mercator_does_not_report_drained_while_work_is_in_flight() -> None:
    """`next()` returns None only when pending == 0 AND in_flight == 0.

    Wrapped in `wait_for` so the "hangs forever" failure mode shows up as a
    test timeout rather than a hung suite.
    """
    f = MercatorFrontier(cfg(min_host_interval=0.0), workers=1, poll_interval=0.001)
    f.add(url("a.test", "/only"))

    item = await asyncio.wait_for(f.next(), 1.0)
    assert item is not None
    assert f.pending() == 0
    assert f.in_flight() == 1

    # Queues empty, one page still being processed. Reporting None here is the
    # bug that truncates a crawl after the seed page.
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(f.next(), 0.05)

    f.done(item[0])
    assert f.in_flight() == 0
    assert await asyncio.wait_for(f.next(), 1.0) is None
    # ...and it stays drained.
    assert await asyncio.wait_for(f.next(), 1.0) is None


@pytest.mark.asyncio
async def test_mercator_picks_up_urls_enqueued_by_in_flight_work() -> None:
    """The reason waiting is mandatory: in-flight work is what finds new links."""
    f = MercatorFrontier(cfg(min_host_interval=0.0), workers=1, poll_interval=0.001)
    f.add(url("a.test", "/seed"))

    seed = await asyncio.wait_for(f.next(), 1.0)
    assert seed is not None

    async def parse_then_finish() -> None:
        await asyncio.sleep(0.02)  # "fetching and parsing"
        f.add(url("a.test", "/child"), depth=1)
        f.done(seed[0])

    task = asyncio.create_task(parse_then_finish())
    nxt = await asyncio.wait_for(f.next(), 2.0)
    await task

    assert nxt == (url("a.test", "/child"), 1), "frontier gave up before the child arrived"
    f.done(nxt[0])
    assert await asyncio.wait_for(f.next(), 1.0) is None


@pytest.mark.asyncio
async def test_mercator_all_workers_terminate_together() -> None:
    """Many idle workers must all observe None once the last page completes."""
    f = MercatorFrontier(cfg(min_host_interval=0.0), workers=6, poll_interval=0.001)
    f.add(url("a.test", "/one"))

    held = await asyncio.wait_for(f.next(), 1.0)
    assert held is not None

    async def idle_worker() -> str:
        item = await f.next()
        return "none" if item is None else item[0]

    workers = [asyncio.create_task(idle_worker()) for _ in range(5)]
    await asyncio.sleep(0.02)
    assert not any(w.done() for w in workers), "workers quit while a page was in flight"

    f.done(held[0])
    results = await asyncio.wait_for(asyncio.gather(*workers), 2.0)
    assert results == ["none"] * 5


def test_done_is_safe_for_failures_and_strays() -> None:
    """`done()` must never raise, whatever the caller passes."""
    f = MercatorFrontier(cfg())
    f.done(url("a.test", "/never-handed-out"))
    f.done("")
    assert f.in_flight() == 0
    assert f.stray_done == 2


@pytest.mark.asyncio
async def test_double_done_cannot_drive_in_flight_negative() -> None:
    """A repeated `done()` must not fake an empty crawl.

    In-flight URLs are tracked as a set, not a counter, precisely so this
    cannot silently end a crawl early.
    """
    f = MercatorFrontier(cfg(min_host_interval=0.0), workers=1, poll_interval=0.001)
    f.add(url("a.test", "/a"))
    f.add(url("b.test", "/b"))

    first = await asyncio.wait_for(f.next(), 1.0)
    second = await asyncio.wait_for(f.next(), 1.0)
    assert first is not None and second is not None

    f.done(first[0])
    f.done(first[0])  # duplicate
    f.done(first[0])  # and again
    assert f.in_flight() == 1, "double done() corrupted the in-flight count"
    assert f.stray_done == 2

    f.done(second[0])
    assert await asyncio.wait_for(f.next(), 1.0) is None


# --------------------------------------------------------------------------
# concurrency
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mercator_concurrent_workers_each_url_exactly_once() -> None:
    """No URL is handed to two workers and none is dropped, under contention."""
    f = MercatorFrontier(
        cfg(min_host_interval=0.001, max_pages=10_000),
        workers=8,
        poll_interval=0.001,
        rng=random.Random(99),
    )
    expected = {url(f"h{i}.test", f"/p{j}") for i in range(20) for j in range(10)}
    for u in expected:
        assert f.add(u) is True
    assert f.pending() == 200

    got: list[str] = []

    async def worker() -> None:
        while True:
            item = await f.next()
            if item is None:
                return
            got.append(item[0])
            await asyncio.sleep(0)  # yield, maximising interleaving
            f.done(item[0])

    await asyncio.wait_for(asyncio.gather(*(worker() for _ in range(8))), 10.0)

    assert len(got) == 200, "a URL was dropped or delivered twice"
    assert set(got) == expected
    assert f.pending() == 0 and f.in_flight() == 0


@pytest.mark.asyncio
async def test_mercator_crawl_loop_with_link_discovery() -> None:
    """End-to-end shape: workers fetch, discover links, enqueue, and stop."""
    f = MercatorFrontier(
        cfg(min_host_interval=0.0, max_depth=3, max_pages=40),
        workers=4,
        poll_interval=0.001,
        rng=random.Random(5),
    )
    f.add(url("a.test", "/"), depth=0)

    visited: list[tuple[str, int]] = []

    async def worker() -> None:
        while True:
            item = await f.next()
            if item is None:
                return
            got_url, depth = item
            visited.append(item)
            await asyncio.sleep(0)
            path = got_url.removeprefix("https://a.test")
            for i in range(3):  # every page links to three more
                f.add(url("a.test", f"{path}/{depth}{i}"), depth=depth + 1)
            f.done(got_url)

    await asyncio.wait_for(asyncio.gather(*(worker() for _ in range(4))), 10.0)

    assert len(visited) == 40, "max_pages should have been the binding limit"
    assert len({u for u, _ in visited}) == 40
    assert max(d for _, d in visited) <= 3
    assert f.admitted == 40
    assert f.pending() == 0 and f.in_flight() == 0


@pytest.mark.asyncio
async def test_mercator_shares_limits_and_dedupe_with_inmemory() -> None:
    f = MercatorFrontier(cfg(max_pages=3, max_depth=2, max_pages_per_host=2))
    assert f.add(url("a.test", "/x")) is True
    assert f.add(url("a.test", "/x")) is False           # duplicate
    assert f.add(url("a.test", "/y"), depth=3) is False  # over max_depth
    assert f.add(url("a.test", "/y")) is True
    assert f.add(url("a.test", "/z")) is False           # over max_pages_per_host
    assert f.add(url("b.test", "/z")) is True
    # max_pages intentionally does NOT gate admission (see
    # test_max_pages_does_not_gate_admission); per-host and depth caps do.
    assert f.add(url("c.test", "/z")) is True
    assert f.pending() == 4
    assert f.admitted == 4


@pytest.mark.asyncio
async def test_mercator_empty_frontier_is_immediately_drained() -> None:
    f = MercatorFrontier(cfg(), workers=2, poll_interval=0.001)
    assert await asyncio.wait_for(f.next(), 1.0) is None


@pytest.mark.asyncio
async def test_mercator_cancelling_next_does_not_lose_a_url() -> None:
    """Cancelling a worker mid-wait must not consume a queued URL.

    Safe by construction -- the only awaits in `next()` happen *before* a URL
    is taken -- but worth pinning, since an orchestrator shutdown cancels
    exactly here.
    """
    f = MercatorFrontier(
        cfg(min_host_interval=0.05), workers=1, poll_interval=0.002, rng=random.Random(7)
    )
    f.add(url("a.test", "/a"))
    f.add(url("a.test", "/b"))

    first = await asyncio.wait_for(f.next(), 1.0)
    assert first is not None
    f.done(first[0])

    # /b is queued but its host timer has not expired: next() will be sleeping.
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(f.next(), 0.01)
    assert f.pending() == 1, "a cancelled next() swallowed the queued URL"

    second = await asyncio.wait_for(f.next(), 2.0)
    assert second == (url("a.test", "/b"), 0)
    f.done(second[0])
    assert await asyncio.wait_for(f.next(), 1.0) is None


@pytest.mark.asyncio
async def test_frontiers_share_a_seen_instance_when_injected() -> None:
    """Resuming a crawl means pre-seeding the dedupe structure."""
    from crawler.dedupe import SeenUrls

    seen = SeenUrls()
    seen.add(url("a.test", "/already-done"))

    f = MercatorFrontier(cfg(), seen=seen)
    assert f.add(url("a.test", "/already-done")) is False
    assert f.add(url("a.test", "/new")) is True
    assert f.seen is seen
