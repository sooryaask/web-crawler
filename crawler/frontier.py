"""URL frontiers: the queue that decides what gets fetched, and when.

Two implementations, both satisfying `contracts.Frontier`:

* `InMemoryFrontier` -- one FIFO deque. Breadth-first, trivially correct, the
  right thing for a few thousand URLs on one host.
* `MercatorFrontier` -- the real algorithm (Heydon & Najork's Mercator, 1999).
  Front queues carry *priority*, back queues carry *politeness*, and a min-heap
  of per-host ready times joins them. A single priority queue cannot express
  both at once; see `MercatorFrontier` for why.

Concurrency model
-----------------
These are **asyncio-safe, not thread-safe**. Every mutating method except
`next()` is fully synchronous -- it contains no `await` -- so on a single event
loop it runs to completion without interleaving, which is all the mutual
exclusion we need. Inside `next()` the only awaits are `asyncio.sleep`, and the
sequence that actually hands out a URL (pop the heap root, popleft the back
queue, bump the counters) is await-free, so two workers can never be handed the
same URL. Do not call these from multiple OS threads without adding a lock.
"""

from __future__ import annotations

import asyncio
import heapq
import random
import time
from collections import Counter, deque
from typing import Callable, Iterable
from urllib.parse import urlsplit

from crawler.contracts import CrawlConfig
from crawler.dedupe import SeenUrls

__all__ = ["InMemoryFrontier", "MercatorFrontier"]


# --------------------------------------------------------------------------
# host extraction -- prefer urls.py, but never hard-depend on it
# --------------------------------------------------------------------------

_DEFAULT_PORTS = {"http": "80", "https": "443"}


def _fallback_host_of(url: str) -> str:
    """Lowercased host with any default port stripped. Minimal on purpose --
    `urls.host_of` is the real implementation; this only keeps the frontier
    importable and testable while that module is being written in parallel."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    host = (parts.hostname or "").lower()
    if not host:
        return ""
    port = parts.port
    if port is not None and str(port) != _DEFAULT_PORTS.get(parts.scheme.lower(), ""):
        return f"{host}:{port}"
    return host


def _pick_host_of() -> Callable[[str], str]:
    """Use `crawler.urls.host_of` when it is importable and sane, else fall
    back. Probed once at import time so call sites stay guard-free."""
    try:
        from crawler.urls import host_of as candidate  # type: ignore[attr-defined]

        probe = candidate("https://Example.COM/a?b=1")
        if isinstance(probe, str) and probe:
            return candidate
    except Exception:  # module missing, half-written, or signature mismatch
        pass
    return _fallback_host_of


_host_of = _pick_host_of()


# --------------------------------------------------------------------------
# shared admission policy
# --------------------------------------------------------------------------


class _FrontierBase:
    """Scope / limit / dedupe checks and the in-flight bookkeeping, shared by
    both frontiers so the two cannot drift apart on admission policy."""

    def __init__(
        self,
        cfg: CrawlConfig,
        *,
        seen: SeenUrls | None = None,
        in_scope: Callable[[str], bool] | None = None,
        poll_interval: float = 0.05,
    ) -> None:
        self._cfg = cfg
        self._seen = seen if seen is not None else SeenUrls.from_config(cfg)
        # Injected rather than imported: `urls.in_scope` takes a config shape we
        # must not assume while that module is being written concurrently, so
        # the orchestrator wires it in as a one-argument predicate.
        self._in_scope_fn = in_scope
        self._poll = max(1e-4, float(poll_interval))

        self._seed_hosts = frozenset(
            h for h in (_host_of(s) for s in getattr(cfg, "seeds", ()) or ()) if h
        )
        self._per_host: Counter[str] = Counter()
        self._admitted = 0
        self._inflight: set[str] = set()
        self._stray_done = 0

        # Frontier CAPACITY, deliberately decoupled from the page budget.
        #
        # This used to be `cfg.max_pages`, and that collapsed prioritisation
        # entirely: `add()` is called in document order, so a 25-page budget
        # admitted only the first 25 URLs a page happened to link -- on
        # books.toscrape.com a 50-link category sidebar that precedes the
        # product grid in the markup. Priority can only reorder what has been
        # admitted; it cannot rescue URLs that were never let in, so the crawl
        # fetched 23 category pages and zero product pages.
        #
        # The page budget belongs on FETCHES (the orchestrator enforces it).
        # This bound exists only to stop the frontier growing without limit, so
        # it is generous: admit widely, then let priority choose what is
        # actually worth fetching.
        self._max_admitted = int(
            getattr(cfg, "max_frontier", 0) or max(cfg.max_pages * 200, 20_000)
        )

    # -- scope ------------------------------------------------------------

    def _default_in_scope(self, url: str) -> bool:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            return False
        host = _host_of(url)
        if not host:
            return False
        allowed = getattr(self._cfg, "allowed_hosts", frozenset())
        if allowed:
            return host in allowed
        if getattr(self._cfg, "same_host_only", True) and self._seed_hosts:
            return host in self._seed_hosts
        # same_host_only with no seeds and no allowlist gives us nothing to
        # restrict against, so allow it rather than silently crawl nothing.
        return True

    def _check_scope(self, url: str) -> bool:
        if self._in_scope_fn is not None:
            return bool(self._in_scope_fn(url))
        return self._default_in_scope(url)

    # -- admission --------------------------------------------------------

    def _admit(self, url: str, depth: int) -> str | None:
        """Run every admission check. Returns the URL's host on success, None
        if the URL must be rejected.

        Order matters: cheap pure checks first, dedupe LAST, so a duplicate
        never consumes page budget and a budget rejection never marks a URL as
        seen before we had a chance to enqueue it.
        """
        if not url or not isinstance(url, str):
            return None
        if len(url) > getattr(self._cfg, "max_url_length", 2000):
            # Cheap guard only; real trap detection (A10) lives elsewhere.
            return None
        if depth < 0 or depth > self._cfg.max_depth:
            return None
        if not self._check_scope(url):
            return None
        if self._admitted >= self._max_admitted:
            return None
        host = _host_of(url)
        if self._per_host[host] >= self._cfg.max_pages_per_host:
            return None
        if not self._seen.add(url):
            return None
        self._per_host[host] += 1
        self._admitted += 1
        return host

    # -- in-flight --------------------------------------------------------

    def done(self, url: str) -> None:
        """Mark `url` finished. Safe to call for failures, and idempotent.

        Pass back exactly the URL `next()` returned -- the pre-redirect
        `Page.url`, never `Page.final_url`. We track in-flight URLs as a set
        rather than a bare counter so that a double `done()` cannot drive the
        count below the truth and end the crawl early. The cost of that choice
        is that a `done()` for a URL we never handed out is a no-op (counted in
        `stray_done` for debugging) instead of a decrement, so a caller that
        reports the wrong URL will stall termination rather than truncate the
        crawl. Loud stall over silent data loss.
        """
        if url in self._inflight:
            self._inflight.discard(url)
        else:
            self._stray_done += 1

    def in_flight(self) -> int:
        return len(self._inflight)

    @property
    def stray_done(self) -> int:
        """`done()` calls for URLs that were not in flight -- always a caller
        bug, and the first thing to check if a crawl refuses to finish."""
        return self._stray_done

    @property
    def admitted(self) -> int:
        """URLs ever enqueued (the quantity `max_pages` caps)."""
        return self._admitted

    @property
    def seen(self) -> SeenUrls:
        return self._seen

    def per_host(self) -> dict[str, int]:
        return dict(self._per_host)

    def extend(self, urls: Iterable[str], *, priority: int = 0, depth: int = 0) -> int:
        """Add many; returns how many were newly enqueued."""
        return sum(1 for u in urls if self.add(u, priority=priority, depth=depth))

    # subclasses provide these
    def add(self, url: str, *, priority: int = 0, depth: int = 0) -> bool:  # pragma: no cover
        raise NotImplementedError

    def pending(self) -> int:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------
# A1 -- the simple one
# --------------------------------------------------------------------------


class InMemoryFrontier(_FrontierBase):
    """FIFO (breadth-first) frontier backed by a single `collections.deque`.

    Breadth-first, not depth-first, and that is a content decision rather than
    a performance one. A site's high-value pages -- category indexes, the
    pages everything links to -- sit near the root; depth-first dives into one
    arbitrary branch and spends the whole page budget on pagination tails and
    faceted-search dead ends. With a hard `max_pages`, BFS is the ordering that
    makes the budget buy the most useful pages. It also keeps per-host load
    spread out naturally when several hosts are in scope, because sibling links
    from different hosts stay adjacent in the queue.

    `priority` is accepted for Protocol compatibility and intentionally
    ignored: this frontier's whole policy is "FIFO = BFS". Use
    `MercatorFrontier` when priority or per-host pacing matters.

    Politeness is NOT handled here. `next()` returns as fast as it is asked.
    Pair it with a `RateLimiter`, or use `MercatorFrontier`.
    """

    def __init__(
        self,
        cfg: CrawlConfig,
        *,
        seen: SeenUrls | None = None,
        in_scope: Callable[[str], bool] | None = None,
        poll_interval: float = 0.05,
    ) -> None:
        super().__init__(cfg, seen=seen, in_scope=in_scope, poll_interval=poll_interval)
        self._q: deque[tuple[str, int]] = deque()

    def add(self, url: str, *, priority: int = 0, depth: int = 0) -> bool:
        if self._admit(url, depth) is None:
            return False
        self._q.append((url, depth))
        return True

    async def next(self) -> tuple[str, int] | None:
        """Next URL in BFS order, or None when the crawl is genuinely finished.

        See `MercatorFrontier.next` for why "queue empty" alone is not
        finished -- the same rule applies here.
        """
        while True:
            if self._q:
                url, depth = self._q.popleft()
                self._inflight.add(url)
                return (url, depth)
            if not self._inflight:
                return None
            # Empty queue but work outstanding: that work may still enqueue
            # more. Wait for it instead of declaring the crawl over.
            await asyncio.sleep(self._poll)

    def pending(self) -> int:
        return len(self._q)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"InMemoryFrontier(pending={self.pending()}, in_flight={self.in_flight()}, "
            f"admitted={self._admitted})"
        )


# --------------------------------------------------------------------------
# A2 -- Mercator
# --------------------------------------------------------------------------


class MercatorFrontier(_FrontierBase):
    """Mercator-style frontier: priority and politeness, decoupled.

    Why a single queue cannot work
    ------------------------------
    The crawler wants two things at once:

      1. *fetch important URLs first* (priority), and
      2. *never hit one host faster than its interval* (politeness).

    One priority queue can only serve the first. Put the highest-priority URL
    at the head and you will usually find it belongs to the host you fetched a
    millisecond ago -- so every worker blocks on that one host's timer while
    thousands of URLs for idle hosts sit behind it. Sort by ready-time instead
    and priority is gone. The two orderings are simply incompatible in one
    structure, because priority is a property of the URL and readiness is a
    property of its *host*.

    The structure
    -------------
    ::

        add(url, priority)                     next()
              |                                  ^
              v                                  |
        +-------------+   refill    +-----------+-------------+
        | F front     | ----------> | B back queues           |
        | queues      |  one host   | one host each, FIFO     |
        | (priority)  |  per queue  +-----------+-------------+
        +-------------+                         ^
                                                |
                                   min-heap of (ready_time, back_queue_id)

    * **Front queues** (`F`, default 4) hold URLs by priority. Front queue 0 is
      the most important; a URL's `priority` clamps into `[0, F-1]`. Dequeue
      picks a front queue by *biased random choice* -- weights 8:4:2:1 for
      F=4 -- rather than strict "drain 0 first". Strict priority starves the
      low queues forever, and a starved low-priority URL is indistinguishable
      from a lost one. Biased randomness keeps the important work overwhelmingly
      ahead while guaranteeing the tail still drains.

    * **Back queues** (`B`, default 4x workers) each hold URLs from exactly one
      host at a time, tracked by a `host -> back_queue_id` map. B is a multiple
      of the worker count so there are always more ready hosts than workers --
      otherwise workers idle while hosts are available. One host per queue is
      what makes politeness a property of a *queue*, which is what makes it
      schedulable.

    * **Min-heap** of `(earliest_next_fetch_time, back_queue_id)`. The root is
      by definition the back queue that becomes fetchable soonest, so `next()`
      never scans and never spins over hosts that are not ready.

    Per-host intervals come from an injected `host_interval(host) -> float`, so
    robots.txt `Crawl-delay` or an AIMD limiter can raise a single host's pace
    without the frontier knowing anything about robots.
    """

    def __init__(
        self,
        cfg: CrawlConfig,
        *,
        workers: int | None = None,
        front_queues: int = 4,
        back_queues: int | None = None,
        host_interval: Callable[[str], float] | None = None,
        rng: random.Random | None = None,
        seen: SeenUrls | None = None,
        in_scope: Callable[[str], bool] | None = None,
        poll_interval: float = 0.05,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(cfg, seen=seen, in_scope=in_scope, poll_interval=poll_interval)

        self._workers = max(1, int(workers if workers is not None else cfg.concurrency))
        self._nfront = max(1, int(front_queues))
        self._nback = max(1, int(back_queues if back_queues is not None else 4 * self._workers))
        self._rng = rng if rng is not None else random.Random()
        self._clock = clock

        default_interval = float(getattr(cfg, "min_host_interval", 1.0))
        self._host_interval_fn = host_interval or (lambda host: default_interval)
        self._default_interval = default_interval

        # Front queues: FIFO within a priority band; the band *is* the priority.
        self._front: list[deque[tuple[str, int]]] = [deque() for _ in range(self._nfront)]
        # Geometric weights, biased toward queue 0 but never zero anywhere.
        self._front_weights: list[float] = [
            float(2 ** (self._nfront - 1 - i)) for i in range(self._nfront)
        ]

        # Back queues plus the two halves of the host <-> queue binding.
        self._back: list[deque[tuple[str, int]]] = [deque() for _ in range(self._nback)]
        self._back_host: list[str | None] = [None] * self._nback
        self._host_back: dict[str, int] = {}

        # (ready_time, back_queue_id); invariant: bid is in the heap iff
        # self._back[bid] is non-empty.
        self._heap: list[tuple[float, int]] = []
        self._in_heap: set[int] = set()

        # Survives a host's back queue being released and later reassigned, so
        # politeness is not reset by requeueing.
        self._host_ready: dict[str, float] = {}

        self._pending = 0

    # -- geometry ---------------------------------------------------------

    @property
    def num_front_queues(self) -> int:
        return self._nfront

    @property
    def num_back_queues(self) -> int:
        return self._nback

    def front_sizes(self) -> list[int]:
        return [len(q) for q in self._front]

    def back_sizes(self) -> list[int]:
        return [len(q) for q in self._back]

    def assigned_hosts(self) -> dict[str, int]:
        return dict(self._host_back)

    # -- add --------------------------------------------------------------

    def add(self, url: str, *, priority: int = 0, depth: int = 0) -> bool:
        if self._admit(url, depth) is None:
            return False
        band = 0 if priority < 0 else min(int(priority), self._nfront - 1)
        self._front[band].append((url, depth))
        self._pending += 1
        return True

    # -- internals --------------------------------------------------------

    def _interval_for(self, host: str | None) -> float:
        if not host:
            return self._default_interval
        try:
            value = float(self._host_interval_fn(host))
        except Exception:
            return self._default_interval
        return value if value > 0.0 else 0.0

    def _push(self, bid: int, ready: float) -> None:
        if bid in self._in_heap:
            return
        self._in_heap.add(bid)
        heapq.heappush(self._heap, (ready, bid))

    def _choose_front(self) -> deque[tuple[str, int]] | None:
        """Pick a non-empty front queue, biased toward higher priority.

        Weighted random rather than strict ordering: see the class docstring on
        starvation. Only non-empty queues take part, so the bias never wastes a
        draw on an empty queue.
        """
        nonempty = [i for i, q in enumerate(self._front) if q]
        if not nonempty:
            return None
        if len(nonempty) == 1:
            return self._front[nonempty[0]]
        weights = [self._front_weights[i] for i in nonempty]
        r = self._rng.random() * sum(weights)
        acc = 0.0
        for i, w in zip(nonempty, weights):
            acc += w
            if r < acc:
                return self._front[i]
        return self._front[nonempty[-1]]

    def _fill_back(self, bid: int) -> bool:
        """Bind an unassigned host to the empty back queue `bid`.

        Pulls URLs off front queues one at a time. A URL whose host already
        owns a different back queue is routed *there* (that is where its
        politeness timer lives) and we keep looking; the first URL for a host
        nobody owns claims `bid`. Returns True once `bid` is filled, False if
        the front queues ran dry first.
        """
        # Defensive: an empty back queue must own no host. If a stale binding
        # ever survived here, overwriting `_back_host[bid]` below would leave
        # `_host_back[old_host]` pointing at a queue that no longer holds it,
        # and that host would be unschedulable for the rest of the crawl.
        if self._back_host[bid] is not None:
            self._release(bid)

        now = self._clock()
        while True:
            fq = self._choose_front()
            if fq is None:
                return False
            url, depth = fq.popleft()
            host = _host_of(url)
            owner = self._host_back.get(host)
            if owner is None:
                self._host_back[host] = bid
                self._back_host[bid] = host
                self._back[bid].append((url, depth))
                self._push(bid, max(now, self._host_ready.get(host, 0.0)))
                return True
            # Host already has a back queue: append there. (Its queue is
            # non-empty by the release-on-empty rule, so it is already heaped;
            # the guard is belt-and-braces.)
            was_empty = not self._back[owner]
            self._back[owner].append((url, depth))
            if was_empty:
                self._push(owner, max(now, self._host_ready.get(host, 0.0)))

    def _refill(self) -> None:
        """Top up every empty back queue from the front queues."""
        for bid in range(self._nback):
            if self._back[bid]:
                continue
            if not any(self._front):
                return
            self._fill_back(bid)

    def _release(self, bid: int) -> None:
        """Unbind a drained back queue's host so another queue can take it.

        The host's next-allowed time stays in `_host_ready`, so re-binding it
        later cannot accidentally grant an immediate fetch.
        """
        host = self._back_host[bid]
        self._back_host[bid] = None
        if host is not None and self._host_back.get(host) == bid:
            del self._host_back[host]

    # -- next -------------------------------------------------------------

    async def next(self) -> tuple[str, int] | None:
        """Return a (url, depth) that is polite to fetch *now*, or None when the
        crawl is genuinely over.

        Termination (A13) -- get this wrong and the crawler either truncates
        the crawl or hangs forever
        --------------------------------------------------------------------
        `None` is returned **only** when `pending() == 0 AND in_flight() == 0`.

        An empty queue is NOT a finished crawl. A URL handed out but not yet
        `done()` is a page still being fetched and parsed, and parsing it is
        exactly what produces the next batch of links. Return None while
        anything is in flight and every worker exits at the first momentary
        lull -- a crawl that stops after the seed page and reports success.

        The mirror-image bug is to wait on queue-emptiness alone: if `done()`
        is never called for a failed fetch, `in_flight` never reaches zero and
        the crawler hangs forever on a crawl that is actually complete. Hence
        the contract that `done()` MUST be called for failures too.

        So when the queues are drained but work is outstanding, this method
        *waits* (short poll) and re-checks. The same poll bounds how long a
        worker sleeps on a host timer, so a URL added meanwhile for an idle
        host gets picked up promptly instead of after the slowest host's delay.
        """
        while True:
            self._refill()
            if self._heap:
                ready, bid = self._heap[0]
                now = self._clock()
                if ready <= now:
                    heapq.heappop(self._heap)
                    self._in_heap.discard(bid)
                    q = self._back[bid]
                    if not q:  # defensive: invariant says unreachable
                        self._release(bid)
                        continue
                    url, depth = q.popleft()
                    host = self._back_host[bid]
                    self._pending -= 1
                    self._inflight.add(url)
                    next_ready = now + self._interval_for(host)
                    if host:
                        self._host_ready[host] = next_ready
                    if q:
                        self._push(bid, next_ready)
                    else:
                        self._release(bid)
                    return (url, depth)
                delay = min(ready - now, self._poll)
            else:
                # Heap empty => every back queue is empty. If the front queues
                # were non-empty, _refill above would have bound one, so there
                # is truly nothing queued.
                if self._pending == 0 and not self._inflight:
                    return None
                delay = self._poll
            await asyncio.sleep(delay)

    def pending(self) -> int:
        """URLs enqueued and not yet handed out (front queues + back queues)."""
        return self._pending

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"MercatorFrontier(F={self._nfront}, B={self._nback}, "
            f"pending={self._pending}, in_flight={self.in_flight()}, "
            f"hosts={len(self._host_back)})"
        )
