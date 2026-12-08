"""Per-host rate limiting with AIMD backoff (algorithm A6).

Implements `contracts.RateLimiter`.

The one non-negotiable design point: there is no global delay. A single shared
"sleep 1s between requests" turns a crawl of 50 hosts into a serial crawl of
one host at a time, for no politeness benefit whatsoever -- politeness is owed
to each *server*, and two different servers know nothing about each other. So
all state here is keyed by host, and the only lock a worker contends for is the
lock of the host it is about to hit.

Timing uses `time.monotonic` exclusively. Wall clock jumps (NTP steps, DST,
manual clock changes) would otherwise either stall a host for hours or let a
whole queue through at once.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from .contracts import CrawlConfig

__all__ = ["HostRateLimiter", "BACKOFF_FACTOR", "DEFAULT_MAX_INTERVAL", "PENALTY_SEED"]


BACKOFF_FACTOR = 2.0
"""Multiplicative increase on a 429/503. Doubling is the standard choice: it
reaches a safe interval in O(log n) failures, where a small additive step would
keep hammering a struggling server for dozens more requests."""

DEFAULT_MAX_INTERVAL = 120.0
"""Cap on the penalty interval. Without a cap, a run of errors can push the
interval past the lifetime of the crawl, which is indistinguishable from a
hang; 2 minutes is slow enough to be harmless and short enough to recover."""

PENALTY_SEED = 1.0
"""Interval a penalty starts from when the host had no pacing at all. Doubling
is useless against a floor of 0 (0 x 2 == 0), so an unpaced host that gets a
429 needs a concrete first step; 1s matches the default `min_host_interval`."""

DEFAULT_BURST = 1.0
"""Bucket capacity in requests. 1.0 means strict spacing with no burst, which
is the polite default; raising it lets a host absorb a short burst and then
settle back to the configured rate."""


@dataclass(slots=True)
class _HostState:
    """Token bucket plus the AIMD interval for one host."""

    interval: float            # current seconds-per-request
    floor: float               # fastest we are ever willing to go for this host
    tokens: float              # available requests, fractional
    last_refill: float         # monotonic timestamp of the last refill
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class HostRateLimiter:
    """Per-host token bucket with AIMD interval control.

    Safe for arbitrarily many concurrent workers on one event loop: the
    reservation step for a host is serialized by that host's own `asyncio.Lock`
    (FIFO, so workers are not starved), while other hosts proceed untouched.
    """

    def __init__(
        self,
        config: CrawlConfig | None = None,
        *,
        min_interval: float | None = None,
        max_interval: float = DEFAULT_MAX_INTERVAL,
        burst: float = DEFAULT_BURST,
        backoff_factor: float = BACKOFF_FACTOR,
        recover_step: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        cfg = config or CrawlConfig()
        base = cfg.min_host_interval if min_interval is None else min_interval
        self._base_floor = max(0.0, float(base))
        self._max_interval = max(self._base_floor, float(max_interval))
        self._burst = max(1.0, float(burst))
        self._backoff = max(1.0, float(backoff_factor))
        # Additive decrease, scaled to the floor so it stays meaningful whether
        # the floor is 1s (production) or 5ms (tests). Never 0, or a penalized
        # host could never recover.
        self._recover_step = (
            max(0.01, self._base_floor * 0.5) if recover_step is None else max(1e-9, float(recover_step))
        )
        self._clock = clock
        self._sleep = sleep
        self._floors: dict[str, float] = {}
        self._hosts: dict[str, _HostState] = {}

    # ---- RateLimiter -----------------------------------------------------

    async def acquire(self, host: str) -> None:
        """Block until it is polite to hit `host`.

        The host lock is deliberately held across the sleep. That makes the
        wait a queue rather than a thundering herd: without it, ten workers
        would all compute the same "wait 1s", all wake together, and all fire
        at once. Different hosts hold different locks, so this never becomes a
        global serialization point.
        """
        st = self._state(host)
        async with st.lock:
            while True:
                self._refill(st)
                if st.tokens >= 1.0:
                    st.tokens -= 1.0
                    return
                wait = (1.0 - st.tokens) * st.interval
                await self._sleep(max(wait, 0.0))

    def penalize(self, host: str, *, retry_after: float | None = None) -> None:
        """Multiplicative increase after a 429/503.

        An explicit `Retry-After` wins over the computed value: the server has
        told us exactly what it wants, and guessing over an explicit
        instruction is both ruder and less effective. It is still clamped into
        [floor, max_interval] so a hostile or broken header cannot make us
        faster than configured nor stall the crawl forever.

        The bucket is also drained, so the backoff takes effect on the *next*
        request rather than only on some later one.
        """
        st = self._state(host)
        if retry_after is not None and retry_after >= 0:
            st.interval = min(self._max_interval, max(st.floor, float(retry_after)))
        else:
            raised = st.interval * self._backoff if st.interval > 0 else PENALTY_SEED
            st.interval = min(self._max_interval, max(st.floor, raised))
        st.tokens = 0.0
        st.last_refill = self._clock()

    def reward(self, host: str) -> None:
        """Additive decrease toward the floor after a success.

        Additive (not multiplicative) on the way down is the whole point of
        AIMD: back off fast when a server complains, return slowly so a single
        lucky response does not undo the backoff and restart the overload.
        """
        st = self._state(host)
        if st.interval > st.floor:
            st.interval = max(st.floor, st.interval - self._recover_step)

    # ---- extras (not part of the Protocol) -------------------------------

    def set_floor(self, host: str, seconds: float) -> None:
        """Raise a host's minimum interval, e.g. from a robots `Crawl-delay`.

        Monotonic upward only: the floor can never drop below the configured
        `min_host_interval`, so a `Crawl-delay: 0` cannot be used to make us
        crawl faster than our own policy allows.
        """
        floor = max(self._base_floor, max(0.0, float(seconds)))
        key = self._key(host)
        self._floors[key] = floor
        st = self._hosts.get(key)
        if st is not None:
            st.floor = floor
            if st.interval < floor:
                st.interval = floor

    def interval(self, host: str) -> float:
        """Current seconds-per-request for `host` (metrics/tests)."""
        return self._state(host).interval

    #: Alias used by the frontier, which injects `host_interval(host) -> float`.
    interval_for = interval

    def floor(self, host: str) -> float:
        return self._state(host).floor

    def hosts(self) -> list[str]:
        return sorted(self._hosts)

    # ---- internals -------------------------------------------------------

    @staticmethod
    def _key(host: str) -> str:
        return (host or "").strip().lower()

    def _state(self, host: str) -> _HostState:
        key = self._key(host)
        st = self._hosts.get(key)
        if st is None:
            floor = self._floors.get(key, self._base_floor)
            st = _HostState(
                interval=floor,
                floor=floor,
                # Start full so the first request to a host is not delayed --
                # one request cannot overload anyone.
                tokens=self._burst,
                last_refill=self._clock(),
            )
            self._hosts[key] = st
        return st

    def _refill(self, st: _HostState) -> None:
        now = self._clock()
        elapsed = now - st.last_refill
        if elapsed > 0:
            if st.interval <= 0:
                st.tokens = self._burst  # unlimited: floor of 0 disables pacing
            else:
                st.tokens = min(self._burst, st.tokens + elapsed / st.interval)
            st.last_refill = now
        elif st.interval <= 0:
            st.tokens = self._burst
