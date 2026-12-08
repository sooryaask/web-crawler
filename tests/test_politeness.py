"""Tests for crawler.politeness (A6).

Deterministic and fast. Timing behaviour is tested two ways:

* with a virtual clock (`FakeClock`) where `sleep` advances time instead of
  waiting, so spacing can be asserted exactly and the test costs nothing;
* with the real clock at ~20ms intervals, to prove the wiring to
  `asyncio.sleep`/`time.monotonic` is actually correct.

Nothing here sleeps for a measurable fraction of a second.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from crawler.contracts import CrawlConfig, RateLimiter
from crawler.politeness import HostRateLimiter

pytestmark = pytest.mark.asyncio

TINY = 0.02  # seconds, for the handful of real-clock tests


class FakeClock:
    """Virtual monotonic clock whose `sleep` jumps the clock forward.

    `await asyncio.sleep(0)` inside `sleep` yields to the event loop, so
    concurrent tasks still interleave the way they would in real time.
    """

    def __init__(self, now: float = 100.0) -> None:
        self.now = now
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make(interval: float = 1.0, **kw) -> tuple[HostRateLimiter, FakeClock]:
    clock = FakeClock()
    limiter = HostRateLimiter(
        CrawlConfig(min_host_interval=interval), clock=clock, sleep=clock.sleep, **kw
    )
    return limiter, clock


# --------------------------------------------------------------------------
# contract conformance
# --------------------------------------------------------------------------


async def test_implements_rate_limiter_protocol() -> None:
    limiter, _ = make()
    assert isinstance(limiter, RateLimiter)


# --------------------------------------------------------------------------
# spacing
# --------------------------------------------------------------------------


async def test_first_acquire_for_a_host_is_immediate() -> None:
    limiter, clock = make(1.0)
    await limiter.acquire("a.com")
    assert clock.sleeps == []
    assert clock.now == 100.0


async def test_sequential_acquires_are_spaced_by_the_interval() -> None:
    limiter, clock = make(1.0)
    stamps: list[float] = []
    for _ in range(4):
        await limiter.acquire("a.com")
        stamps.append(clock.now)

    assert stamps == [100.0, 101.0, 102.0, 103.0]
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert all(g >= 1.0 for g in gaps)


async def test_sequential_acquires_are_spaced_on_the_real_clock() -> None:
    limiter = HostRateLimiter(CrawlConfig(min_host_interval=TINY))
    await limiter.acquire("a.com")  # free
    t0 = time.monotonic()
    await limiter.acquire("a.com")
    elapsed = time.monotonic() - t0
    assert elapsed >= TINY


async def test_time_already_elapsed_counts_toward_the_interval() -> None:
    limiter, clock = make(1.0)
    await limiter.acquire("a.com")
    clock.advance(5.0)  # host has been idle
    await limiter.acquire("a.com")
    assert clock.sleeps == []  # no need to wait, the token refilled


async def test_burst_allows_a_short_batch_then_paces() -> None:
    limiter, clock = make(1.0, burst=3.0)
    for _ in range(3):
        await limiter.acquire("a.com")
    assert clock.sleeps == []
    await limiter.acquire("a.com")
    assert clock.sleeps == [1.0]


# --------------------------------------------------------------------------
# the key property: hosts are independent
# --------------------------------------------------------------------------


async def test_different_hosts_do_not_block_each_other() -> None:
    limiter, clock = make(10.0)

    # Spend a.com's token and force it into a long wait.
    await limiter.acquire("a.com")
    await limiter.acquire("a.com")
    assert clock.sleeps == [10.0]

    # Every other host is still free: no sleeping, no clock movement.
    before = clock.now
    sleeps_before = len(clock.sleeps)
    for host in ("b.com", "c.com", "d.com"):
        await limiter.acquire(host)
    assert len(clock.sleeps) == sleeps_before
    assert clock.now == before


async def test_a_blocked_host_does_not_delay_another_host_in_real_time() -> None:
    # Real clock, deliberately slow host interval: if the limiter had any
    # global component, the b.com acquire could not finish inside the timeout.
    limiter = HostRateLimiter(CrawlConfig(min_host_interval=5.0))
    await limiter.acquire("slow.com")  # consumes slow.com's only token

    blocked = asyncio.create_task(limiter.acquire("slow.com"))
    await asyncio.sleep(0)

    t0 = time.monotonic()
    await asyncio.wait_for(limiter.acquire("fast.com"), timeout=1.0)
    assert time.monotonic() - t0 < 0.5

    blocked.cancel()
    with pytest.raises(asyncio.CancelledError):
        await blocked


async def test_many_concurrent_workers_on_one_host_are_serialized() -> None:
    limiter, clock = make(1.0)
    order: list[float] = []

    async def worker() -> None:
        await limiter.acquire("a.com")
        order.append(clock.now)

    await asyncio.gather(*(worker() for _ in range(4)))

    # One immediately, then one per interval -- no thundering herd.
    assert order == [100.0, 101.0, 102.0, 103.0]


async def test_host_key_is_case_and_whitespace_insensitive() -> None:
    limiter, clock = make(1.0)
    await limiter.acquire("A.com")
    await limiter.acquire(" a.com ")
    assert clock.sleeps == [1.0]
    assert limiter.hosts() == ["a.com"]


# --------------------------------------------------------------------------
# AIMD
# --------------------------------------------------------------------------


async def test_penalize_multiplicatively_raises_the_interval() -> None:
    limiter, _ = make(1.0)
    assert limiter.interval("a.com") == 1.0
    limiter.penalize("a.com")
    assert limiter.interval("a.com") == 2.0
    limiter.penalize("a.com")
    assert limiter.interval("a.com") == 4.0
    limiter.penalize("a.com")
    assert limiter.interval("a.com") == 8.0


async def test_penalize_is_capped() -> None:
    limiter, _ = make(1.0, max_interval=10.0)
    for _ in range(20):
        limiter.penalize("a.com")
    assert limiter.interval("a.com") == 10.0


async def test_penalize_only_affects_the_named_host() -> None:
    limiter, _ = make(1.0)
    limiter.penalize("a.com")
    assert limiter.interval("a.com") == 2.0
    assert limiter.interval("b.com") == 1.0


async def test_penalize_delays_the_very_next_acquire() -> None:
    limiter, clock = make(1.0)
    limiter.penalize("a.com")  # drains the bucket too
    await limiter.acquire("a.com")
    assert clock.sleeps == [2.0]


async def test_retry_after_wins_over_the_computed_interval() -> None:
    limiter, _ = make(1.0)
    limiter.penalize("a.com", retry_after=30.0)
    assert limiter.interval("a.com") == 30.0

    # Even when it is lower than what doubling would have produced: the server
    # told us explicitly.
    limiter.penalize("b.com")
    limiter.penalize("b.com")  # interval would now be 4.0
    assert limiter.interval("b.com") == 4.0
    limiter.penalize("b.com", retry_after=3.0)
    assert limiter.interval("b.com") == 3.0


async def test_retry_after_is_clamped_to_floor_and_cap() -> None:
    limiter, _ = make(2.0, max_interval=50.0)
    limiter.penalize("a.com", retry_after=0.0)
    assert limiter.interval("a.com") == 2.0  # never faster than the floor
    limiter.penalize("b.com", retry_after=9999.0)
    assert limiter.interval("b.com") == 50.0  # never slower than the cap


async def test_retry_after_is_honoured_by_the_next_acquire() -> None:
    limiter, clock = make(1.0)
    limiter.penalize("a.com", retry_after=7.0)
    await limiter.acquire("a.com")
    assert clock.sleeps == [7.0]


async def test_reward_additively_decays_the_interval_back_to_the_floor() -> None:
    limiter, _ = make(1.0, recover_step=0.25)
    limiter.penalize("a.com")
    limiter.penalize("a.com")
    assert limiter.interval("a.com") == 4.0

    limiter.reward("a.com")
    assert limiter.interval("a.com") == 3.75  # additive, not a reset
    limiter.reward("a.com")
    assert limiter.interval("a.com") == 3.5

    for _ in range(100):
        limiter.reward("a.com")
    assert limiter.interval("a.com") == 1.0  # and never below the floor


async def test_reward_on_a_healthy_host_is_a_no_op() -> None:
    limiter, _ = make(1.0)
    limiter.reward("a.com")
    limiter.reward("a.com")
    assert limiter.interval("a.com") == 1.0


async def test_recovery_step_is_never_zero() -> None:
    # A floor of 0 must still leave a usable recovery step, or a penalized host
    # could never return to full speed.
    limiter, _ = make(0.0)
    limiter.penalize("a.com")
    penalized = limiter.interval("a.com")
    assert penalized > 0.0
    for _ in range(10_000):
        limiter.reward("a.com")
    assert limiter.interval("a.com") == 0.0


# --------------------------------------------------------------------------
# floors / crawl-delay
# --------------------------------------------------------------------------


async def test_set_floor_raises_the_interval_immediately() -> None:
    limiter, clock = make(1.0)
    limiter.set_floor("a.com", 5.0)
    assert limiter.floor("a.com") == 5.0
    assert limiter.interval("a.com") == 5.0

    await limiter.acquire("a.com")
    await limiter.acquire("a.com")
    assert clock.sleeps == [5.0]


async def test_set_floor_works_before_the_host_is_known() -> None:
    limiter, _ = make(1.0)
    limiter.set_floor("new.com", 3.0)
    assert limiter.interval("new.com") == 3.0


async def test_set_floor_cannot_go_below_the_configured_minimum() -> None:
    # A robots "Crawl-delay: 0" must not make us faster than our own policy.
    limiter, _ = make(2.0)
    limiter.set_floor("a.com", 0.0)
    assert limiter.floor("a.com") == 2.0
    limiter.set_floor("a.com", 0.5)
    assert limiter.floor("a.com") == 2.0


async def test_set_floor_does_not_lower_an_active_penalty() -> None:
    limiter, _ = make(1.0)
    limiter.penalize("a.com")
    limiter.penalize("a.com")  # interval 4.0
    limiter.set_floor("a.com", 2.0)
    assert limiter.interval("a.com") == 4.0
    assert limiter.floor("a.com") == 2.0
    limiter.reward("a.com")
    assert limiter.interval("a.com") >= 2.0


async def test_floor_of_zero_disables_pacing() -> None:
    limiter, clock = make(0.0)
    for _ in range(50):
        await limiter.acquire("a.com")
    assert clock.sleeps == []


async def test_interval_for_alias_matches_interval() -> None:
    # The frontier injects `host_interval: Callable[[str], float]`; this alias
    # is what it binds to.
    limiter, _ = make(1.0)
    limiter.penalize("a.com")
    assert limiter.interval_for("a.com") == limiter.interval("a.com") == 2.0
