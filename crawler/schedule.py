"""A9 -- adaptive recrawl scheduling (Cho & Garcia-Molina).

Model each page's changes as a Poisson process with rate lambda, estimate
lambda-hat from observed history, and choose a revisit interval from it.

The counterintuitive result from the literature, and the reason this module
exists rather than a simple "visit fast-changing pages more often" rule: the
optimal revisit frequency is NON-MONOTONIC in lambda. A page that changes
faster than you could ever poll it is unwinnable -- every visit finds it
already stale -- so past some threshold the right move is to visit it LESS and
spend the budget on pages where freshness is achievable.

`optimal_interval` implements that shape. `AdaptiveScheduler` implements the
practical proxy most crawlers actually ship (multiplicative backoff on
no-change, halving on change), which needs no lambda estimate and behaves
sensibly from the very first observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

HOUR = 3600.0
DAY = 24 * HOUR


def estimate_lambda(changes: int, observations: int, span_seconds: float) -> float:
    """Changes per second, with the naive estimator's bias corrected.

    `changes / span` is biased low: visiting a page twice and seeing it differ
    tells you it changed AT LEAST once, not exactly once. Cho & Garcia-Molina
    give a better estimator; this uses the standard corrected form
    `-log((n - X + 0.5) / (n + 0.5)) / interval`, which stays finite when every
    observation showed a change (where the naive MLE diverges).
    """
    if observations <= 0 or span_seconds <= 0:
        return 0.0
    n, x = observations, min(changes, observations)
    interval = span_seconds / n
    ratio = (n - x + 0.5) / (n + 0.5)
    return max(0.0, -math.log(ratio) / interval)


def optimal_interval(
    lam: float,
    *,
    capacity_lambda: float = 1.0 / DAY,
    min_interval: float = HOUR,
    max_interval: float = 30 * DAY,
) -> float:
    """Revisit interval for change rate `lam`. Non-monotonic by construction.

    Revisit FREQUENCY is modelled as

        f(lam) = lam * exp(-lam / capacity_lambda)

    which rises with lam while the page is trackable and then decays once it
    churns faster than the crawler is provisioned for. The interval is 1/f:

        interval(lam) = exp(lam / capacity_lambda) / lam

    * lam -> 0   : interval ~ 1/lam, very long -- nothing ever changes
    * lam = l_c  : interval is at its MINIMUM (differentiating gives exactly
                   lam == capacity_lambda as the stationary point)
    * lam -> inf : interval grows exponentially -- the page is unwinnable, so
                   stop chasing it and spend the budget where freshness is
                   achievable

    A naive "visit proportionally to lam" rule misses the right-hand side
    entirely and burns a crawl budget on pages it can never keep fresh. Note
    that a linear volatility penalty cannot produce this shape: it cancels the
    1/lam term and leaves a constant.

    `capacity_lambda` is the change rate the crawler is provisioned to track;
    the default of once-per-day puts the sweet spot at a few days.
    """
    if lam <= 0:
        return max_interval
    exponent = lam / capacity_lambda
    # Guard the exponential: anything this volatile is abandoned anyway.
    if exponent > 64:
        return max_interval
    interval = math.exp(exponent) / lam
    return max(min_interval, min(max_interval, interval))


@dataclass
class PageHistory:
    url: str
    visits: int = 0
    changes: int = 0
    first_seen: datetime | None = None
    last_visit: datetime | None = None
    last_change: datetime | None = None
    last_fingerprint: int | None = None
    interval: float = DAY

    @property
    def span_seconds(self) -> float:
        if not self.first_seen or not self.last_visit:
            return 0.0
        return max(0.0, (self.last_visit - self.first_seen).total_seconds())

    @property
    def lam(self) -> float:
        return estimate_lambda(self.changes, self.visits, self.span_seconds)


@dataclass
class AdaptiveScheduler:
    """TCP-like interval control: back off when nothing changes, close in when
    it does. Needs no lambda estimate, so it behaves well from visit one."""

    min_interval: float = HOUR
    max_interval: float = 30 * DAY
    initial_interval: float = DAY
    growth: float = 2.0
    shrink: float = 0.5
    pages: dict[str, PageHistory] = field(default_factory=dict)

    def observe(
        self, url: str, fingerprint: int, *, now: datetime | None = None
    ) -> PageHistory:
        """Record a visit. `fingerprint` is a content hash (e.g. a SimHash)."""
        now = now or datetime.now(timezone.utc)
        h = self.pages.get(url)
        if h is None:
            h = PageHistory(url=url, first_seen=now, interval=self.initial_interval)
            self.pages[url] = h

        changed = h.last_fingerprint is not None and fingerprint != h.last_fingerprint
        h.visits += 1
        h.last_visit = now
        h.last_fingerprint = fingerprint

        if changed:
            h.changes += 1
            h.last_change = now
            h.interval = max(self.min_interval, h.interval * self.shrink)
        elif h.visits > 1:
            h.interval = min(self.max_interval, h.interval * self.growth)
        return h

    def due(self, url: str, *, now: datetime | None = None) -> bool:
        now = now or datetime.now(timezone.utc)
        h = self.pages.get(url)
        if h is None or h.last_visit is None:
            return True
        return (now - h.last_visit).total_seconds() >= h.interval

    def next_visit(self, url: str) -> datetime | None:
        h = self.pages.get(url)
        if h is None or h.last_visit is None:
            return None
        return h.last_visit + timedelta(seconds=h.interval)

    def due_urls(self, *, now: datetime | None = None) -> list[str]:
        now = now or datetime.now(timezone.utc)
        return sorted(u for u in self.pages if self.due(u, now=now))
