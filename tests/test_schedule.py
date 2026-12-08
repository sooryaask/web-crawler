from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from crawler.schedule import (
    DAY,
    HOUR,
    AdaptiveScheduler,
    estimate_lambda,
    optimal_interval,
)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_estimate_lambda_degenerate_inputs():
    assert estimate_lambda(0, 0, 0) == 0.0
    assert estimate_lambda(5, 0, 100) == 0.0
    assert estimate_lambda(0, 10, 0) == 0.0


def test_estimate_lambda_zero_changes_is_zero():
    assert estimate_lambda(0, 10, 10 * DAY) == pytest.approx(0.0, abs=1e-9)


def test_estimate_lambda_stays_finite_when_every_visit_changed():
    """The naive MLE diverges here; the corrected estimator must not."""
    lam = estimate_lambda(10, 10, 10 * DAY)
    assert 0 < lam < float("inf")


def test_estimate_lambda_increases_with_change_count():
    span, n = 20 * DAY, 20
    rates = [estimate_lambda(c, n, span) for c in (1, 5, 10, 18)]
    assert rates == sorted(rates)


def test_optimal_interval_is_non_monotonic():
    """The headline result, tested as a SHAPE rather than three lucky points.

    Sweep lambda over five orders of magnitude and confirm the interval curve
    has an INTERIOR minimum: long intervals at both ends, short in the middle.
    A monotonic "visit proportionally to lambda" rule would put the minimum at
    the fast end and fail this.
    """
    lams = [(10 ** (i / 20.0)) / DAY for i in range(-60, 81)]
    intervals = [optimal_interval(l) for l in lams]

    imin = min(range(len(intervals)), key=lambda i: intervals[i])
    assert 0 < imin < len(intervals) - 1, "minimum must be interior, not at an edge"

    # Falling then rising, either side of that minimum.
    assert intervals[0] > intervals[imin], "static pages should be revisited less"
    assert intervals[-1] > intervals[imin], (
        "frantic pages are unwinnable; the policy must back off rather than chase"
    )


def test_optimal_interval_minimum_sits_at_capacity():
    """Analytically the stationary point is exactly lam == capacity_lambda."""
    cap = 1.0 / DAY
    lams = [(10 ** (i / 60.0)) / DAY for i in range(-120, 121)]
    best = min(lams, key=lambda l: optimal_interval(l, capacity_lambda=cap))
    assert best * DAY == pytest.approx(1.0, rel=0.1)


def test_volatile_and_static_both_abandoned_to_max():
    """Both extremes saturate at the cap -- for opposite reasons."""
    assert optimal_interval(1 / (365 * DAY)) == 30 * DAY   # nothing to see
    assert optimal_interval(60 / HOUR) == 30 * DAY          # hopeless to track


def test_mid_range_beats_both_extremes():
    daily = optimal_interval(1.0 / DAY)
    assert daily < optimal_interval(1 / (365 * DAY))
    assert daily < optimal_interval(60 / HOUR)
    assert daily == pytest.approx(math.e * DAY, rel=0.01)


def test_optimal_interval_clamped():
    assert optimal_interval(0) == 30 * DAY
    assert optimal_interval(1e9, min_interval=HOUR) >= HOUR
    assert optimal_interval(1e-12) <= 30 * DAY


def test_first_visit_is_always_due():
    s = AdaptiveScheduler()
    assert s.due("https://x/") is True


def test_no_change_backs_off_and_change_closes_in():
    s = AdaptiveScheduler(initial_interval=DAY)
    s.observe("https://x/", 111, now=T0)
    first = s.pages["https://x/"].interval

    s.observe("https://x/", 111, now=T0 + timedelta(days=1))
    backed_off = s.pages["https://x/"].interval
    assert backed_off > first

    s.observe("https://x/", 222, now=T0 + timedelta(days=3))
    closed_in = s.pages["https://x/"].interval
    assert closed_in < backed_off
    assert s.pages["https://x/"].changes == 1


def test_intervals_respect_bounds_under_repetition():
    s = AdaptiveScheduler(min_interval=HOUR, max_interval=7 * DAY)
    now = T0
    for i in range(40):  # never changes -> should pin to max, not overflow
        now += timedelta(days=1)
        s.observe("https://static/", 1, now=now)
    assert s.pages["https://static/"].interval == 7 * DAY

    for i in range(40):  # changes every time -> should pin to min
        now += timedelta(hours=1)
        s.observe("https://churn/", i, now=now)
    assert s.pages["https://churn/"].interval == HOUR


def test_due_and_next_visit():
    s = AdaptiveScheduler(initial_interval=DAY)
    s.observe("https://x/", 1, now=T0)
    assert s.due("https://x/", now=T0 + timedelta(hours=1)) is False
    assert s.due("https://x/", now=T0 + timedelta(days=2)) is True
    assert s.next_visit("https://x/") == T0 + timedelta(seconds=DAY)
    assert s.next_visit("https://never-seen/") is None


def test_due_urls_filters():
    s = AdaptiveScheduler(initial_interval=DAY)
    s.observe("https://a/", 1, now=T0)
    s.observe("https://b/", 1, now=T0 + timedelta(days=5))
    due = s.due_urls(now=T0 + timedelta(days=2))
    assert due == ["https://a/"]


def test_lambda_from_history_tracks_observed_changes():
    s = AdaptiveScheduler()
    now = T0
    for i in range(10):
        now += timedelta(days=1)
        s.observe("https://x/", i, now=now)   # changes every visit
    h = s.pages["https://x/"]
    assert h.visits == 10
    assert h.changes == 9
    assert h.lam > 0
