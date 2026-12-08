"""A10 trap-detector tests.

Two halves, and the second matters as much as the first: every heuristic must
fire on its trap, and must NOT fire on ordinary URLs. A trap detector that
eats real content is worse than none, because the loss is silent.
"""

from __future__ import annotations

import pytest

from crawler.contracts import CrawlConfig
from crawler.traps import TrapDetector


@pytest.fixture
def d() -> TrapDetector:
    return TrapDetector(CrawlConfig())


# -- must REJECT ---------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://x.com/events?date=2047-03",
    "https://x.com/events?month=2031-12",
    "https://x.com/cal?year=2099",
    "https://x.com/a/b/a/b/a/b/a/b/a/b",
    "https://x.com/" + "deep/" * 30,
    "https://x.com/" + "q" * 2100,
    "https://x.com/s(abc123xyz)/page",
    "https://x.com/page;jsessionid=ABC123",
    "https://x.com/list?sort=asc",
    "https://x.com/list?sort=asc&order=desc&view=grid",
    "https://x.com/f?a=1&b=2&c=3&d=4&e=5&f=6&g=7&h=8&i=9&j=10&k=11&l=12&m=13",
])
def test_rejects_traps(d: TrapDetector, url: str):
    assert d(url) is True, f"should have been rejected: {url}"


# -- must ACCEPT ---------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://x.com/",
    "https://x.com/news/technology",
    "https://x.com/articles/apple-announces-new-silicon",
    "https://x.com/catalogue/page-2.html",
    "https://x.com/search?q=apple+silicon",
    "https://x.com/product?id=12345",
    "https://x.com/product?id=12345&sort=price",   # real id + facet = keep
    "https://x.com/2026/03/14/a-story-slug",        # dates in PATH are fine
    "https://x.com/a/b/c/d/e",
])
def test_accepts_normal_urls(d: TrapDetector, url: str):
    assert d(url) is False, f"should have been accepted: {url}"


def test_dates_in_path_are_not_calendar_traps(d: TrapDetector):
    """Permalinks are date-shaped and completely legitimate."""
    for i in range(1, 29):
        assert d(f"https://x.com/2026/03/{i:02d}/story-{i}") is False


def test_param_set_explosion_is_per_host_and_bounded(d: TrapDetector):
    """200 distinct query SHAPES on one host = combinatorial generation."""
    rejected = 0
    for i in range(260):
        if d(f"https://filters.example/f?p{i}=1"):
            rejected += 1
    assert rejected > 0, "unbounded parameter shapes should eventually trip"

    # A different host keeps its own budget and is unaffected.
    assert d("https://other.example/f?p1=1") is False


def test_host_budget_enforced():
    cfg = CrawlConfig(max_pages_per_host=50)
    det = TrapDetector(cfg)
    accepted = sum(0 if det(f"https://y.com/p/{i}") else 1 for i in range(80))
    assert accepted == 50, f"expected exactly the budget, got {accepted}"
    assert det.stats()["host_budget"] == 30


def test_stats_name_the_reason(d: TrapDetector):
    d("https://x.com/events?date=2047-03")
    d("https://x.com/a/b/a/b/a/b/a/b")
    s = d.stats()
    assert s.get("calendar") == 1
    assert s.get("repeated_segments") == 1
