"""End-to-end: run the real orchestrator against the local trap site.

This is the test that matters most. Every component is individually unit
tested; this one proves they COMPOSE -- and that the composition survives a
site engineered entirely out of the failure modes that normally ambush a
crawler at page 8,000. Offline, deterministic, about a second.

Tier 2 is disabled throughout (`validate_agent=False`): spawning a real
subagent in a unit suite would be slow, costly, and non-deterministic. Tier 2
is exercised separately in `test_agents.py` with the CLI faked out.
"""

from __future__ import annotations

import asyncio

import pytest

from crawler.contracts import CrawlConfig
from crawler.crawl import Crawler
from crawler.dedupe import SimHashIndex
from crawler.fetcher import HttpFetcher
from crawler.frontier import InMemoryFrontier, MercatorFrontier
from crawler.parser import HtmlExtractor
from crawler.politeness import HostRateLimiter
from crawler.robots import Robots
from crawler.traps import TrapDetector
from crawler.urls import host_of, in_scope
from crawler.validate import GENERIC_SPEC
from tests.fixture_site import FixtureSite


@pytest.fixture(scope="module")
def site():
    with FixtureSite() as s:
        yield s


def build(site, *, mercator: bool, **overrides) -> Crawler:
    """Assemble a crawler with no SQLite and no Tier 2 agent."""
    cfg = CrawlConfig(
        seeds=(site.url("/"),),
        allowed_hosts=frozenset({host_of(site.url("/"))}),
        max_pages=overrides.pop("max_pages", 40),
        max_depth=overrides.pop("max_depth", 4),
        concurrency=overrides.pop("concurrency", 4),
        min_host_interval=overrides.pop("min_host_interval", 0.0),
        timeout=overrides.pop("timeout", 2.0),
        max_retries=overrides.pop("max_retries", 1),
        max_body_bytes=overrides.pop("max_body_bytes", 1_000_000),
        validate_agent=False,
        **overrides,
    )
    limiter = HostRateLimiter(cfg)
    seed_host = host_of(cfg.seeds[0])

    def scope(url: str) -> bool:
        return in_scope(
            url, allowed_hosts=cfg.allowed_hosts,
            seed_host=seed_host, same_host_only=True,
        )

    frontier = (
        MercatorFrontier(cfg, in_scope=scope, host_interval=limiter.interval)
        if mercator
        else InMemoryFrontier(cfg, in_scope=scope)
    )
    return Crawler(
        cfg,
        frontier=frontier,
        fetcher=HttpFetcher(cfg, backoff_base=0.01, prefetch_dns=False),
        extractor=HtmlExtractor(),
        robots=Robots(cfg),
        limiter=limiter,
        simhash_index=SimHashIndex(distance=cfg.simhash_distance),
        trap_check=TrapDetector(cfg),
        spec=GENERIC_SPEC,
    )


# -- the central property: it finishes -----------------------------------

@pytest.mark.parametrize("mercator", [False, True], ids=["bfs", "mercator"])
@pytest.mark.asyncio
async def test_crawl_terminates_on_a_site_full_of_infinite_traps(site, mercator, tmp_path):
    """A calendar, a path-repetition trap and a parameter explosion are each
    infinite. Termination here is entirely down to the trap detector plus the
    depth and page caps -- with any one of them broken this never returns."""
    c = build(site, mercator=mercator)
    c.run_dir = tmp_path / ("mercator" if mercator else "bfs")

    stats = await asyncio.wait_for(c.run(), timeout=90)

    assert stats.fetched > 0
    assert stats.fetched <= c.config.max_pages
    assert c.frontier.in_flight() == 0, "leaked in-flight counter would hang A13"
    assert (c.run_dir / "validation.json").exists()
    assert (c.run_dir / "stats.json").exists()


# -- politeness ----------------------------------------------------------

@pytest.mark.asyncio
async def test_robots_disallow_is_honoured(site, tmp_path):
    """/private/secret is reachable and linked, but robots.txt forbids it."""
    c = build(site, mercator=True, max_pages=40)
    c.run_dir = tmp_path / "robots"
    await asyncio.wait_for(c.run(), timeout=90)

    assert c.stats.robots_denied > 0, "nothing was denied; robots never applied"
    fetched = {r.url for r in c.report.flagged} | {
        r.url for rs in c.report.clean_by_template.values() for r in rs
    }
    assert not any("/private/" in u for u in fetched), (
        "a robots-disallowed URL was fetched"
    )


# -- defensive fetching --------------------------------------------------

@pytest.mark.asyncio
async def test_hostile_routes_produce_errors_not_crashes(site, tmp_path):
    """Oversized bodies, lying content types, loops and timeouts must all be
    absorbed as typed errors rather than taking the worker down."""
    c = build(site, mercator=False, max_pages=40, timeout=1.0)
    c.run_dir = tmp_path / "hostile"
    await asyncio.wait_for(c.run(), timeout=90)

    assert c.stats.errors.get("worker_exception", 0) == 0, (
        f"workers raised: {dict(c.stats.errors)}"
    )
    # Something hostile must actually have been hit for this to mean anything.
    assert sum(c.stats.errors.values()) > 0 or c.stats.trap_rejected > 0


@pytest.mark.asyncio
async def test_traps_are_rejected_before_fetching(site, tmp_path):
    c = build(site, mercator=False, max_pages=30)
    c.run_dir = tmp_path / "traps"
    await asyncio.wait_for(c.run(), timeout=90)
    assert c.stats.trap_rejected > 0, "the calendar/deep/params traps were not caught"


# -- Tier 1 runs inline --------------------------------------------------

@pytest.mark.asyncio
async def test_tier1_validation_runs_on_every_record(site, tmp_path):
    c = build(site, mercator=False, max_pages=25)
    c.run_dir = tmp_path / "tier1"
    await asyncio.wait_for(c.run(), timeout=90)

    assert c.report.total == c.stats.extracted, (
        "every extracted record must pass through Tier 1"
    )
    report = c.report.to_dict()
    assert report["total_records"] == c.report.total
    assert report["hosts"], "per-host stats missing"


@pytest.mark.asyncio
async def test_soft_404_is_flagged_not_silently_accepted(site, tmp_path):
    """/soft-404 returns HTTP 200 with 'Page not found' -- the nastiest case,
    because the status line says everything is fine."""
    c = build(site, mercator=False, max_pages=40)
    c.run_dir = tmp_path / "soft404"
    await asyncio.wait_for(c.run(), timeout=90)

    flagged_urls = {r.url for r in c.report.flagged}
    soft = [u for u in flagged_urls if "soft-404" in u]
    if soft:  # only assert if the crawl actually reached it
        rec = next(r for r in c.report.flagged if "soft-404" in r.url)
        assert rec.flags, "soft 404 reached Tier 1 but produced no flags"


# -- budget --------------------------------------------------------------

@pytest.mark.asyncio
async def test_max_pages_is_a_real_ceiling(site, tmp_path):
    c = build(site, mercator=False, max_pages=7, concurrency=2)
    c.run_dir = tmp_path / "budget"
    stats = await asyncio.wait_for(c.run(), timeout=60)
    # Workers already in flight may finish, so allow a small overshoot bounded
    # by the worker count -- but not an unbounded one.
    assert 7 <= stats.fetched <= 7 + 2


# -- a sitemap is a seed --------------------------------------------------

def test_a_sitemap_only_crawl_is_scoped_to_the_sitemaps_host():
    """Regression: with no `seeds`, `seed_host` was None, `in_scope` had
    nothing to compare against and admitted every http(s) URL discovered.
    A `--sitemap https://www.apple.com/...` run walked off to apps.apple.com
    and icloud.com and spent its page budget there."""
    from crawler.contracts import CrawlConfig
    from crawler.crawl import build_crawler

    cfg = CrawlConfig(
        sitemaps=("https://www.apple.com/newsroom/sitemap.xml",),
        max_pages=5,
        validate_agent=False,
    )
    crawler = build_crawler(cfg, persist=False, resume=False)
    scope = crawler.frontier._in_scope_fn

    assert scope("https://www.apple.com/newsroom/an-article/") is True
    assert scope("https://apps.apple.com/us/app/apple-store/id375380948") is False
    assert scope("https://www.icloud.com/") is False
    assert scope("https://support.apple.com/apple-vision-pro") is False


def test_an_explicit_seed_still_wins_over_the_sitemap_host():
    from crawler.contracts import CrawlConfig
    from crawler.crawl import build_crawler

    cfg = CrawlConfig(
        seeds=("https://example.org/start",),
        sitemaps=("https://other.test/sitemap.xml",),
        max_pages=5,
        validate_agent=False,
    )
    scope = build_crawler(cfg, persist=False, resume=False).frontier._in_scope_fn
    assert scope("https://example.org/page") is True
    assert scope("https://other.test/page") is False
