"""Tests for crawler.robots (A7).

Fully offline: every test feeds fixture text through the injected fetcher, so
no `httpx.AsyncClient` is ever constructed and no socket is ever opened.
"""

from __future__ import annotations

import asyncio

import pytest

from crawler.contracts import CrawlConfig, RobotsPolicy
from crawler.robots import Robots, parse_robots

pytestmark = pytest.mark.asyncio


# --------------------------------------------------------------------------
# Test doubles
# --------------------------------------------------------------------------


class FakeFetch:
    """Records every robots.txt request and replays canned responses.

    `gate`, when set, blocks each fetch until the test releases it -- that is
    how the "concurrent first calls fetch once" test gets several coroutines
    parked inside the critical section at the same time.
    """

    def __init__(
        self,
        *,
        body: str = "",
        status: int = 200,
        responses: dict[str, tuple[int, str]] | None = None,
        raises: BaseException | None = None,
        gate: asyncio.Event | None = None,
        started: asyncio.Event | None = None,
    ) -> None:
        self.body = body
        self.status = status
        self.responses = responses or {}
        self.raises = raises
        self.gate = gate
        self.started = started
        self.calls: list[str] = []

    async def __call__(self, url: str) -> tuple[int, str]:
        self.calls.append(url)
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.raises is not None:
            raise self.raises
        if url in self.responses:
            return self.responses[url]
        return self.status, self.body


class FakeClock:
    """Virtual monotonic clock so TTL expiry is testable without sleeping."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def robots_for(text: str, **kw) -> tuple[Robots, FakeFetch]:
    fetch = FakeFetch(body=text, status=200)
    return Robots(fetch=fetch, **kw), fetch


# --------------------------------------------------------------------------
# contract conformance
# --------------------------------------------------------------------------


async def test_implements_robots_policy_protocol() -> None:
    r, _ = robots_for("")
    assert isinstance(r, RobotsPolicy)


# --------------------------------------------------------------------------
# longest-match-wins
# --------------------------------------------------------------------------


async def test_longest_match_wins_disallow_inside_allow() -> None:
    r, _ = robots_for(
        """
        User-agent: *
        Allow: /docs/
        Disallow: /docs/secret/
        """
    )
    assert await r.allowed("http://e.com/docs/intro")
    assert not await r.allowed("http://e.com/docs/secret/x")


async def test_longest_match_wins_allow_inside_disallow() -> None:
    r, _ = robots_for(
        """
        User-agent: *
        Disallow: /private/
        Allow: /private/public
        """
    )
    assert not await r.allowed("http://e.com/private/x")
    assert await r.allowed("http://e.com/private/public")
    assert await r.allowed("http://e.com/private/public/deeper")


async def test_most_specific_of_three_nested_rules_wins() -> None:
    r, _ = robots_for(
        """
        User-agent: *
        Disallow: /a/
        Allow: /a/b/
        Disallow: /a/b/c/
        """
    )
    assert not await r.allowed("http://e.com/a/x")
    assert await r.allowed("http://e.com/a/b/x")
    assert not await r.allowed("http://e.com/a/b/c/x")


async def test_allow_beats_disallow_at_equal_specificity() -> None:
    # Identical patterns, opposite verdicts: RFC 9309 says the least
    # restrictive rule wins.
    r, _ = robots_for(
        """
        User-agent: *
        Disallow: /maybe
        Allow: /maybe
        """
    )
    assert await r.allowed("http://e.com/maybe")

    # Same thing with the lines swapped: order must not matter.
    r2, _ = robots_for(
        """
        User-agent: *
        Allow: /maybe
        Disallow: /maybe
        """
    )
    assert await r2.allowed("http://e.com/maybe")


async def test_unmatched_paths_are_allowed_by_default() -> None:
    r, _ = robots_for("User-agent: *\nDisallow: /private/\n")
    assert await r.allowed("http://e.com/")
    assert await r.allowed("http://e.com/anything/else")


async def test_disallow_everything() -> None:
    r, _ = robots_for("User-agent: *\nDisallow: /\n")
    assert not await r.allowed("http://e.com/")
    assert not await r.allowed("http://e.com/any/path")


async def test_empty_disallow_means_allow_all() -> None:
    r, _ = robots_for("User-agent: *\nDisallow:\n")
    assert await r.allowed("http://e.com/anything")


# --------------------------------------------------------------------------
# wildcards and anchors
# --------------------------------------------------------------------------


async def test_star_wildcard_in_middle_of_pattern() -> None:
    r, _ = robots_for("User-agent: *\nDisallow: /*/private\n")
    assert not await r.allowed("http://e.com/users/private")
    assert not await r.allowed("http://e.com/a/b/private")
    assert await r.allowed("http://e.com/private")


async def test_dollar_anchors_end_of_path() -> None:
    r, _ = robots_for("User-agent: *\nDisallow: /*.pdf$\n")
    assert not await r.allowed("http://e.com/files/report.pdf")
    assert await r.allowed("http://e.com/files/report.pdf.html")
    # The anchor applies to path+query, so a query string escapes the rule.
    assert await r.allowed("http://e.com/files/report.pdf?dl=1")


async def test_dollar_anchor_on_root_only() -> None:
    r, _ = robots_for("User-agent: *\nDisallow: /$\n")
    assert not await r.allowed("http://e.com/")
    assert await r.allowed("http://e.com/page")


async def test_query_string_patterns_match() -> None:
    r, _ = robots_for("User-agent: *\nDisallow: /*?sort=\n")
    assert not await r.allowed("http://e.com/catalog?sort=price")
    assert await r.allowed("http://e.com/catalog")


async def test_rule_without_leading_slash_is_tolerated() -> None:
    r, _ = robots_for("User-agent: *\nDisallow: private\n")
    assert not await r.allowed("http://e.com/private/x")


# --------------------------------------------------------------------------
# agent group selection
# --------------------------------------------------------------------------


async def test_specific_agent_group_beats_wildcard() -> None:
    r, _ = robots_for(
        """
        User-agent: *
        Disallow: /

        User-agent: learning-crawler
        Disallow: /admin/
        """
    )
    # Our named group replaces the wildcard group entirely.
    assert await r.allowed("http://e.com/public")
    assert not await r.allowed("http://e.com/admin/x")


async def test_other_agents_groups_are_ignored() -> None:
    r, _ = robots_for(
        """
        User-agent: evilbot
        Disallow: /

        User-agent: *
        Disallow: /admin/
        """
    )
    assert await r.allowed("http://e.com/public")
    assert not await r.allowed("http://e.com/admin/x")


async def test_agent_match_is_case_insensitive_and_prefix_based() -> None:
    r, _ = robots_for("User-agent: Learning-Crawler\nDisallow: /x\n")
    assert not await r.allowed("http://e.com/x")


async def test_consecutive_user_agent_lines_share_one_group() -> None:
    r, _ = robots_for(
        """
        User-agent: somebot
        User-agent: learning-crawler
        Disallow: /shared/
        """
    )
    assert not await r.allowed("http://e.com/shared/x")


async def test_repeated_groups_for_same_agent_accumulate() -> None:
    r, _ = robots_for(
        """
        User-agent: *
        Disallow: /a/

        User-agent: *
        Disallow: /b/
        """
    )
    assert not await r.allowed("http://e.com/a/x")
    assert not await r.allowed("http://e.com/b/x")


async def test_custom_user_agent_selects_its_own_group() -> None:
    text = """
    User-agent: *
    Disallow: /

    User-agent: mybot
    Disallow: /nope
    """
    r = Robots(fetch=FakeFetch(body=text), user_agent="mybot/2.0 (+http://x)")
    assert await r.allowed("http://e.com/yes")
    assert not await r.allowed("http://e.com/nope")


# --------------------------------------------------------------------------
# comments, crawl-delay, sitemaps
# --------------------------------------------------------------------------


async def test_comments_and_blank_lines_are_ignored() -> None:
    r, _ = robots_for(
        """
        # a comment
        User-agent: *   # trailing comment
        Disallow: /x    # another

        # Disallow: /y
        """
    )
    assert not await r.allowed("http://e.com/x")
    assert await r.allowed("http://e.com/y")


async def test_crawl_delay_is_parsed() -> None:
    r, _ = robots_for("User-agent: *\nCrawl-delay: 2.5\n")
    assert await r.crawl_delay("http://e.com/x") == 2.5


async def test_crawl_delay_integer_and_absent() -> None:
    r, _ = robots_for("User-agent: *\nCrawl-delay: 10\n")
    assert await r.crawl_delay("http://e.com/") == 10.0

    r2, _ = robots_for("User-agent: *\nDisallow: /x\n")
    assert await r2.crawl_delay("http://e.com/") is None


async def test_invalid_crawl_delay_is_ignored() -> None:
    r, _ = robots_for("User-agent: *\nCrawl-delay: soon\n")
    assert await r.crawl_delay("http://e.com/") is None


async def test_crawl_delay_prefers_our_group_then_falls_back_to_wildcard() -> None:
    r, _ = robots_for(
        """
        User-agent: *
        Crawl-delay: 5

        User-agent: learning-crawler
        Crawl-delay: 1
        """
    )
    assert await r.crawl_delay("http://e.com/") == 1.0

    # No delay in our group: the wildcard pacing still applies (politeness
    # falls back even though Allow/Disallow does not).
    r2, _ = robots_for(
        """
        User-agent: *
        Crawl-delay: 7

        User-agent: learning-crawler
        Disallow: /x
        """
    )
    assert await r2.crawl_delay("http://e.com/") == 7.0


async def test_sitemaps_are_global_not_per_agent() -> None:
    r, _ = robots_for(
        """
        Sitemap: http://e.com/sitemap1.xml

        User-agent: evilbot
        Disallow: /
        Sitemap: http://e.com/sitemap2.xml
        """
    )
    assert await r.sitemaps_for("http://e.com/anything") == [
        "http://e.com/sitemap1.xml",
        "http://e.com/sitemap2.xml",
    ]


async def test_no_sitemaps_returns_empty_list() -> None:
    r, _ = robots_for("User-agent: *\nDisallow: /x\n")
    assert await r.sitemaps_for("http://e.com/") == []


# --------------------------------------------------------------------------
# HTTP status handling
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410, 418, 429, 451])
async def test_4xx_allows_everything(status: int) -> None:
    r = Robots(fetch=FakeFetch(status=status, body="User-agent: *\nDisallow: /\n"))
    assert await r.allowed("http://e.com/")
    assert await r.allowed("http://e.com/deep/path")
    # A body we must not trust is also not a source of crawl-delay/sitemaps.
    assert await r.crawl_delay("http://e.com/") is None


@pytest.mark.parametrize("status", [500, 502, 503, 504, 599])
async def test_5xx_denies_everything(status: int) -> None:
    r = Robots(fetch=FakeFetch(status=status, body=""))
    assert not await r.allowed("http://e.com/")
    assert not await r.allowed("http://e.com/deep/path")


async def test_network_failure_denies_everything() -> None:
    r = Robots(fetch=FakeFetch(raises=OSError("connection refused")))
    assert not await r.allowed("http://e.com/")


async def test_timeout_denies_everything() -> None:
    r = Robots(fetch=FakeFetch(raises=TimeoutError("timed out")))
    assert not await r.allowed("http://e.com/x")


async def test_unresolved_redirect_is_treated_as_missing() -> None:
    r = Robots(fetch=FakeFetch(status=302, body=""))
    assert await r.allowed("http://e.com/x")


async def test_empty_robots_file_allows_everything() -> None:
    r, _ = robots_for("")
    assert await r.allowed("http://e.com/anything")


# --------------------------------------------------------------------------
# caching
# --------------------------------------------------------------------------


async def test_ttl_cache_means_exactly_one_fetch_for_repeated_calls() -> None:
    r, fetch = robots_for("User-agent: *\nDisallow: /x\nCrawl-delay: 1\nSitemap: http://e.com/s.xml\n")
    for _ in range(5):
        assert not await r.allowed("http://e.com/x")
        assert await r.allowed("http://e.com/y")
        await r.crawl_delay("http://e.com/")
        await r.sitemaps_for("http://e.com/")
    assert fetch.calls == ["http://e.com/robots.txt"]


async def test_cache_expires_after_ttl() -> None:
    clock = FakeClock()
    fetch = FakeFetch(body="User-agent: *\nDisallow: /x\n")
    r = Robots(fetch=fetch, ttl=100.0, clock=clock)

    await r.allowed("http://e.com/x")
    clock.advance(99.0)
    await r.allowed("http://e.com/x")
    assert len(fetch.calls) == 1

    clock.advance(2.0)  # now past the TTL
    await r.allowed("http://e.com/x")
    assert len(fetch.calls) == 2


async def test_separate_origins_are_cached_separately() -> None:
    fetch = FakeFetch(
        responses={
            "http://e.com/robots.txt": (200, "User-agent: *\nDisallow: /\n"),
            "https://e.com/robots.txt": (200, "User-agent: *\nDisallow:\n"),
            "http://other.com/robots.txt": (200, "User-agent: *\nDisallow:\n"),
        }
    )
    r = Robots(fetch=fetch)
    assert not await r.allowed("http://e.com/p")
    assert await r.allowed("https://e.com/p")
    assert await r.allowed("http://other.com/p")
    assert len(fetch.calls) == 3
    assert r.cached_origins() == ["http://e.com", "http://other.com", "https://e.com"]


async def test_default_port_shares_the_cache_entry_with_no_port() -> None:
    r, fetch = robots_for("User-agent: *\nDisallow: /x\n")
    assert not await r.allowed("http://e.com/x")
    assert not await r.allowed("http://e.com:80/x")
    assert fetch.calls == ["http://e.com/robots.txt"]


async def test_concurrent_first_calls_cause_exactly_one_fetch() -> None:
    gate = asyncio.Event()
    started = asyncio.Event()
    fetch = FakeFetch(body="User-agent: *\nDisallow: /x\n", gate=gate, started=started)
    r = Robots(fetch=fetch)

    urls = [f"http://e.com/x/{i}" for i in range(10)]
    tasks = [asyncio.create_task(r.allowed(u)) for u in urls]

    # Wait until the single in-flight fetch has begun, then let every other
    # task reach the per-origin lock before releasing it.
    await started.wait()
    for _ in range(20):
        await asyncio.sleep(0)

    gate.set()
    results = await asyncio.gather(*tasks)

    assert fetch.calls == ["http://e.com/robots.txt"]
    assert results == [False] * 10


async def test_concurrent_calls_to_different_hosts_fetch_each_once() -> None:
    gate = asyncio.Event()
    fetch = FakeFetch(body="User-agent: *\nDisallow: /x\n", gate=gate)
    r = Robots(fetch=fetch)

    hosts = [f"http://h{i}.com/x" for i in range(4)]
    tasks = [asyncio.create_task(r.allowed(u)) for u in hosts for _ in range(3)]
    for _ in range(20):
        await asyncio.sleep(0)
    gate.set()
    await asyncio.gather(*tasks)

    assert sorted(fetch.calls) == sorted(f"http://h{i}.com/robots.txt" for i in range(4))


# --------------------------------------------------------------------------
# misc
# --------------------------------------------------------------------------


async def test_non_http_url_is_not_allowed_and_fetches_nothing() -> None:
    r, fetch = robots_for("")
    assert not await r.allowed("mailto:a@e.com")
    assert await r.crawl_delay("mailto:a@e.com") is None
    assert await r.sitemaps_for("javascript:void(0)") == []
    assert fetch.calls == []


async def test_respect_robots_false_skips_everything() -> None:
    fetch = FakeFetch(body="User-agent: *\nDisallow: /\n")
    r = Robots(CrawlConfig(respect_robots=False), fetch=fetch)
    assert await r.allowed("http://e.com/anything")
    assert fetch.calls == []


async def test_user_agent_defaults_to_config() -> None:
    text = "User-agent: mybot\nDisallow: /x\n"
    r = Robots(CrawlConfig(user_agent="mybot/1.0"), fetch=FakeFetch(body=text))
    assert not await r.allowed("http://e.com/x")


async def test_aclose_is_safe_without_an_owned_client() -> None:
    r, _ = robots_for("")
    await r.allowed("http://e.com/")
    await r.aclose()  # must not raise, and must not create a client


async def test_parse_robots_is_usable_standalone() -> None:
    rf = parse_robots("User-agent: *\nDisallow: /a\nSitemap: http://e.com/s.xml\n")
    assert rf.sitemaps == ["http://e.com/s.xml"]
    assert len(rf.groups) == 1
    assert rf.groups[0].agents == ["*"]


async def test_rules_before_any_user_agent_line_apply_as_wildcard() -> None:
    r, _ = robots_for("Disallow: /x\n")
    assert not await r.allowed("http://e.com/x")
    assert await r.allowed("http://e.com/y")


async def test_robots_txt_itself_is_always_allowed() -> None:
    r = Robots(fetch=FakeFetch(status=503, body=""))
    assert await r.allowed("http://e.com/robots.txt")
    # ...and the rest of the host is still denied by the 5xx.
    assert not await r.allowed("http://e.com/other")


class FakeCrawlFetcher:
    """Stands in for a `contracts.Fetcher` (returns Page | FetchError)."""

    def __init__(self, result) -> None:
        self.result = result
        self.calls: list[str] = []

    async def get(self, url: str, *, depth: int = 0):
        self.calls.append(url)
        return self.result

    async def aclose(self) -> None:
        pass


async def test_can_borrow_the_crawls_own_fetcher() -> None:
    from datetime import datetime, timezone

    from crawler.contracts import Page

    page = Page(
        url="http://e.com/robots.txt",
        final_url="http://e.com/robots.txt",
        status=200,
        text="User-agent: *\nDisallow: /x\n",
        headers={},
        fetched_at=datetime.now(timezone.utc),
        elapsed_ms=1,
        content_type="text/plain",
    )
    fetcher = FakeCrawlFetcher(page)
    r = Robots(CrawlConfig(), fetcher=fetcher)
    assert not await r.allowed("http://e.com/x")
    assert await r.allowed("http://e.com/y")
    assert fetcher.calls == ["http://e.com/robots.txt"]


async def test_fetch_error_from_borrowed_fetcher_denies_everything() -> None:
    from crawler.contracts import FetchError

    fetcher = FakeCrawlFetcher(FetchError(url="http://e.com/robots.txt", kind="dns", detail="NXDOMAIN"))
    r = Robots(CrawlConfig(), fetcher=fetcher)
    assert not await r.allowed("http://e.com/anything")
