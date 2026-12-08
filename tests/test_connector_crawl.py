"""The CRAWL-route bridge between the research layer and the crawler.

The regression that matters most here is the sitemap-precedence bug: the
connector originally preferred a sitemap URL stored in the registry over the
one the site advertises in robots.txt. Our stored Bank of England sitemap
(/sitemap.xml) returns HTTP 500 while the advertised /_api/sitemap/getsitemap
serves 2.5MB of valid XML, so a perfectly crawlable source looked empty.
"""

from __future__ import annotations

import pytest

from crawler.connectors.base import Connector, ConnectorResult
from crawler.connectors.crawl import CrawlConnector, _score, _terms
from crawler.sources import BY_KEY, Access

BOE = BY_KEY["boe"]

SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://www.bankofengland.co.uk/news/artificial-intelligence-forum</loc></url>
  <url><loc>https://www.bankofengland.co.uk/news/banknote-redesign</loc></url>
  <url><loc>https://www.bankofengland.co.uk/speech/machine-learning-risk</loc></url>
</urlset>"""

PAGE = """<html><head><title>AI and the PRA | Bank of England</title>
<meta name="description" content="Our approach to artificial intelligence.">
</head><body><article><h1>AI and the PRA</h1>
<p>{body}</p></article></body></html>"""


class _FakePage:
    def __init__(self, url, text, status=200, ct="text/html"):
        self.url = self.final_url = url
        self.text, self.status, self.content_type = text, status, ct
        self.ok, self.is_html = 200 <= status < 300, "html" in ct


class _FakeFetcher:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    async def get(self, url, **kw):
        self.calls.append(url)
        return self.routes.get(url) or _FakePage(url, PAGE.format(body="x" * 400))

    async def aclose(self):
        pass


class _FakeRobots:
    def __init__(self, advertised=(), denied=()):
        self.advertised, self.denied = list(advertised), set(denied)
        self.sitemap_calls = 0

    async def sitemaps_for(self, url):
        self.sitemap_calls += 1
        return list(self.advertised)

    async def allowed(self, url):
        return url not in self.denied

    async def aclose(self):
        pass


def _wire(conn, *, advertised=(), denied=(), routes=None):
    conn._robots = _FakeRobots(advertised, denied)
    conn._fetcher = _FakeFetcher(routes or {})
    conn._ensure = lambda: None            # already wired
    return conn


# -- construction --------------------------------------------------------

def test_satisfies_the_protocol():
    assert isinstance(CrawlConnector(BOE), Connector)


def test_refuses_a_non_crawlable_source():
    """A paid/blocked source must not be crawlable by accident."""
    for key in ("crunchbase", "wsj", "linkedin", "companies_house"):
        with pytest.raises(ValueError):
            CrawlConnector(BY_KEY[key])


def test_accepts_only_crawl_and_open_routes():
    for s in (BY_KEY["boe"], BY_KEY["google_patents"]):
        assert s.access in (Access.CRAWL, Access.OPEN_API)
        CrawlConnector(s)


# -- the precedence regression -------------------------------------------

@pytest.mark.asyncio
async def test_robots_advertised_sitemap_takes_precedence_over_the_registry():
    """The BoE bug: a stale stored URL must not shadow the live declaration."""
    adv = "https://www.bankofengland.co.uk/_api/sitemap/getsitemap"
    conn = _wire(CrawlConnector(BOE, max_pages=2), advertised=[adv],
                 routes={adv: _FakePage(adv, SITEMAP, ct="text/xml")})
    conn.config.min_host_interval = 0
    conn.source = BOE
    res = await conn.search("artificial intelligence", limit=2)
    assert res.ok, res.reason
    assert adv in conn._fetcher.calls, "the advertised sitemap was never fetched"
    assert conn._robots.sitemap_calls == 1


@pytest.mark.asyncio
async def test_registry_sitemaps_are_still_used_as_a_fallback():
    stored = "https://example.test/stored.xml"
    src = BY_KEY["boe"].__class__(**{**BOE.__dict__, "sitemaps": (stored,)}) \
        if hasattr(BOE, "__dict__") else BOE
    import dataclasses
    src = dataclasses.replace(BOE, sitemaps=(stored,))
    conn = _wire(CrawlConnector(src, max_pages=2), advertised=[],
                 routes={stored: _FakePage(stored, SITEMAP, ct="text/xml")})
    conn.config.min_host_interval = 0
    res = await conn.search("artificial", limit=2)
    assert res.ok
    assert stored in conn._fetcher.calls


@pytest.mark.asyncio
async def test_no_sitemap_anywhere_is_ok_with_zero_findings_not_an_error():
    conn = _wire(CrawlConnector(BOE), advertised=[])
    res = await conn.search("anything")
    assert res.ok and res.count == 0
    assert "no sitemap" in res.reason.lower()


# -- relevance ordering --------------------------------------------------

def test_terms_drops_stopwords_not_just_short_tokens():
    """"and"/"the" match almost any URL path, so keeping them flattens every
    candidate's score and the ordering becomes meaningless."""
    assert _terms("AI and the UK economy") == ["economy"]
    assert _terms("artificial intelligence regulation") == [
        "artificial", "intelligence", "regulation"]


def test_score_counts_query_terms_in_the_url():
    url = "https://x.test/news/artificial-intelligence-forum"
    assert _score(url, ["artificial", "intelligence"]) == 2
    assert _score(url, ["banknote"]) == 0


@pytest.mark.asyncio
async def test_relevant_urls_are_fetched_before_irrelevant_ones():
    adv = "https://s.test/sitemap.xml"
    conn = _wire(CrawlConnector(BOE, max_pages=1), advertised=[adv],
                 routes={adv: _FakePage(adv, SITEMAP, ct="text/xml")})
    conn.config.min_host_interval = 0
    await conn.search("artificial intelligence", limit=1)
    fetched = [u for u in conn._fetcher.calls if u != adv]
    assert fetched and "artificial-intelligence" in fetched[0], (
        f"budget went to the wrong page first: {fetched}"
    )


@pytest.mark.asyncio
async def test_zero_term_matches_falls_back_to_sitemap_order(monkeypatch):
    """A valid source must not return empty just because no URL contains the
    query terms -- the URL is a weak signal, not a filter."""
    adv = "https://s.test/sitemap.xml"
    conn = _wire(CrawlConnector(BOE, max_pages=2), advertised=[adv],
                 routes={adv: _FakePage(adv, SITEMAP, ct="text/xml")})
    conn.config.min_host_interval = 0
    res = await conn.search("zzzznomatch", limit=2)
    assert res.ok and res.count > 0


# -- politeness ----------------------------------------------------------

@pytest.mark.asyncio
async def test_robots_disallowed_pages_are_skipped():
    adv = "https://s.test/sitemap.xml"
    blocked = "https://www.bankofengland.co.uk/news/artificial-intelligence-forum"
    conn = _wire(CrawlConnector(BOE, max_pages=3), advertised=[adv],
                 denied=[blocked],
                 routes={adv: _FakePage(adv, SITEMAP, ct="text/xml")})
    conn.config.min_host_interval = 0
    res = await conn.search("artificial intelligence", limit=3)
    assert res.ok
    assert blocked not in conn._fetcher.calls, "fetched a robots-disallowed URL"
    assert all(f.url != blocked for f in res.findings)


# -- robustness ----------------------------------------------------------

@pytest.mark.asyncio
async def test_a_raising_fetcher_becomes_a_failed_result_not_an_exception():
    class _Boom:
        async def get(self, url, **kw):
            raise RuntimeError("network gone")

        async def aclose(self):
            pass

    conn = CrawlConnector(BOE)
    conn._robots = _FakeRobots(["https://s.test/sitemap.xml"])
    conn._fetcher = _Boom()
    conn._ensure = lambda: None
    res = await conn.search("x")
    assert isinstance(res, ConnectorResult)
    # A sitemap root existed but yielded nothing: that is a FAILURE, not an
    # empty source. Reporting ok=True here would tell the report the source was
    # reached and had no content, which is a silent lie about a dead network.
    assert not res.ok, res.reason
    assert "sitemap root" in res.reason and "failed" in res.reason


@pytest.mark.asyncio
async def test_pages_without_a_title_are_not_emitted_as_findings():
    adv = "https://s.test/sitemap.xml"
    empty = "https://www.bankofengland.co.uk/news/artificial-intelligence-forum"
    conn = _wire(CrawlConnector(BOE, max_pages=3), advertised=[adv], routes={
        adv: _FakePage(adv, SITEMAP, ct="text/xml"),
        empty: _FakePage(empty, "<html><body><p>no heading</p></body></html>"),
    })
    conn.config.min_host_interval = 0
    res = await conn.search("artificial intelligence", limit=3)
    assert all(f.title.strip() for f in res.findings)


@pytest.mark.asyncio
async def test_findings_carry_source_authority_and_an_openable_url():
    adv = "https://s.test/sitemap.xml"
    conn = _wire(CrawlConnector(BOE, max_pages=1), advertised=[adv],
                 routes={adv: _FakePage(adv, SITEMAP, ct="text/xml")})
    conn.config.min_host_interval = 0
    res = await conn.search("artificial intelligence", limit=1)
    assert res.findings
    f = res.findings[0]
    assert f.authority is BOE.authority
    assert f.url.startswith("https://")
    assert f.source_key == "boe"


@pytest.mark.asyncio
async def test_aclose_is_idempotent():
    conn = _wire(CrawlConnector(BOE), advertised=[])
    await conn.aclose()
    await conn.aclose()


# -- date resolution -----------------------------------------------------

from crawler.connectors.crawl import _date_from_url  # noqa: E402

SITEMAP_DATED = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://www.bankofengland.co.uk/events/2026/june/artificial-intelligence</loc>
    <lastmod>2026-06-15T09:00:00+00:00</lastmod>
  </url>
</urlset>"""

SITEMAP_UNDATED = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://www.bankofengland.co.uk/events/2026/june/artificial-intelligence</loc></url>
</urlset>"""


@pytest.mark.parametrize("url,expect", [
    ("https://x.test/events/2026/june/ai", "2026-06-01"),
    ("https://x.test/2024/03/thing", "2024-03-01"),
    ("https://x.test/2026/december/x", "2026-12-01"),
    ("https://x.test/news/no-date-here", None),
    ("https://x.test/2026/13/impossible-month", None),
    ("https://x.test/1999/06/too-old-for-the-pattern", None),
])
def test_date_from_url_path(url, expect):
    assert _date_from_url(url) == expect


@pytest.mark.asyncio
async def test_sitemap_lastmod_is_used_when_the_page_has_no_date():
    """Bank of England pages carry no meta date, no JSON-LD and no <time>, so
    discarding the sitemap's lastmod left every crawled finding undated and the
    report's newest-first ordering with nothing to sort on."""
    adv = "https://s.test/sitemap.xml"
    conn = _wire(CrawlConnector(BOE, max_pages=1), advertised=[adv],
                 routes={adv: _FakePage(adv, SITEMAP_DATED, ct="text/xml")})
    conn.config.min_host_interval = 0
    res = await conn.search("artificial intelligence", limit=1)
    assert res.findings
    f = res.findings[0]
    assert f.published and f.published.startswith("2026-06-15")
    assert f.fields["date_source"] == "sitemap"


@pytest.mark.asyncio
async def test_url_path_date_is_the_last_resort():
    adv = "https://s.test/sitemap.xml"
    conn = _wire(CrawlConnector(BOE, max_pages=1), advertised=[adv],
                 routes={adv: _FakePage(adv, SITEMAP_UNDATED, ct="text/xml")})
    conn.config.min_host_interval = 0
    res = await conn.search("artificial intelligence", limit=1)
    assert res.findings
    f = res.findings[0]
    assert f.published == "2026-06-01", "should fall back to /2026/june/ in the path"
    assert f.fields["date_source"] == "url_path"
