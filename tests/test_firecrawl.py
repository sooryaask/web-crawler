"""Tests for the Firecrawl-backed Fetcher. All offline (httpx.MockTransport).

Three properties carry most of the weight:

* **`rawHtml`, never `html`.** Firecrawl's `html` strips <script> and <meta>,
  which would disable the JSON-LD and meta rungs of the extraction ladder
  without raising anything. `test_requests_rawhtml_not_cleaned_html` and
  `test_json_ld_survives_the_round_trip` are the regression guards.
* **robots still decides.** Delegating the fetch must not delegate the
  permission. `test_robots_denied_url_never_reaches_firecrawl` is the WSJ
  property, re-proven against this transport.
* **The key never escapes.** `test_api_key_never_appears_anywhere`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import pytest

from crawler.contracts import CrawlConfig, FetchError, Fetcher, Page
from crawler.firecrawl import DEFAULT_API_BASE, FirecrawlFetcher

SENTINEL = "fc-SENTINEL-key-must-not-leak-4b1e"

LD_JSON_PAGE = """<!doctype html><html><head>
<meta property="og:title" content="Meta headline">
<script type="application/ld+json">
{"@type":"NewsArticle","headline":"JSON-LD headline",
 "datePublished":"2026-11-02T09:00:00Z","author":{"name":"A. Reporter"}}
</script></head><body><nav><a href="/other">Other</a></nav>
<article><p>Body text here.</p></article></body></html>"""


def _envelope(html=LD_JSON_PAGE, *, status=200, url=None, content_type="text/html",
              success=True, extra_meta=None, drop_rawhtml=False):
    data = {"metadata": {"statusCode": status, "contentType": content_type,
                         **({"url": url} if url else {}), **(extra_meta or {})}}
    if not drop_rawhtml:
        data["rawHtml"] = html
    return {"success": success, "data": data}


def _fetcher(handler, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    kw.setdefault("api_key", SENTINEL)
    return FirecrawlFetcher(client=client, **kw)


def _ok(payload=None):
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=payload if payload is not None else _envelope())

    return handler, captured


# --- protocol -------------------------------------------------------------

def test_satisfies_the_fetcher_protocol():
    assert isinstance(FirecrawlFetcher(api_key=SENTINEL), Fetcher)


# --- the request we send --------------------------------------------------

@pytest.mark.asyncio
async def test_requests_rawhtml_not_cleaned_html():
    """`html` strips <script>/<meta>; using it would gut the ladder silently."""
    handler, captured = _ok()
    f = _fetcher(handler)
    await f.get("https://example.com/a")
    body = json.loads(captured[0].content)
    assert body["formats"] == ["rawHtml"]
    assert "html" not in body["formats"]


@pytest.mark.asyncio
async def test_defaults_to_a_fresh_fetch_not_firecrawls_two_day_cache():
    handler, captured = _ok()
    await _fetcher(handler).get("https://example.com/a")
    assert json.loads(captured[0].content)["maxAge"] == 0


@pytest.mark.asyncio
async def test_cache_is_available_when_asked_for():
    handler, captured = _ok()
    await _fetcher(handler, max_age_ms=3600_000).get("https://example.com/a")
    assert json.loads(captured[0].content)["maxAge"] == 3600_000


@pytest.mark.asyncio
async def test_keeps_boilerplate_because_the_frontier_eats_nav_links():
    handler, captured = _ok()
    await _fetcher(handler).get("https://example.com/a")
    assert json.loads(captured[0].content)["onlyMainContent"] is False


@pytest.mark.asyncio
async def test_sends_our_contactable_user_agent_through():
    handler, captured = _ok()
    cfg = CrawlConfig(user_agent="learning-crawler/0.1 (+contact: x@example.org)")
    await _fetcher(handler, config=cfg).get("https://example.com/a")
    assert json.loads(captured[0].content)["headers"]["User-Agent"] == cfg.user_agent


@pytest.mark.asyncio
async def test_bearer_header_is_set_and_base_is_overridable():
    handler, captured = _ok()
    f = _fetcher(handler, api_base="http://localhost:3002/v2/")
    await f.get("https://example.com/a")
    assert captured[0].headers["authorization"] == f"Bearer {SENTINEL}"
    assert str(captured[0].url) == "http://localhost:3002/v2/scrape"


@pytest.mark.asyncio
async def test_works_unauthenticated_without_an_authorization_header():
    """Firecrawl serves keyless callers at a lower rate limit, so no key is
    a degraded mode, not a crash."""
    handler, captured = _ok()
    f = FirecrawlFetcher(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        api_key="",
    )
    assert f.authenticated is False
    page = await f.get("https://example.com/a")
    assert isinstance(page, Page)
    assert "authorization" not in captured[0].headers


# --- mapping the response -------------------------------------------------

@pytest.mark.asyncio
async def test_maps_a_successful_scrape_onto_a_page():
    handler, _ = _ok()
    page = await _fetcher(handler).get("https://example.com/a")
    assert isinstance(page, Page)
    assert page.status == 200 and page.ok
    assert "JSON-LD headline" in page.text
    assert page.content_type == "text/html"
    assert page.fetched_at.tzinfo is timezone.utc
    assert page.elapsed_ms >= 0


@pytest.mark.asyncio
async def test_json_ld_survives_the_round_trip():
    """The real point of rawHtml: rung one of the ladder still works."""
    from crawler.parser import HtmlExtractor

    handler, _ = _ok()
    page = await _fetcher(handler).get("https://example.com/a")
    record = HtmlExtractor().extract(page)
    assert record.fields.get("headline") == "JSON-LD headline"


@pytest.mark.asyncio
async def test_nav_links_survive_so_the_frontier_can_be_fed():
    from crawler.parser import HtmlExtractor

    handler, _ = _ok()
    page = await _fetcher(handler).get("https://example.com/a")
    assert any("/other" in link for link in HtmlExtractor().links(page))


@pytest.mark.asyncio
async def test_target_404_is_a_page_not_a_fetch_error():
    """A 404 from the site is a successful fetch of an error page -- the
    distinction drives retry policy, so it must survive the vendor hop."""
    handler, _ = _ok(_envelope(status=404))
    page = await _fetcher(handler).get("https://example.com/missing")
    assert isinstance(page, Page)
    assert page.status == 404 and not page.ok


@pytest.mark.asyncio
async def test_redirects_are_reported_from_metadata():
    handler, _ = _ok(_envelope(url="https://example.com/final"))
    page = await _fetcher(handler).get("https://example.com/a")
    assert page.final_url == "https://example.com/final"
    assert page.redirect_chain == ("https://example.com/a", "https://example.com/final")


@pytest.mark.asyncio
async def test_a_json_true_status_does_not_become_one():
    """`bool` subclasses `int`; statusCode: true must not read as HTTP 1."""
    handler, _ = _ok({"success": True, "data": {
        "rawHtml": "<html></html>", "metadata": {"statusCode": True}}})
    page = await _fetcher(handler).get("https://example.com/a")
    assert page.status == 200


@pytest.mark.asyncio
async def test_content_type_allowlist_is_still_enforced():
    handler, _ = _ok(_envelope(content_type="application/pdf"))
    cfg = CrawlConfig(allowed_content_types=("text/html",))
    result = await _fetcher(handler, config=cfg).get("https://example.com/a.pdf")
    assert isinstance(result, FetchError) and result.kind == "bad_type"


# --- failures -------------------------------------------------------------

@pytest.mark.asyncio
async def test_out_of_credits_is_its_own_kind_and_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(402, json={"success": False, "error": "Insufficient credits",
                                         "code": "insufficient_credits"})

    result = await _fetcher(handler).get("https://example.com/a")
    assert isinstance(result, FetchError)
    assert result.kind == "credits"
    assert len(calls) == 1, "paying-customer failure must not be retried"
    assert "out of credits" in result.detail


@pytest.mark.asyncio
async def test_rejected_key_is_reported_as_auth():
    def handler(request):
        return httpx.Response(401, json={"success": False, "error": "Unauthorized"})

    result = await _fetcher(handler).get("https://example.com/a")
    assert result.kind == "auth"


@pytest.mark.asyncio
async def test_missing_key_auth_failure_points_at_signup():
    def handler(request):
        return httpx.Response(401, json={"success": False, "error": "Unauthorized"})

    f = FirecrawlFetcher(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), api_key="")
    result = await f.get("https://example.com/a")
    assert "firecrawl.dev" in result.detail


@pytest.mark.asyncio
async def test_rate_limit_is_retried_then_surfaced():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, json={"success": False, "error": "Rate limit exceeded"})

    f = _fetcher(handler, max_retries=3, backoff_base=0.0)
    result = await f.get("https://example.com/a")
    assert isinstance(result, FetchError)
    assert len(calls) == 3
    assert f.stats()["retries"] == 2


@pytest.mark.asyncio
async def test_a_transient_failure_then_success_yields_a_page():
    seq = [httpx.Response(503, json={"success": False, "error": "unresolved"}),
           httpx.Response(200, json=_envelope())]

    def handler(request):
        return seq.pop(0)

    page = await _fetcher(handler, backoff_base=0.0).get("https://example.com/a")
    assert isinstance(page, Page) and page.ok


@pytest.mark.asyncio
async def test_success_false_envelope_is_an_error():
    handler, _ = _ok({"success": False, "error": "could not scrape"})
    result = await _fetcher(handler).get("https://example.com/a")
    assert isinstance(result, FetchError)
    assert "could not scrape" in result.detail


@pytest.mark.asyncio
async def test_missing_rawhtml_is_reported_as_our_bug_not_an_empty_page():
    """An empty Page would read downstream as 'this site has no content'."""
    handler, _ = _ok(_envelope(drop_rawhtml=True))
    result = await _fetcher(handler).get("https://example.com/a")
    assert isinstance(result, FetchError)
    assert result.kind == "bad_type"
    assert "rawHtml" in result.detail


@pytest.mark.asyncio
async def test_non_json_body_is_an_error():
    def handler(request):
        return httpx.Response(200, text="<html>gateway</html>")

    result = await _fetcher(handler).get("https://example.com/a")
    assert isinstance(result, FetchError) and "non-JSON" in result.detail


@pytest.mark.asyncio
async def test_timeout_is_retried_and_classified():
    def handler(request):
        raise httpx.ReadTimeout("too slow", request=request)

    f = _fetcher(handler, max_retries=2, backoff_base=0.0)
    result = await f.get("https://example.com/a")
    assert isinstance(result, FetchError) and result.kind == "timeout"


# --- money ----------------------------------------------------------------

@pytest.mark.asyncio
async def test_credits_are_counted_per_scrape():
    handler, _ = _ok()
    f = _fetcher(handler)
    for i in range(3):
        await f.get(f"https://example.com/{i}")
    assert f.credits_used == 3
    assert f.stats()["credits"] == 3


@pytest.mark.asyncio
async def test_failed_scrapes_are_not_billed_locally():
    def handler(request):
        return httpx.Response(402, json={"success": False, "error": "no credits"})

    f = _fetcher(handler)
    await f.get("https://example.com/a")
    assert f.credits_used == 0


@pytest.mark.asyncio
async def test_the_budget_stops_spending():
    handler, captured = _ok()
    f = _fetcher(handler, max_credits=2)
    results = [await f.get(f"https://example.com/{i}") for i in range(4)]
    assert sum(isinstance(r, Page) for r in results) == 2
    assert f.credits_used == 2
    assert len(captured) == 2, "no request may be sent once the budget is spent"
    assert f.budget_exhausted()
    assert isinstance(results[-1], FetchError) and results[-1].kind == "credits"


# --- the leak guard -------------------------------------------------------

@pytest.mark.asyncio
async def test_api_key_never_appears_anywhere():
    """Drive every failure path and assert the key is in none of the output."""
    bodies = [
        httpx.Response(402, json={"success": False, "error": f"no credits for {SENTINEL}"}),
        httpx.Response(401, json={"success": False, "error": f"bad key {SENTINEL}"}),
        httpx.Response(429, json={"success": False, "error": SENTINEL}),
        httpx.Response(500, text=f"upstream said {SENTINEL}"),
        httpx.Response(200, text=f"not json {SENTINEL}"),
        httpx.Response(200, json={"success": False, "error": SENTINEL}),
        httpx.Response(200, json=_envelope(drop_rawhtml=True)),
    ]
    for response in bodies:
        def handler(request, _r=response):
            return _r

        f = _fetcher(handler, max_retries=1, backoff_base=0.0)
        result = await f.get("https://example.com/a")
        blob = " ".join(str(x) for x in (result, getattr(result, "detail", ""),
                                        repr(result), f.stats()))
        assert SENTINEL not in blob, f"key leaked via {response.status_code}"


# --- the property that makes this swap legitimate -------------------------

@pytest.mark.asyncio
async def test_robots_denied_url_never_reaches_firecrawl(tmp_path):
    """Delegating the fetch must not delegate the permission.

    This is the WSJ guarantee. `crawl.py` evaluates robots.txt and acquires
    the host's token bucket BEFORE calling any fetcher, so a disallowed URL
    must produce zero Firecrawl requests -- no credit spent, no vendor asked
    to do something we would not do ourselves.
    """
    from crawler.crawl import Crawler

    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_envelope())

    class DenyAll:
        async def allowed(self, url: str) -> bool:
            return False

        async def sitemaps_for(self, url: str):
            return []

        async def crawl_delay(self, url: str):
            return None

    from crawler.frontier import InMemoryFrontier
    from crawler.parser import HtmlExtractor

    config = CrawlConfig(
        seeds=("https://wsj.com/articles/x",),
        allowed_hosts=frozenset({"wsj.com"}),
        max_pages=5,
        respect_robots=True,
        min_host_interval=0.0,
        validate_agent=False,
    )
    crawler = Crawler(
        config,
        frontier=InMemoryFrontier(config, in_scope=lambda u: True),
        fetcher=_fetcher(handler),
        extractor=HtmlExtractor(),
        robots=DenyAll(),
    )
    crawler.run_dir = tmp_path / "wsj"
    stats = await crawler.run()

    assert sent == [], "a robots-denied URL must never be sent to Firecrawl"
    assert stats.fetched == 0
    assert stats.robots_denied >= 1
