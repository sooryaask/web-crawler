"""Tests for crawler.connectors.sec. Fixture-driven and strictly OFFLINE.

Every response comes from `tests/fixtures/sec_*.json`, captured once from the
live API and trimmed. The transport is an `httpx.MockTransport`, so the real
client code path runs -- headers, retries, status handling, JSON decoding -- but
no socket is ever opened. If a test needs a response nobody routed, the
transport raises rather than falling through to the network, which is how we
keep "offline" an enforced property rather than an intention.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Callable

import httpx
import pytest

from crawler.connectors.base import Connector, ConnectorResult, Finding
from crawler.connectors.sec import (
    DEFAULT_CONCEPTS,
    SecConnector,
    filing_url,
    pad_cik,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

pytestmark = pytest.mark.asyncio


# --------------------------------------------------------------------------
# Fixture loading + fake transport
# --------------------------------------------------------------------------


def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


TICKERS = load("sec_tickers.json")
SUBMISSIONS = load("sec_submissions_aapl.json")
CONCEPT = load("sec_concept_revenue.json")
CONCEPT_404 = load("sec_concept_missing.json")
FTS = load("sec_fts.json")
FTS_EMPTY = load("sec_fts_empty.json")
FORBIDDEN = load("sec_403.json")


Handler = Callable[[httpx.Request], httpx.Response]


def routes(**overrides: Any) -> Handler:
    """Route SEC URLs to captured fixtures.

    `overrides` replaces one route with either an `httpx.Response`, a callable,
    or an exception instance to raise -- enough to express every failure mode
    the tests need without a second transport implementation.
    """

    table: dict[str, Any] = {
        "tickers": httpx.Response(200, json=TICKERS),
        "submissions": httpx.Response(200, json=SUBMISSIONS),
        "concept": httpx.Response(200, json=CONCEPT),
        "search": httpx.Response(200, json=FTS),
    }
    table.update(overrides)

    def which(url: httpx.URL) -> str:
        path = url.path
        if path.endswith("company_tickers.json"):
            return "tickers"
        if "/submissions/" in path:
            return "submissions"
        if "/companyconcept/" in path:
            return "concept"
        if "search-index" in path:
            return "search"
        return "unrouted"

    def handler(request: httpx.Request) -> httpx.Response:
        key = which(request.url)
        if key == "unrouted":  # pragma: no cover -- a routing bug, not a case
            raise AssertionError(f"test tried to reach an unrouted URL: {request.url}")
        entry = table[key]
        if isinstance(entry, BaseException):
            raise entry
        if callable(entry) and not isinstance(entry, httpx.Response):
            return entry(request)
        return entry

    return handler


def conn(handler: Handler | None = None, **kw: Any) -> SecConnector:
    """A connector wired to a mock transport, with throttling and backoff off.

    `rate=0` disables the throttle: the real 10 req/s ceiling would make the
    retry tests sleep for no reason, and the throttle has its own test.
    """
    kw.setdefault("rate", 0)
    kw.setdefault("backoff_base", 0.0)
    return SecConnector(transport=httpx.MockTransport(handler or routes()), **kw)


def resp404() -> httpx.Response:
    """The real 404 for an untagged concept.

    Worth noting what came back: SEC serves these JSON routes off S3, so a
    missing concept answers with an *XML* ``NoSuchKey`` document, not JSON.
    A connector that assumed "404 implies a JSON error body" would blow up
    decoding it, which is why the status is checked before the body is parsed.
    """
    return httpx.Response(
        404, text=CONCEPT_404["body"], headers={"content-type": "application/xml"}
    )


def resp403() -> httpx.Response:
    return httpx.Response(
        403, text=FORBIDDEN["body"], headers={"content-type": "text/html"}
    )


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------


async def test_satisfies_connector_protocol() -> None:
    c = conn()
    try:
        assert isinstance(c, Connector)
        assert c.source.key == "sec_edgar"
        assert c.source.authority.value == "primary_filing"
        assert c.source.authority.is_primary
    finally:
        await c.aclose()


async def test_declarative_user_agent_is_sent_and_is_not_a_browser() -> None:
    """The whole reason this connector exists in this shape (see module doc)."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("user-agent", ""))
        assert request.headers.get("accept-encoding") == "gzip, deflate"
        return httpx.Response(200, json=SUBMISSIONS)

    c = conn(handler)
    try:
        await c.company("320193")
    finally:
        await c.aclose()
    assert seen, "no request was made"
    ua = seen[0]
    assert "learning-crawler" in ua
    for browser in ("Mozilla", "Chrome", "Safari", "AppleWebKit", "Gecko"):
        assert browser not in ua, f"browser-spoofed UA leaked into SEC request: {ua!r}"


# --------------------------------------------------------------------------
# CIK padding and resolution
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (320193, "0000320193"),
        ("320193", "0000320193"),
        ("0000320193", "0000320193"),
        (1, "0000000001"),
        ("CIK0000320193", "0000320193"),
        (1045810, "0001045810"),
    ],
)
async def test_pad_cik(raw: Any, expected: str) -> None:
    assert pad_cik(raw) == expected
    assert len(pad_cik(raw)) == 10


async def test_pad_cik_rejects_non_numeric() -> None:
    with pytest.raises(ValueError):
        pad_cik("not-a-cik")


@pytest.mark.parametrize(
    ("probe", "cik"),
    [
        ("AAPL", 320193),      # exact ticker
        ("aapl", 320193),      # case-insensitive ticker
        ("AaPl", 320193),      # mixed case
        ("Apple Inc.", 320193),  # exact title
        ("apple inc.", 320193),  # case-insensitive title
        ("Apple", 320193),     # title substring
        ("nvidia", 1045810),   # title substring, differently-cased source title
        ("320193", 320193),    # literal CIK
        ("0000320193", 320193),
        ("CIK0000320193", 320193),
    ],
)
async def test_resolve_cik(probe: str, cik: int) -> None:
    c = conn()
    try:
        got, _title = await c.resolve_cik(probe)
    finally:
        await c.aclose()
    assert got == cik


async def test_resolve_prefers_ticker_over_title_substring() -> None:
    """A ticker must win outright, or 'V' resolves to whatever company name
    happens to contain the letter v."""
    c = conn()
    try:
        cik, title = await c.resolve_cik("V")
    finally:
        await c.aclose()
    assert title.upper().startswith("VISA")
    assert cik == 1403161


async def test_ticker_map_is_fetched_once_and_cached() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return routes()(request)

    c = conn(handler)
    try:
        await c.resolve_cik("AAPL")
        await c.resolve_cik("MSFT")
        await c.resolve_cik("NVDA")
    finally:
        await c.aclose()
    assert sum("company_tickers" in p for p in calls) == 1


async def test_unresolvable_name_is_ok_false_with_a_clear_reason() -> None:
    c = conn()
    try:
        res = await c.company("Definitely Not A Public Company Ltd")
    finally:
        await c.aclose()
    assert res.ok is False
    assert res.count == 0
    assert "could not resolve" in res.reason
    assert "Definitely Not A Public Company Ltd" in res.reason
    assert "ticker" in res.reason.lower()


async def test_unresolvable_name_fails_financials_too() -> None:
    c = conn()
    try:
        res = await c.financials("No Such Company At All")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "could not resolve" in res.reason


# --------------------------------------------------------------------------
# Permalink construction -- the exact strings
# --------------------------------------------------------------------------


async def test_filing_url_exact_string() -> None:
    assert (
        filing_url(320193, "0000320193-26-000026", "aapl-20260926.htm")
        == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm"
    )


async def test_filing_url_strips_dashes_and_unpads_cik() -> None:
    """Padded CIK in, unpadded CIK out: the Archives path uses the integer."""
    assert (
        filing_url("0000320193", "0000320193-26-000026", "aapl-20260926.htm")
        == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm"
    )
    assert "0000320193-26-000026" not in filing_url(
        320193, "0000320193-26-000026", "x.htm"
    )


async def test_filing_url_with_xsl_rendered_segment() -> None:
    assert (
        filing_url(1387361, "0001225208-14-007432", "doc4.xml", xsl="xslF345X03")
        == "https://www.sec.gov/Archives/edgar/data/1387361/000122520814007432/xslF345X03/doc4.xml"
    )


async def test_company_findings_use_the_human_permalink_not_the_endpoint() -> None:
    c = conn()
    try:
        res = await c.company("AAPL", forms=["10-K"], limit=1)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == 1
    f = res.findings[0]
    assert (
        f.url
        == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm"
    )
    assert f.url.startswith("https://www.sec.gov/Archives/edgar/data/")
    assert "data.sec.gov" not in f.url
    assert ".json" not in f.url
    assert f.raw_endpoint == "https://data.sec.gov/submissions/CIK0000320193.json"
    assert f.fields["accession"] == "0000320193-26-000026"
    assert f.fields["form"] == "10-K"
    assert f.authority.value == "primary_filing"
    assert f.is_primary


async def test_company_filters_forms_and_respects_limit() -> None:
    c = conn()
    try:
        res = await c.company("Apple", forms=("10-Q",), limit=2)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert 0 < res.count <= 2
    assert {f.fields["form"] for f in res.findings} == {"10-Q"}


async def test_company_unknown_form_is_ok_with_zero_findings() -> None:
    """An empty result is a successful answer, not an error."""
    c = conn()
    try:
        res = await c.company("AAPL", forms=("S-1",))
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 0
    assert "no filings matched" in res.reason


async def test_company_newest_first_and_metadata_present() -> None:
    c = conn()
    try:
        res = await c.company("AAPL", limit=5)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    dates = [f.published for f in res.findings if f.published]
    assert dates == sorted(dates, reverse=True)
    assert all(f.source_key == "sec_edgar" for f in res.findings)
    assert all(f.fields["company"] == "Apple Inc." for f in res.findings)


async def test_company_survives_short_parallel_arrays() -> None:
    """SEC's filings.recent is a column store; a short column must not crash."""
    mangled = json.loads(json.dumps(SUBMISSIONS))
    rec = mangled["filings"]["recent"]
    rec["primaryDocument"] = rec["primaryDocument"][:2]
    rec["reportDate"] = []
    c = conn(routes(submissions=httpx.Response(200, json=mangled)))
    try:
        res = await c.company("320193", limit=6)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == 6
    # Entries past the short column fall back to the filing index page, which
    # is still a page a human can open.
    assert res.findings[-1].url.endswith("-index.htm")


# --------------------------------------------------------------------------
# Full-text search
# --------------------------------------------------------------------------


async def test_search_parses_hits_and_builds_permalinks() -> None:
    c = conn()
    try:
        res = await c.search("supply chain resilience", limit=5)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == 5
    for f in res.findings:
        assert f.url.startswith("https://www.sec.gov/Archives/edgar/data/")
        assert f.fields["accession"]
        assert f.fields["primary_document"]
        assert f.fields["match"] == "full_text_search"
        assert "efts.sec.gov" in f.raw_endpoint
    first = res.findings[0]
    expected = filing_url(
        FTS["hits"]["hits"][0]["_source"]["ciks"][0],
        FTS["hits"]["hits"][0]["_source"]["adsh"],
        FTS["hits"]["hits"][0]["_id"].split(":", 1)[1],
        xsl=FTS["hits"]["hits"][0]["_source"].get("xsl"),
    )
    assert first.url == expected


async def test_search_passes_forms_and_date_range_through() -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json=FTS)

    c = conn(handler)
    try:
        await c.search("inflation", forms=("10-K", "8-K"), since="2026-01-01", until="2026-06-30")
    finally:
        await c.aclose()
    q = seen[0].params
    assert q["q"] == "inflation"
    assert q["forms"] == "10-K,8-K"
    assert q["dateRange"] == "custom"
    assert q["startdt"] == "2026-01-01"
    assert q["enddt"] == "2026-06-30"


async def test_search_empty_hits_is_ok_with_zero_findings() -> None:
    c = conn(routes(search=httpx.Response(200, json=FTS_EMPTY)))
    try:
        res = await c.search("zzqqxx no such phrase anywhere in edgar")
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 0
    assert "no matches" in res.reason


async def test_search_empty_query_short_circuits_without_a_request() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(str(request.url))
        return httpx.Response(200, json=FTS)

    c = conn(handler)
    try:
        res = await c.search("   ")
    finally:
        await c.aclose()
    assert res.ok is True and res.count == 0
    assert calls == []


async def test_search_skips_hits_missing_an_accession() -> None:
    broken = json.loads(json.dumps(FTS))
    broken["hits"]["hits"][0]["_source"].pop("adsh")
    broken["hits"]["hits"][1]["_source"]["ciks"] = []
    c = conn(routes(search=httpx.Response(200, json=broken)))
    try:
        res = await c.search("supply chain resilience", limit=50)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == len(broken["hits"]["hits"]) - 2


# --------------------------------------------------------------------------
# XBRL
# --------------------------------------------------------------------------


async def test_financials_parses_datapoints_into_fields() -> None:
    c = conn()
    try:
        res = await c.financials(
            "AAPL",
            concepts=("RevenueFromContractWithCustomerExcludingAssessedTax",),
            per_concept=3,
        )
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == 3
    f = res.findings[0]
    assert f.fields["concept"] == "RevenueFromContractWithCustomerExcludingAssessedTax"
    assert f.fields["unit"] == "USD"
    assert isinstance(f.fields["value"], (int, float))
    assert f.fields["period_end"]
    assert f.fields["form"]
    assert f.fields["taxonomy"] == "us-gaap"
    assert f.url.startswith("https://www.sec.gov/Archives/edgar/data/")
    assert "companyconcept" in f.raw_endpoint


async def test_financials_sorts_newest_period_first() -> None:
    c = conn()
    try:
        res = await c.financials(
            "AAPL", concepts=("RevenueFromContractWithCustomerExcludingAssessedTax",),
            per_concept=8,
        )
    finally:
        await c.aclose()
    ends = [f.fields["period_end"] for f in res.findings]
    assert ends == sorted(ends, reverse=True)


async def test_financials_handles_multiple_units() -> None:
    """A concept can report under several units at once; all must come through."""
    multi = json.loads(json.dumps(CONCEPT))
    usd = multi["units"]["USD"]
    multi["units"] = {
        "USD": usd[:2],
        "shares": [dict(p, val=1_000 + i) for i, p in enumerate(usd[:3])],
        "USD/shares": [dict(usd[0], val=1.5)],
    }
    c = conn(routes(concept=httpx.Response(200, json=multi)))
    try:
        res = await c.financials("AAPL", concepts=("NetIncomeLoss",), per_concept=10)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert {f.fields["unit"] for f in res.findings} == {"USD", "shares", "USD/shares"}
    assert res.count == 6


async def test_financials_missing_concept_is_reported_not_raised() -> None:
    c = conn(routes(concept=resp404()))
    try:
        res = await c.financials("AAPL", concepts=("NotAConceptAtAll",))
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 0
    assert "not tagged by this filer" in res.reason
    assert "NotAConceptAtAll" in res.reason


async def test_financials_mixes_found_and_missing_concepts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/companyconcept/" in request.url.path:
            if "Assets" in request.url.path:
                return resp404()
            return httpx.Response(200, json=CONCEPT)
        return routes()(request)

    c = conn(handler)
    try:
        res = await c.financials("AAPL", concepts=("NetIncomeLoss", "Assets"), per_concept=2)
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 2
    assert "Assets" in res.reason


async def test_financials_empty_units_is_ok_with_zero_findings() -> None:
    empty = json.loads(json.dumps(CONCEPT))
    empty["units"] = {}
    c = conn(routes(concept=httpx.Response(200, json=empty)))
    try:
        res = await c.financials("AAPL", concepts=("Assets",))
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 0


async def test_financials_empty_unit_list_is_ok_with_zero_findings() -> None:
    empty = json.loads(json.dumps(CONCEPT))
    empty["units"] = {"USD": []}
    c = conn(routes(concept=httpx.Response(200, json=empty)))
    try:
        res = await c.financials("AAPL", concepts=("Assets",))
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 0


async def test_financials_datapoint_outside_recent_window_cites_index_page() -> None:
    """Old accessions are not in filings.recent, so there is no document name --
    the citation degrades to the filing index page rather than to a bad URL."""
    old = json.loads(json.dumps(CONCEPT))
    old["units"] = {"USD": [dict(old["units"]["USD"][0], accn="0000320193-99-000001")]}
    c = conn(routes(concept=httpx.Response(200, json=old)))
    try:
        res = await c.financials("AAPL", concepts=("Assets",))
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.findings[0].url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019399000001/"
        "0000320193-99-000001-index.htm"
    )


async def test_default_concepts_includes_the_post_asc606_revenue_tag() -> None:
    assert "RevenueFromContractWithCustomerExcludingAssessedTax" in DEFAULT_CONCEPTS


# --------------------------------------------------------------------------
# Failure modes -- none of these may raise
# --------------------------------------------------------------------------


async def test_403_reason_names_the_user_agent_requirement() -> None:
    """The trap: a bare 'HTTP 403' here sends the reader off to spoof a browser,
    which is exactly wrong. The reason string has to teach."""
    c = conn(routes(submissions=resp403(), tickers=resp403(), concept=resp403(), search=resp403()))
    try:
        res = await c.company("320193")
    finally:
        await c.aclose()
    assert res.ok is False
    assert res.count == 0
    low = res.reason.lower()
    assert "403" in res.reason
    assert "user-agent" in low
    assert "crawler_contact" in low
    assert "contact" in low
    assert "learning-crawler" in res.reason  # what we actually sent


@pytest.mark.parametrize("method", ["search", "company", "financials"])
async def test_403_never_raises_from_any_entry_point(method: str) -> None:
    c = conn(routes(submissions=resp403(), tickers=resp403(), concept=resp403(), search=resp403()))
    try:
        res: ConnectorResult = await getattr(c, method)("AAPL")
    finally:
        await c.aclose()
    assert isinstance(res, ConnectorResult)
    assert res.ok is False
    assert "403" in res.reason


async def test_403_during_financials_stops_and_explains() -> None:
    c = conn(routes(concept=resp403()))
    try:
        res = await c.financials("AAPL", concepts=("Assets", "Liabilities"))
    finally:
        await c.aclose()
    assert res.ok is False
    assert "user-agent" in res.reason.lower()


@pytest.mark.parametrize(
    "body",
    [
        '{"filings": {"recent": {"form": ["10-K"',   # truncated
        "<html><body>maintenance</body></html>",      # HTML instead of JSON
        "",                                            # empty body
        "null",                                        # valid JSON, wrong type
    ],
)
async def test_malformed_json_is_ok_false_never_an_exception(body: str) -> None:
    c = conn(routes(submissions=httpx.Response(200, text=body,
                                               headers={"content-type": "application/json"})))
    try:
        res = await c.company("320193")
    finally:
        await c.aclose()
    assert isinstance(res, ConnectorResult)
    assert res.ok is False
    assert res.reason
    assert "malformed JSON" in res.reason or "unexpected payload type" in res.reason


async def test_malformed_search_json_is_ok_false() -> None:
    c = conn(routes(search=httpx.Response(200, text='{"hits": {"hits": [',
                                          headers={"content-type": "application/json"})))
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "malformed JSON" in res.reason


async def test_timeout_is_ok_false() -> None:
    c = conn(routes(submissions=httpx.ReadTimeout("read timed out")))
    try:
        res = await c.company("320193")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "timeout" in res.reason.lower()


async def test_connect_error_is_ok_false() -> None:
    c = conn(routes(search=httpx.ConnectError("name resolution failed")))
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "transport error" in res.reason


async def test_429_is_retried_then_reported() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/submissions/" in request.url.path:
            attempts.append(1)
            return httpx.Response(429, text="slow down")
        return routes()(request)

    c = conn(handler, max_retries=2)
    try:
        res = await c.company("320193")
    finally:
        await c.aclose()
    assert len(attempts) == 3, "expected the initial attempt plus 2 retries"
    assert res.ok is False
    assert "429" in res.reason


async def test_500_then_success_recovers() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "/submissions/" in request.url.path:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503, text="unavailable")
            return httpx.Response(200, json=SUBMISSIONS)
        return routes()(request)

    c = conn(handler, max_retries=2)
    try:
        res = await c.company("320193", limit=1)
    finally:
        await c.aclose()
    assert res.ok is True, res.reason
    assert res.count == 1
    assert calls["n"] == 2


async def test_submissions_404_is_ok_false_with_the_url() -> None:
    c = conn(routes(submissions=httpx.Response(404, text="not found")))
    try:
        res = await c.company("9999999")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "404" in res.reason
    assert "CIK0009999999" in res.reason


async def test_financials_degrades_when_submissions_is_unavailable() -> None:
    """Losing the document-name map must not fail the financials call."""
    def handler(request: httpx.Request) -> httpx.Response:
        if "/submissions/" in request.url.path:
            return httpx.Response(500, text="boom")
        return routes()(request)

    c = conn(handler, max_retries=0)
    try:
        res = await c.financials("AAPL", concepts=("Assets",), per_concept=2)
    finally:
        await c.aclose()
    assert res.ok is True, res.reason
    assert res.count == 2
    assert all(f.url.endswith("-index.htm") for f in res.findings)


async def test_results_carry_request_accounting() -> None:
    c = conn()
    try:
        res = await c.company("AAPL", limit=1)
    finally:
        await c.aclose()
    assert res.requests_made == 2  # ticker map + submissions
    assert res.elapsed_s >= 0.0


# --------------------------------------------------------------------------
# Throttle
# --------------------------------------------------------------------------


async def test_throttle_spaces_requests_to_the_configured_rate() -> None:
    """SEC publishes a 10 req/s ceiling, so 4 requests at 50/s must take >= 60ms.

    Rate is set high enough that the test stays fast while still proving the
    gap is real rather than asserting on the 10/s production value.
    """
    import time as _time

    from crawler.connectors.sec import _Throttle

    t = _Throttle(rate=50.0)
    start = _time.monotonic()
    for _ in range(4):
        await t.acquire()
    assert _time.monotonic() - start >= 0.055


async def test_throttle_is_concurrency_safe() -> None:
    """Without the lock, N coroutines read the same deadline and all fire now."""
    import asyncio as _asyncio
    import time as _time

    from crawler.connectors.sec import _Throttle

    t = _Throttle(rate=100.0)
    start = _time.monotonic()
    await _asyncio.gather(*(t.acquire() for _ in range(6)))
    assert _time.monotonic() - start >= 0.045


async def test_throttle_disabled_at_rate_zero() -> None:
    from crawler.connectors.sec import _Throttle

    t = _Throttle(rate=0)
    await t.acquire()
    await t.acquire()  # must not hang


async def test_production_default_rate_is_within_secs_limit() -> None:
    c = SecConnector(transport=httpx.MockTransport(routes()))
    try:
        assert c._throttle._interval >= 0.1  # <= 10 req/s
    finally:
        await c.aclose()


async def test_findings_are_findings() -> None:
    c = conn()
    try:
        res = await c.search("supply chain resilience", limit=2)
    finally:
        await c.aclose()
    assert all(isinstance(f, Finding) for f in res.findings)
    assert all(f.retrieved_at.tzinfo is not None for f in res.findings)
