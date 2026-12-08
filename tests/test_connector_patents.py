"""Tests for the Google Patents connector (the CRAWL route).

Offline and deterministic. The one piece of live data is a real capture of
``https://patents.google.com/patent/US11000000B2/en`` taken on 2026-12-07
(HTTP 200, 217,712 bytes) and stored at
``tests/fixtures/patents_us11000000b2.html``; the real ``robots.txt`` from the
same host is at ``tests/fixtures/patents_robots.txt``. Both are read from disk,
and `crawler.robots.Robots` is driven through its injectable `fetch=` hook, so
no test opens a socket.

Two things get the most attention:

* **Which extraction path won.** Parsing is asserted against the real page, and
  the per-field provenance in `PatentRecord.extraction` is asserted too -- so if
  Google drops a meta tag and the DOM silently takes over (or vice versa), a
  test says which one moved rather than just "the title is still non-empty".
* **Robots is consulted before fetching, not after.** A disallowed path must
  return `ok=False` with the content transport never having been called.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest

from crawler.connectors.base import Connector, ConnectorResult
from crawler.connectors.patents import (
    GooglePatentsConnector,
    normalize_number,
    parse_patent_html,
)
from crawler.robots import Robots
from crawler.sources import Authority, BY_KEY

FIXTURES = Path(__file__).parent / "fixtures"
PATENT_FIXTURE = FIXTURES / "patents_us11000000b2.html"
ROBOTS_FIXTURE = FIXTURES / "patents_robots.txt"

PATENT_URL = "https://patents.google.com/patent/US11000000B2/en"


# --------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def patent_html() -> str:
    """The captured live page. 217KB, read once per module."""
    return PATENT_FIXTURE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def real_robots() -> str:
    """The real robots.txt from patents.google.com, captured 2026-12-07."""
    return ROBOTS_FIXTURE.read_text(encoding="utf-8")


def robots_with(body: str, *, status: int = 200) -> Robots:
    """A `Robots` whose fetch is faked, so it never touches the network."""

    async def fetch(_url: str) -> tuple[int, str]:
        return status, body

    return Robots(fetch=fetch)


class Recorder:
    """Fake content transport. Records every request it is asked to make."""

    def __init__(self, handler: Callable[[httpx.Request], tuple[int, str]]) -> None:
        self._handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = self._handler(request)
        content_type = (
            "application/json" if body.lstrip().startswith(("{", "["))
            else "text/html; charset=utf-8"
        )
        return httpx.Response(
            status, content=body.encode("utf-8"), headers={"Content-Type": content_type}
        )

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def count(self) -> int:
        return len(self.requests)


def serving(body: str, *, status: int = 200) -> Recorder:
    return Recorder(lambda _r: (status, body))


class FakeClock:
    """A clock whose `sleep` advances it, so rate limiting costs no real time."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def build(
    rec: Recorder, *, robots_body: str | None = None, clock: FakeClock | None = None
) -> GooglePatentsConnector:
    """A connector wired entirely to fakes."""
    clock = clock or FakeClock()
    body = "User-agent: *\nAllow: /\n" if robots_body is None else robots_body
    return GooglePatentsConnector(
        transport=rec.transport,
        robots=robots_with(body),
        clock=clock,
        sleep=clock.sleep,
    )


# --------------------------------------------------------------------------
# 1. Parsing the real captured page
# --------------------------------------------------------------------------


def test_parses_the_real_captured_page(patent_html: str) -> None:
    """Title, assignee and dates all come out non-empty from the live capture."""
    rec = parse_patent_html(patent_html, requested="US11000000B2")

    assert rec.title
    assert rec.title.startswith("Repositioning wires and methods")
    # The `<h1>` prefixes the number; the title must not carry it.
    assert not rec.title.startswith("US11000000")

    assert rec.assignee
    assert rec.assignee == "4C Medical Technologies Inc"

    # At least one date, and in fact all three, non-empty and ISO-shaped.
    assert rec.filing_date == "2019-09-12"
    assert rec.priority_date == "2018-09-14"
    assert rec.publication_date == "2021-05-11"
    assert rec.grant_date == "2021-05-11"
    assert len([d for d in (rec.filing_date, rec.priority_date, rec.grant_date) if d]) >= 1

    assert rec.number == "US11000000B2"
    assert rec.inventors == ["Jason S. Diedering", "Saravana B. Kumar"]
    assert rec.abstract.startswith("The invention provides methods, devices and systems")
    assert len(rec.abstract) > 500
    assert "Abstract" not in rec.abstract[:20]

    assert rec.claims_count == 11
    assert len(rec.cpc) == 17
    assert "A61F2/2427" in rec.cpc
    assert all("/" in code for code in rec.cpc), "hierarchy prefixes must be dropped"

    assert rec.application_number == "US:16/568,903"
    assert rec.pdf_url.startswith("https://patentimages.storage.googleapis.com/")


def test_which_extraction_path_won(patent_html: str) -> None:
    """Assert the provenance of each field, not merely that it is populated.

    The live page carries **no JSON-LD at all**, meta carries the free text, and
    the DOM's microdata carries everything that meta cannot disambiguate. This
    test pins that division so a layout change is reported as a *moved field*
    rather than discovered as wrong output.
    """
    rec = parse_patent_html(patent_html, requested="US11000000B2")

    # JSON-LD contributed nothing -- there is none on the page.
    assert "_json_ld" not in rec.extraction
    assert not any(v.startswith("json-ld") for v in rec.extraction.values())
    assert rec.carrier == "meta+dom"

    # meta won the free text and the application identifiers.
    assert rec.extraction["title"] == "meta:DC.title"
    assert rec.extraction["abstract"] == "meta:DC.description"
    assert rec.extraction["application_number"] == "meta:citation_patent_application_number"
    assert rec.extraction["pdf_url"] == "meta:citation_pdf_url"

    # The DOM won everything meta conflates or truncates.
    assert rec.extraction["number"] == 'dom:dd[itemprop="publicationNumber"]'
    assert rec.extraction["assignee"] == 'dom:[itemprop="assigneeCurrent"]'
    assert rec.extraction["inventors"] == 'dom:[itemprop="inventor"]'
    assert rec.extraction["filing_date"] == 'dom:time[itemprop="filingDate"][datetime]'
    assert rec.extraction["priority_date"] == 'dom:time[itemprop="priorityDate"][datetime]'
    assert rec.extraction["publication_date"] == 'dom:time[itemprop="publicationDate"][datetime]'
    assert rec.extraction["cpc"] == 'dom:[itemprop="Code"]'
    assert rec.extraction["claims_count"] == "dom:div.claim[num]"


def test_the_live_page_really_has_no_json_ld(patent_html: str) -> None:
    """The claim above, asserted against the bytes rather than taken on trust."""
    assert "application/ld+json" not in patent_html


def test_meta_publication_number_lacks_the_kind_code(patent_html: str) -> None:
    """Why the DOM wins the number.

    `citation_patent_number` reads `US:11000000` -- colon-separated and with the
    kind code stripped -- so it cannot round-trip into a patent URL. Also pins
    that `citation_patent_publication_number` (a plausible-looking name) does
    not exist on the page at all.
    """
    assert 'content="US:11000000"' in patent_html
    assert "citation_patent_number" in patent_html
    assert "citation_patent_publication_number" not in patent_html

    rec = parse_patent_html(patent_html, requested="US11000000B2")
    assert rec.number == "US11000000B2", "the kind code must survive"


def test_dates_are_taken_from_the_header_not_the_cited_tables(patent_html: str) -> None:
    """The page repeats `itemprop="publicationDate"` ~94 times for *other*
    patents; only the header's node carries a `datetime` attribute."""
    assert patent_html.count('itemprop="publicationDate"') > 50
    rec = parse_patent_html(patent_html, requested="US11000000B2")
    # 2021-05-11 is this patent's grant date; the repeats include 2024 and 2026.
    assert rec.publication_date == "2021-05-11"


def test_assignee_is_the_current_one_not_a_cited_patents(patent_html: str) -> None:
    """`assigneeOriginal` appears 72 times including cited patents' assignees;
    `assigneeCurrent` appears exactly once."""
    assert patent_html.count('itemprop="assigneeOriginal"') > 20
    rec = parse_patent_html(patent_html, requested="US11000000B2")
    assert rec.assignee == "4C Medical Technologies Inc"
    assert "Regents" not in rec.assignee


def test_claims_count_ignores_wrappers_and_continuations(patent_html: str) -> None:
    """`div.claim[num]` is the only reliable signal.

    `.claim` gives 12 (the set is wrapped in another `.claim`) and `.claim-text`
    gives 20 (claims span several paragraphs). The real answer is 11.
    """
    rec = parse_patent_html(patent_html, requested="US11000000B2")
    assert rec.claims_count == 11


# --------------------------------------------------------------------------
# 2. Parser robustness
# --------------------------------------------------------------------------


def test_parser_falls_back_to_the_dom_when_meta_is_absent() -> None:
    """If Google drops the meta tags, the DOM path must take over *and say so*."""
    html = """
    <html><head><title>US9999999B1 - A thing</title></head><body>
      <h1 itemprop="pageTitle">US9999999B1 - A gadget for testing</h1>
      <dd itemprop="publicationNumber">US9999999B1</dd>
      <section itemprop="abstract"><div>Abstract</div>
        <div>A gadget that does a thing.</div></section>
      <dd itemprop="assigneeCurrent">Example Industries Ltd</dd>
      <dd itemprop="inventor">Ada Lovelace</dd>
      <time itemprop="filingDate" datetime="2020-01-02">2020-01-02</time>
      <time itemprop="publicationDate" datetime="2022-03-04">2022-03-04</time>
      <span itemprop="Code">H04L9/32</span>
      <div class="claims"><div class="claim" num="00001">
        <div class="claim-text">1. A gadget.</div></div></div>
    </body></html>
    """
    rec = parse_patent_html(html, requested="US9999999B1")

    assert rec.title == "A gadget for testing"
    assert rec.extraction["title"].startswith("dom:")
    assert rec.assignee == "Example Industries Ltd"
    assert rec.inventors == ["Ada Lovelace"]
    assert rec.filing_date == "2020-01-02"
    assert rec.grant_date == "2022-03-04"
    assert rec.cpc == ["H04L9/32"]
    assert rec.claims_count == 1
    assert rec.abstract == "A gadget that does a thing."
    assert rec.carrier == "dom"


def test_parser_prefers_json_ld_when_it_exists() -> None:
    """JSON-LD is checked first, so it wins *if* Google ever adds it.

    Nothing on today's pages exercises this, which is exactly why it is worth a
    test: the branch is otherwise dead code nobody would notice breaking.
    """
    payload = {
        "@context": "https://schema.org",
        "@type": "Patent",
        "publicationNumber": "US8888888B2",
        "name": "A structured-data gadget",
        "abstract": "Described in JSON-LD.",
        "assignee": {"name": "LD Corp"},
    }
    html = f"""
    <html><head>
      <meta name="DC.title" content="A meta gadget"/>
      <meta name="DC.description" content="Described in meta."/>
      <script type="application/ld+json">{json.dumps(payload)}</script>
    </head><body>
      <dd itemprop="assigneeCurrent">DOM Corp</dd>
    </body></html>
    """
    rec = parse_patent_html(html, requested="US8888888B2")

    assert rec.title == "A structured-data gadget"
    assert rec.extraction["title"] == "json-ld:name"
    assert rec.abstract == "Described in JSON-LD."
    assert rec.extraction["abstract"] == "json-ld:abstract"
    assert "json-ld" in rec.carrier
    # Assignee still prefers the DOM, which is unambiguous there.
    assert rec.assignee == "DOM Corp"


def test_parser_drops_the_assignee_from_dc_contributor_fallback() -> None:
    """`DC.contributor` mixes inventors and the assignee under one tag name.

    Reporting a company as a person is worse than reporting no inventors, so the
    fallback removes whatever matches the assignee.
    """
    html = """
    <html><head>
      <meta name="DC.title" content="A thing"/>
      <meta name="DC.contributor" content="Jane Smith"/>
      <meta name="DC.contributor" content="John Doe"/>
      <meta name="DC.contributor" content="Acme Holdings Inc"/>
    </head><body>
      <dd itemprop="assigneeCurrent">Acme Holdings Inc</dd>
    </body></html>
    """
    rec = parse_patent_html(html, requested="US1B2")
    assert rec.inventors == ["Jane Smith", "John Doe"]
    assert "Acme Holdings Inc" not in rec.inventors
    assert rec.extraction["inventors"] == "meta:DC.contributor"


def test_parser_survives_malformed_json_ld() -> None:
    html = """
    <html><head>
      <script type="application/ld+json">{ not valid json </script>
      <meta name="DC.title" content="Still fine"/>
    </head><body></body></html>
    """
    rec = parse_patent_html(html, requested="US1B2")
    assert rec.title == "Still fine"
    assert rec.extraction["title"] == "meta:DC.title"


@pytest.mark.parametrize(
    "html",
    [
        pytest.param("", id="empty"),
        pytest.param("<html></html>", id="bare"),
        pytest.param("not html at all", id="not-html"),
        pytest.param("<html><body><h1></h1></body></html>", id="empty-h1"),
    ],
)
def test_parser_never_raises_on_degenerate_input(html: str) -> None:
    rec = parse_patent_html(html, requested="US1B2")
    assert rec.claims_count == 0
    assert rec.carrier in ("none", "arg")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("US11000000B2", "US11000000B2"),
        ("us11000000b2", "US11000000B2"),
        ("us 11000000 b2", "US11000000B2"),
        ("US:11000000", "US11000000"),
        ("  ep3621546a1  ", "EP3621546A1"),
        ("", ""),
    ],
)
def test_normalize_number(raw: str, expected: str) -> None:
    """Google's meta tags use `US:11000000` and its URLs use `US11000000B2`."""
    assert normalize_number(raw) == expected


# --------------------------------------------------------------------------
# 3. patent(): fetching, with robots honoured first
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_patent_fetches_and_returns_a_finding(
    patent_html: str, real_robots: str
) -> None:
    """End to end against the real page and the real robots.txt."""
    rec = serving(patent_html)
    conn = build(rec, robots_body=real_robots)
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert isinstance(result, ConnectorResult)
    assert result.ok is True
    assert result.count == 1

    finding = result.findings[0]
    assert finding.url == PATENT_URL
    assert finding.source_key == "google_patents"
    assert finding.authority is Authority.PRIMARY_IP
    assert finding.is_primary is True
    assert finding.title.startswith("Repositioning wires")
    assert finding.published == "2021-05-11"
    assert finding.summary

    assert finding.fields["number"] == "US11000000B2"
    assert finding.fields["assignee"] == "4C Medical Technologies Inc"
    assert finding.fields["filing_date"] == "2019-09-12"
    assert finding.fields["claims_count"] == 11
    assert finding.fields["extraction_carrier"] == "meta+dom"
    assert finding.fields["extraction"]["assignee"] == 'dom:[itemprop="assigneeCurrent"]'

    assert "meta+dom" in result.reason
    assert rec.count == 1
    assert rec.requests[0].url.path == "/patent/US11000000B2/en"


@pytest.mark.asyncio
async def test_patent_identifies_itself_honestly(
    patent_html: str, real_robots: str
) -> None:
    """The UA is the project's declarative one -- never a spoofed browser."""
    rec = serving(patent_html)
    conn = build(rec, robots_body=real_robots)
    try:
        await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    ua = rec.requests[0].headers["User-Agent"]
    assert ua.startswith("learning-crawler/")
    assert "Mozilla" not in ua
    assert "Chrome" not in ua


def test_patent_url_is_the_human_openable_page() -> None:
    """The crawl target and the citable permalink are the same URL here."""
    assert GooglePatentsConnector.patent_url("US11000000B2") == PATENT_URL
    assert GooglePatentsConnector.patent_url("us 11000000 b2") == PATENT_URL
    assert GooglePatentsConnector.patent_url("EP3621546A1", lang="de") == (
        "https://patents.google.com/patent/EP3621546A1/de"
    )


@pytest.mark.asyncio
async def test_robots_disallowed_patent_path_returns_ok_false_without_fetching(
    patent_html: str,
) -> None:
    """The headline robots test: refuse *before* the request, not after.

    Asking afterwards is not respecting robots.txt, it is apologising. So the
    assertion that matters is `rec.count == 0`.
    """
    rec = serving(patent_html)
    conn = build(rec, robots_body="User-agent: *\nDisallow: /\n")
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert result.findings == []
    assert "robots" in result.reason.lower()
    assert PATENT_URL in result.reason
    assert rec.count == 0, "a disallowed URL must never be requested"


@pytest.mark.asyncio
async def test_robots_disallowing_only_the_patent_prefix_is_honoured(
    patent_html: str,
) -> None:
    """A targeted `Disallow: /patent/` is enough; we do not look for loopholes."""
    rec = serving(patent_html)
    conn = build(rec, robots_body="User-agent: *\nAllow: /\nDisallow: /patent/\n")
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert rec.count == 0


@pytest.mark.asyncio
async def test_real_robots_allows_patent_paths(real_robots: str) -> None:
    """Pin what the captured robots.txt actually permits.

    ``Disallow: /*`` with ``Allow: /patent/`` resolves to *allowed* under
    longest-match-wins, which is the entire reason this connector exists.
    """
    robots = robots_with(real_robots)
    assert await robots.allowed(PATENT_URL) is True
    assert await robots.allowed("https://patents.google.com/patent/EP3621546A1/en") is True
    assert await robots.allowed("https://patents.google.com/sitemap/") is True
    assert await robots.allowed("https://patents.google.com/") is True
    assert await robots.allowed("https://patents.google.com/advanced") is True


@pytest.mark.asyncio
async def test_real_robots_disallows_the_xhr_and_query_paths(real_robots: str) -> None:
    """The measured finding that decides `search()`.

    No `Allow` covers `/xhr/`, and `Allow: /$` is `$`-anchored so a query string
    takes `/?q=...` outside it. Both are therefore disallowed.
    """
    robots = robots_with(real_robots)
    assert await robots.allowed("https://patents.google.com/xhr/query?url=q%3Dx") is False
    assert await robots.allowed("https://patents.google.com/xhr/result") is False
    assert await robots.allowed("https://patents.google.com/?q=quantum") is False


@pytest.mark.asyncio
async def test_patent_rejects_a_number_that_cannot_be_one(patent_html: str) -> None:
    """Validate before spending a request on an obvious mistake."""
    rec = serving(patent_html)
    conn = build(rec)
    try:
        for bad in ("", "   ", "12345678", "not a patent!"):
            result = await conn.patent(bad)
            assert result.ok is False
            assert result.reason
    finally:
        await conn.aclose()
    assert rec.count == 0


@pytest.mark.parametrize("status", [403, 404, 429, 500, 503])
@pytest.mark.asyncio
async def test_patent_http_errors_degrade_to_ok_false(status: int) -> None:
    rec = serving("<html>error</html>", status=status)
    conn = build(rec)
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert isinstance(result, ConnectorResult)
    assert result.ok is False
    assert result.findings == []
    assert str(status) in result.reason


@pytest.mark.asyncio
async def test_patent_transport_failure_degrades_to_ok_false() -> None:
    def explode(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    rec = Recorder(lambda _r: (200, ""))
    clock = FakeClock()
    conn = GooglePatentsConnector(
        transport=httpx.MockTransport(explode),
        robots=robots_with("User-agent: *\nAllow: /\n"),
        clock=clock,
        sleep=clock.sleep,
    )
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert "ConnectTimeout" in result.reason


@pytest.mark.asyncio
async def test_patent_empty_body_degrades_to_ok_false() -> None:
    rec = serving("")
    conn = build(rec)
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()
    assert result.ok is False
    assert "empty" in result.reason.lower()


@pytest.mark.asyncio
async def test_patent_unrecognisable_page_degrades_to_ok_false() -> None:
    """A page that parses to nothing means the layout changed -- say so, loudly,
    rather than emitting a `Finding` with an empty title."""
    rec = serving("<html><body><div>nothing useful here</div></body></html>")
    conn = build(rec)
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert "layout" in result.reason.lower() or "parsed" in result.reason.lower()


@pytest.mark.asyncio
async def test_patent_429_is_retried(patent_html: str) -> None:
    """Two retries, then the real page on the third attempt."""
    state = {"n": 0}

    def handler(_request: httpx.Request) -> tuple[int, str]:
        state["n"] += 1
        if state["n"] < 3:
            return 429, "slow down"
        return 200, patent_html

    rec = Recorder(handler)
    conn = build(rec)
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert result.ok is True
    assert rec.count == 3


# --------------------------------------------------------------------------
# 4. Rate limiting
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_requests_are_spaced_at_least_one_second_apart(
    patent_html: str,
) -> None:
    """robots.txt advertises no `Crawl-delay`, and "unstated" is not "unlimited".

    The registry says 1.0s for this host, so consecutive fetches must wait.
    """
    rec = serving(patent_html)
    clock = FakeClock()
    conn = build(rec, clock=clock)
    try:
        for number in ("US11000000B2", "US11000001B2", "US11000002B2"):
            result = await conn.patent(number)
            assert result.ok is True
    finally:
        await conn.aclose()

    assert rec.count == 3
    # First fetch is immediate; each later one waits out the interval.
    assert len(clock.slept) == 2
    assert all(s >= 1.0 for s in clock.slept), clock.slept
    assert clock.now >= 2.0


@pytest.mark.asyncio
async def test_no_delay_before_the_very_first_request(patent_html: str) -> None:
    rec = serving(patent_html)
    clock = FakeClock()
    conn = build(rec, clock=clock)
    try:
        await conn.patent("US11000000B2")
    finally:
        await conn.aclose()
    assert clock.slept == []


# --------------------------------------------------------------------------
# 5. search(): robots forbids the only route that carries results
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_returns_ok_false_because_robots_disallows_xhr(
    real_robots: str,
) -> None:
    """The honest answer, against the real robots.txt.

    Results are client-rendered and only `/xhr/query` carries them, which robots
    disallows -- so `search()` refuses and names the routes that do work. It must
    not fetch, and it must not invent results.
    """
    rec = serving("{}")
    conn = build(rec, robots_body=real_robots)
    try:
        result = await conn.search("prosthetic heart valve", assignee="4C Medical")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert result.findings == []
    assert rec.count == 0, "the disallowed XHR endpoint must never be requested"

    reason = result.reason
    assert "robots" in reason.lower()
    assert "/xhr/query" in reason
    assert "BigQuery" in reason
    assert "patents-public-data" in reason
    assert "EpoOpsConnector" in reason
    # And it points out that patent() is unaffected.
    assert "patent()" in reason


@pytest.mark.asyncio
async def test_search_still_refuses_for_every_filter_combination(
    real_robots: str,
) -> None:
    rec = serving("{}")
    conn = build(rec, robots_body=real_robots)
    try:
        for kwargs in (
            {"assignee": "IBM"},
            {"country": "US"},
            {"after": "priority:20200101"},
            {"assignee": "IBM", "country": "US", "after": "priority:20200101"},
            {},
        ):
            result = await conn.search("quantum", **kwargs)
            assert result.ok is False
            assert "BigQuery" in result.reason
    finally:
        await conn.aclose()
    assert rec.count == 0


@pytest.mark.asyncio
async def test_search_with_no_query_at_all_is_rejected(real_robots: str) -> None:
    rec = serving("{}")
    conn = build(rec, robots_body=real_robots)
    try:
        result = await conn.search("")
    finally:
        await conn.aclose()
    assert result.ok is False
    assert rec.count == 0


def test_build_query_composes_google_patents_grammar() -> None:
    assert GooglePatentsConnector.build_query("quantum") == "quantum"
    assert GooglePatentsConnector.build_query(
        "quantum", assignee="IBM", country="US", after="priority:20200101"
    ) == "quantum,assignee=IBM,country=US,after=priority:20200101"
    assert GooglePatentsConnector.build_query("", assignee="IBM") == "assignee=IBM"


def test_xhr_url_double_encodes_the_query_as_the_site_does() -> None:
    """The real query is nested inside a `url` parameter, hence the encoding."""
    assert GooglePatentsConnector.xhr_url("quantum,assignee=IBM") == (
        "https://patents.google.com/xhr/query?url=q%3Dquantum%2Cassignee%3DIBM"
    )


@pytest.mark.asyncio
async def test_search_uses_the_xhr_route_only_if_robots_starts_allowing_it() -> None:
    """The gated branch, exercised with a **synthetic** payload.

    Robots forbids fetching the real endpoint, so its response shape was never
    observed and this payload is invented. The test therefore proves only that
    the gate opens and the parser is wired up -- it is *not* evidence that
    Google Patents search works. See `GooglePatentsConnector.search`.
    """
    synthetic = {
        "results": {
            "cluster": [
                {
                    "result": [
                        {
                            "patent": {
                                "publication_number": "US11000000B2",
                                "title": "Repositioning <b>wires</b>",
                                "snippet": "A <b>valve</b> thing.",
                                "assignee": "4C Medical Technologies Inc",
                                "inventor": "Jason S. Diedering",
                                "filing_date": "2019-09-12",
                                "grant_date": "2021-05-11",
                            }
                        }
                    ]
                }
            ]
        }
    }
    rec = serving(json.dumps(synthetic))
    conn = build(rec, robots_body="User-agent: *\nAllow: /\n")
    try:
        result = await conn.search("valve", limit=5)
    finally:
        await conn.aclose()

    assert result.ok is True
    assert result.count == 1
    finding = result.findings[0]
    # Even by this route the citation is the human-openable patent page.
    assert finding.url == PATENT_URL
    assert finding.title == "Repositioning wires", "markup must be stripped"
    assert finding.summary == "A valve thing."
    assert finding.fields["extraction_carrier"] == "xhr-json"
    assert "unverified" in finding.fields["extraction"]["_route"]
    assert rec.count == 1


@pytest.mark.asyncio
async def test_search_reports_honestly_if_the_permitted_xhr_route_fails() -> None:
    """Robots permits it but the endpoint misbehaves: still no invented data."""
    for body, status in (("not json", 200), ("{}", 200), ("", 500)):
        rec = serving(body, status=status)
        conn = build(rec, robots_body="User-agent: *\nAllow: /\n")
        try:
            result = await conn.search("valve")
        finally:
            await conn.aclose()

        assert result.ok is False
        assert result.findings == []
        assert "BigQuery" in result.reason or "EpoOpsConnector" in result.reason


@pytest.mark.asyncio
async def test_search_ignores_unrecognisable_xhr_shapes() -> None:
    """A wrong guess at the shape must yield zero findings, never fabrications."""
    for payload in ({"results": {"cluster": [{"result": [{"nope": 1}]}]}},
                    {"results": {"cluster": "not a list"}},
                    {"results": []},
                    [1, 2, 3]):
        rec = serving(json.dumps(payload))
        conn = build(rec, robots_body="User-agent: *\nAllow: /\n")
        try:
            result = await conn.search("valve")
        finally:
            await conn.aclose()
        assert result.ok is False
        assert result.findings == []


# --------------------------------------------------------------------------
# 6. Contract conformance
# --------------------------------------------------------------------------


def test_satisfies_the_connector_protocol() -> None:
    conn = GooglePatentsConnector()
    assert isinstance(conn, Connector)
    assert conn.source is BY_KEY["google_patents"]


def test_needs_no_credential() -> None:
    """This is the CRAWL route: nothing to configure, nothing to leak."""
    source = BY_KEY["google_patents"]
    assert source.usable_now is True
    assert source.needs_key is False
    assert source.env_key == ""


@pytest.mark.asyncio
async def test_aclose_is_idempotent() -> None:
    rec = serving("")
    conn = build(rec)
    await conn.aclose()
    await conn.aclose()


@pytest.mark.asyncio
async def test_a_broken_robots_policy_fails_closed(patent_html: str) -> None:
    """If we cannot learn the rules, we do not fetch."""

    class Exploding:
        async def allowed(self, _url: str) -> bool:
            raise RuntimeError("robots backend is down")

        async def aclose(self) -> None:
            return None

    rec = serving(patent_html)
    clock = FakeClock()
    conn = GooglePatentsConnector(
        transport=rec.transport,
        robots=Exploding(),  # type: ignore[arg-type]
        clock=clock,
        sleep=clock.sleep,
    )
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert rec.count == 0


@pytest.mark.asyncio
async def test_robots_unreachable_fails_closed(patent_html: str) -> None:
    """A 5xx on robots.txt means "unreachable" -> deny, per RFC 9309."""
    rec = serving(patent_html)
    clock = FakeClock()
    conn = GooglePatentsConnector(
        transport=rec.transport,
        robots=robots_with("", status=503),
        clock=clock,
        sleep=clock.sleep,
    )
    try:
        result = await conn.patent("US11000000B2")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert rec.count == 0
