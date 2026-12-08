"""Google Patents connector -- the CRAWL route, no credential required.

Google Patents is the rare case where crawling is both permitted and genuinely
productive: ``/patent/`` is explicitly allowed in robots.txt and the server
ships the full bibliographic record, abstract, claims and description in the
initial HTML. Measured against ``US11000000B2`` on 2026-12-07: HTTP 200,
217,712 bytes of HTML, 71,074 characters of extractable body text.

The search side is the opposite story, and :meth:`GooglePatentsConnector.search`
documents it honestly rather than pretending otherwise. See that method.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Final, Iterable
from urllib.parse import quote, urlencode

# selectolax 1.0 removed the Modest backend; lexbor is the only engine now.
from selectolax.lexbor import LexborHTMLParser as HTMLParser

from crawler.contracts import USER_AGENT
from crawler.robots import Robots
from crawler.sources import Source
from crawler.connectors.base import ConnectorResult, Finding

# `HttpConnectorBase` carries the timeout/retry/aclose behaviour shared with the
# keyed connectors; `_Reply` is its flattened response type. See that class for
# why the shared base lives in a module named `keyed`.
from crawler.connectors.keyed import HttpConnectorBase, _Reply

__all__ = ["GooglePatentsConnector", "PatentRecord", "parse_patent_html"]


PATENT_BASE: Final[str] = "https://patents.google.com/patent"
XHR_QUERY: Final[str] = "https://patents.google.com/xhr/query"
MIN_INTERVAL: Final[float] = 1.0
"""Floor of one second between requests. robots.txt advertises no
``Crawl-delay`` for this host, and "no stated delay" is not "go as fast as you
like" -- `sources.google_patents.crawl_delay` is 1.0 and this honours it."""

_NUMBER_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z]{2}[A-Z0-9/.\-]{1,30}$")
_CLAIM_LEAD_RE: Final[re.Pattern[str]] = re.compile(r"^\s*(\d{1,4})\s*\.")


# --------------------------------------------------------------------------
# Parsed record
# --------------------------------------------------------------------------


@dataclass(slots=True)
class PatentRecord:
    """Everything we pull out of one patent page, plus how we got it.

    `extraction` maps each field to the path that supplied it (``meta:DC.title``,
    ``dom:itemprop=assigneeCurrent``, ...) and `carrier` summarises it. That is
    not decoration: when Google changes the page, the first useful question is
    which path stopped producing, and a record that cannot answer it forces a
    bisect against a 217KB fixture.
    """

    number: str = ""
    title: str = ""
    abstract: str = ""
    assignee: str = ""
    inventors: list[str] = field(default_factory=list)
    filing_date: str = ""
    priority_date: str = ""
    grant_date: str = ""
    publication_date: str = ""
    cpc: list[str] = field(default_factory=list)
    claims_count: int = 0
    application_number: str = ""
    pdf_url: str = ""
    extraction: dict[str, str] = field(default_factory=dict)

    @property
    def carrier(self) -> str:
        """Which extraction families actually contributed: e.g. ``meta+dom``."""
        fams = {v.split(":", 1)[0] for v in self.extraction.values() if v}
        return "+".join(n for n in ("json-ld", "meta", "dom") if n in fams) or "none"


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def _meta_index(tree: HTMLParser) -> dict[str, list[str]]:
    """All `<meta>` content keyed by `name`/`property`, order preserved.

    Values are lists because this page repeats keys: `DC.date` appears once per
    date and `DC.contributor` once per person *and* once for the assignee.
    Collapsing to a single value would silently pick one and hide the rest.
    """
    out: dict[str, list[str]] = {}
    for node in tree.css("meta"):
        attrs = node.attributes
        key = attrs.get("name") or attrs.get("property") or ""
        if not key:
            continue
        out.setdefault(key, []).append((attrs.get("content") or "").strip())
    return out


def _first_meta(index: dict[str, list[str]], *keys: str) -> tuple[str, str]:
    """First non-empty value across `keys`, with the key that supplied it."""
    for k in keys:
        for v in index.get(k, ()):
            if v:
                return v, f"meta:{k}"
    return "", ""


def _node_text(node: Any) -> str:
    if node is None:
        return ""
    return re.sub(r"\s+", " ", node.text(separator=" ", strip=True) or "").strip()


def _first_dom(tree: HTMLParser, *selectors: str) -> tuple[str, str]:
    for sel in selectors:
        node = tree.css_first(sel)
        text = _node_text(node)
        if text:
            return text, f"dom:{sel}"
    return "", ""


def _first_dated(tree: HTMLParser, itemprop: str) -> tuple[str, str]:
    """The authoritative date for `itemprop`.

    A patent page carries ~90 nodes with ``itemprop="publicationDate"``, because
    the cited-documents, similar-documents and legal-events tables reuse the same
    microdata names for *other* patents. Only the header block's nodes carry a
    real ``datetime`` attribute, and the first of those in document order is the
    one describing *this* patent. Taking any matching node -- or the last -- gets
    you a neighbour's date, which is the sort of error that reads as plausible
    forever.
    """
    for node in tree.css(f'time[itemprop="{itemprop}"][datetime]'):
        value = (node.attributes.get("datetime") or "").strip()
        if value:
            return value, f'dom:time[itemprop="{itemprop}"][datetime]'
    node = tree.css_first(f'[itemprop="{itemprop}"]')
    text = _node_text(node)
    return (text, f'dom:[itemprop="{itemprop}"]') if text else ("", "")


def _dedupe(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(v for v in values if v))


def _strip_number_prefix(title: str, number: str) -> str:
    """`<h1>` reads "US11000000B2 - Repositioning wires..."; drop the prefix."""
    cleaned = title.strip()
    if number and cleaned.upper().startswith(number.upper()):
        cleaned = cleaned[len(number):].lstrip(" -–—\t")
    return cleaned.strip()


def normalize_number(raw: str) -> str:
    """`"us 11000000 b2"` / `"US:11000000"` -> `"US11000000B2"` / `"US11000000"`.

    Google Patents' own meta tags use a colon (`US:11000000`) while its URLs use
    none, so normalising in one place keeps that detail out of four call sites.
    """
    return re.sub(r"[\s:]+", "", (raw or "")).upper()


def parse_patent_html(html: str, *, requested: str = "") -> PatentRecord:
    """Extract a :class:`PatentRecord` from a Google Patents page.

    **Which path actually carries the data** -- verified against a live capture
    of ``US11000000B2`` (2026-12-07, 217,712 bytes, in
    ``tests/fixtures/patents_us11000000b2.html``):

    * **JSON-LD carries nothing. There is none.** The page contains zero
      ``<script type="application/ld+json">`` elements. It is checked for first
      anyway, because it is the cheapest and most stable path *if* Google ever
      adds it -- but on today's page it never wins, and any claim that this
      connector reads JSON-LD would be false.
    * **`<meta>` wins for the free text and the application identifiers**:
      `DC.title` (title), `DC.description` (the complete 868-character abstract
      -- not a truncated summary; it matches the DOM abstract exactly),
      `citation_patent_application_number` (`US:16/568,903`) and
      `citation_pdf_url`.

      Note the name: it is `citation_patent_number`, **not**
      `citation_patent_publication_number`, which does not exist on the page.
      It is also the *worse* source for the publication number, because it
      reads `US:11000000` with the kind code stripped, so the DOM's
      ``dd[itemprop="publicationNumber"]`` (`US11000000B2`) is preferred.
    * **`<meta>` loses for people and dates, so the DOM wins those.** `DC.date`
      appears twice with no label (`2019-09-12`, `2021-05-11`) so filing cannot
      be told from grant, and `DC.contributor` appears three times covering two
      inventors *and* the assignee under one tag name. The DOM's microdata
      separates them: ``[itemprop="assigneeCurrent"]`` (exactly one node, vs 72
      ``assigneeOriginal`` nodes that include cited patents' assignees),
      ``[itemprop="inventor"]`` (exactly two) and the first
      ``time[itemprop=...][datetime]`` per name for each date.
    * **DOM only** for CPC codes (``[itemprop="Code"]``, 17 unique full codes)
      and the claim count (``div.claim[num]`` = 11; note `.claim-text` gives 20
      because claims span multiple paragraphs, and `.claim` gives 12 because the
      set is wrapped in another `.claim`).

    So the honest summary for this page is **meta+dom**, with meta providing
    title/abstract/numbers and the DOM providing assignee, inventors, labelled
    dates, classifications and claims. Every field records its own source in
    `PatentRecord.extraction`.
    """
    tree = HTMLParser(html)
    rec = PatentRecord()
    metas = _meta_index(tree)

    # ---- JSON-LD first, as the cheapest structured path if it exists ----
    ld = _json_ld_patent(tree)
    if ld:
        rec.extraction["_json_ld"] = "json-ld:present"

    def take(field_name: str, *candidates: tuple[str, str]) -> str:
        """First non-empty candidate, recording which path supplied it."""
        for value, how in candidates:
            if value:
                rec.extraction[field_name] = how
                return value
        return ""

    # number -- DOM first: `dd[itemprop="publicationNumber"]` carries the kind
    # code ("US11000000B2") while `citation_patent_number` drops it
    # ("US:11000000"). The `dd` qualifier matters: the bare itemprop matches 95
    # nodes, the rest belonging to cited and similar documents.
    meta_num, meta_num_how = _first_meta(metas, "citation_patent_number")
    dom_num, dom_num_how = _first_dom(tree, 'dd[itemprop="publicationNumber"]')
    rec.number = normalize_number(
        take(
            "number",
            (_ld_str(ld, "publicationNumber"), "json-ld:publicationNumber"),
            (dom_num, dom_num_how),
            (meta_num, meta_num_how),
            (requested, "arg:requested"),
        )
    )

    # title
    meta_title, meta_title_how = _first_meta(metas, "DC.title", "og:title")
    h1_title, h1_how = _first_dom(tree, 'h1[itemprop="pageTitle"]', "h1")
    raw_title = take(
        "title",
        (_ld_str(ld, "name") or _ld_str(ld, "headline"), "json-ld:name"),
        (meta_title, meta_title_how),
        (h1_title, h1_how),
    )
    rec.title = _strip_number_prefix(
        re.sub(r"\s+", " ", raw_title).strip(), rec.number or normalize_number(requested)
    )

    # abstract
    meta_abs, meta_abs_how = _first_meta(metas, "DC.description", "description")
    dom_abs, dom_abs_how = _first_dom(tree, '[itemprop="abstract"]', "abstract", ".abstract")
    rec.abstract = re.sub(
        r"\s+", " ",
        take(
            "abstract",
            (_ld_str(ld, "abstract") or _ld_str(ld, "description"), "json-ld:abstract"),
            (meta_abs, meta_abs_how),
            (dom_abs, dom_abs_how),
        ),
    ).strip()
    # The DOM node includes its own "Abstract" heading; meta does not.
    rec.abstract = re.sub(r"^Abstract\s+", "", rec.abstract)

    # assignee -- DOM first on purpose: see the docstring on DC.contributor.
    dom_assignee, dom_assignee_how = _first_dom(
        tree, '[itemprop="assigneeCurrent"]', '[itemprop="assigneeOriginal"]',
        '[itemprop="assigneeSearch"]',
    )
    rec.assignee = take(
        "assignee",
        (dom_assignee, dom_assignee_how),
        (_ld_str(ld, "assignee"), "json-ld:assignee"),
    )

    # inventors
    inventors = _dedupe(_node_text(n) for n in tree.css('[itemprop="inventor"]'))
    if inventors:
        rec.extraction["inventors"] = 'dom:[itemprop="inventor"]'
    else:
        # DC.contributor mixes inventors and the assignee; drop the assignee
        # entry rather than reporting a company as a person.
        contributors = [c for c in metas.get("DC.contributor", []) if c]
        inventors = _dedupe(c for c in contributors if c != rec.assignee)
        if inventors:
            rec.extraction["inventors"] = "meta:DC.contributor"
    rec.inventors = inventors

    # dates
    for attr, itemprop in (
        ("filing_date", "filingDate"),
        ("priority_date", "priorityDate"),
        ("publication_date", "publicationDate"),
    ):
        value, how = _first_dated(tree, itemprop)
        if value:
            rec.extraction[attr] = how
        setattr(rec, attr, value)
    # For a granted patent (kind code B*) the publication date *is* the grant
    # date; Google Patents exposes no separate `grantDate` itemprop.
    grant, grant_how = _first_dated(tree, "grantDate")
    if grant:
        rec.grant_date, rec.extraction["grant_date"] = grant, grant_how
    elif rec.publication_date and re.search(r"B\d?$", rec.number or ""):
        rec.grant_date = rec.publication_date
        rec.extraction["grant_date"] = rec.extraction.get("publication_date", "") + " (kind=B)"
    else:
        rec.grant_date = rec.publication_date
        if rec.publication_date:
            rec.extraction["grant_date"] = rec.extraction.get("publication_date", "")

    # CPC: [itemprop="Code"] holds the hierarchy too ("A", "A61", "A61F"); only
    # the subclass-and-below codes contain a slash and are worth recording.
    codes = _dedupe(
        t for t in (_node_text(n) for n in tree.css('[itemprop="Code"]')) if "/" in t
    )
    if codes:
        rec.extraction["cpc"] = 'dom:[itemprop="Code"]'
    rec.cpc = codes

    # claims
    numbered = tree.css("div.claim[num]")
    if numbered:
        rec.claims_count = len(numbered)
        rec.extraction["claims_count"] = "dom:div.claim[num]"
    else:
        leads = {
            int(m.group(1))
            for m in (
                _CLAIM_LEAD_RE.match(_node_text(n)) for n in tree.css(".claim-text, .claim")
            )
            if m
        }
        rec.claims_count = len(leads)
        if leads:
            rec.extraction["claims_count"] = "dom:.claim-text leading number"

    app, app_how = _first_meta(metas, "citation_patent_application_number")
    if app:
        rec.application_number, rec.extraction["application_number"] = app, app_how
    pdf, pdf_how = _first_meta(metas, "citation_pdf_url")
    if pdf:
        rec.pdf_url, rec.extraction["pdf_url"] = pdf, pdf_how
    return rec


def _json_ld_patent(tree: HTMLParser) -> dict[str, Any]:
    """Any JSON-LD object on the page that could describe a patent.

    Returns `{}` on today's pages -- there is no JSON-LD at all. Kept because
    checking costs one CSS query and the alternative is discovering the change
    through wrong output.
    """
    import json

    for node in tree.css('script[type="application/ld+json"]'):
        raw = node.text() or ""
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except ValueError:
            continue
        for obj in payload if isinstance(payload, list) else [payload]:
            if not isinstance(obj, dict):
                continue
            graph = obj.get("@graph")
            for cand in (graph if isinstance(graph, list) else [obj]):
                if isinstance(cand, dict) and (
                    "patent" in str(cand.get("@type", "")).lower()
                    or cand.get("publicationNumber")
                ):
                    return cand
    return {}


def _ld_str(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key) if obj else None
    if isinstance(value, dict):
        value = value.get("name") or value.get("@id")
    if isinstance(value, list):
        value = value[0] if value else None
        if isinstance(value, dict):
            value = value.get("name")
    return str(value).strip() if value not in (None, "") else ""


# --------------------------------------------------------------------------
# The connector
# --------------------------------------------------------------------------


class GooglePatentsConnector(HttpConnectorBase):
    """Fetch and parse Google Patents pages, honouring robots.txt and 1 req/s.

    Needs no credential: this is `Access.CRAWL`, and robots.txt explicitly
    allows ``/patent/``.

    Robots is consulted through `crawler.robots.Robots` **before every fetch**,
    including the first, and a disallowed path returns `ok=False` without a
    request going out. That ordering is the point -- asking afterwards is not
    respecting robots, it is apologising.
    """

    source_key = "google_patents"

    def __init__(
        self,
        *,
        robots: Robots | None = None,
        min_interval: float = MIN_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
        **kw: Any,
    ) -> None:
        kw.setdefault("user_agent", USER_AGENT)
        super().__init__(**kw)
        # Default Robots shares nothing with our client: it owns its own, so a
        # robots fetch cannot be mistaken for a content fetch by the rate gate.
        self._robots = robots if robots is not None else Robots()
        self._min_interval = max(0.0, float(min_interval))
        self._clock = clock
        self._last_request: float | None = None

    # ---- politeness ------------------------------------------------------

    async def _rate_gate(self) -> None:
        """Hold until at least `min_interval` has passed since the last fetch."""
        if self._min_interval <= 0:
            return
        now = self._clock()
        if self._last_request is not None:
            wait = self._min_interval - (now - self._last_request)
            if wait > 0:
                await self._sleep(wait)
        self._last_request = self._clock()

    async def _robots_allows(self, url: str) -> tuple[bool, str]:
        """`(allowed, reason)`. A robots failure is a refusal, never an exception."""
        try:
            allowed = await self._robots.allowed(url)
        except Exception as exc:  # pragma: no cover - Robots already fails closed
            return False, f"could not evaluate robots.txt for {url}: {type(exc).__name__}"
        if allowed:
            return True, ""
        return False, (
            f"robots.txt at patents.google.com disallows {url} for our user agent, "
            f"so it was not fetched"
        )

    async def _fetch(self, url: str) -> _Reply:
        await self._rate_gate()
        return await self._get(url, headers={"Accept": "text/html,application/xhtml+xml"})

    async def aclose(self) -> None:
        await super().aclose()
        if self._robots is not None:
            try:
                await self._robots.aclose()
            except Exception:  # pragma: no cover - defensive
                pass

    # ---- patent() --------------------------------------------------------

    @staticmethod
    def patent_url(number: str, *, lang: str = "en") -> str:
        """The human-openable page, which is also exactly what we fetch."""
        return f"{PATENT_BASE}/{quote(normalize_number(number), safe='')}/{lang}"

    async def patent(self, number: str, *, lang: str = "en") -> ConnectorResult:
        """Fetch one patent and parse its bibliographic record.

        `Finding.url` is the page itself -- unusually, the crawl target and the
        citable permalink are the same URL here, so a reader can open precisely
        what we parsed.
        """
        start, n0 = time.monotonic(), self._requests
        num = normalize_number(number)
        if not num:
            return self._fail("no patent number given")
        if not _NUMBER_RE.match(num):
            return self._fail(
                f"{number!r} does not look like a patent publication number "
                f"(expected a country prefix, e.g. US11000000B2)"
            )

        url = self.patent_url(num, lang=lang)
        allowed, why = await self._robots_allows(url)
        if not allowed:
            return self._fail(why, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)

        reply = await self._fetch(url)
        if not reply.ok:
            return self._fail(self._http_reason(reply, f"Google Patents page for {num}"),
                              requests=self._requests - n0,
                              elapsed=time.monotonic() - start)
        if not reply.text.strip():
            return self._fail(f"Google Patents returned an empty body for {num}",
                              requests=self._requests - n0,
                              elapsed=time.monotonic() - start)

        try:
            rec = parse_patent_html(reply.text, requested=num)
        except Exception as exc:
            # Parsing a 217KB third-party page must not take the run down.
            return self._fail(
                f"could not parse the Google Patents page for {num}: {type(exc).__name__}: {exc}",
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )
        if not (rec.title or rec.abstract):
            return self._fail(
                f"Google Patents page for {num} parsed to no title and no abstract "
                f"-- the page layout has probably changed",
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )

        finding = Finding(
            source_key=self.source.key,
            authority=self.source.authority,
            url=url,
            title=rec.title or rec.number or num,
            published=rec.grant_date or rec.publication_date or None,
            summary=rec.abstract,
            body=rec.abstract,
            fields={
                "number": rec.number or num,
                "assignee": rec.assignee,
                "inventors": rec.inventors,
                "filing_date": rec.filing_date,
                "priority_date": rec.priority_date,
                "grant_date": rec.grant_date,
                "publication_date": rec.publication_date,
                "cpc": rec.cpc,
                "claims_count": rec.claims_count,
                "application_number": rec.application_number,
                "pdf_url": rec.pdf_url,
                "extraction": dict(rec.extraction),
                "extraction_carrier": rec.carrier,
            },
            raw_endpoint=url,
        )
        return self._ok(
            [finding],
            reason=f"parsed {rec.number or num} via {rec.carrier}",
            requests=self._requests - n0,
            elapsed=time.monotonic() - start,
        )

    # ---- search() --------------------------------------------------------

    @staticmethod
    def xhr_url(query: str) -> str:
        """Google Patents' internal results endpoint, for the robots check.

        The site calls `/xhr/query?url=q%3D<terms>` -- the real query is
        double-encoded inside a `url` parameter, which is why this is built here
        rather than inline.
        """
        return f"{XHR_QUERY}?{urlencode({'url': f'q={query}'})}"

    @staticmethod
    def build_query(
        query: str,
        *,
        assignee: str | None = None,
        country: str | None = None,
        after: str | None = None,
    ) -> str:
        """Compose Google Patents' search grammar (`q=...,assignee=...`)."""
        parts = [query.strip()] if query and query.strip() else []
        if assignee:
            parts.append(f"assignee={assignee}")
        if country:
            parts.append(f"country={country}")
        if after:
            parts.append(f"after={after}")
        return ",".join(parts)

    async def search(
        self,
        query: str,
        *,
        assignee: str | None = None,
        country: str | None = None,
        after: str | None = None,
        limit: int = 25,
        **kw: Any,
    ) -> ConnectorResult:
        """Search -- **not available by this route, and this says so.**

        Google Patents' results page is client-rendered: the HTML at
        ``/?q=...`` contains no results, only the app shell. The data arrives
        from an internal XHR endpoint, ``/xhr/query?url=q%3D...``.

        **Measured on 2026-12-07.** ``https://patents.google.com/robots.txt``
        reads, in full::

            User-agent: *
            Disallow: /*
            Allow: /$
            Allow: /advanced$
            Allow: /patent/
            Allow: /sitemap/

        Evaluated with `crawler.robots.Robots` (longest-match-wins, so
        ``Allow: /patent/`` beats ``Disallow: /*``), that resolves to:

        * ``/patent/US11000000B2/en`` -> **allowed**, which is why
          :meth:`patent` works.
        * ``/xhr/query?url=q%3D...`` -> **disallowed**. No `Allow` covers it.
        * ``/?q=...`` -> **disallowed** too: ``Allow: /$`` is `$`-anchored and
          the query string makes the match path ``/?q=...``.

        So the XHR endpoint was **never fetched** -- not once, not to probe it.
        Checking whether it "returns usable JSON" would have meant requesting a
        path robots forbids, and `connectors.base` rule 1 is that we do not
        defeat a block. Whether it would have worked is therefore unknown and
        deliberately left that way.

        The route is still implemented below, gated on a live robots check, so
        that it starts working by itself if Google ever allows the path. That
        branch has **never run against the live endpoint** and its response
        shape is inferred, not verified -- it is covered only by a synthetic
        payload in the tests. Do not read its presence as evidence that search
        works.

        Working alternatives, in preference order:

        1. **BigQuery** -- `patents-public-data.patents.publications` is
           Google's own sanctioned bulk route, supports assignee-by-location
           and date filters, and needs a GCP project rather than a scrape.
        2. **EPO OPS** -- `crawler.connectors.keyed.EpoOpsConnector` searches
           CQL over the same families; free tier, and `pa="..."` covers
           assignee-by-location.
        3. **`/sitemap/`** -- robots-allowed, for enumeration rather than query.

        :meth:`patent` is unaffected: once a number is known from any of those,
        the full record is one allowed fetch away.
        """
        start, n0 = time.monotonic(), self._requests
        composed = self.build_query(query, assignee=assignee, country=country, after=after)
        if not composed:
            return self._fail("no query given")

        url = self.xhr_url(composed)
        allowed, _why = await self._robots_allows(url)
        if not allowed:
            return self._fail(
                "Google Patents search is not available over the crawl route: results are "
                "client-rendered, and robots.txt disallows the /xhr/query endpoint that "
                "carries them (it allows only /$, /advanced$, /patent/ and /sitemap/), so "
                "it was not fetched. Use BigQuery "
                "(patents-public-data.patents.publications) for assignee/date search, or "
                "EpoOpsConnector for CQL search over the same families; patent() still "
                "works for any known publication number.",
                requests=self._requests - n0,
                elapsed=time.monotonic() - start,
            )

        # --- Unverified branch: reachable only if robots starts allowing it. ---
        reply = await self._fetch(url)
        if not reply.ok:
            return self._fail(
                self._http_reason(reply, "Google Patents XHR search")
                + " -- robots now permits /xhr/query but the request failed; "
                  "use BigQuery (patents-public-data.patents.publications) or "
                  "EpoOpsConnector instead",
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )
        payload, bad = self._parse_json(reply, "Google Patents XHR search")
        if bad:
            return self._fail(
                bad + " -- the XHR response shape is undocumented; prefer BigQuery "
                      "or EpoOpsConnector for search",
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )

        findings = _parse_xhr_results(payload, self.source, limit=max(1, int(limit)))
        if not findings:
            return self._fail(
                "Google Patents XHR search returned JSON with no recognisable results; "
                "the endpoint is undocumented and its shape may have changed. Prefer "
                "BigQuery (patents-public-data.patents.publications) or EpoOpsConnector.",
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )
        return self._ok(
            findings,
            reason=f"{len(findings)} results via the /xhr/query route "
                   f"(robots permitted it at request time)",
            requests=self._requests - n0,
            elapsed=time.monotonic() - start,
        )


def _parse_xhr_results(payload: Any, source: Source, *, limit: int) -> list[Finding]:
    """Best-effort read of the XHR search envelope.

    **Inferred, not verified** -- robots forbids fetching the endpoint, so no
    real response was ever seen (see :meth:`GooglePatentsConnector.search`).
    Written to walk `results.cluster[].result[].patent` and to give up quietly
    on anything else, so a wrong guess yields zero findings and an honest
    `ok=False` rather than invented data.
    """
    if not isinstance(payload, dict):
        return []
    results = payload.get("results")
    if not isinstance(results, dict):
        return []
    findings: list[Finding] = []
    clusters = results.get("cluster")
    for cluster in clusters if isinstance(clusters, list) else []:
        if not isinstance(cluster, dict):
            continue
        for item in cluster.get("result") or []:
            if not isinstance(item, dict):
                continue
            patent = item.get("patent")
            if not isinstance(patent, dict):
                continue
            number = normalize_number(str(patent.get("publication_number") or ""))
            if not number:
                continue
            findings.append(
                Finding(
                    source_key=source.key,
                    authority=source.authority,
                    url=GooglePatentsConnector.patent_url(number),
                    title=re.sub(r"<[^>]+>", "", str(patent.get("title") or "")).strip() or number,
                    published=str(patent.get("grant_date") or "") or None,
                    summary=re.sub(r"<[^>]+>", "", str(patent.get("snippet") or "")).strip(),
                    fields={
                        "number": number,
                        "assignee": str(patent.get("assignee") or ""),
                        "inventor": str(patent.get("inventor") or ""),
                        "filing_date": str(patent.get("filing_date") or ""),
                        "grant_date": str(patent.get("grant_date") or ""),
                        "extraction": {"_route": "xhr/query (unverified)"},
                        "extraction_carrier": "xhr-json",
                    },
                    raw_endpoint=XHR_QUERY,
                )
            )
            if len(findings) >= limit:
                return findings
    return findings
