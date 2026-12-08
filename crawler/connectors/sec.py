"""SEC EDGAR connector: filings, full-text search and XBRL financials.

Why this file is careful about two things in particular
======================================================

**1. The User-Agent is a functional requirement, not politeness.**

SEC publishes a fair-access policy that requires automated clients to declare
themselves with a contactable User-Agent. The gate is enforced at the edge:
a request with no (or an empty) User-Agent gets ``403 Forbidden`` with an HTML
page telling you to declare yourself, and the same request with a descriptive
UA gets ``200``. During this build, a request with *no* UA returned 403 and one
with ``learning-crawler/0.1 (+research project; contact: ...)`` returned 200 for
the identical URL.

The trap is that the 403 is indistinguishable from a block if you only look at
the status code, so the obvious "fix" is to spoof a browser -- which is exactly
backwards. Browser-spoofing has been observed to 403 here historically, and
even when it happens to pass it violates the policy the 403 is enforcing. So:

* we always send ``USER_AGENT`` from :mod:`crawler.contracts`, which carries the
  operator's ``CRAWLER_CONTACT``;
* we never send a browser UA;
* and a 403 from SEC is reported with the UA requirement spelled out in the
  reason string, because a bare "HTTP 403" costs the next person an hour.

**2. Findings must cite a page a human can open.**

The JSON endpoints are machine routes, not citations. EDGAR's human-openable
permalink is assembled from three separate pieces of the JSON:

    https://www.sec.gov/Archives/edgar/data/<cik-as-int>/<accession-no-dashes>/<primaryDocument>

Note all three transformations -- the CIK is the *unpadded* integer in this path
(the padded form is only used in the ``data.sec.gov`` JSON routes), the
accession number has its dashes stripped for the directory segment, and the
document filename comes from a different array than the accession number. Get
any one wrong and you get a 404 that looks like a missing filing. The endpoint
that produced the data goes in ``Finding.raw_endpoint`` instead.

Rate limiting
=============
SEC's published limit is 10 requests/second. :class:`_Throttle` enforces that
inside the connector rather than relying on the crawler's host limiter, because
a connector can be driven directly by an agent that never touches the frontier.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Mapping, Sequence

import httpx

from crawler.connectors.base import ConnectorResult, Finding
from crawler.contracts import USER_AGENT
from crawler.sources import BY_KEY, Source

__all__ = ["SecConnector", "DEFAULT_CONCEPTS", "filing_url", "pad_cik"]


# --------------------------------------------------------------------------
# Endpoints -- every one of these was probed live and returned 200
# --------------------------------------------------------------------------

SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik10}.json"
COMPANY_CONCEPT = (
    "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik10}/{taxonomy}/{concept}.json"
)
COMPANY_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
TICKER_MAP = "https://www.sec.gov/files/company_tickers.json"
FULL_TEXT_SEARCH = "https://efts.sec.gov/LATEST/search-index"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data"

DEFAULT_CONCEPTS: tuple[str, ...] = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "NetIncomeLoss",
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "ResearchAndDevelopmentExpense",
)
"""Concepts worth asking for by default. Revenue first because the obvious tag
(``Revenues``) is *not* what most large filers use post-ASC-606 -- they report
``RevenueFromContractWithCustomerExcludingAssessedTax``, which is why asking for
``Revenues`` alone comes back empty for Apple and friends."""

UA_HINT = (
    "SEC requires a descriptive User-Agent with a contact address (set the "
    "CRAWLER_CONTACT environment variable). A 403 here is an identification "
    "requirement, not a ban -- and spoofing a browser User-Agent makes it "
    "worse, not better."
)


# --------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------


class _Fetch(Exception):
    """Internal transport failure carrying a human-readable reason.

    Private on purpose: nothing escapes the public methods, which convert this
    into ``ConnectorResult(ok=False, reason=...)``.
    """

    def __init__(self, reason: str, *, status: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status


class _Unresolved(_Fetch):
    """A company name/ticker could not be mapped to a CIK."""


class _Throttle:
    """Serialising async rate limiter: at most `rate` requests per second.

    Deliberately simple and local. A token bucket would allow bursts, and SEC's
    limit is a hard per-second ceiling whose breach gets you temporarily
    blocked, so paying a flat minimum interval between requests is the safer
    trade. The lock is what makes it correct under concurrency -- without it,
    N coroutines all read the same `_last` and all fire at once.
    """

    __slots__ = ("_interval", "_lock", "_last")

    def __init__(self, rate: float = 10.0) -> None:
        self._interval = 1.0 / rate if rate > 0 else 0.0
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def acquire(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            wait = self._last + self._interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()


def pad_cik(cik: int | str) -> str:
    """Zero-pad a CIK to the 10 digits the data.sec.gov JSON routes require.

    ``320193`` -> ``"0000320193"``. The padded form is *only* for those routes;
    the ``/Archives/`` permalink path uses the unpadded integer.
    """
    digits = "".join(ch for ch in str(cik) if ch.isdigit())
    if not digits:
        raise ValueError(f"not a CIK: {cik!r}")
    return digits.zfill(10)[-10:] if len(digits) > 10 else digits.zfill(10)


def filing_url(cik: int | str, accession: str, primary_document: str, *, xsl: str | None = None) -> str:
    """Build the human-openable EDGAR permalink for one filing document.

    Three transformations, all of them easy to get wrong:

    * ``cik`` appears as an *unpadded integer* in this path, unlike the padded
      form used by the data.sec.gov JSON routes;
    * the accession number's dashes are stripped for the directory segment
      (``0000320193-26-000026`` -> ``000032019326000026``) while the dashed form
      is what the JSON gives you;
    * ``primary_document`` is the filename, which may itself contain a
      directory prefix for XSL-rendered forms.

    `xsl` is the full-text-search ``_source.xsl`` field: when present the
    rendered (human-readable) view lives under that extra path segment, which
    is what a person wants to open for XML-bodied forms such as a Form 4.
    """
    cik_int = int("".join(ch for ch in str(cik) if ch.isdigit()))
    folder = accession.replace("-", "").strip()
    doc = (primary_document or "").lstrip("/")
    parts = [ARCHIVES, str(cik_int), folder]
    if xsl:
        parts.append(xsl.strip("/"))
    if doc:
        parts.append(doc)
    return "/".join(parts)


def _index_url(cik: int | str, accession: str) -> str:
    """Permalink to a filing's index page.

    Used for XBRL datapoints whose accession is older than the ~1000 filings in
    ``filings.recent``, so no ``primaryDocument`` is available to point at. The
    index page is still a page a human can open and read, which is the contract
    `Finding.url` actually makes.
    """
    cik_int = int("".join(ch for ch in str(cik) if ch.isdigit()))
    return f"{ARCHIVES}/{cik_int}/{accession.replace('-', '')}/{accession}-index.htm"


def _first(seq: Sequence[Any], default: str = "") -> Any:
    return seq[0] if seq else default


# --------------------------------------------------------------------------
# The connector
# --------------------------------------------------------------------------


class SecConnector:
    """SEC EDGAR over its open JSON APIs. No credential required.

    Satisfies the :class:`crawler.connectors.base.Connector` protocol. Every
    public method returns a :class:`ConnectorResult` and never raises: a
    research run that touches a dozen sources must not die because EDGAR is
    having a bad minute.
    """

    source: Source = BY_KEY["sec_edgar"]

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 20.0,
        rate: float = 10.0,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        user_agent: str = USER_AGENT,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
            headers={
                # See the module docstring: this header is the difference
                # between 200 and 403 on every SEC host.
                "User-Agent": user_agent,
                # SEC asks clients to accept compression; their JSON is large
                # and uncompressed transfers waste their bandwidth and ours.
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json, text/html;q=0.5",
            },
        )
        self._throttle = _Throttle(rate)
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._tickers: list[dict[str, Any]] | None = None
        self._requests = 0

    # ---------------------------------------------------------------- transport

    async def _get_json(
        self, url: str, *, params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None
    ) -> Any:
        """GET and decode JSON, retrying 429/5xx. Raises `_Fetch` on failure."""
        last = "no attempt made"
        for attempt in range(self._max_retries + 1):
            await self._throttle.acquire()
            self._requests += 1
            try:
                resp = await self._client.get(url, params=params)
            except httpx.TimeoutException as exc:
                last = f"timeout after {self._client.timeout.read}s on {url}: {exc!r}"
            except httpx.HTTPError as exc:
                last = f"transport error on {url}: {type(exc).__name__}: {exc}"
            else:
                if resp.status_code == 403:
                    # Terminal, and the single most expensive failure to
                    # misdiagnose -- say exactly what is wrong.
                    raise _Fetch(
                        f"HTTP 403 from {url}. {UA_HINT} "
                        f"Sent User-Agent: {self._client.headers.get('user-agent', '')!r}",
                        status=403,
                    )
                if resp.status_code == 404:
                    raise _Fetch(f"HTTP 404 (not found) for {url}", status=404)
                if resp.status_code == 429 or resp.status_code >= 500:
                    last = f"HTTP {resp.status_code} from {url}"
                    if attempt < self._max_retries:
                        await asyncio.sleep(self._backoff_base * (2**attempt))
                        continue
                    raise _Fetch(last, status=resp.status_code)
                if resp.status_code >= 400:
                    raise _Fetch(f"HTTP {resp.status_code} from {url}", status=resp.status_code)
                try:
                    return resp.json()
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
                    # Truncated or HTML-instead-of-JSON. Not retryable: the
                    # server answered, it just did not answer with JSON.
                    raise _Fetch(
                        f"malformed JSON from {url}: {type(exc).__name__}: {exc}"
                    ) from exc
            if attempt < self._max_retries:
                await asyncio.sleep(self._backoff_base * (2**attempt))
        raise _Fetch(last)

    # ------------------------------------------------------- ticker resolution

    async def _ticker_rows(self) -> list[dict[str, Any]]:
        """Fetch and cache the ticker->CIK map (one ~790KB request per process).

        SEC publishes it as a dict keyed by stringified row index, not a list,
        so it is normalised here into rows with the shape the resolver wants.
        """
        if self._tickers is None:
            raw = await self._get_json(TICKER_MAP)
            rows: list[dict[str, Any]] = []
            items = raw.values() if isinstance(raw, dict) else raw
            for entry in items:
                if not isinstance(entry, dict):
                    continue
                cik = entry.get("cik_str")
                if cik is None:
                    continue
                rows.append(
                    {
                        "cik": int(cik),
                        "ticker": str(entry.get("ticker", "")).strip(),
                        "title": str(entry.get("title", "")).strip(),
                    }
                )
            self._tickers = rows
        return self._tickers

    async def resolve_cik(self, who: str) -> tuple[int, str]:
        """Map a CIK, ticker or company name to ``(cik_int, title)``.

        Resolution order, most specific first, so that a ticker never loses to
        an accidental substring hit in some other company's name:

        1. a literal CIK (all digits, or ``CIK0000320193``);
        2. exact ticker, case-insensitive;
        3. exact company title, case-insensitive;
        4. title *substring*, case-insensitive, shortest title wins -- so
           "Apple" picks ``Apple Inc.`` over ``Applebee's Holding Corp``.

        Raises `_Unresolved` with the attempted name when nothing matches; the
        callers turn that into ``ok=False`` with that reason.
        """
        probe = (who or "").strip()
        if not probe:
            raise _Unresolved("no company name, ticker or CIK given")

        bare = probe[3:] if probe[:3].upper() == "CIK" else probe
        if bare.replace("-", "").isdigit():
            return int(bare.replace("-", "")), ""

        rows = await self._ticker_rows()
        needle = probe.casefold()

        for row in rows:
            if row["ticker"].casefold() == needle:
                return row["cik"], row["title"]
        for row in rows:
            if row["title"].casefold() == needle:
                return row["cik"], row["title"]

        hits = [r for r in rows if needle in r["title"].casefold()]
        if hits:
            hits.sort(key=lambda r: (len(r["title"]), r["title"]))
            return hits[0]["cik"], hits[0]["title"]

        raise _Unresolved(
            f"could not resolve {probe!r} to a CIK: no ticker, company title or "
            f"title substring matched in SEC's company_tickers.json "
            f"({len(rows)} companies). Try the exact ticker or the 10-digit CIK."
        )

    # ------------------------------------------------------------------ search

    async def search(
        self,
        query: str,
        *,
        limit: int = 25,
        forms: Sequence[str] | None = ("10-K", "10-Q", "8-K"),
        since: str | None = None,
        until: str | None = None,
        **_kw: Any,
    ) -> ConnectorResult:
        """EDGAR full-text search over filing documents.

        `since`/`until` are ISO dates (``"2026-01-01"``). EDGAR wants them
        alongside ``dateRange=custom``, which is why that literal is sent
        whenever either bound is given.

        The response is Elasticsearch-shaped: ``hits.hits[]`` with the metadata
        under ``_source`` and the document filename hidden in ``_id``, formatted
        ``"<accession>:<filename>"`` -- that split is the only place the
        filename appears, so the permalink depends on it.
        """
        started = time.monotonic()
        self._requests = 0
        if not (query or "").strip():
            return self._ok([], "empty query", started)
        params: list[tuple[str, Any]] = [("q", query)]
        if forms:
            params.append(("forms", ",".join(forms)))
        if since or until:
            params.append(("dateRange", "custom"))
            if since:
                params.append(("startdt", since))
            if until:
                params.append(("enddt", until))
        try:
            payload = await self._get_json(FULL_TEXT_SEARCH, params=params)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001 -- degrade, never raise
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)

        endpoint = str(httpx.URL(FULL_TEXT_SEARCH, params=params))
        findings: list[Finding] = []
        for hit in self._hits(payload)[: max(0, limit)]:
            src = hit.get("_source") or {}
            if not isinstance(src, dict):
                continue
            accession = str(src.get("adsh") or "")
            doc = str(hit.get("_id") or "")
            filename = doc.split(":", 1)[1] if ":" in doc else ""
            ciks = src.get("ciks") or []
            cik = _first(ciks if isinstance(ciks, list) else [], "")
            if not (accession and cik):
                continue
            names = src.get("display_names") or []
            name = str(_first(names if isinstance(names, list) else [], "")) or f"CIK {cik}"
            form = str(src.get("form") or src.get("file_type") or "")
            filed = str(src.get("file_date") or "") or None
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=filing_url(cik, accession, filename, xsl=src.get("xsl")),
                    title=f"{form} -- {name}".strip(" -"),
                    published=filed,
                    summary=str(src.get("file_description") or ""),
                    fields={
                        "cik": int(str(cik).lstrip("0") or 0),
                        "company": name,
                        "form": form,
                        "root_forms": src.get("root_forms") or [],
                        "accession": accession,
                        "primary_document": filename,
                        "filed": filed,
                        "period_ending": src.get("period_ending") or None,
                        "score": hit.get("_score"),
                        "match": "full_text_search",
                    },
                    raw_endpoint=endpoint,
                )
            )
        total = self._total(payload)
        note = f"{len(findings)} of {total} full-text matches" if total else "no matches"
        return self._ok(findings, note, started)

    # ----------------------------------------------------------------- company

    async def company(
        self,
        name_or_ticker_or_cik: str,
        *,
        forms: Sequence[str] | None = None,
        limit: int = 25,
        since: str | None = None,
        **_kw: Any,
    ) -> ConnectorResult:
        """Recent filings for one company, newest first.

        `filings.recent` is a *column store*: parallel arrays, one per field,
        index-aligned. Zipping them is the whole parse. A short array (SEC does
        not guarantee every column is present on every entry) must not shorten
        the result, hence the index-guarded reads.
        """
        started = time.monotonic()
        self._requests = 0
        try:
            cik, title = await self.resolve_cik(name_or_ticker_or_cik)
            url = SUBMISSIONS.format(cik10=pad_cik(cik))
            payload = await self._get_json(url)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)

        if not isinstance(payload, dict):
            return self._fail(_Fetch(f"unexpected payload type {type(payload).__name__}"), started)

        name = str(payload.get("name") or title or f"CIK {cik}")
        recent = ((payload.get("filings") or {}).get("recent")) or {}
        if not isinstance(recent, dict):
            recent = {}
        wanted = {f.upper() for f in forms} if forms else None

        def col(key: str) -> list[Any]:
            v = recent.get(key)
            return v if isinstance(v, list) else []

        form_col = col("form")
        findings: list[Finding] = []
        for i, form in enumerate(form_col):
            if len(findings) >= max(0, limit):
                break
            form = str(form or "")
            if wanted and form.upper() not in wanted:
                continue
            filed = str(_at(col("filingDate"), i, "")) or None
            if since and filed and filed < since:
                continue
            accession = str(_at(col("accessionNumber"), i, ""))
            doc = str(_at(col("primaryDocument"), i, ""))
            if not accession:
                continue
            desc = str(_at(col("primaryDocDescription"), i, ""))
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=filing_url(cik, accession, doc) if doc else _index_url(cik, accession),
                    title=f"{form} -- {name} ({filed or 'undated'})",
                    published=filed,
                    summary=desc,
                    fields={
                        "cik": int(cik),
                        "company": name,
                        "form": form,
                        "accession": accession,
                        "primary_document": doc,
                        "filed": filed,
                        "report_date": str(_at(col("reportDate"), i, "")) or None,
                        "items": str(_at(col("items"), i, "")) or None,
                        "is_xbrl": bool(_at(col("isXBRL"), i, 0)),
                        "index_url": _index_url(cik, accession),
                        "match": "submissions",
                    },
                    raw_endpoint=url,
                )
            )
        note = f"{len(findings)} filings for {name} (CIK {cik})"
        if not findings:
            note = (
                f"no filings matched for {name} (CIK {cik})"
                + (f"; forms={list(forms)}" if forms else "")
            )
        return self._ok(findings, note, started)

    # -------------------------------------------------------------- financials

    async def financials(
        self,
        name_or_ticker_or_cik: str,
        concepts: Sequence[str] = DEFAULT_CONCEPTS,
        *,
        taxonomy: str = "us-gaap",
        per_concept: int = 12,
        **_kw: Any,
    ) -> ConnectorResult:
        """XBRL datapoints for one company, newest period first.

        One request per concept (``companyconcept``) rather than one big
        ``companyfacts`` fetch: companyfacts for a large filer is multi-megabyte
        and almost all of it is concepts nobody asked for.

        A concept the company never tagged returns 404. That is a *normal*
        outcome -- tagging varies by filer and by year -- so it is recorded in
        `reason` and the other concepts still return. Only a failure that
        affects every concept makes the whole call fail.

        Each datapoint's `Finding.url` points at the filing that reported it.
        The XBRL endpoints give an accession but no document name, so the
        submissions index is fetched once to map accession -> primaryDocument;
        accessions older than that window fall back to the filing index page.
        """
        started = time.monotonic()
        self._requests = 0
        try:
            cik, title = await self.resolve_cik(name_or_ticker_or_cik)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)

        docs, company = await self._doc_index(cik)
        company = company or title or f"CIK {cik}"

        findings: list[Finding] = []
        missing: list[str] = []
        errors: list[str] = []
        for concept in concepts or ():
            url = COMPANY_CONCEPT.format(
                cik10=pad_cik(cik), taxonomy=taxonomy, concept=concept
            )
            try:
                payload = await self._get_json(url)
            except _Fetch as exc:
                (missing if exc.status == 404 else errors).append(
                    concept if exc.status == 404 else f"{concept}: {exc.reason}"
                )
                if exc.status == 403:
                    # The UA gate applies to every request; stop and say so.
                    return self._fail(exc, started)
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{concept}: unexpected {type(exc).__name__}: {exc}")
                continue
            findings.extend(
                self._concept_findings(
                    payload, cik=cik, company=company, concept=concept,
                    endpoint=url, docs=docs, per_concept=per_concept,
                )
            )

        if errors and not findings:
            return self._fail(
                _Fetch("no XBRL data retrieved; " + "; ".join(errors)), started
            )
        notes = [f"{len(findings)} datapoints for {company} (CIK {cik})"]
        if missing:
            notes.append(f"not tagged by this filer: {', '.join(missing)}")
        if errors:
            notes.append("errors: " + "; ".join(errors))
        return self._ok(findings, "; ".join(notes), started)

    def _concept_findings(
        self,
        payload: Any,
        *,
        cik: int,
        company: str,
        concept: str,
        endpoint: str,
        docs: Mapping[str, str],
        per_concept: int,
    ) -> list[Finding]:
        """Flatten one companyconcept payload into Findings.

        ``units`` is a dict keyed by unit of measure (``USD``, ``shares``,
        ``USD/shares``, ...) -- a concept can and does report under several at
        once, so every unit is walked rather than assuming USD. An empty
        ``units`` dict, or a concept whose unit lists are empty, is simply zero
        findings, not an error.
        """
        if not isinstance(payload, dict):
            return []
        units = payload.get("units")
        if not isinstance(units, dict):
            return []
        label = str(payload.get("label") or concept)
        out: list[Finding] = []
        for unit, points in units.items():
            if not isinstance(points, list):
                continue
            rows = [p for p in points if isinstance(p, dict)]
            # Newest period first; datapoints arrive oldest-first and the
            # recent ones are what a research question almost always wants.
            rows.sort(key=lambda p: str(p.get("end") or p.get("filed") or ""), reverse=True)
            for point in rows[: max(0, per_concept)]:
                accession = str(point.get("accn") or "")
                doc = docs.get(accession, "")
                url = (
                    filing_url(cik, accession, doc)
                    if accession and doc
                    else (_index_url(cik, accession) if accession else
                          f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={pad_cik(cik)}")
                )
                end = str(point.get("end") or "") or None
                out.append(
                    Finding(
                        source_key=self.source.key,
                        authority=self.source.authority,
                        url=url,
                        title=f"{company}: {label} = {point.get('val')} {unit} ({end or 'n/a'})",
                        published=str(point.get("filed") or "") or None,
                        summary=str(payload.get("description") or "")[:400],
                        fields={
                            "cik": int(cik),
                            "company": company,
                            "concept": concept,
                            "label": label,
                            "taxonomy": str(payload.get("taxonomy") or ""),
                            "unit": unit,
                            "value": point.get("val"),
                            "period_start": point.get("start"),
                            "period_end": end,
                            "fiscal_year": point.get("fy"),
                            "fiscal_period": point.get("fp"),
                            "form": point.get("form"),
                            "filed": point.get("filed"),
                            "frame": point.get("frame"),
                            "accession": accession,
                            "match": "xbrl_companyconcept",
                        },
                        raw_endpoint=endpoint,
                    )
                )
        return out

    async def _doc_index(self, cik: int) -> tuple[dict[str, str], str]:
        """accession -> primaryDocument, so XBRL findings can cite a real page.

        Best-effort: if submissions is unavailable we return an empty map and
        the datapoints cite the filing index page instead. Losing the exact
        document is not worth failing a financials call over.
        """
        try:
            payload = await self._get_json(SUBMISSIONS.format(cik10=pad_cik(cik)))
        except Exception:  # noqa: BLE001 -- best effort by design
            return {}, ""
        if not isinstance(payload, dict):
            return {}, ""
        recent = ((payload.get("filings") or {}).get("recent")) or {}
        accs = recent.get("accessionNumber") if isinstance(recent, dict) else None
        docs = recent.get("primaryDocument") if isinstance(recent, dict) else None
        mapping: dict[str, str] = {}
        if isinstance(accs, list) and isinstance(docs, list):
            for accession, doc in zip(accs, docs):
                if accession and doc:
                    mapping.setdefault(str(accession), str(doc))
        return mapping, str(payload.get("name") or "")

    # ------------------------------------------------------------------ result

    def _ok(self, findings: list[Finding], reason: str, started: float) -> ConnectorResult:
        return ConnectorResult(
            source_key=self.source.key, ok=True, findings=findings, reason=reason,
            requests_made=self._requests, elapsed_s=round(time.monotonic() - started, 3),
        )

    def _fail(self, exc: _Fetch, started: float) -> ConnectorResult:
        return ConnectorResult(
            source_key=self.source.key, ok=False, reason=exc.reason,
            requests_made=self._requests, elapsed_s=round(time.monotonic() - started, 3),
        )

    @staticmethod
    def _hits(payload: Any) -> list[dict[str, Any]]:
        hits = ((payload or {}).get("hits") or {}).get("hits") if isinstance(payload, dict) else None
        return [h for h in hits if isinstance(h, dict)] if isinstance(hits, list) else []

    @staticmethod
    def _total(payload: Any) -> int:
        if not isinstance(payload, dict):
            return 0
        total = ((payload.get("hits") or {}).get("total")) or 0
        if isinstance(total, dict):
            total = total.get("value") or 0
        try:
            return int(total)
        except (TypeError, ValueError):
            return 0

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _at(seq: Sequence[Any], i: int, default: Any = "") -> Any:
    """Index `seq` tolerantly: SEC's parallel arrays are not always equal length."""
    return seq[i] if 0 <= i < len(seq) else default
