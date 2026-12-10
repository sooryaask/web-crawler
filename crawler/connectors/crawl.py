"""Generic connector for CRAWL-route sources, bridging research to the crawler.

Most sources in the registry are reached by an API. A few publish no API but do
permit crawling and serve real data in their HTML -- Bank of England is the
current example. This connector covers those, so a `CRAWL` entry in the
registry is a working route rather than "connector not available in this build".

It is a thin adapter rather than a second crawler: discovery, fetching,
politeness, extraction and trap rejection all come from the modules that
already do those jobs (`sitemap`, `fetcher`, `robots`, `politeness`, `parser`,
`traps`). The only thing added here is the shape of the question -- picking
which of a sitemap's URLs are worth fetching for a given query.

Why sitemap-first rather than link-following: a research run has a small page
budget and no interest in a site's navigation. The sitemap is the site's own
list of its real content, so filtering it is far cheaper and better targeted
than walking from the homepage and hoping to land somewhere relevant.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from crawler.connectors.base import ConnectorResult, Finding
from crawler.contracts import CrawlConfig, FetchError
from crawler.sources import Access, Source, robots_governs


def _terms(query: str) -> list[str]:
    """Query terms worth matching against a URL.

    Stopwords are dropped, not just short tokens. A length filter alone keeps
    "and"/"the", and since scoring counts substring hits in a URL path those
    words match almost everything -- inflating every candidate's score equally
    and destroying the ordering the score exists to provide.
    """
    from crawler.research import _STOPWORDS

    return [
        t for t in re.split(r"[^a-z0-9]+", query.lower())
        if len(t) > 2 and t not in _STOPWORDS
    ]


_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}


def _date_from_url(url: str) -> str | None:
    """Pull a date out of a URL path like /2026/june/ or /2026/06/.

    Last resort, used only when neither the page nor the sitemap offers one.
    Many publishers encode the publication month in the path, and a
    month-accurate date is far more useful for ordering than no date at all --
    but it is a path convention, not metadata, so it is tried last.
    """
    m = re.search(r"/(20\d{2})/(\d{1,2})(?:/|$)", url)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}-01"
    m = re.search(r"/(20\d{2})/([a-z]+)(?:/|$)", url, re.I)
    if m and m.group(2).lower() in _MONTHS:
        return f"{int(m.group(1)):04d}-{_MONTHS[m.group(2).lower()]:02d}-01"
    return None


def _score(url: str, terms: list[str]) -> int:
    """How many query terms appear in the URL path.

    Deliberately crude. The URL is all we have before fetching, and the point
    is only to order the sitemap so the page budget goes somewhere plausible --
    the real relevance judgement happens after extraction.
    """
    low = url.lower()
    return sum(1 for t in terms if t in low)


class CrawlConnector:
    """Satisfies the `Connector` protocol for a crawlable source."""

    def __init__(
        self,
        source: Source,
        *,
        config: CrawlConfig | None = None,
        max_pages: int = 25,
        archive: Any = None,
    ) -> None:
        if source.access not in (Access.CRAWL, Access.OPEN_API):
            raise ValueError(
                f"{source.key} is {source.access.value}; CrawlConnector only "
                f"serves crawlable sources"
            )
        self.source = source
        self.max_pages = max_pages
        # Optional `crawler.archive.Archive`. The page bytes are only in hand
        # here, inside the fetch loop -- by the time a Finding exists the HTML
        # has been reduced to extracted fields, and by the time the manifest
        # is written even those are gone. If the evidence is not captured at
        # this exact point it is not captured at all.
        self.archive = archive
        self.config = config or CrawlConfig(
            timeout=20,
            max_retries=2,
            min_host_interval=max(source.crawl_delay, 1.0),
            user_agent=CrawlConfig().user_agent,
        )
        self._fetcher: Any = None
        self._robots: Any = None

    # -- lifecycle --------------------------------------------------------

    def _ensure(self) -> None:
        if self._fetcher is None:
            from crawler.fetcher import HttpFetcher
            from crawler.robots import Robots

            self._fetcher = HttpFetcher(self.config, prefetch_dns=False)
            self._robots = Robots(self.config)

    async def aclose(self) -> None:
        for obj in (self._fetcher, self._robots):
            if obj is not None:
                try:
                    await obj.aclose()
                except Exception:
                    pass
        self._fetcher = self._robots = None

    # -- discovery --------------------------------------------------------

    async def _candidate_urls(
        self, query: str
    ) -> tuple[list[tuple[str, str | None]], int]:
        """(url, lastmod) pairs ordered by relevance, plus the root count.

        The sitemap's `<lastmod>` is carried through rather than discarded.
        It is often the ONLY date available: Bank of England pages ship no
        meta date tag, no JSON-LD and no `<time>` element, so without this
        every crawled finding came back "undated" and the report's
        newest-first ordering had nothing to sort on.
        """
        from crawler.sitemap import discover

        # robots.txt FIRST, registry second. The site's own robots.txt is its
        # live, authoritative declaration of where its sitemap is; a URL stored
        # in our registry is a guess that was true once. Measured: our stored
        # Bank of England sitemap (/sitemap.xml) returns HTTP 500, while the
        # robots-advertised /_api/sitemap/getsitemap returns 2.5MB of valid XML.
        # Preferring the stored value made a perfectly crawlable source look
        # like it had no content.
        roots: list[str] = []
        try:
            roots = list(await self._robots.sitemaps_for(
                f"https://{self.source.hosts[0]}/"))
        except Exception:
            roots = []
        for extra in self.source.sitemaps:
            if extra not in roots:
                roots.append(extra)
        if not roots:
            return [], 0

        async def _fetch(u: str) -> str:
            # Sitemaps are subject to robots like anything else.
            if robots_governs(self.source) and not await self._robots.allowed(u):
                raise PermissionError(f"robots disallows {u}")
            page = await self._fetcher.get(u)
            if isinstance(page, FetchError):
                raise RuntimeError(f"{page.kind}: {page.detail}")
            return page.text

        entries = await discover(_fetch, roots, max_sitemaps=12, max_depth=2)
        terms = _terms(query)
        pairs: list[tuple[str, str | None]] = [
            (e.loc, e.lastmod.isoformat() if getattr(e, "lastmod", None) else None)
            for e in entries
        ]
        if terms:
            hits = [pr for pr in pairs if _score(pr[0], terms) > 0]
            # Fall back to sitemap order when nothing matches, rather than
            # returning an empty result for a valid source.
            pairs = hits or pairs
            pairs.sort(key=lambda pr: -_score(pr[0], terms))
        return pairs[: self.max_pages * 3], len(roots)

    # -- the protocol -----------------------------------------------------

    async def search(self, query: str, *, limit: int = 25, **kw: Any) -> ConnectorResult:
        started = time.monotonic()
        requests = 0
        try:
            self._ensure()
            from crawler.parser import HtmlExtractor
            from crawler.traps import TrapDetector

            candidates, roots_found = await self._candidate_urls(query)
            if not candidates:
                # Distinguish "this source advertises no sitemap" from "we had a
                # sitemap URL and got nothing out of it". `sitemap.discover`
                # deliberately prunes a failing fetch rather than aborting the
                # walk, so without this split a dead network looks identical to
                # a source with no content -- and the report would say the
                # source was reachable and empty, which is a silent lie.
                reason = (
                    f"{roots_found} sitemap root(s) advertised but no URLs could "
                    f"be read from them (fetch or parse failed)"
                    if roots_found
                    else "no sitemap advertised by robots.txt or registry"
                )
                return ConnectorResult(
                    self.source.key, not roots_found, reason=reason,
                    elapsed_s=time.monotonic() - started,
                )

            extractor = HtmlExtractor()
            traps = TrapDetector(self.config)
            findings: list[Finding] = []
            budget = min(limit, self.max_pages)

            for url, lastmod in candidates:
                if len(findings) >= budget:
                    break
                if traps(url):
                    continue
                if robots_governs(self.source) and not await self._robots.allowed(url):
                    continue
                await asyncio.sleep(self.config.min_host_interval)
                page = await self._fetcher.get(url)
                requests += 1
                if isinstance(page, FetchError) or not page.ok or not page.is_html:
                    continue
                if self.archive is not None:
                    try:
                        self.archive.save_page(page)
                    except Exception:
                        # Evidence capture must never cost a finding. A full
                        # disk is a reason to lose the archive, not the run.
                        pass
                rec = extractor.extract(page)
                title = (rec.fields.get("headline") or "").strip()
                if not title:
                    continue
                # Date precedence: the page's own metadata, then the
                # sitemap's lastmod, then the URL path convention.
                published = (
                    rec.fields.get("published") or lastmod or _date_from_url(page.url)
                )
                findings.append(Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=page.url,
                    title=title,
                    published=published,
                    summary=(rec.fields.get("description")
                             or (rec.fields.get("body") or "")[:400]),
                    body=rec.fields.get("body") or "",
                    fields={"extraction_source": rec.source,
                            "date_source": ("page" if rec.fields.get("published")
                                            else "sitemap" if lastmod else
                                            "url_path" if published else "none")},
                    raw_endpoint=page.final_url,
                ))

            return ConnectorResult(
                self.source.key, True, findings=findings,
                reason=f"{len(findings)} pages crawled from "
                       f"{len(candidates)} sitemap candidates",
                requests_made=requests,
                elapsed_s=time.monotonic() - started,
            )
        except Exception as exc:
            return ConnectorResult(
                self.source.key, False,
                reason=f"{type(exc).__name__}: {exc}",
                requests_made=requests,
                elapsed_s=time.monotonic() - started,
            )
