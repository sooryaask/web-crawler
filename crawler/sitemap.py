"""Sitemap discovery -- algorithm A12.

On a news site, sitemaps do not merely *supplement* link-following, they
**replace** it as the primary discovery channel. One GET of
``/sitemap.xml`` (or the Google News sitemap) returns every article URL the
publisher wants indexed *together with* ``<lastmod>``. That single response
answers both questions a crawler has -- "what exists?" and "what changed?" --
whereas link-following answers only the first, and only after fetching and
parsing every intermediate index page. Discovery plus freshness in one
request is an enormous saving in both bandwidth and politeness budget, and it
is also more complete: paginated archives routinely bury old articles beyond
any reachable link depth, while the sitemap still lists them.

The freshness half is what makes recrawl cheap: comparing ``lastmod`` against
what we stored last run turns "refetch everything" into "refetch the handful
of URLs that actually moved".
"""

from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterable

__all__ = [
    "SitemapEntry",
    "SitemapResult",
    "parse_sitemap",
    "discover",
    "parse_lastmod",
]

#: An async callable injected by the caller: ``await fetch(url) -> str|bytes``.
#: Injected rather than imported so the whole module tests offline, and so the
#: real crawl can route these fetches through its rate limiter and robots cache
#: like any other request.
FetchFn = Callable[[str], Awaitable[Any]]

_GZIP_MAGIC = b"\x1f\x8b"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SitemapEntry:
    """One ``<url>`` record.

    ``news_title``/``news_published`` come from the Google News extension,
    which is strictly better freshness data than ``lastmod`` when present:
    ``lastmod`` changes when a typo is fixed, ``news:publication_date`` does
    not.
    """

    loc: str
    lastmod: datetime | None = None
    changefreq: str | None = None
    priority: float | None = None
    news_title: str | None = None
    news_published: datetime | None = None
    news_publication: str | None = None
    images: tuple[str, ...] = ()
    videos: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SitemapResult:
    """Outcome of parsing one sitemap document.

    Exactly one of the two lists is normally populated: ``<urlset>`` documents
    yield ``urls``, ``<sitemapindex>`` documents yield ``sitemaps``.
    """

    urls: list[SitemapEntry] = field(default_factory=list)
    sitemaps: list[str] = field(default_factory=list)
    kind: str = "unknown"  # "urlset" | "sitemapindex" | "unknown"


# --------------------------------------------------------------------------
# XML helpers
# --------------------------------------------------------------------------


def _localname(tag: Any) -> str:
    """Strip any XML namespace from a tag name.

    Deliberately namespace-*agnostic*: real sitemaps are served with the
    sitemaps.org 0.9 namespace, with 0.84, with http vs https spellings, with
    the wrong namespace, and with none at all. Hardcoding one URI rejects
    perfectly good documents, so we match on local names only.
    """
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        tag = tag.rsplit("}", 1)[1]
    if ":" in tag:
        tag = tag.rsplit(":", 1)[1]
    return tag.lower()


def _text(node: ET.Element | None) -> str | None:
    if node is None or node.text is None:
        return None
    value = " ".join(node.text.split())
    return value or None


def _maybe_gunzip(payload: Any) -> str:
    """Decode a sitemap body, transparently decompressing ``.xml.gz``.

    Detection is by gzip magic bytes rather than by URL suffix, because
    servers serve ``.xml`` gzipped and ``.xml.gz`` already-decoded about as
    often as they get it right.
    """
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
        if raw[:2] == _GZIP_MAGIC:
            try:
                raw = gzip.decompress(raw)
            except (OSError, EOFError, gzip.BadGzipFile):
                pass
        return raw.decode("utf-8", errors="replace")
    return str(payload or "")


def parse_lastmod(value: str | None) -> datetime | None:
    """Parse a sitemap date into a timezone-aware datetime, or None.

    Formats that actually occur: ``2026-12-03T13:59:51Z``,
    ``2026-12-03T13:59:51+00:00``, ``2026-12-03T13:59:51.123Z``, and bare
    ``2026-12-03``. Naive values are anchored to UTC so that comparisons
    against stored timestamps never raise the aware/naive TypeError.

    Never raises -- a publisher's broken date must not cost us the URL.
    """
    if not value:
        return None
    text = " ".join(str(value).split())
    if not text:
        return None
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    for attempt in (candidate, candidate[:19], candidate[:10]):
        try:
            parsed = datetime.fromisoformat(attempt)
        except (ValueError, TypeError):
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    return None


def _parse_priority(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def parse_sitemap(xml: str | bytes) -> SitemapResult:
    """Parse a sitemap or sitemap index.

    Which one it is comes from the *root tag*, not from the URL or filename --
    plenty of sites serve an index from ``sitemap.xml`` and the real URLs from
    ``sitemap.xml?page=2``.

    A malformed document yields an empty result rather than an exception: one
    broken sitemap should prune a branch of discovery, not abort the crawl.
    """
    text = _maybe_gunzip(xml)
    if not text.strip():
        return SitemapResult(kind="unknown")
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return SitemapResult(kind="unknown")

    root_name = _localname(root.tag)

    if root_name == "sitemapindex":
        children: list[str] = []
        for node in root:
            if _localname(node.tag) != "sitemap":
                continue
            loc = _text(_find_child(node, "loc"))
            if loc:
                children.append(loc)
        return SitemapResult(urls=[], sitemaps=children, kind="sitemapindex")

    if root_name == "urlset":
        return SitemapResult(
            urls=[e for e in (_parse_url_node(n) for n in root if _localname(n.tag) == "url") if e],
            sitemaps=[],
            kind="urlset",
        )

    return SitemapResult(kind="unknown")


def _find_child(parent: ET.Element, name: str) -> ET.Element | None:
    for child in parent:
        if _localname(child.tag) == name:
            return child
    return None


def _parse_url_node(node: ET.Element) -> SitemapEntry | None:
    loc = _text(_find_child(node, "loc"))
    if not loc:
        return None  # a <url> without a <loc> is unusable

    lastmod = parse_lastmod(_text(_find_child(node, "lastmod")))
    changefreq = _text(_find_child(node, "changefreq"))
    priority = _parse_priority(_text(_find_child(node, "priority")))

    news_title = news_published = news_publication = None
    images: list[str] = []
    videos: list[str] = []

    for child in node:
        name = _localname(child.tag)
        if name == "news":
            news_title, news_published, news_publication = _parse_news(child)
        elif name == "image":
            url = _text(_find_child(child, "loc"))
            if url:
                images.append(url)
        elif name == "video":
            url = _text(_find_child(child, "content_loc")) or _text(
                _find_child(child, "player_loc")
            )
            if url:
                videos.append(url)

    return SitemapEntry(
        loc=loc,
        lastmod=lastmod,
        changefreq=changefreq.lower() if changefreq else None,
        priority=priority,
        news_title=news_title,
        news_published=news_published,
        news_publication=news_publication,
        images=tuple(images),
        videos=tuple(videos),
    )


def _parse_news(node: ET.Element) -> tuple[str | None, datetime | None, str | None]:
    """Pull title/date/publication out of a ``<news:news>`` block."""
    title = _text(_find_child(node, "title"))
    published = parse_lastmod(_text(_find_child(node, "publication_date")))
    publication = None
    pub_node = _find_child(node, "publication")
    if pub_node is not None:
        publication = _text(_find_child(pub_node, "name"))
    return title, published, publication


# --------------------------------------------------------------------------
# Recursive discovery
# --------------------------------------------------------------------------


async def discover(
    fetch: FetchFn,
    roots: Iterable[str],
    *,
    max_sitemaps: int = 50,
    max_depth: int = 3,
) -> list[SitemapEntry]:
    """Walk sitemap indexes breadth-first and return every URL entry found.

    Three guards, all load-bearing:

    * **visited set** -- sitemaps reference each other, sometimes in cycles
      (an index that lists itself is a real and common misconfiguration).
      Without it this function never terminates.
    * **max_sitemaps** -- caps total *fetches*, so a site with 40k child
      sitemaps cannot consume the entire crawl budget before a single page is
      fetched.
    * **max_depth** -- indexes nest, but legitimately only two or three deep;
      anything deeper is a generator loop.

    ``fetch`` is injected (``await fetch(url) -> str | bytes``) so this is
    fully testable offline and so the live crawl can route sitemap fetches
    through its own rate limiter. A fetch that raises prunes that branch and
    the walk continues -- one 404 child sitemap is not a crawl failure.
    """
    queue: list[tuple[str, int]] = [(url, 0) for url in roots if url]
    visited: set[str] = set()
    entries: list[SitemapEntry] = []
    seen_locs: set[str] = set()
    fetched = 0

    while queue:
        if fetched >= max_sitemaps:
            break
        url, depth = queue.pop(0)
        if url in visited or depth > max_depth:
            continue
        visited.add(url)

        try:
            payload = await fetch(url)
        except Exception:
            continue  # dead child sitemap -> prune, do not abort
        fetched += 1

        result = parse_sitemap(payload)

        for entry in result.urls:
            if entry.loc not in seen_locs:
                seen_locs.add(entry.loc)
                entries.append(entry)

        if depth < max_depth:
            for child in result.sitemaps:
                if child not in visited:
                    queue.append((child, depth + 1))

    return entries
