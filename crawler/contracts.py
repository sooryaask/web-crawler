"""Frozen interfaces for the crawler.

IMMUTABLE during the parallel build phase. Every module codes against these
types; no implementation module may change them. If something here is genuinely
insufficient, stop and report it rather than editing around it -- a silent
divergence here is what makes parallel builds fail to compose.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Protocol, runtime_checkable

# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------

_CONTACT = os.environ.get("CRAWLER_CONTACT", "").strip()

USER_AGENT = (
    f"learning-crawler/0.1 (+research project; contact: {_CONTACT})"
    if _CONTACT
    else "learning-crawler/0.1 (+research project; set CRAWLER_CONTACT to identify)"
)
"""Honest, identifying User-Agent. Never impersonate a browser or a named bot:
sites make allow/deny decisions on this string and lying about it defeats the
whole point of reading robots.txt.

The contact comes from the CRAWLER_CONTACT environment variable rather than a
literal in this file. Two reasons: a personal address committed to a repo gets
published with it, and some sources (notably SEC EDGAR) require a declarative
contact in the header, which should be the operator's choice to supply rather
than something baked in. With the variable unset the crawler still identifies
itself honestly -- it just has no contact to offer."""


# --------------------------------------------------------------------------
# Data carried between stages
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Page:
    """One fetched HTTP response.

    `url` is the normalized URL we requested; `final_url` is where we landed
    after redirects. They differ whenever a redirect chain ran, and callers
    MUST resolve relative links against `final_url`, not `url` -- resolving
    against the pre-redirect URL is a classic source of 404 storms.
    """

    url: str
    final_url: str
    status: int
    text: str
    headers: Mapping[str, str]
    fetched_at: datetime
    elapsed_ms: int
    content_type: str = "text/html"
    encoding: str | None = None
    redirect_chain: tuple[str, ...] = ()
    depth: int = 0

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    @property
    def is_html(self) -> bool:
        return "html" in self.content_type.lower()


@dataclass(frozen=True, slots=True)
class FetchError:
    """A fetch that never produced a response (DNS, timeout, TLS, refused).

    Distinct from a Page with a 4xx/5xx status: that is a *successful* fetch of
    an error page, and the two need different retry policy.
    """

    url: str
    kind: str  # "timeout" | "dns" | "tls" | "refused" | "too_large" | "bad_type" | "other"
    detail: str
    attempts: int = 1
    depth: int = 0


@dataclass(slots=True)
class Record:
    """Fields extracted from one page, plus validation state.

    Mutable on purpose: Tier 1 validation appends to `flags` in place after the
    extractor returns.
    """

    url: str
    host: str
    fields: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    simhash: int = 0
    template: str = "unknown"
    extracted_at: datetime | None = None
    source: str = "dom"  # "json-ld" | "dom" | "api" | "rendered"

    @property
    def clean(self) -> bool:
        return not self.flags


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass(slots=True)
class CrawlConfig:
    """All tunables in one place. Defaults are deliberately polite."""

    seeds: tuple[str, ...] = ()
    sitemaps: tuple[str, ...] = ()

    # scope
    allowed_hosts: frozenset[str] = frozenset()
    same_host_only: bool = True
    max_depth: int = 5
    max_pages: int = 100
    max_pages_per_host: int = 10_000
    # Frontier capacity. Distinct from `max_pages` on purpose: the page budget
    # caps FETCHES, while this only bounds frontier memory. Tying the two
    # together collapses prioritisation, because URLs are admitted in document
    # order and the budget runs out before priority can choose anything.
    # 0 means "derive a generous default from max_pages".
    max_frontier: int = 0

    # politeness (A6/A7)
    concurrency: int = 8
    per_host_concurrency: int = 1
    min_host_interval: float = 1.0  # seconds; raised by robots Crawl-delay
    respect_robots: bool = True
    user_agent: str = USER_AGENT

    # fetching (A11)
    timeout: float = 20.0
    max_retries: int = 3
    max_body_bytes: int = 5 * 1024 * 1024
    max_redirects: int = 5
    # Must include the XML/text types, or sitemap.xml and robots.txt are
    # rejected by the content-type guard before their bodies are ever read --
    # which silently disables sitemap-driven discovery (A12).
    allowed_content_types: tuple[str, ...] = (
        "text/html",
        "application/xhtml+xml",
        "application/json",
        "application/xml",
        "text/xml",
        "text/plain",
    )

    # traps (A10)
    max_url_length: int = 2000
    max_repeated_segments: int = 3

    # dedupe (A4/A5)
    simhash_distance: int = 3
    bloom_capacity: int = 1_000_000
    bloom_error_rate: float = 0.01

    # validation
    validate_agent: bool = True
    repair_null_rate: float = 0.8
    repair_min_pages: int = 20

    # output
    db_path: str = "crawl.db"
    run_dir: str = "runs"


# --------------------------------------------------------------------------
# Protocols -- the seams the orchestrator talks through
# --------------------------------------------------------------------------


@runtime_checkable
class Frontier(Protocol):
    """URL queue + dedupe. Implementations: InMemoryFrontier, MercatorFrontier.

    `add` returns True if the URL was newly enqueued, False if it was a
    duplicate or out of scope -- the orchestrator uses that for its counters.
    """

    def add(self, url: str, *, priority: int = 0, depth: int = 0) -> bool: ...

    async def next(self) -> tuple[str, int] | None:
        """Return (url, depth) that is polite to fetch NOW, or None if drained.

        May block until a host's rate limit expires. Returning None must mean
        genuinely finished, not merely 'nothing ready yet' -- see `in_flight`.
        """
        ...

    def done(self, url: str) -> None:
        """Mark a URL's processing complete. MUST be called for every URL handed
        out by `next`, including failures, or termination (A13) never fires."""
        ...

    def in_flight(self) -> int: ...

    def pending(self) -> int: ...


@runtime_checkable
class Fetcher(Protocol):
    async def get(self, url: str, *, depth: int = 0) -> Page | FetchError: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class Extractor(Protocol):
    def extract(self, page: Page) -> Record: ...
    def links(self, page: Page) -> list[str]:
        """Absolute, un-normalized candidate links. Normalization is urls.py's
        job -- do not pre-filter here beyond dropping obvious non-links."""
        ...


@runtime_checkable
class Store(Protocol):
    def save_record(self, record: Record) -> None: ...
    def save_error(self, error: FetchError) -> None: ...
    def seen_urls(self) -> set[str]:
        """Completed URLs, for resuming a crawl without refetching."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class RobotsPolicy(Protocol):
    async def allowed(self, url: str) -> bool: ...
    async def crawl_delay(self, url: str) -> float | None: ...
    async def sitemaps_for(self, url: str) -> list[str]: ...


@runtime_checkable
class RateLimiter(Protocol):
    async def acquire(self, host: str) -> None:
        """Block until it is polite to hit `host`."""
        ...

    def penalize(self, host: str, *, retry_after: float | None = None) -> None:
        """Called on 429/503. Multiplicative decrease (AIMD)."""
        ...

    def reward(self, host: str) -> None:
        """Called on success. Additive recovery toward the configured floor."""
        ...
