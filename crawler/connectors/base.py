"""Connector contract. FROZEN -- implementations code against this.

A connector fetches from ONE source's sanctioned route and returns `Finding`s.
It is the API-shaped sibling of the crawler's `Extractor`: same destination
(validated records with provenance), different transport.

Design rules every connector follows:

1. **Never defeat a block.** If the route needs a credential and none is set,
   return `unavailable(...)` with the signup URL. Do not fall back to scraping
   a source whose API you could not reach -- that is how a research tool ends
   up violating terms it was built to respect.
2. **Degrade, never raise.** A research run touching twelve sources must not
   die because one is down. Every failure becomes a `ConnectorResult` with
   `ok=False` and a reason.
3. **Provenance is not optional.** Every `Finding` carries the exact URL a
   human can open to check the claim, plus its authority tier.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, Sequence, runtime_checkable

from crawler.credentials import ensure_env_loaded
from crawler.sources import Access, Authority, Source


@dataclass(slots=True)
class Finding:
    """One retrieved item with its provenance.

    `url` must be a page a human can open to verify the content. An API
    endpoint is acceptable only when it is itself citable; otherwise record the
    human-facing permalink and keep the endpoint in `raw`.
    """

    source_key: str
    authority: Authority
    url: str
    title: str
    published: str | None = None
    summary: str = ""
    body: str = ""
    fields: dict[str, Any] = field(default_factory=dict)
    raw_endpoint: str = ""
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def is_primary(self) -> bool:
        return self.authority.is_primary


@dataclass(slots=True)
class ConnectorResult:
    source_key: str
    ok: bool
    findings: list[Finding] = field(default_factory=list)
    reason: str = ""          # why not ok, or a note when ok
    needs_key: str = ""       # env var to set, when that is the blocker
    signup: str = ""
    requests_made: int = 0
    elapsed_s: float = 0.0

    @property
    def count(self) -> int:
        return len(self.findings)


def unavailable(source: Source, reason: str) -> ConnectorResult:
    return ConnectorResult(
        source_key=source.key, ok=False, reason=reason,
        needs_key=source.env_key, signup=source.signup,
    )


def credential(source: Source) -> str | None:
    """The credential for `source`, or None.

    Seeds the environment from `.env` first (once per process, never
    overriding a real environment variable). Connectors that need a *second*
    variable -- Adzuna's app id, EPO's secret -- read it straight from
    `os.environ` immediately after calling this, so this one call is what
    makes `.env` visible to them too. Keep it that way: if a connector ever
    reads its second variable *before* calling this, it must call
    `ensure_env_loaded()` itself.
    """
    ensure_env_loaded()
    if not source.env_key:
        return None
    return os.environ.get(source.env_key, "").strip() or None


@runtime_checkable
class Connector(Protocol):
    source: Source

    async def search(self, query: str, *, limit: int = 25, **kw: Any) -> ConnectorResult:
        """Find items matching `query`. Must never raise."""
        ...

    async def aclose(self) -> None: ...
