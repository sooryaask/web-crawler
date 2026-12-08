"""A ``Fetcher`` backed by Firecrawl's hosted scrape API.

Why this exists
---------------
``HttpFetcher`` issues the request itself, which means it sees exactly what
``curl`` sees: no JavaScript, no PDF text, no CAPTCHA-adjacent nonsense
handled for it. For a large slice of the real web that is enough -- Apple's
newsroom ships JSON-LD in the served HTML, GOV.UK is server-rendered -- and
when it is enough it is faster, free, and auditable end to end.

For the rest, Firecrawl renders in a real browser and parses PDFs. Swapping it
in behind the ``Fetcher`` protocol buys that capability without touching the
frontier, the extraction ladder, the validators or the report writer.

What this class does NOT take over
----------------------------------
**robots.txt and politeness stay ours.** ``crawl.py`` checks robots
(``crawl.py``, per-URL, before the fetch) and acquires the per-host token
bucket *before* calling any fetcher, so a URL this class never sees is a URL
Firecrawl is never asked for. That ordering is the whole reason this swap is
safe, and it must not be inverted.

This is deliberate rather than redundant. Firecrawl's README states it
respects robots.txt by default; its scrape-endpoint reference does not mention
robots.txt at all, and either way it is a third-party claim about a closed
system we cannot audit. This project's guarantee that WSJ yields zero pages is
a guarantee because *we* evaluate the rule. Delegating it to a vendor would
turn a verified property into a promise. Keeping our gate in front costs one
cached robots.txt lookup and keeps the property verified.

One honest caveat: the target host sees Firecrawl's IP, not ours, so our
per-host pacing no longer describes what that host experiences from the
internet at large. It still bounds what we *cause*, which is the part we can
be responsible for.

Credits are real money
----------------------
Every scrape is billed. A 500-page crawl is 500 credits against a free tier of
1,000/month, so this fetcher is never the default: it is opt-in per run, it
counts what it spends, and ``max_credits`` stops the crawl rather than
quietly draining an account. A fetcher that can silently spend money should
behave like one.

Two format decisions worth knowing
----------------------------------
``formats: ["rawHtml"]``, not ``"html"``. Firecrawl's ``html`` is *cleaned*
HTML, and the cleaning strips ``<script>``, ``<style>``, ``<noscript>``,
``<meta>`` and ``<head>``. That would remove
``<script type="application/ld+json">`` and the ``og:``/``article:`` meta
tags -- rungs one and two of the three-rung extraction ladder in
``parser.py``. Extraction would not error; it would quietly fall back to DOM
scraping and get worse. ``rawHtml`` keeps the document intact.

``maxAge: 0``, not the default. Firecrawl's default ``maxAge`` is 172800000 ms
-- two days -- so by default it may answer from cache. This crawler stamps
``Page.fetched_at`` with the wall clock and feeds change observations to the
recrawl estimator in ``schedule.py``; a two-day-old body presented as fresh
corrupts both the report's dates and the estimator's change-rate. Caching is
a legitimate way to save credits, so it stays available via ``max_age_ms``,
but it has to be asked for.

An unresolved question, and the instrument for it
-------------------------------------------------
Firecrawl's docs describe ``rawHtml`` as "unmodified HTML as received from the
page" without saying whether that is captured before or after the browser runs
JavaScript. The existence of a separate ``rawBase64`` format, documented as
the "original HTTP response body", implies ``rawHtml`` is the rendered DOM --
otherwise the two would be the same thing. That reading is probably right, and
it is still an inference.

It is also cheaply decidable: ``quotes.toscrape.com/js/`` serves zero quote
nodes in its HTTP response and ten after JavaScript runs.
``scripts/firecrawl_probe.py`` fetches exactly that page and counts the nodes,
which settles the question for one credit. Run it before trusting this fetcher
on a JS-heavy target.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any, Final, Mapping

import httpx

from crawler.contracts import CrawlConfig, FetchError, Page
from crawler.credentials import ensure_env_loaded
from crawler.fetcher import RETRY_STATUSES, _media_type

__all__ = [
    "FIRECRAWL_KEY_ENV",
    "FIRECRAWL_BASE_ENV",
    "DEFAULT_API_BASE",
    "FirecrawlError",
    "FirecrawlFetcher",
]

FIRECRAWL_KEY_ENV: Final[str] = "FIRECRAWL_API_KEY"
FIRECRAWL_BASE_ENV: Final[str] = "FIRECRAWL_API_URL"
DEFAULT_API_BASE: Final[str] = "https://api.firecrawl.dev/v2"
SIGNUP_URL: Final[str] = "https://firecrawl.dev"

# Firecrawl's own limits on the scrape endpoint's `timeout` field (ms).
_MIN_SCRAPE_MS: Final[int] = 1_000
_MAX_SCRAPE_MS: Final[int] = 300_000
# Browser rendering routinely outlasts a plain HTTP fetch, so the floor here is
# higher than CrawlConfig.timeout (20s) would give. A JS page that needs 25s is
# ordinary, not pathological.
_FLOOR_SCRAPE_MS: Final[int] = 30_000
# Our client must outlive Firecrawl's own deadline or we abort before they
# answer and pay for a scrape we then throw away.
_CLIENT_MARGIN_S: Final[float] = 15.0

# Firecrawl-side statuses worth another attempt. All three are states where no
# scrape completed, so a retry does not double-bill.
_RETRY_FIRECRAWL_STATUSES: Final[frozenset[int]] = frozenset({429, 500, 502, 503})


class FirecrawlError(RuntimeError):
    """A Firecrawl API call failed in a way the caller should see."""


def _scrub(text: str, secret: str | None) -> str:
    """Remove the API key from *text*.

    The key travels in an ``Authorization`` header rather than a URL, so it
    should never appear in a message -- but ``httpx`` exceptions and
    ``request.headers`` reprs have a habit of carrying more than you expect,
    and a credential in a log is a credential on disk.
    """
    if not secret:
        return text
    return text.replace(secret, "<redacted>")


class FirecrawlFetcher:
    """``Fetcher`` implementation over ``POST {api_base}/scrape``.

    Satisfies the same protocol as ``HttpFetcher``: ``get()`` returns a
    ``Page`` for anything that produced a response (including a 404 from the
    target) and a ``FetchError`` for anything that did not.

    Args:
        config: crawl config; supplies timeout, user agent and content-type
            allowlist.
        api_key: Firecrawl key. Defaults to ``$FIRECRAWL_API_KEY`` (seeded
            from ``.env``). Firecrawl also serves unauthenticated callers at a
            lower rate limit, so ``None`` is allowed rather than fatal.
        api_base: override for self-hosted or the local binary. Defaults to
            ``$FIRECRAWL_API_URL`` then the hosted API.
        client: injectable ``httpx.AsyncClient``; the tests pass a
            ``MockTransport`` client so none of this touches the network.
        max_age_ms: accept a cached body up to this old. ``0`` forces a fresh
            fetch -- see the module docstring on why that is the default.
        wait_for_ms: extra settle time after load, on top of Firecrawl's own
            smart wait.
        only_main_content: Firecrawl's boilerplate stripper. Off, because this
            crawler needs the whole document: ``parser.links()`` harvests nav
            links to drive the frontier, and stripping the nav would starve it.
        max_credits: stop fetching once this many scrapes have been billed.
            ``None`` means no ceiling.
        country: ISO alpha-2 for geo-routing (``"gb"`` for UK-local results).
    """

    def __init__(
        self,
        config: CrawlConfig | None = None,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        client: httpx.AsyncClient | None = None,
        max_age_ms: int = 0,
        wait_for_ms: int = 0,
        only_main_content: bool = False,
        max_credits: int | None = None,
        country: str | None = None,
        max_retries: int | None = None,
        backoff_base: float = 0.5,
    ) -> None:
        ensure_env_loaded()
        self.config = config or CrawlConfig()
        self._key = (api_key if api_key is not None
                     else os.environ.get(FIRECRAWL_KEY_ENV, "").strip()) or None
        base = (api_base if api_base is not None
                else os.environ.get(FIRECRAWL_BASE_ENV, "").strip()) or DEFAULT_API_BASE
        self._base = base.rstrip("/")

        self._max_age_ms = max(0, int(max_age_ms))
        self._wait_for_ms = max(0, int(wait_for_ms))
        self._only_main_content = bool(only_main_content)
        self._max_credits = max_credits
        self._country = country
        self._max_retries = (self.config.max_retries if max_retries is None
                             else max_retries)
        self._backoff_base = backoff_base

        self._scrape_ms = min(
            _MAX_SCRAPE_MS,
            max(_MIN_SCRAPE_MS, _FLOOR_SCRAPE_MS, int(self.config.timeout * 1000)),
        )

        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._scrape_ms / 1000 + _CLIENT_MARGIN_S),
            headers={"Content-Type": "application/json"},
        )
        self._closed = False
        self._credits = 0
        self._stats: dict[str, Any] = {
            "requests": 0, "pages": 0, "credits": 0, "retries": 0,
            "status": {}, "errors": {}, "cached": 0,
        }

    # -- introspection ----------------------------------------------------

    @property
    def credits_used(self) -> int:
        """Billable scrapes completed by this instance."""
        return self._credits

    @property
    def authenticated(self) -> bool:
        return self._key is not None

    def stats(self) -> dict[str, Any]:
        return {**self._stats, "credits": self._credits}

    def budget_exhausted(self) -> bool:
        return self._max_credits is not None and self._credits >= self._max_credits

    # -- Fetcher protocol -------------------------------------------------

    async def get(self, url: str, *, depth: int = 0) -> Page | FetchError:
        if self._closed:
            raise RuntimeError("fetcher is closed")
        if self.budget_exhausted():
            return self._error(
                url, "credits", depth,
                f"local credit budget of {self._max_credits} reached; "
                f"raise --firecrawl-max-credits to continue",
            )

        started = datetime.now(timezone.utc)
        last: Page | FetchError | None = None
        for attempt in range(1, self._max_retries + 1):
            final = attempt == self._max_retries
            self._stats["requests"] += 1
            result = await self._attempt(url, depth=depth, started=started)

            if isinstance(result, _Retryable):
                last = result.error
                if final:
                    break
                self._stats["retries"] += 1
                await asyncio.sleep(
                    result.retry_after
                    if result.retry_after is not None
                    else self._backoff_base * (2 ** (attempt - 1))
                )
                continue
            return result

        return last if last is not None else self._error(
            url, "other", depth, "no attempt produced a result"
        )

    async def aclose(self) -> None:
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    # -- internals --------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        return h

    def _body(self, url: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "url": url,
            # rawHtml ONLY: `html` strips <script>/<meta>/<head> and would
            # silently disable the JSON-LD and meta rungs of the ladder.
            "formats": ["rawHtml"],
            "onlyMainContent": self._only_main_content,
            "maxAge": self._max_age_ms,
            "timeout": self._scrape_ms,
        }
        if self._wait_for_ms:
            body["waitFor"] = self._wait_for_ms
        if self._country:
            body["location"] = {"country": self._country}
        # Pass our identifying User-Agent through, so a site operator reading
        # their logs still sees a contactable agent rather than only a vendor.
        if self.config.user_agent:
            body["headers"] = {"User-Agent": self.config.user_agent}
        return body

    def _error(self, url: str, kind: str, depth: int, detail: str) -> FetchError:
        self._stats["errors"][kind] = self._stats["errors"].get(kind, 0) + 1
        return FetchError(
            url=url, kind=kind, detail=_scrub(detail, self._key), depth=depth
        )

    async def _attempt(
        self, url: str, *, depth: int, started: datetime
    ) -> Page | FetchError | "_Retryable":
        try:
            response = await self._client.post(
                f"{self._base}/scrape",
                content=json.dumps(self._body(url)).encode("utf-8"),
                headers=self._headers(),
            )
        except httpx.TimeoutException as exc:
            return _Retryable(
                self._error(url, "timeout", depth, f"{type(exc).__name__}: {exc}")
            )
        except httpx.HTTPError as exc:
            return _Retryable(
                self._error(url, "network", depth, f"{type(exc).__name__}: {exc}")
            )

        status = response.status_code
        if status != 200:
            return self._from_api_error(url, response, depth)

        try:
            payload = response.json()
        except ValueError as exc:
            return self._error(
                url, "other", depth, f"Firecrawl returned non-JSON: {exc}"
            )
        if not isinstance(payload, dict):
            return self._error(
                url, "other", depth,
                f"Firecrawl returned {type(payload).__name__}, expected an object",
            )
        if not payload.get("success"):
            detail = _text(payload.get("error")) or "no error message given"
            return self._error(url, "other", depth, f"Firecrawl declined: {detail}")

        return self._to_page(url, payload, depth=depth, started=started)

    def _from_api_error(
        self, url: str, response: httpx.Response, depth: int
    ) -> FetchError | "_Retryable":
        """Map a non-200 from *Firecrawl itself* onto a FetchError.

        Note the asymmetry with ``_to_page``: this is Firecrawl failing, which
        is an infrastructure problem. A 404 from the *target site* arrives
        inside a 200 envelope and becomes a perfectly good ``Page``.
        """
        status = response.status_code
        code, message = _api_error_fields(response)
        suffix = f" ({code})" if code else ""
        detail = f"Firecrawl HTTP {status}{suffix}: {message}"

        if status == 402:
            # Out of credits. Never retry, and make it unmistakable: this is
            # the one failure that will not fix itself.
            return self._error(
                url, "credits", depth,
                f"{detail} -- Firecrawl account is out of credits; "
                f"top up or switch back to --fetcher http",
            )
        if status in (401, 403):
            hint = ("no FIRECRAWL_API_KEY set; unauthenticated callers get a low "
                    f"rate limit -- sign up at {SIGNUP_URL}"
                    if not self._key else "check FIRECRAWL_API_KEY")
            return self._error(url, "auth", depth, f"{detail} -- {hint}")
        if status == 408:
            return _Retryable(self._error(url, "timeout", depth, detail))
        if status in _RETRY_FIRECRAWL_STATUSES:
            return _Retryable(
                self._error(url, "network", depth, detail),
                retry_after=_retry_after_seconds(response.headers),
            )
        return self._error(url, "other", depth, detail)

    def _to_page(
        self, url: str, payload: Mapping[str, Any], *, depth: int, started: datetime
    ) -> Page | FetchError:
        data = payload.get("data")
        if not isinstance(data, dict):
            return self._error(
                url, "other", depth, "Firecrawl success envelope carried no data object"
            )
        meta = data.get("metadata")
        meta = meta if isinstance(meta, dict) else {}

        html = data.get("rawHtml")
        if not isinstance(html, str):
            # We asked for rawHtml and did not get a string. Either the account
            # cannot serve that format or the response shape changed. Both are
            # ours to fix, so say so rather than returning an empty Page that
            # would read downstream as "this site has no content".
            return self._error(
                url, "bad_type", depth,
                "Firecrawl returned no rawHtml string (asked for "
                "formats=['rawHtml']); got keys: "
                + ", ".join(sorted(k for k in data if k != "metadata")),
            )

        # The TARGET's status, not Firecrawl's. Absent it, a body we were
        # handed is a 200 by construction.
        status = _int_or(meta.get("statusCode"), 200)
        final_url = _text(meta.get("url")) or _text(meta.get("sourceURL")) or url
        content_type = _text(meta.get("contentType")) or "text/html"

        media = _media_type(content_type)
        allowed = self.config.allowed_content_types
        if allowed and media and media not in allowed:
            return self._error(
                url, "bad_type", depth,
                f"content-type {media!r} is not in the allowlist",
            )

        self._credits += 1
        self._stats["pages"] += 1
        self._stats["status"][status] = self._stats["status"].get(status, 0) + 1
        if self._max_age_ms and _is_cached(data, meta):
            self._stats["cached"] += 1

        finished = datetime.now(timezone.utc)
        return Page(
            url=url,
            final_url=final_url,
            status=status,
            text=html,
            # Firecrawl does not return the target's response headers, and
            # inventing plausible ones would be worse than returning none:
            # downstream code checks `headers` for real signals like
            # Last-Modified, and a fabricated value is indistinguishable from
            # a measured one. The one header we can state truthfully is the
            # content type.
            headers={"content-type": content_type},
            fetched_at=finished,
            elapsed_ms=max(0, int((finished - started).total_seconds() * 1000)),
            content_type=content_type,
            encoding="utf-8",
            redirect_chain=((url, final_url) if final_url != url else ()),
            depth=depth,
        )


class _Retryable:
    """Internal marker: this attempt failed but another is worth making."""

    __slots__ = ("error", "retry_after")

    def __init__(self, error: FetchError, retry_after: float | None = None) -> None:
        self.error = error
        self.retry_after = retry_after


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _int_or(value: Any, default: int) -> int:
    # `bool` is an `int` subclass, so a JSON `true` would otherwise become 1.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(value)


def _is_cached(data: Mapping[str, Any], meta: Mapping[str, Any]) -> bool:
    for source in (data, meta):
        for key in ("cached", "fromCache", "cacheHit"):
            if source.get(key) is True:
                return True
    return False


def _api_error_fields(response: httpx.Response) -> tuple[str, str]:
    try:
        body = response.json()
    except ValueError:
        return "", (response.text or "")[:200].strip()
    if not isinstance(body, dict):
        return "", str(body)[:200]
    return _text(body.get("code")), (
        _text(body.get("error")) or _text(body.get("message")) or "no message"
    )


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    from crawler.fetcher import parse_retry_after

    return parse_retry_after(headers.get("retry-after"))
