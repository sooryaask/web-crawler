"""HTTP fetching (algorithm A11): defensive, streaming, retry-aware.

The whole point of this module is to never let a single hostile or broken
response take down a long crawl. Four things do most of that work:

1. **Page vs FetchError.** A 404 or a 500 is a *successful* fetch of an error
   page and comes back as a ``Page``. ``FetchError`` is reserved for "no
   response at all" (DNS, timeout, TLS, refused) plus the cases where we
   deliberately refused to finish (too large, wrong type, redirect cycle).
   They need opposite retry policies, so conflating them guarantees you either
   hammer 404s or give up on transient blips.
2. **Streaming size guard.** ``Content-Length`` is checked as a fast path and
   then distrusted, because it is routinely absent (chunked/close-framed) or
   simply wrong. The limit is enforced chunk by chunk while reading, so a 12 MB
   or infinite body costs us one buffer, not a crawl.
3. **Narrow retries.** Only timeouts, connection failures and 429/502/503/504
   are retried. A 404 will still be a 404 on the fourth attempt; retrying
   non-429 4xx is pure waste and, aimed at a live site, indistinguishable from
   abuse.
4. **Encoding ladder.** Header charset, then a ``<meta charset>`` sniff, then
   UTF-8 with replacement -- with one defensive twist described in
   :func:`decode_body`. Mojibake is almost always decided here, and every
   downstream extractor inherits the mistake.
"""

from __future__ import annotations

import asyncio
import random
import re
import socket
import ssl
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Final
from urllib.parse import urljoin, urlsplit

import httpx

from .contracts import CrawlConfig, FetchError, Page

__all__ = [
    "HttpFetcher",
    "DnsCache",
    "RETRY_STATUSES",
    "RETRYABLE_KINDS",
    "decode_body",
    "looks_binary",
    "meta_charset",
    "parse_retry_after",
]


# --------------------------------------------------------------------------
# Policy constants
# --------------------------------------------------------------------------

RETRY_STATUSES: Final[frozenset[int]] = frozenset({429, 502, 503, 504})
"""Statuses worth a second attempt. Note what is *absent*: 404, 403, 410, 400.

Those are stable answers about the resource, not transient failures."""

RETRYABLE_KINDS: Final[frozenset[str]] = frozenset({"timeout", "refused", "dns", "network"})
"""FetchError kinds worth a second attempt.

``tls``, ``too_large``, ``bad_type``, ``redirect_loop`` and
``too_many_redirects`` are deterministic: the identical request will fail the
identical way, so a retry only spends time and someone else's bandwidth."""

READ_CHUNK: Final[int] = 64 * 1024
DEFAULT_DNS_TTL: Final[float] = 300.0
DEFAULT_BACKOFF_BASE: Final[float] = 0.25
DEFAULT_BACKOFF_CAP: Final[float] = 10.0
MAX_RETRY_AFTER: Final[float] = 60.0
"""Cap on an honoured ``Retry-After``. A server asking us to wait an hour is
telling us to go away; the frontier should re-queue the URL instead of parking
a worker on it."""

_SNIFF_WINDOW: Final[int] = 4096

_LEGACY_SINGLE_BYTE: Final[frozenset[str]] = frozenset(
    {
        "ascii",
        "us-ascii",
        "latin-1",
        "latin1",
        "iso-8859-1",
        "iso8859-1",
        "iso-8859-15",
        "cp1252",
        "windows-1252",
    }
)
"""Charsets that *cannot* raise on bad input, so trusting them hides the bug."""

_BINARY_MAGIC: Final[tuple[bytes, ...]] = (
    b"\x89PNG\r\n\x1a\n",  # png
    b"GIF87a",
    b"GIF89a",
    b"\xff\xd8\xff",  # jpeg
    b"%PDF-",
    b"PK\x03\x04",  # zip / docx / jar
    b"\x1f\x8b",  # gzip
    b"BZh",
    b"\x7fELF",
    b"RIFF",
    b"OggS",
    b"\x00\x00\x01\x00",  # ico
    b"MZ",  # pe
)

_META_CHARSET_RE: Final[re.Pattern[bytes]] = re.compile(
    rb"""<meta[^>]+charset\s*=\s*["']?\s*([a-zA-Z0-9_:.+-]+)""", re.IGNORECASE
)
_RETRY_AFTER_SECONDS_RE: Final[re.Pattern[str]] = re.compile(r"^\d+(?:\.\d+)?$")


# --------------------------------------------------------------------------
# Small pure helpers (unit-testable without a socket)
# --------------------------------------------------------------------------


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Parse ``Retry-After`` in both legal forms, returning seconds from now.

    RFC 9110 allows delay-seconds (``Retry-After: 120``) *and* an HTTP-date
    (``Retry-After: Wed, 21 Oct 2026 07:28:00 GMT``). Real servers use both, so
    handling only the integer form means silently ignoring half the hints a
    rate-limited site gives you. Returns ``None`` when absent/unparseable and
    never a negative delay (a date already in the past means "retry now").
    """
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    if _RETRY_AFTER_SECONDS_RE.match(raw):
        return max(0.0, float(raw))
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    reference = now or datetime.now(timezone.utc)
    return max(0.0, (when - reference).total_seconds())


def looks_binary(prefix: bytes) -> bool:
    """True if ``prefix`` is clearly not text, whatever the headers claim.

    Needed because ``Content-Type: text/html`` on a PNG is common enough to be
    boring, and a binary blob that reaches the parser produces either garbage
    "text" or a confusing crash several stages later. NUL bytes are the giveaway
    for the formats without a recognisable magic number.
    """
    if not prefix:
        return False
    for magic in _BINARY_MAGIC:
        if prefix.startswith(magic):
            return True
    window = prefix[:1024]
    if b"\x00" in window:
        return True
    # A high share of C0 control bytes (excluding tab/LF/CR/FF) means binary.
    controls = sum(1 for b in window if b < 0x09 or (0x0E <= b < 0x20))
    return controls > max(8, len(window) // 32)


def meta_charset(body: bytes) -> str | None:
    """Pull a charset out of an HTML ``<meta>`` tag in the first few KB."""
    match = _META_CHARSET_RE.search(body[:_SNIFF_WINDOW])
    if match is None:
        return None
    try:
        return match.group(1).decode("ascii").strip().lower() or None
    except UnicodeDecodeError:  # pragma: no cover - group is ASCII by construction
        return None


def _try_decode(body: bytes, charset: str) -> str | None:
    try:
        return body.decode(charset, errors="strict")
    except (UnicodeDecodeError, LookupError):
        return None


def decode_body(body: bytes, declared: str | None) -> tuple[str, str]:
    """Decode a response body, returning ``(text, encoding_actually_used)``.

    The ladder is: declared charset -> ``<meta charset>`` -> UTF-8 ->
    UTF-8 with ``errors="replace"`` (which cannot fail, so there is always an
    answer).

    One deliberate deviation: when the declared charset is a legacy single-byte
    one (latin-1, cp1252, ascii...) **and** the bytes are valid UTF-8 with
    non-ASCII in them, UTF-8 wins. Those charsets map every possible byte to
    some character, so they never error -- they just quietly turn ``café``
    into ``cafÃ©``. Since a mislabelled UTF-8 document is far more likely than a
    latin-1 document that happens to be valid multi-byte UTF-8, preferring
    UTF-8 here is the choice that produces correct text in practice.
    """
    declared_norm = (declared or "").strip().lower().strip('"\'') or None

    if declared_norm:
        if declared_norm in _LEGACY_SINGLE_BYTE and not body.isascii():
            as_utf8 = _try_decode(body, "utf-8")
            if as_utf8 is not None:
                return as_utf8, "utf-8"
        text = _try_decode(body, declared_norm)
        if text is not None:
            return text, declared_norm

    sniffed = meta_charset(body)
    if sniffed and sniffed != declared_norm:
        text = _try_decode(body, sniffed)
        if text is not None:
            return text, sniffed

    text = _try_decode(body, "utf-8")
    if text is not None:
        return text, "utf-8"

    return body.decode("utf-8", errors="replace"), "utf-8/replace"


def _media_type(content_type: str | None) -> str:
    """Bare media type: ``text/html; charset=utf-8`` -> ``text/html``."""
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


def _charset_of(content_type: str | None) -> str | None:
    if not content_type:
        return None
    for part in content_type.split(";")[1:]:
        key, _, value = part.partition("=")
        if key.strip().lower() == "charset":
            return value.strip().strip('"\'') or None
    return None


def _default_port(scheme: str) -> int:
    return 443 if scheme.lower() == "https" else 80


# --------------------------------------------------------------------------
# DNS cache (A11)
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _DnsEntry:
    addrs: tuple[str, ...]
    expires_at: float
    error: str | None = None


class DnsCache:
    """TTL cache of ``host -> addresses``, resolved on the event loop.

    WHY a crawler needs this: the Mercator papers single out DNS as a top
    bottleneck -- a stock resolver call is synchronous, can take hundreds of
    milliseconds, and a crawl issues one per URL. Caching per host collapses
    thousands of lookups into one, and the hit rate is a genuinely useful health
    metric (a low rate means the frontier is thrashing between hosts).

    WHY we resolve with ``loop.getaddrinfo`` and not ``socket.getaddrinfo``:
    the blocking call parks the *entire* event loop for the duration, so one
    slow NS turns a 200-connection crawler into a single-threaded one. The loop
    version runs it in a thread pool.

    WHY the result is never substituted into the URL: rewriting
    ``https://example.com/`` to ``https://93.184.216.34/`` breaks TLS SNI and
    certificate validation, and breaks every virtually-hosted site (the vast
    majority), because the ``Host`` header and SNI name are what select the
    site. So the cache is used for *pre-resolution* -- warming the OS/resolver
    path and failing fast on dead hosts -- and for metrics. The connection
    itself is still made by name.
    """

    def __init__(self, ttl: float = DEFAULT_DNS_TTL, *, negative_ttl: float = 10.0) -> None:
        self._ttl = ttl
        self._negative_ttl = negative_ttl
        self._entries: dict[str, _DnsEntry] = {}
        self._hits = 0
        self._misses = 0
        self._errors = 0
        self._expired = 0

    async def resolve(self, host: str, port: int = 80) -> tuple[str, ...]:
        """Return cached or freshly resolved addresses. Raises ``OSError`` on failure."""
        now = time.monotonic()
        entry = self._entries.get(host)
        if entry is not None:
            if entry.expires_at > now:
                self._hits += 1
                if entry.error is not None:
                    raise OSError(entry.error)
                return entry.addrs
            self._expired += 1
            del self._entries[host]

        self._misses += 1
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            self._errors += 1
            detail = f"{type(exc).__name__}: {exc}"
            self._entries[host] = _DnsEntry((), now + self._negative_ttl, error=detail)
            raise
        addrs = tuple(dict.fromkeys(str(info[4][0]) for info in infos))
        self._entries[host] = _DnsEntry(addrs, now + self._ttl)
        return addrs

    def stats(self) -> dict[str, Any]:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "errors": self._errors,
            "expired": self._expired,
            "entries": len(self._entries),
            "hit_rate": (self._hits / total) if total else 0.0,
        }

    def clear(self) -> None:
        self._entries.clear()


# --------------------------------------------------------------------------
# The fetcher
# --------------------------------------------------------------------------


class HttpFetcher:
    """``Fetcher`` implementation over ``httpx.AsyncClient``.

    Redirects are followed manually (``follow_redirects=False`` on the client)
    because we need the full chain in ``Page.redirect_chain``, loop detection,
    and the ability to apply the content-type and size guards to the *final*
    response only -- none of which httpx's internal redirect handling exposes.
    """

    def __init__(
        self,
        config: CrawlConfig | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_cap: float = DEFAULT_BACKOFF_CAP,
        dns_ttl: float = DEFAULT_DNS_TTL,
        prefetch_dns: bool = True,
        http2: bool = False,
    ) -> None:
        self.config = config or CrawlConfig()
        # NOTE: CrawlConfig has no backoff/dns knobs, so they are constructor
        # arguments here; tests shrink backoff_base to keep the suite fast.
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._prefetch_dns = prefetch_dns
        self.dns = DnsCache(dns_ttl)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            http2=http2,
            follow_redirects=False,  # we drive redirects ourselves, see class docstring
            timeout=httpx.Timeout(self.config.timeout),
            headers={
                "User-Agent": self.config.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.1",
                "Accept-Language": "en",
            },
            limits=httpx.Limits(
                max_connections=max(self.config.concurrency * 2, 10),
                max_keepalive_connections=max(self.config.concurrency, 5),
            ),
        )
        self._closed = False
        self._stats: dict[str, Any] = {
            "requests": 0,
            "pages": 0,
            "bytes": 0,
            "wire_bytes": 0,
            "retries": 0,
            "redirects": 0,
            "status": {},
            "errors": {},
        }

    # -- Fetcher protocol -------------------------------------------------

    async def get(self, url: str, *, depth: int = 0) -> Page | FetchError:
        """Fetch ``url``, retrying only what is worth retrying.

        Returns a ``Page`` for any completed response (2xx/3xx-exhausted/4xx/5xx)
        and a ``FetchError`` when no usable response was obtained.
        """
        attempts_allowed = max(0, self.config.max_retries) + 1
        result: Page | FetchError = FetchError(url=url, kind="other", detail="not attempted", depth=depth)

        for attempt in range(1, attempts_allowed + 1):
            result = await self._attempt(url, depth=depth, attempt=attempt)
            last = attempt >= attempts_allowed

            if isinstance(result, Page):
                if result.status in RETRY_STATUSES and not last:
                    delay = parse_retry_after(result.headers.get("retry-after"))
                    await self._sleep_before_retry(attempt, retry_after=delay)
                    continue
                self._stats["pages"] += 1
                return result

            if result.kind in RETRYABLE_KINDS and not last:
                await self._sleep_before_retry(attempt, retry_after=None)
                continue

            error = replace(result, attempts=attempt)
            self._stats["errors"][error.kind] = self._stats["errors"].get(error.kind, 0) + 1
            return error

        # Retries exhausted on a retryable condition.
        if isinstance(result, Page):
            self._stats["pages"] += 1
            return result
        error = replace(result, attempts=attempts_allowed)
        self._stats["errors"][error.kind] = self._stats["errors"].get(error.kind, 0) + 1
        return error

    async def aclose(self) -> None:
        """Close the underlying client (idempotent)."""
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    # -- one attempt, including its redirect chain ------------------------

    async def _attempt(self, url: str, *, depth: int, attempt: int) -> Page | FetchError:
        config = self.config
        started = time.perf_counter()
        current = url
        visited: list[str] = [url]
        chain: list[str] = []

        for hop in range(config.max_redirects + 1):
            dns_error = await self._prefetch(current)
            if dns_error is not None:
                return FetchError(url=url, kind="dns", detail=dns_error, attempts=attempt, depth=depth)

            self._stats["requests"] += 1
            try:
                async with self._client.stream("GET", current) as response:
                    status = response.status_code
                    self._stats["status"][status] = self._stats["status"].get(status, 0) + 1

                    if response.has_redirect_location:
                        target = self._redirect_target(response, current)
                        self._stats["redirects"] += 1
                        if target in visited:
                            return FetchError(
                                url=url,
                                kind="redirect_loop",
                                detail=f"{current} -> {target} revisits the chain {visited}",
                                attempts=attempt,
                                depth=depth,
                            )
                        visited.append(target)
                        chain.append(target)
                        current = target
                        continue  # body intentionally unread; the CM closes it

                    guard = self._guard_headers(url, response, attempt=attempt, depth=depth)
                    if guard is not None:
                        return guard

                    body, overflow = await self._read_capped(response)
                    self._stats["wire_bytes"] += response.num_bytes_downloaded
                    self._stats["bytes"] += len(body)
                    if overflow:
                        return FetchError(
                            url=url,
                            kind="too_large",
                            detail=(
                                f"body exceeded max_body_bytes={config.max_body_bytes} "
                                f"(aborted after {len(body)} bytes)"
                            ),
                            attempts=attempt,
                            depth=depth,
                        )
                    if looks_binary(body[:1024]):
                        return FetchError(
                            url=url,
                            kind="bad_type",
                            detail=(
                                "body is binary despite "
                                f"Content-Type={response.headers.get('content-type')!r}"
                            ),
                            attempts=attempt,
                            depth=depth,
                        )

                    content_type = response.headers.get("content-type")
                    text, encoding = decode_body(body, _charset_of(content_type))
                    return Page(
                        url=url,
                        final_url=str(response.url),
                        status=status,
                        text=text,
                        headers=dict(response.headers),
                        fetched_at=datetime.now(timezone.utc),
                        elapsed_ms=int((time.perf_counter() - started) * 1000),
                        content_type=_media_type(content_type) or "application/octet-stream",
                        encoding=encoding,
                        redirect_chain=tuple(chain),
                        depth=depth,
                    )
            except httpx.HTTPError as exc:
                kind, detail = self._classify(exc)
                return FetchError(url=url, kind=kind, detail=detail, attempts=attempt, depth=depth)
            except (ssl.SSLError, ssl.CertificateError) as exc:  # pragma: no cover - defensive
                return FetchError(
                    url=url, kind="tls", detail=f"{type(exc).__name__}: {exc}", attempts=attempt, depth=depth
                )

        return FetchError(
            url=url,
            kind="too_many_redirects",
            detail=f"exceeded max_redirects={config.max_redirects}: {' -> '.join(visited)}",
            attempts=attempt,
            depth=depth,
        )

    # -- guards -----------------------------------------------------------

    def _guard_headers(
        self, url: str, response: httpx.Response, *, attempt: int, depth: int
    ) -> FetchError | None:
        """Reject on headers alone, before a single body byte is transferred.

        Order is deliberate: content-type first (a 2 GB video we will never
        parse should cost us zero bytes), then the ``Content-Length`` fast path.
        """
        config = self.config
        content_type = response.headers.get("content-type")
        media = _media_type(content_type)
        if media and config.allowed_content_types and media not in config.allowed_content_types:
            return FetchError(
                url=url,
                kind="bad_type",
                detail=f"content-type {media!r} not in {config.allowed_content_types}",
                attempts=attempt,
                depth=depth,
            )

        declared = response.headers.get("content-length")
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                length = -1
            if length > config.max_body_bytes:
                return FetchError(
                    url=url,
                    kind="too_large",
                    detail=f"Content-Length {length} > max_body_bytes {config.max_body_bytes}",
                    attempts=attempt,
                    depth=depth,
                )
        return None

    async def _read_capped(self, response: httpx.Response) -> tuple[bytes, bool]:
        """Stream the body, stopping the moment it passes ``max_body_bytes``.

        Returns ``(body_so_far, overflowed)``. The cap is enforced here and not
        only from ``Content-Length`` because that header is absent on every
        chunked/close-framed response and wrong on a depressing number of the
        rest -- and an endless body (a generator endpoint, a log tail, a zip
        bomb) advertises nothing at all. Leaving the context manager right after
        an overflow sends the connection close that stops the sender.

        The chunk that would cross the cap is discarded rather than appended, so
        the buffer never holds more than ``max_body_bytes``: the guard is a
        memory bound, and a bound you exceed by a chunk before noticing is not
        a bound.
        """
        cap = self.config.max_body_bytes
        buf = bytearray()
        async for chunk in response.aiter_bytes(READ_CHUNK):
            if len(buf) + len(chunk) > cap:
                return bytes(buf), True
            buf.extend(chunk)
        return bytes(buf), False

    # -- support ----------------------------------------------------------

    @staticmethod
    def _redirect_target(response: httpx.Response, current: str) -> str:
        nxt = response.next_request
        if nxt is not None:
            return str(nxt.url)
        return urljoin(current, response.headers.get("location", ""))

    async def _prefetch(self, url: str) -> str | None:
        """Warm the DNS cache for ``url``'s host. Returns an error string or None."""
        if not self._prefetch_dns:
            return None
        parts = urlsplit(url)
        host = parts.hostname
        if not host:
            return f"no host in URL {url!r}"
        port = parts.port or _default_port(parts.scheme)
        try:
            await self.dns.resolve(host, port)
        except OSError as exc:
            return f"could not resolve {host!r}: {exc}"
        return None

    @staticmethod
    def _classify(exc: BaseException) -> tuple[str, str]:
        """Map an httpx exception onto a ``FetchError.kind``."""
        detail = f"{type(exc).__name__}: {exc}"
        cause = exc.__cause__ or exc.__context__
        if isinstance(cause, (ssl.SSLError, ssl.CertificateError)):
            return "tls", detail
        if isinstance(exc, httpx.TimeoutException):
            return "timeout", detail
        if isinstance(exc, httpx.ProxyError):
            return "refused", detail
        if isinstance(exc, httpx.ConnectError):
            text = str(exc).lower()
            if "ssl" in text or "certificate" in text:
                return "tls", detail
            if "name or service not known" in text or "nodename nor servname" in text:
                return "dns", detail
            return "refused", detail
        if isinstance(exc, httpx.NetworkError):
            return "network", detail
        if isinstance(exc, httpx.RemoteProtocolError):
            return "network", detail
        if isinstance(exc, httpx.ProtocolError):
            return "other", detail
        if isinstance(exc, httpx.DecodingError):
            return "other", detail
        return "other", detail

    async def _sleep_before_retry(self, attempt: int, *, retry_after: float | None) -> None:
        """Exponential backoff with jitter, overridden by ``Retry-After``.

        Jitter matters at crawl scale: without it, a host that rate-limits a
        burst of our workers releases them all at the same instant and they
        collide again (and again) in lockstep.
        """
        self._stats["retries"] += 1
        if retry_after is not None:
            delay = min(retry_after, MAX_RETRY_AFTER)
        else:
            window = min(self._backoff_cap, self._backoff_base * (2 ** (attempt - 1)))
            delay = random.uniform(window / 2.0, window)
        if delay > 0:
            await asyncio.sleep(delay)

    # -- metrics ----------------------------------------------------------

    def dns_cache_stats(self) -> dict[str, Any]:
        """Hit/miss counters for the DNS cache (see :class:`DnsCache`)."""
        return self.dns.stats()

    def stats(self) -> dict[str, Any]:
        """Counters the orchestrator prints at the end of a run."""
        snapshot = {
            "requests": self._stats["requests"],
            "pages": self._stats["pages"],
            "bytes": self._stats["bytes"],
            "wire_bytes": self._stats["wire_bytes"],
            "retries": self._stats["retries"],
            "redirects": self._stats["redirects"],
            "status": dict(sorted(self._stats["status"].items())),
            "errors": dict(sorted(self._stats["errors"].items())),
            "dns": self.dns_cache_stats(),
        }
        return snapshot
