"""robots.txt fetching, parsing and matching (algorithm A7).

Implements `contracts.RobotsPolicy`.

Why hand-rolled instead of `urllib.robotparser`: the stdlib parser predates the
de-facto extensions every large site now relies on -- `*` wildcards inside
paths, `$` end-anchors, and `Crawl-delay` -- and its handling of them differs
between versions. Matching rules is ~60 lines; guessing which stdlib quirk you
inherited is worse.

Fetching is injected (`fetch=`), so tests never touch the network. The default
uses an `httpx.AsyncClient` owned by this object.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Awaitable, Callable, Iterable
from urllib.parse import urlsplit

from .contracts import USER_AGENT, CrawlConfig, FetchError, Fetcher
from .urls import DEFAULT_PORTS, split_netloc

if TYPE_CHECKING:  # pragma: no cover - typing only
    import httpx

__all__ = ["Robots", "RobotsFile", "RobotsFetch"]


class _RobotsUnreachable(Exception):
    """The robots.txt fetch produced no response at all (DNS/TLS/timeout).

    Raised by the `Fetcher` adapter so a `FetchError` lands in the same
    fail-closed branch as a raw socket error.
    """

RobotsFetch = Callable[[str], Awaitable[tuple[int, str]]]
"""`async (robots_url) -> (status, body)`. Raising is allowed and is treated as
a network failure (deny-all)."""

DEFAULT_TTL = 24 * 60 * 60.0

# RFC 9309 semantics for the two failure classes.
_ALLOW_ALL = "allow_all"   # robots.txt is absent/unavailable -> nothing is denied
_DENY_ALL = "deny_all"     # robots.txt is unreachable -> assume we are unwelcome
_RULES = "rules"


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _Rule:
    allow: bool
    pattern: str
    regex: re.Pattern[str]
    specificity: int


@dataclass(slots=True)
class _Group:
    agents: list[str] = field(default_factory=list)
    rules: list[_Rule] = field(default_factory=list)
    crawl_delay: float | None = None


@dataclass(slots=True)
class RobotsFile:
    """A parsed robots.txt, or a sentinel for one of the failure modes."""

    mode: str = _RULES
    groups: list[_Group] = field(default_factory=list)
    sitemaps: list[str] = field(default_factory=list)

    # ---- agent group selection -------------------------------------------

    def _select(self, product_token: str, full_agent: str) -> list[_Group]:
        """Pick the groups that govern us.

        An exact/prefix match on our product token beats `User-agent: *`, and a
        longer matching token beats a shorter one, because robots.txt authors
        use specificity to carve out exceptions. All groups tied at the winning
        score are merged: files in the wild repeat the same agent header several
        times and expect the rules to accumulate.
        """
        scored: list[tuple[int, _Group]] = []
        for g in self.groups:
            best = -1
            for agent in g.agents:
                a = agent.lower().strip()
                if not a:
                    continue
                if a == "*":
                    best = max(best, 0)
                elif product_token.startswith(a) or a in full_agent:
                    # +1 so a 0-length specific match still outranks "*"
                    best = max(best, len(a) + 1)
            if best >= 0:
                scored.append((best, g))
        if not scored:
            return []
        top = max(s for s, _ in scored)
        return [g for s, g in scored if s == top]

    def rules_for(self, product_token: str, full_agent: str) -> list[_Rule]:
        out: list[_Rule] = []
        for g in self._select(product_token, full_agent):
            out.extend(g.rules)
        return out

    def delay_for(self, product_token: str, full_agent: str) -> float | None:
        """Crawl-delay for our agent, falling back to the `*` group.

        Allow/Disallow deliberately do NOT fall back -- a specific group fully
        replaces the wildcard group, which is what RFC 9309 requires. A delay
        is different: ignoring a site's stated `*` pacing just because it also
        named us in a rules-only group would be rude, and erring toward slower
        is always safe. Duplicate values resolve to the most polite (largest).
        """
        delays = [
            g.crawl_delay for g in self._select(product_token, full_agent) if g.crawl_delay is not None
        ]
        if not delays:
            delays = [
                g.crawl_delay
                for g in self.groups
                if g.crawl_delay is not None and any(a.strip() == "*" for a in g.agents)
            ]
        return max(delays) if delays else None


def _compile(pattern: str) -> re.Pattern[str]:
    """Translate a robots path pattern into an anchored regex.

    `*` is any run of characters, a trailing `$` anchors the end of the path,
    and everything else is literal. Patterns are always anchored at the start
    of the path (that is what "Disallow: /a" means).
    """
    anchored_end = pattern.endswith("$")
    body = pattern[:-1] if anchored_end else pattern
    rx = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile("^" + rx + ("$" if anchored_end else ""), re.DOTALL)


def _make_rule(allow: bool, value: str) -> _Rule | None:
    if not value:
        # An empty Disallow means "nothing is disallowed" and an empty Allow
        # means nothing at all; either way there is no rule to record.
        return None
    if not value.startswith(("/", "*")):
        # Tolerate "Disallow: foo" -- common typo, obviously meant "/foo".
        value = "/" + value
    return _Rule(allow=allow, pattern=value, regex=_compile(value), specificity=len(value))


def parse_robots(text: str) -> RobotsFile:
    """Parse robots.txt into per-agent groups plus global `Sitemap:` lines.

    Group boundaries follow RFC 9309: consecutive `User-agent` lines share one
    group, and the first non-agent directive closes the header block -- so a
    later `User-agent` starts a fresh group.
    """
    rf = RobotsFile()
    current: _Group | None = None
    accepting_agents = False

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        field_name, _, value = line.partition(":")
        key = field_name.strip().lower()
        value = value.strip()

        if key in ("user-agent", "useragent"):
            if current is None or not accepting_agents:
                current = _Group()
                rf.groups.append(current)
                accepting_agents = True
            current.agents.append(value)
            continue

        if key == "sitemap":
            # Sitemap is a file-level directive, not part of any agent group.
            if value:
                rf.sitemaps.append(value)
            continue

        if key in ("allow", "disallow"):
            accepting_agents = False
            if current is None:
                # Rules before any User-agent line: treat as a "*" group rather
                # than silently dropping them.
                current = _Group(agents=["*"])
                rf.groups.append(current)
            rule = _make_rule(key == "allow", value)
            if rule is not None:
                current.rules.append(rule)
            continue

        if key in ("crawl-delay", "crawldelay"):
            accepting_agents = False
            if current is None:
                current = _Group(agents=["*"])
                rf.groups.append(current)
            try:
                delay = float(value)
            except ValueError:
                continue
            if delay >= 0:
                current.crawl_delay = delay
            continue

        # Unknown directives (Host, Request-rate, ...) are ignored but do close
        # the agent header block.
        accepting_agents = False

    return rf


def _match(rules: Iterable[_Rule], path: str) -> bool:
    """Longest-match-wins, with Allow breaking ties.

    Two rules can both match (`Disallow: /p/` and `Allow: /p/public`); the more
    specific one -- here simply the longer pattern -- expresses the author's
    intent. At *equal* specificity RFC 9309 says the least restrictive rule
    wins, so `Allow` beats `Disallow`; the `r.allow` term in the sort key
    encodes exactly that tie-break. No match at all means allowed: robots.txt
    is a deny-list.
    """
    best: _Rule | None = None
    best_key: tuple[int, bool] = (-1, False)
    for r in rules:
        if not r.regex.match(path):
            continue
        key = (r.specificity, r.allow)
        if key > best_key:
            best_key = key
            best = r
    return True if best is None else best.allow


# --------------------------------------------------------------------------
# The policy object
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _Entry:
    robots: RobotsFile
    expires_at: float


class Robots:
    """Per-host robots.txt policy with a TTL cache. Implements `RobotsPolicy`.

    Cached by scheme+host+port: `http://x` and `https://x` are different
    origins and may serve different files. One fetch per origin per TTL, even
    if a hundred workers ask simultaneously.
    """

    def __init__(
        self,
        config: CrawlConfig | None = None,
        *,
        fetch: RobotsFetch | None = None,
        fetcher: Fetcher | None = None,
        user_agent: str | None = None,
        ttl: float = DEFAULT_TTL,
        timeout: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        cfg = config or CrawlConfig()
        self._respect = cfg.respect_robots
        self._agent = (user_agent or cfg.user_agent or USER_AGENT).strip()
        self._agent_lower = self._agent.lower()
        # "learning-crawler/0.1 (+http://...)" -> "learning-crawler". robots.txt
        # authors write the product token, not the whole header.
        _tok = self._agent_lower.split("/", 1)[0].split()
        self._product = _tok[0] if _tok else "*"
        self._ttl = float(ttl)
        self._timeout = cfg.timeout if timeout is None else timeout
        self._clock = clock
        self._fetch = fetch
        # `fetcher` lets the orchestrator reuse the crawl's own Fetcher (and so
        # its retries, limits and headers) instead of a second HTTP client.
        self._fetcher = fetcher
        self._max_redirects = cfg.max_redirects
        # Lazily created, and only when no fetcher was injected.
        self._client: httpx.AsyncClient | None = None
        self._cache: dict[str, _Entry] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    # ---- RobotsPolicy ----------------------------------------------------

    async def allowed(self, url: str) -> bool:
        if not self._respect:
            return True
        origin = _origin(url)
        if origin is None:
            return False  # not an http(s) URL: nothing to ask robots about
        if _match_path(url) == "/robots.txt":
            # robots.txt is always fetchable -- a file cannot forbid reading
            # itself, and short-circuiting avoids a pointless round trip.
            return True
        rf = await self._get(origin)
        if rf.mode == _ALLOW_ALL:
            return True
        if rf.mode == _DENY_ALL:
            return False
        return _match(rf.rules_for(self._product, self._agent_lower), _match_path(url))

    async def crawl_delay(self, url: str) -> float | None:
        origin = _origin(url)
        if origin is None:
            return None
        rf = await self._get(origin)
        if rf.mode != _RULES:
            return None
        return rf.delay_for(self._product, self._agent_lower)

    async def sitemaps_for(self, url: str) -> list[str]:
        origin = _origin(url)
        if origin is None:
            return []
        rf = await self._get(origin)
        return list(rf.sitemaps)

    # ---- plumbing --------------------------------------------------------

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def cached_origins(self) -> list[str]:
        """Introspection hook for metrics and tests."""
        return sorted(self._cache)

    async def _get(self, origin: str) -> RobotsFile:
        now = self._clock()
        entry = self._cache.get(origin)
        if entry is not None and entry.expires_at > now:
            return entry.robots

        # One lock per origin: concurrent first-callers for the same host queue
        # here and the loser re-reads the cache instead of issuing a second
        # fetch. A global lock would serialize robots fetches across all hosts.
        lock = self._locks.get(origin)
        if lock is None:
            lock = self._locks.setdefault(origin, asyncio.Lock())
        async with lock:
            entry = self._cache.get(origin)
            now = self._clock()
            if entry is not None and entry.expires_at > now:
                return entry.robots
            robots = await self._load(origin)
            self._cache[origin] = _Entry(robots=robots, expires_at=self._clock() + self._ttl)
            return robots

    async def _load(self, origin: str) -> RobotsFile:
        url = origin + "/robots.txt"
        try:
            status, body = await self._do_fetch(url)
        except Exception:
            # DNS/TLS/timeout/refused: we cannot know the rules, so fail
            # closed. A site that is down gets left alone.
            return RobotsFile(mode=_DENY_ALL)

        if 200 <= status < 300:
            return parse_robots(body)
        if 300 <= status < 400:
            # Redirect we did not resolve (loop, or past the redirect limit).
            # RFC 9309 calls that "unavailable" -> allow.
            return RobotsFile(mode=_ALLOW_ALL)
        if 400 <= status < 500:
            # 404/410/403/401 -- "unavailable". The overwhelmingly common case
            # is simply that the site has no robots.txt.
            return RobotsFile(mode=_ALLOW_ALL)
        # 5xx and anything nonsensical: "unreachable" -> deny.
        return RobotsFile(mode=_DENY_ALL)

    async def _do_fetch(self, url: str) -> tuple[int, str]:
        if self._fetch is not None:
            return await self._fetch(url)
        if self._fetcher is not None:
            result = await self._fetcher.get(url, depth=0)
            if isinstance(result, FetchError):
                raise _RobotsUnreachable(f"{result.kind}: {result.detail}")
            return result.status, result.text
        if self._client is None:
            import httpx  # imported lazily so pure-parsing use needs no client

            self._client = httpx.AsyncClient(
                follow_redirects=True,
                timeout=self._timeout,
                headers={"User-Agent": self._agent},
                max_redirects=self._max_redirects,
            )
        resp = await self._client.get(url)
        return resp.status_code, resp.text


def _origin(url: str) -> str | None:
    """`scheme://host[:port]` with default ports stripped, or None if not http(s).

    This is the cache key: robots.txt is per-origin, so http and https on the
    same host are two separate files that may disagree.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    host, port = split_netloc(parts.netloc)
    if not host:
        return None
    if port and port == DEFAULT_PORTS.get(scheme):
        port = ""
    return f"{scheme}://{host}:{port}" if port else f"{scheme}://{host}"


def _match_path(url: str) -> str:
    """The string robots patterns are matched against: path plus query.

    Including the query is required -- `Disallow: /*?sort=` is a standard way to
    keep crawlers out of faceted-navigation explosions.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return "/"
    path = parts.path or "/"
    return f"{path}?{parts.query}" if parts.query else path
