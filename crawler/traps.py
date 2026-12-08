"""A10 -- spider trap detection.

A crawl trap is a URL space that is infinite but looks perfectly ordinary:
every page is a 200 with real markup and real links, and nothing about any
single response says "stop". Without these checks a crawler will happily spend
its entire budget walking a calendar into the year 3000.

All checks here are CHEAP and STATELESS-per-URL where possible, because they
run on every candidate URL before it is ever enqueued. The two stateful ones
(parameter-set explosion, per-host budget) keep small bounded counters.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from urllib.parse import parse_qs, urlsplit

from crawler.contracts import CrawlConfig

# A date-ish query parameter that can be incremented forever. Calendars are the
# single most common infinite space on the real web.
_CALENDAR_PARAMS = frozenset(
    {"date", "month", "year", "day", "week", "from", "to", "start", "end",
     "mon", "yr", "ym", "period", "when", "calendar", "cal"}
)

_DATEISH_RE = re.compile(r"^\d{4}([-/]\d{1,2}){0,2}$|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$")

# Params that reorder or re-present the SAME content. Each distinct value
# multiplies the URL space without adding anything.
_FACET_PARAMS = frozenset(
    {"sort", "order", "orderby", "sort_by", "dir", "view", "layout", "display",
     "per_page", "limit", "offset", "sessionid", "sid", "phpsessid",
     "jsessionid", "replytocom", "share", "print"}
)

# Session identifiers smuggled into the PATH rather than the query string.
# Two real-world shapes: ASP-style `/(S(abc123))/` segments, and Java
# servlet `;jsessionid=` appended directly to a segment (no slash before
# the semicolon -- getting that wrong is why this check silently missed).
_SESSION_PATH_RE = re.compile(
    r"/\((?:[Ss]|sid|session)\([^)]+\)\)/"
    r"|/(?:[Ss]|sid|session)\([^)]+\)/"
    r"|;(?:jsessionid|sessionid|sid|phpsessid|aspsessionid)=",
    re.I,
)


class TrapDetector:
    """Callable: `detector(url) -> True` means REJECT the URL.

    Returning True is a decision to never fetch, so each heuristic is tuned to
    be conservative -- a false positive silently hides real content, which is
    the same failure mode as a Bloom false positive and just as hard to notice.
    """

    def __init__(self, config: CrawlConfig | None = None) -> None:
        cfg = config or CrawlConfig()
        self.max_url_length = cfg.max_url_length
        self.max_repeated_segments = cfg.max_repeated_segments
        self.max_pages_per_host = cfg.max_pages_per_host
        self.max_param_sets_per_host = 200
        self.max_path_depth = 24
        self.max_query_params = 12

        self._host_counts: Counter[str] = Counter()
        self._param_sets: dict[str, set[frozenset[str]]] = defaultdict(set)
        self.rejections: Counter[str] = Counter()

    # -- individual heuristics -------------------------------------------

    def _too_long(self, url: str) -> bool:
        return len(url) > self.max_url_length

    def _repeated_segments(self, path: str) -> bool:
        """`/a/b/a/b/a/b/...` -- a self-referential link walked in a cycle.

        Counts the most frequent segment rather than looking for an exact
        repeating pattern, which catches `/a/b/a/c/a/d/a/...` too.
        """
        segs = [s for s in path.split("/") if s]
        if len(segs) < self.max_repeated_segments * 2:
            return False
        counts = Counter(segs)
        return counts.most_common(1)[0][1] > self.max_repeated_segments

    def _too_deep(self, path: str) -> bool:
        return len([s for s in path.split("/") if s]) > self.max_path_depth

    def _calendar(self, qs: dict[str, list[str]]) -> bool:
        for key, values in qs.items():
            if key.lower() in _CALENDAR_PARAMS:
                for v in values:
                    if _DATEISH_RE.match(v.strip()):
                        return True
        return False

    def _session_in_path(self, path: str) -> bool:
        return bool(_SESSION_PATH_RE.search(path))

    def _facet_explosion(self, qs: dict[str, list[str]]) -> bool:
        """Reject only when faceting is the ONLY thing distinguishing the URL.

        A `?sort=` on an otherwise-identical listing is noise; a `?sort=` next
        to a real identifier may be a legitimate distinct page, so we keep it.
        """
        if not qs:
            return False
        keys = {k.lower() for k in qs}
        return bool(keys) and keys.issubset(_FACET_PARAMS)

    def _param_set_explosion(self, host: str, qs: dict[str, list[str]]) -> bool:
        """Track DISTINCT PARAMETER-KEY COMBINATIONS per host.

        Keyed on the key-set, not the values: a host with 200 different shapes
        of query string is generating URLs combinatorially, which is the
        signature of a filter UI with no bound.
        """
        if not qs:
            return False
        shape = frozenset(k.lower() for k in qs)
        seen = self._param_sets[host]
        if shape in seen:
            return False
        if len(seen) >= self.max_param_sets_per_host:
            return True
        seen.add(shape)
        return False

    # -- entry point ------------------------------------------------------

    def __call__(self, url: str) -> bool:
        parts = urlsplit(url)
        host, path, query = parts.netloc.lower(), parts.path, parts.query
        qs = parse_qs(query, keep_blank_values=True) if query else {}

        checks = (
            ("url_too_long", self._too_long(url)),
            ("repeated_segments", self._repeated_segments(path)),
            ("path_too_deep", self._too_deep(path)),
            ("calendar", self._calendar(qs)),
            ("session_in_path", self._session_in_path(path)),
            ("too_many_params", len(qs) > self.max_query_params),
            ("facet_only", self._facet_explosion(qs)),
            ("param_set_explosion", self._param_set_explosion(host, qs)),
        )
        for name, hit in checks:
            if hit:
                self.rejections[name] += 1
                return True

        self._host_counts[host] += 1
        if self._host_counts[host] > self.max_pages_per_host:
            self.rejections["host_budget"] += 1
            return True
        return False

    def stats(self) -> dict[str, int]:
        return dict(self.rejections)
