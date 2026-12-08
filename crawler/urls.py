"""URL canonicalization and scope rules (algorithm A3).

Pure functions only: no network, no disk, no global mutable state. Every
caller in the crawler funnels candidate links through `normalize` before they
reach the frontier, so this module *is* the deduplication layer. If it
normalizes two spellings of the same page differently, the crawler fetches
that page twice (or four hundred times, once per tracking parameter a site
sprinkles into its own internal links).

The rules below are therefore chosen to be aggressive about things that are
provably not part of a document's identity (fragments, tracking parameters,
default ports, query ordering) and conservative about everything else. In
particular paths are never lowercased: on a case-sensitive filesystem
`/About` and `/about` really are different resources.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

__all__ = [
    "normalize",
    "host_of",
    "registrable_domain",
    "in_scope",
    "is_probably_binary",
    "split_netloc",
    "TRACKING_PARAMS",
    "TRACKING_PREFIXES",
    "BINARY_EXTENSIONS",
    "MULTI_PART_SUFFIXES",
]


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

HTTP_SCHEMES: frozenset[str] = frozenset({"http", "https"})

DEFAULT_PORTS: dict[str, str] = {"http": "80", "https": "443"}

TRACKING_PREFIXES: tuple[str, ...] = ("utm_",)
"""Prefix-matched junk. `utm_source`, `utm_medium`, `utm_content`, ..."""

TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "ref",
        "ref_src",
    }
)
"""Exact-matched junk. These identify *how you arrived*, never *what you are
looking at*, so two URLs differing only in these name the same document."""

MULTI_PART_SUFFIXES: frozenset[str] = frozenset(
    {
        "co.uk",
        "com.au",
        "co.jp",
        "org.uk",
        "ac.uk",
        "com.br",
        "co.in",
        "gov.uk",
        "net.au",
        "com.cn",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        # images
        "jpg", "jpeg", "png", "gif", "bmp", "webp", "svg", "ico", "tif", "tiff", "avif", "heic",
        # documents / archives
        "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "odp",
        "zip", "gz", "tgz", "bz2", "xz", "7z", "rar", "tar", "dmg", "iso", "exe", "msi",
        "apk", "deb", "rpm", "jar", "bin",
        # audio / video
        "mp3", "mp4", "m4a", "m4v", "wav", "ogg", "oga", "ogv", "flac", "aac", "avi",
        "mov", "mkv", "webm", "wmv", "flv", "mpg", "mpeg",
        # front-end assets: not binary in the strict sense, but never a crawlable
        # HTML document, and following them is pure waste
        "css", "js", "mjs", "map", "woff", "woff2", "ttf", "otf", "eot",
        # data dumps
        "csv", "tsv", "rss", "atom", "swf", "psd", "ai", "eps",
    }
)

# Scheme detection on the *raw* href, before urljoin gets a chance to glue a
# `mailto:` onto an http base and produce something nonsensical.
_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*):")

_PCT_RE = re.compile(r"%([0-9A-Fa-f]{2})")

# Characters that may legally appear unescaped in a path (RFC 3986 pchar plus
# "/" and "%" so existing escapes survive untouched).
_PATH_SAFE = "/:@-._~!$&'()*+,;=%"

_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

# Loose shape check for an authority, used to reject outright garbage rather
# than return it as a cache key.
_HOSTISH_RE = re.compile(r"^(?:[A-Za-z0-9._~%\-]+|\[[0-9A-Fa-f:.]+\])(?::\d*)?$")

# Whitespace inside an href is always an authoring accident; browsers strip
# tab/CR/LF outright, so we do too.
_STRIP_CHARS = "\t\r\n\f\v"


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------


def _uppercase_escapes(text: str) -> str:
    """`%2f` -> `%2F`. RFC 3986 says uppercase hex is the canonical spelling,
    and the two are byte-identical to a server, so folding them merges
    duplicates for free."""
    return _PCT_RE.sub(lambda m: "%" + m.group(1).upper(), text)


def _encode_path(path: str) -> str:
    """Percent-encode what must be encoded, leave existing escapes alone.

    `%` is in the safe set, so `%20` is not re-encoded to `%2520`; raw spaces
    and non-ASCII bytes do get escaped, which is what a server expects on the
    wire.
    """
    return _uppercase_escapes(quote(path, safe=_PATH_SAFE, encoding="utf-8", errors="replace"))


def _remove_dot_segments(path: str) -> str:
    """RFC 3986 section 5.2.4, plus duplicate-slash collapse.

    Empty segments (from `//`, a leading `/`, or a trailing `/`) are dropped
    during the walk and the leading/trailing slash is reapplied afterwards, so
    `/a//b/../c/` -> `/a/c/`. `..` above the root is clamped rather than
    escaping the authority, matching what browsers and servers both do.
    """
    last = path.rsplit("/", 1)[-1]
    leading_slash = path.startswith("/")
    # A final "." or ".." names a directory, so it leaves a trailing slash.
    trailing_slash = path.endswith("/") or last in (".", "..")

    out: list[str] = []
    for seg in path.split("/"):
        if seg == "" or seg == ".":
            continue
        if seg == "..":
            if out:
                out.pop()
            continue
        out.append(seg)

    result = "/".join(out)
    if leading_slash:
        result = "/" + result
    if trailing_slash and not result.endswith("/"):
        result += "/"
    return result or "/"


def _is_tracking(key: str) -> bool:
    k = key.lower()
    return k in TRACKING_PARAMS or any(k.startswith(p) for p in TRACKING_PREFIXES)


def _clean_query(query: str) -> str:
    """Drop tracking params, then sort by key.

    `sorted` is stable, so repeated keys keep their original relative order:
    `?b=1&a=2&b=0` -> `a=2&b=1&b=0`. That matters because `?x=1&x=2` and
    `?x=2&x=1` are genuinely different requests for most servers.
    """
    if not query:
        return ""
    pairs = parse_qsl(query, keep_blank_values=True, separator="&")
    kept = [(k, v) for k, v in pairs if not _is_tracking(k)]
    kept.sort(key=lambda kv: kv[0])
    return urlencode(kept)


def split_netloc(netloc: str) -> tuple[str, str]:
    """Return (host, port) with any userinfo discarded.

    Credentials are not part of a document's identity, and persisting them
    into a frontier or a results database is a way to leak a password into a
    log file. We also refuse to crash on `http://user:pass@host/`, which is
    what naive splitting on ":" does.
    """
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]
    if netloc.startswith("["):  # IPv6 literal: [::1]:8080
        close = netloc.find("]")
        if close != -1:
            host = netloc[: close + 1]
            rest = netloc[close + 1 :]
            port = rest[1:] if rest.startswith(":") else ""
            return host.lower(), port
    if ":" in netloc:
        host, _, port = netloc.rpartition(":")
        if port.isdigit() or port == "":
            return host.lower(), port
        return netloc.lower(), ""
    return netloc.lower(), ""


def _encode_host(host: str) -> str:
    """Lowercase, and punycode an internationalized host when we safely can.

    IDNA encoding raises on plenty of real-world garbage (empty labels,
    over-long labels, hosts with underscores), so a failure falls back to the
    plain lowercased form instead of discarding the URL.
    """
    host = host.lower()
    if host.isascii():
        return host
    try:
        return host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        return host


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def normalize(base: str, href: str) -> str | None:
    """Absolutize `href` against `base` and return its canonical form.

    Returns None for anything that is not a crawlable http(s) resource: empty
    or whitespace-only hrefs, `mailto:`/`tel:`/`javascript:`/`data:`/`ftp:`
    and friends, and URLs with no host.

    The transformation order is fixed (join, defragment, lowercase
    scheme/host, strip default port, drop tracking params, sort the query,
    clean the path) because several steps depend on earlier ones -- you cannot
    strip a default port before you know the scheme, and you cannot sort a
    query before you have dropped the parameters that would otherwise sort
    into it.
    """
    if not href:
        return None

    raw = href.translate({ord(c): None for c in _STRIP_CHARS}).strip()
    if not raw:
        return None

    # Reject foreign schemes up front, on the raw href.
    m = _SCHEME_RE.match(raw)
    if m and m.group(1).lower() not in HTTP_SCHEMES:
        return None

    try:
        joined = urljoin(base or "", raw)
        parts = urlsplit(joined)
    except ValueError:
        # urlsplit raises on malformed IPv6 brackets / non-numeric ports.
        return None

    scheme = parts.scheme.lower()
    if scheme not in HTTP_SCHEMES:
        return None

    host, port = split_netloc(parts.netloc)
    host = _encode_host(host)
    if not host:
        return None

    if port and port == DEFAULT_PORTS.get(scheme):
        port = ""
    netloc = f"{host}:{port}" if port else host

    path = _encode_path(parts.path)
    path = re.sub(r"/{2,}", "/", path)
    path = _remove_dot_segments(path)

    query = _clean_query(parts.query)

    # urlunsplit omits the "?" for an empty query, which is exactly the
    # trailing-"?" strip the spec asks for. Fragment is dropped by passing "".
    return urlunsplit((scheme, netloc, path, query, ""))


def host_of(url: str) -> str:
    """Lowercased host with userinfo and port stripped; "" if indeterminate.

    This is the rate-limiter / robots cache key, so it must be stable for every
    spelling of the same authority.
    """
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    netloc = parts.netloc
    if not netloc and "//" not in url:
        # Bare "example.com/x" -- treat the leading segment as the authority,
        # but only if it actually looks like one, so free text does not become
        # a rate-limiter key.
        candidate = url.split("/", 1)[0]
        netloc = candidate if _HOSTISH_RE.match(candidate) else ""
    host, _port = split_netloc(netloc)
    host = _encode_host(host)
    return host.strip("[]") if host.startswith("[") else host


def registrable_domain(url: str) -> str:
    """Best-effort eTLD+1 ("news.bbc.co.uk" -> "bbc.co.uk").

    HEURISTIC, NOT A PUBLIC SUFFIX LIST. It knows a hand-written set of common
    two-label suffixes (`MULTI_PART_SUFFIXES`) and otherwise assumes the last
    two labels are the registrable domain. It will get exotic suffixes wrong
    (`foo.s3.amazonaws.com`, `example.pvt.k12.ma.us`, every new multi-label
    ccTLD). It exists so that "same site" checks do not need a dependency on
    the real PSL; if cross-subdomain scoping ever becomes load-bearing,
    replace this with `publicsuffix2`/`tldextract` rather than extending the
    table forever.

    Accepts a full URL or a bare host. IP literals are returned unchanged.
    """
    host = host_of(url) or (url or "").strip().lower()
    if not host:
        return ""
    if _IPV4_RE.match(host) or ":" in host:  # IPv4 / IPv6 literal
        return host
    host = host.rstrip(".")
    labels = host.split(".")
    if len(labels) <= 2:
        return host
    if ".".join(labels[-2:]) in MULTI_PART_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def in_scope(
    url: str,
    *,
    allowed_hosts: frozenset[str],
    seed_host: str | None = None,
    same_host_only: bool = True,
) -> bool:
    """Is `url` inside the crawl's boundary?

    `allowed_hosts` is an explicit allowlist and `seed_host` is implicitly
    allowed. With `same_host_only=True` (the default) matching is exact on the
    host; with it False the comparison relaxes to the registrable domain, so
    subdomains of an allowed host come into scope. With neither an allowlist
    nor a seed there is nothing to compare against, so everything http(s) is
    in scope -- a caller that wants a closed crawl must say which hosts.
    """
    if not url:
        return False
    try:
        scheme = urlsplit(url).scheme.lower()
    except ValueError:
        return False
    if scheme not in HTTP_SCHEMES:
        return False

    host = host_of(url)
    if not host:
        return False

    targets = {host_of(h) or h.strip().lower() for h in allowed_hosts}
    if seed_host:
        targets.add(host_of(seed_host) or seed_host.strip().lower())
    targets.discard("")
    if not targets:
        return True

    if same_host_only:
        return host in targets
    return registrable_domain(host) in {registrable_domain(t) for t in targets}


def is_probably_binary(url: str) -> bool:
    """Extension sniff for "this is not an HTML page".

    Deliberately extension-based: it runs before the fetch, and the whole point
    is to avoid spending a request to learn the Content-Type. Extensionless and
    query-only URLs come back False, so the fetcher's content-type check is
    still the real gate.
    """
    if not url:
        return False
    try:
        path = urlsplit(url).path
    except ValueError:
        return False
    tail = path.rsplit("/", 1)[-1]
    if "." not in tail:
        return False
    ext = tail.rsplit(".", 1)[1].lower()
    return ext in BINARY_EXTENSIONS
