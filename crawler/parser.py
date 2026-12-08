"""HTML extraction -- algorithm A8.

Strategy order is the whole point of this module, and the order is *not*
arbitrary:

1. **JSON-LD first.** Every serious news/commerce site ships
   ``<script type="application/ld+json">`` because Google requires it for rich
   results. That payload is already structured, already normalized by the
   publisher, and already says which string is the headline and which is the
   byline. Reading it is a dict lookup. Guessing the same facts from the DOM
   means writing per-site CSS selectors that rot the next time a designer
   touches the template. So we always look here *before* writing a single
   selector -- it is the highest-yield, lowest-maintenance path.
2. **Meta tags** (OpenGraph / Twitter cards / ``rel=canonical``) fill whatever
   JSON-LD left blank. Same argument, weaker data: publisher-declared, cheap,
   but no body text.
3. **Readability-style DOM scoring** is the fallback that has to guess. Its
   single most important feature is *link density* -- see ``score_block``.

Nothing in here validates or flags: ``Record.flags`` is left empty on purpose
because Tier-1 validation is a separate module and double-flagging would make
its null-rate statistics meaningless.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.parse import urljoin, urlsplit

# selectolax 1.0 removed the old Modest backend (`selectolax.parser.HTMLParser`
# raises ImportError on import). Lexbor is the supported engine and the API is
# the same, so we alias it to keep call sites conventional.
from selectolax.lexbor import LexborHTMLParser as HTMLParser
from selectolax.lexbor import LexborNode as Node

from crawler.contracts import Page, Record

__all__ = [
    "HtmlExtractor",
    "extract_text",
    "find_embedded_state",
    "score_block",
]

# --------------------------------------------------------------------------
# Tunables
# --------------------------------------------------------------------------

#: Elements whose text is never visible content. Removed before any text
#: extraction -- lexbor's ``.text()`` happily returns the body of a <script>,
#: which is how JS source code ends up in "article bodies".
NOISE_TAGS: tuple[str, ...] = ("script", "style", "noscript", "template")

#: Block elements worth scoring as the main content container.
CANDIDATE_TAGS: tuple[str, ...] = ("p", "div", "article", "section", "main")

#: JSON-LD @types we know how to map, best first. Ranking matters: pages
#: routinely carry a WebPage node *and* a NewsArticle node, and the article is
#: the one with the byline and the body.
LD_TYPE_PRIORITY: tuple[str, ...] = (
    "NewsArticle",
    "Article",
    "BlogPosting",
    "Report",
    "Product",
    "WebPage",
)

#: class/id substrings that suggest real content.
POSITIVE_HINT = re.compile(r"article|content|post|story|body", re.I)

#: class/id substrings that suggest chrome, not content.
NEGATIVE_HINT = re.compile(
    r"nav|menu|sidebar|footer|header|comment|share|promo|cookie|banner|related|advert",
    re.I,
)

#: Separators a CMS puts between a headline and the site name in <title>.
_TITLE_SUFFIX = re.compile(r"\s+[|–—·-]\s+")

#: Longest trailing segment we are willing to treat as a site name rather than
#: part of the headline.
_MAX_SITE_SUFFIX = 40

#: Schemes that are not crawlable links.
_DEAD_SCHEMES = ("javascript:", "mailto:", "tel:", "data:", "sms:", "about:")

#: Globals that single-page apps dump their server state into.
_STATE_GLOBALS = re.compile(
    r"(?:window|self|globalThis)?\.?"
    r"(__NEXT_DATA__|__NUXT__|__INITIAL_STATE__|__PRELOADED_STATE__|__APOLLO_STATE__)"
    r"\s*=\s*",
)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _collapse(text: str | None) -> str:
    """Collapse all whitespace runs (including NBSP) to single spaces."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _clean(value: Any) -> str | None:
    """Normalize a scalar JSON-LD/meta value to a non-empty string, else None."""
    if value is None or isinstance(value, (dict, list, tuple)):
        return None
    if isinstance(value, bool):
        return None
    text = _collapse(str(value))
    return text or None


def _parse_datetime(value: Any) -> datetime | None:
    """Best-effort ISO-8601 parse. Returns tz-aware UTC-anchored datetimes.

    Real pages emit ``2026-12-03T13:59:51Z``, ``...+00:00``, bare
    ``2026-12-03`` and -- seen on apple.com -- the odd hybrid ``2026-12-03Z``.
    Never raises: an unparseable date is a missing date, not a crash.
    """
    text = _clean(value)
    if not text:
        return None
    candidate = text
    if candidate.endswith(("Z", "z")):
        candidate = candidate[:-1] + "+00:00"
    for attempt in (candidate, candidate[:19], candidate[:10]):
        try:
            parsed = datetime.fromisoformat(attempt)
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    return None


def _iso_or_raw(value: Any) -> str | None:
    """Store dates as normalized tz-aware ISO strings when we can parse them.

    Keeping the raw string when parsing fails preserves evidence for the
    validation stage instead of silently dropping the field.
    """
    parsed = _parse_datetime(value)
    if parsed is not None:
        return parsed.isoformat()
    return _clean(value)


def _strip_noise(root: Node | None) -> Node | None:
    """Destructively remove NOISE_TAGS from ``root``'s subtree."""
    if root is None:
        return None
    for tag in NOISE_TAGS:
        for node in root.css(tag):
            node.decompose()
    return root


def _node_text(node: Node | None) -> str:
    if node is None:
        return ""
    return _collapse(node.text(separator=" ", strip=True))


def _attr_blob(node: Node) -> str:
    """class + id + role, for hint matching."""
    attrs = node.attributes
    parts = (attrs.get("class"), attrs.get("id"), attrs.get("role"))
    return " ".join(p for p in parts if p)


def _json_slice(text: str, start: int) -> str | None:
    """Return the balanced ``{...}``/``[...]`` literal starting at ``start``.

    Needed because embedded state is assigned in JS (``window.__NUXT__={...};``)
    so there is no tag boundary to cut on -- we have to brace-count, honouring
    string literals and escapes so a ``}`` inside a quoted value does not end
    the scan early.
    """
    if start >= len(text) or text[start] not in "{[":
        return None
    closer = "}" if text[start] == "{" else "]"
    opener = text[start]
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _as_tree(html_or_node: str | Node | HTMLParser) -> HTMLParser:
    """Parse ``html_or_node`` into a fresh tree.

    A Node is re-parsed from its serialized HTML rather than used directly, so
    that noise-stripping (which is destructive) can never mutate a tree the
    caller still holds.
    """
    if isinstance(html_or_node, HTMLParser):
        return HTMLParser(html_or_node.html or "")
    if isinstance(html_or_node, str):
        return HTMLParser(html_or_node)
    return HTMLParser(html_or_node.html or "")


# --------------------------------------------------------------------------
# Public text extraction
# --------------------------------------------------------------------------


def extract_text(html_or_node: str | Node | HTMLParser) -> str:
    """Clean visible text: noise tags removed, whitespace collapsed.

    Accepts raw HTML or a node. Non-destructive -- see ``_as_tree``.
    """
    tree = _as_tree(html_or_node)
    root = _strip_noise(tree.body or tree.root)
    return _node_text(root)


# --------------------------------------------------------------------------
# Readability-style scoring
# --------------------------------------------------------------------------


def score_block(node: Node, *, min_chars: int = 140) -> float:
    """Score one candidate block as "this is the article body".

    **Link density does most of the work.** It is the ratio of characters that
    live inside ``<a>`` tags to the block's total characters. A navigation
    column, a tag cloud, a "related stories" rail and a footer sitemap are all
    *long* -- raw text length alone happily picks them -- but nearly every
    character in them is a link. Prose is the opposite: lots of text, almost no
    anchors. Squaring ``(1 - density)`` makes the penalty bite hard: a block
    that is 70% links keeps only 9% of its score, and a pure link list scores
    zero. That one feature separates content from chrome more reliably than
    every class-name heuristic combined, which is why the structural hints
    below are only multipliers on top of it.

    Comma count is a cheap prose detector: sentences have commas, link lists
    and button labels do not.

    Returns 0.0 for blocks too short to be a body, so callers can ignore them.
    """
    text = _node_text(node)
    length = len(text)
    if length < min_chars:
        return 0.0

    score = length / 100.0 + text.count(",") * 0.5

    link_chars = sum(len(_node_text(anchor)) for anchor in node.css("a"))
    density = min(1.0, link_chars / length)
    score *= (1.0 - density) ** 2
    if score <= 0.0:
        return 0.0

    blob = _attr_blob(node)
    if node.tag in ("article", "main") or node.attributes.get("role") == "main":
        score *= 1.6
    if POSITIVE_HINT.search(blob):
        score *= 1.3
    if NEGATIVE_HINT.search(blob):
        score *= 0.2
    return score


# --------------------------------------------------------------------------
# Embedded state
# --------------------------------------------------------------------------


def find_embedded_state(page: Page | str) -> dict[str, Any] | None:
    """Return server state embedded in the HTML, or None.

    Why this exists: when a page looks empty to a DOM scraper the reflex is
    "it's JS-rendered, launch a headless browser". That reflex is usually
    wrong and always expensive -- a Playwright page load costs roughly 50x a
    plain HTTP GET in CPU, memory and wall time. Frameworks hydrate the client
    by *shipping the data in the HTML they just served*: Next.js writes
    ``<script id="__NEXT_DATA__" type="application/json">``, Nuxt assigns
    ``window.__NUXT__``, countless hand-rolled apps assign
    ``window.__INITIAL_STATE__``. That payload is the API response the page
    would have fetched, already in the bytes we have.

    So this function is what makes "do I actually need a browser?" an
    answerable question: if it returns a dict, the answer is no -- parse the
    dict. Only when it returns None is rendering (or finding the real JSON
    endpoint) worth considering.
    """
    html = page if isinstance(page, str) else page.text
    if not html:
        return None
    tree = HTMLParser(html)

    # 1. Framework payloads that live in a typed script tag (Next.js and the
    #    many frameworks that copied it) -- cleanest case, pure JSON.
    for node in tree.css("script"):
        attrs = node.attributes
        node_id = (attrs.get("id") or "").strip()
        node_type = (attrs.get("type") or "").strip().lower()
        if node_id in ("__NEXT_DATA__", "__NUXT_DATA__") or (
            node_type == "application/json" and node_id
        ):
            parsed = _loads_dict(node.text())
            if parsed is not None:
                return parsed

    # 2. Globals assigned in inline JS -- needs brace matching, not JSON parse.
    for node in tree.css("script"):
        source = node.text() or ""
        if not source:
            continue
        for match in _STATE_GLOBALS.finditer(source):
            literal = _json_slice(source, match.end())
            if literal is None:
                continue
            parsed = _loads_dict(literal)
            if parsed is not None:
                return parsed

    # 3. Any application/json island (schema-less, but often the whole feed).
    for node in tree.css('script[type="application/json"]'):
        parsed = _loads_dict(node.text())
        if parsed is not None:
            return parsed
    return None


def _loads_dict(raw: str | None) -> dict[str, Any] | None:
    """json.loads that only admits objects, and never raises."""
    if not raw or not raw.strip():
        return None
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


# --------------------------------------------------------------------------
# The extractor
# --------------------------------------------------------------------------


class HtmlExtractor:
    """``Extractor`` implementation: JSON-LD -> meta -> DOM scoring."""

    #: Fields that decide which strategy "won" and is reported in Record.source.
    PRIMARY_FIELDS: tuple[str, ...] = ("headline", "body")

    def __init__(self, *, min_body_chars: int = 140) -> None:
        self.min_body_chars = min_body_chars

    # -- Protocol: links -------------------------------------------------

    def links(self, page: Page) -> list[str]:
        """Absolute, un-normalized <a href> targets, in document order.

        Resolution base precedence: ``<base href>`` (itself resolved against
        the response URL) beats ``final_url``, and ``final_url`` -- the URL we
        actually landed on -- beats ``page.url``. Using the pre-redirect
        ``url`` is the classic 404 generator when a site redirects
        ``/blog`` -> ``/blog/`` or http -> https on another path.

        Normalization is deliberately NOT done here; urls.py owns it.
        """
        if not page.text:
            return []
        tree = HTMLParser(page.text)

        # A page-level robots nofollow means "no link equity from here", which
        # we read as "do not enqueue anything from this page".
        if self._meta_robots_nofollow(tree):
            return []

        # Phantom anchors inside <template>/<noscript> are markup, not links.
        _strip_noise(tree.body or tree.root)

        base = page.final_url or page.url
        base_node = tree.css_first("base[href]")
        if base_node is not None:
            declared = (base_node.attributes.get("href") or "").strip()
            if declared:
                base = urljoin(base, declared)

        out: list[str] = []
        seen: set[str] = set()
        for anchor in tree.css("a[href]"):
            attrs = anchor.attributes
            rel = (attrs.get("rel") or "").lower()
            if "nofollow" in rel.split():
                continue
            href = (attrs.get("href") or "").strip()
            if not href or href.startswith("#"):
                continue
            if href.lower().startswith(_DEAD_SCHEMES):
                continue
            resolved = urljoin(base, href)
            if resolved not in seen:
                seen.add(resolved)
                out.append(resolved)
        return out

    @staticmethod
    def _meta_robots_nofollow(tree: HTMLParser) -> bool:
        for node in tree.css("meta[name]"):
            if (node.attributes.get("name") or "").strip().lower() != "robots":
                continue
            content = (node.attributes.get("content") or "").lower()
            tokens = {t.strip() for t in content.replace(";", ",").split(",")}
            if "nofollow" in tokens or "none" in tokens:
                return True
        return False

    # -- Protocol: extract -----------------------------------------------

    def extract(self, page: Page) -> Record:
        """Run the strategy ladder and return a Record.

        ``flags`` is left empty by contract -- validation is another module's
        job and must see un-prejudiced output.
        """
        base_url = page.final_url or page.url
        record = Record(
            url=page.url,
            host=(urlsplit(base_url).hostname or ""),
            extracted_at=datetime.now(timezone.utc),
        )
        if not page.text:
            record.source = "dom"
            return record

        fields: dict[str, Any] = {}
        winner: str | None = None

        tree = HTMLParser(page.text)

        # 1. JSON-LD -- pre-structured, so always ahead of any selector.
        winner = self._fill(fields, self._from_json_ld(tree), "json-ld", winner)

        # 2. Meta tags -- publisher-declared, fills the gaps JSON-LD left.
        winner = self._fill(fields, self._from_meta(tree, base_url), "meta", winner)

        # 3. DOM scoring -- only for what is still missing, since it guesses.
        if not fields.get("body") or not fields.get("headline"):
            dom_tree = HTMLParser(page.text)
            winner = self._fill(fields, self._from_dom(dom_tree), "dom", winner)

        if base_url != page.url:
            fields["final_url"] = base_url

        record.fields = fields
        record.source = winner or "dom"
        return record

    def _fill(
        self,
        fields: dict[str, Any],
        found: dict[str, Any],
        source: str,
        winner: str | None,
    ) -> str | None:
        """Merge ``found`` without overwriting, tracking who won.

        The winner is whichever strategy first supplied a PRIMARY field, so
        ``source`` describes where the *content* came from, not where some
        incidental ``canonical`` came from.
        """
        for key, value in found.items():
            if value in (None, "", [], {}):
                continue
            if fields.get(key) in (None, "", [], {}):
                fields[key] = value
                if winner is None and key in self.PRIMARY_FIELDS:
                    winner = source
        return winner

    # -- Strategy 1: JSON-LD ---------------------------------------------

    def _from_json_ld(self, tree: HTMLParser) -> dict[str, Any]:
        """Map the best-typed JSON-LD node onto our field names.

        Every ld+json tag is parsed independently inside its own try/except:
        one publisher shipping a trailing comma must not cost us the four
        valid payloads next to it.
        """
        best: dict[str, Any] | None = None
        best_rank = len(LD_TYPE_PRIORITY)

        for tag in tree.css('script[type="application/ld+json"]'):
            raw = tag.text()
            if not raw or not raw.strip():
                continue
            try:
                payload = json.loads(raw)
            except (ValueError, TypeError):
                continue  # malformed tag -> skip this tag only
            for node in _iter_ld_nodes(payload):
                rank = _ld_rank(node)
                if rank < best_rank:
                    best, best_rank = node, rank

        if best is None:
            return {}
        return {
            "headline": _clean(best.get("headline")) or _clean(best.get("name")),
            "author": _ld_author(best.get("author")),
            "published": _iso_or_raw(best.get("datePublished")),
            "modified": _iso_or_raw(best.get("dateModified")),
            "description": _clean(best.get("description")),
            "body": _clean(best.get("articleBody")),
            "image": _ld_image(best.get("image")),
        }

    # -- Strategy 2: meta tags -------------------------------------------

    def _from_meta(self, tree: HTMLParser, base_url: str) -> dict[str, Any]:
        """OpenGraph / Twitter cards / rel=canonical."""
        meta: dict[str, str] = {}
        for node in tree.css("meta"):
            attrs = node.attributes
            key = attrs.get("property") or attrs.get("name") or attrs.get("itemprop")
            content = _clean(attrs.get("content"))
            if not key or not content:
                continue
            key = key.strip().lower()
            meta.setdefault(key, content)  # first wins

        def pick(*keys: str) -> str | None:
            for key in keys:
                if meta.get(key):
                    return meta[key]
            return None

        found: dict[str, Any] = {
            "headline": pick("og:title", "twitter:title"),
            "description": pick("og:description", "twitter:description", "description"),
            "image": pick("og:image", "og:image:url", "twitter:image", "twitter:image:src"),
            "published": _iso_or_raw(
                pick("article:published_time", "article:published", "datepublished", "pubdate")
            ),
            "modified": _iso_or_raw(pick("article:modified_time", "og:updated_time", "datemodified")),
            "author": pick("article:author", "author", "twitter:creator"),
            "site_name": pick("og:site_name"),
        }

        canonical = tree.css_first('link[rel="canonical"]')
        if canonical is not None:
            href = (canonical.attributes.get("href") or "").strip()
            if href:
                # Resolved, not normalized -- same division of labour as links().
                found["canonical"] = urljoin(base_url, href)
        return found

    # -- Strategy 3: DOM scoring -----------------------------------------

    def _from_dom(self, tree: HTMLParser) -> dict[str, Any]:
        """Score blocks for the body; fall back through <h1> then <title>."""
        root = tree.body or tree.root
        title_node = tree.css_first("title")
        raw_title = _node_text(title_node)

        _strip_noise(root)

        headline = ""
        heading = root.css_first("h1") if root is not None else None
        if heading is not None:
            headline = _node_text(heading)
        if not headline and raw_title:
            headline = _strip_site_suffix(raw_title)

        best_node: Node | None = None
        best_score = 0.0
        if root is not None:
            for tag in CANDIDATE_TAGS:
                for node in root.css(tag):
                    score = score_block(node, min_chars=self.min_body_chars)
                    if score > best_score:
                        best_node, best_score = node, score

        return {
            "headline": headline or None,
            "body": _node_text(best_node) or None,
        }


# --------------------------------------------------------------------------
# JSON-LD plumbing
# --------------------------------------------------------------------------


def _iter_ld_nodes(payload: Any) -> Iterator[dict[str, Any]]:
    """Yield every dict in a JSON-LD payload.

    Handles the three shapes that occur in the wild interchangeably: a bare
    object, a top-level array of objects, and an ``@graph`` wrapper (which may
    itself be nested inside an array).
    """
    if isinstance(payload, dict):
        yield payload
        graph = payload.get("@graph")
        if isinstance(graph, (list, tuple)):
            for item in graph:
                yield from _iter_ld_nodes(item)
        elif isinstance(graph, dict):
            yield from _iter_ld_nodes(graph)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            yield from _iter_ld_nodes(item)


def _ld_types(node: dict[str, Any]) -> list[str]:
    raw = node.get("@type") or node.get("type")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple)):
        return [t for t in raw if isinstance(t, str)]
    return []


def _ld_rank(node: dict[str, Any]) -> int:
    """Lower is better; len(LD_TYPE_PRIORITY) means "not a type we map"."""
    best = len(LD_TYPE_PRIORITY)
    for type_name in _ld_types(node):
        short = type_name.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
        if short in LD_TYPE_PRIORITY:
            best = min(best, LD_TYPE_PRIORITY.index(short))
    return best


def _ld_author(value: Any) -> str | None:
    """A byline may be a string, an object with .name, or a list of either."""
    if isinstance(value, str):
        return _clean(value)
    if isinstance(value, dict):
        return _clean(value.get("name"))
    if isinstance(value, (list, tuple)):
        names = [_ld_author(item) for item in value]
        joined = ", ".join(name for name in names if name)
        return joined or None
    return None


def _ld_image(value: Any) -> str | None:
    """An image may be a URL string, an ImageObject, or a list of either."""
    if isinstance(value, str):
        return _clean(value)
    if isinstance(value, dict):
        for key in ("url", "contentUrl", "@id"):
            found = _clean(value.get(key))
            if found:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _ld_image(item)
            if found:
                return found
    return None


def _strip_site_suffix(title: str) -> str:
    """``"Headline | Apple"`` -> ``"Headline"``.

    Only the trailing segment is dropped, and only when it is short enough to
    plausibly be a site name -- otherwise a legitimately hyphenated headline
    would lose half of itself.
    """
    text = _collapse(title)
    parts = _TITLE_SUFFIX.split(text)
    if len(parts) > 1 and 0 < len(parts[-1]) <= _MAX_SITE_SUFFIX:
        head = _TITLE_SUFFIX.split(text)[:-1]
        candidate = " - ".join(head).strip() if len(head) > 1 else head[0].strip()
        if candidate:
            return candidate
    return text
