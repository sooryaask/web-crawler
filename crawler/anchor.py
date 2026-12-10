"""Locating a quoted passage inside a page, robustly enough to survive edits.

A finding in a report says "the Bank of England said X" and gives a URL. That
is a pointer to a *document*, and a reader still has to find the sentence. An
anchor points at the *sentence*, so the viewer in `viewer.py` can open the
archived page and highlight exactly the text a claim rests on.

The format is the W3C Web Annotation Data Model's pair of selectors, because
this problem is solved and inventing a format would only be worse:

* **TextQuoteSelector** -- `exact`, plus `prefix` and `suffix` for context.
  Survives the page being reflowed, re-themed, or having content inserted
  above the quote. This is the selector that matters.
* **TextPositionSelector** -- `start` and `end` character offsets. Fast, and
  breaks the moment a single character changes anywhere earlier in the page.
  Kept only as a hint for choosing between several equally good matches.

The resolver is deliberately NOT offset-driven
----------------------------------------------
The tempting design is to record offsets here and have the viewer walk the DOM
counting characters until it reaches them. That fails immediately in practice,
because this module's idea of a page's text and the browser's idea of it will
not agree: the browser collapses whitespace per CSS, drops `display:none`
subtrees, inserts generated content from `::before`, and renders `<br>` as a
line break that exists in no text node. Chasing exact agreement between a
Python extractor and a layout engine is a losing game.

So the offsets are a hint and the quote is the anchor. The viewer searches the
DOM's own text for the quote under the normalization below, and uses `start`
only to break ties. A page that changed since archiving degrades to "quote not
found" rather than to a confidently highlighted *wrong* sentence, which is the
failure mode that matters for a provenance tool.

The normalization contract
--------------------------
Both sides -- :func:`normalize` here and `normalizeText()` in the viewer's
JavaScript -- must implement exactly this, or anchors built here will not
resolve there:

1. Unicode NFC.
2. Every run of whitespace (including NBSP, tabs, newlines) becomes one space.
3. Curly quotes fold to straight, en/em dashes to hyphen, ellipsis to "...".
4. Leading and trailing whitespace removed.

Case is **preserved**. Folding case would make "US" match "us" and quietly
anchor a claim about a country to the word "us".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "DEFAULT_CONTEXT",
    "TextAnchor",
    "normalize",
    "build_anchor",
    "resolve",
]

# Characters of context either side. Long enough to disambiguate a repeated
# sentence (a headline that also appears in a "related" rail), short enough
# that an edit *near* the quote does not invalidate the anchor.
DEFAULT_CONTEXT: Final[int] = 32
MAX_CONTEXT: Final[int] = 160

# The shortest quote worth anchoring. Below this, a "match" is noise: the word
# "the" resolves everywhere and highlights nothing useful.
MIN_QUOTE: Final[int] = 12

_WS: Final[re.Pattern[str]] = re.compile(r"\s+")

_FOLD: Final[dict[int, str]] = {
    0x2018: "'", 0x2019: "'", 0x201A: "'", 0x201B: "'",
    0x201C: '"', 0x201D: '"', 0x201E: '"', 0x201F: '"',
    0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: "-", 0x2015: "-",
    0x2212: "-",
    0x00AD: "",          # soft hyphen: invisible, and splits words if kept
    0x200B: "", 0x200C: "", 0x200D: "", 0xFEFF: "",
    0x2026: "...",
}


def normalize(text: str) -> str:
    """Apply the normalization contract in the module docstring."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text).translate(_FOLD)
    return _WS.sub(" ", out).strip()


@dataclass(frozen=True, slots=True)
class TextAnchor:
    """Where a quote sits in a page, as quote-with-context plus an offset hint.

    Attributes:
        exact: the quoted text, normalized.
        prefix: normalized text immediately before it (may be empty at the
            start of a document).
        suffix: normalized text immediately after it.
        start: offset of `exact` in the normalized page text. A hint only.
        end: `start + len(exact)`.
        unique: whether `prefix + exact + suffix` occurs exactly once in the
            page. False means the anchor is ambiguous even with context, and
            the viewer should say so rather than guess.
    """

    exact: str
    prefix: str = ""
    suffix: str = ""
    start: int = -1
    end: int = -1
    unique: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact": self.exact,
            "prefix": self.prefix,
            "suffix": self.suffix,
            "start": self.start,
            "end": self.end,
            "unique": self.unique,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TextAnchor":
        return cls(
            exact=str(d.get("exact", "")),
            prefix=str(d.get("prefix", "")),
            suffix=str(d.get("suffix", "")),
            start=int(d.get("start", -1)),
            end=int(d.get("end", -1)),
            unique=bool(d.get("unique", True)),
        )


def _occurrences(haystack: str, needle: str, limit: int = 64) -> list[int]:
    out: list[int] = []
    i = haystack.find(needle)
    while i != -1 and len(out) < limit:
        out.append(i)
        i = haystack.find(needle, i + 1)
    return out


def _longest_prefix_present(page: str, quote: str) -> str:
    """The longest leading slice of *quote* that occurs in *page*.

    Summarised quotes get truncated with an ellipsis, and extracted text often
    carries a trailing fragment of the next element. Both leave a quote whose
    head matches the page and whose tail does not. Binary search finds the
    boundary in ~log2(len) lookups instead of trimming a word at a time.
    """
    if quote and quote in page:
        return quote
    lo, hi = MIN_QUOTE, len(quote)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        if quote[:mid] in page:
            best = quote[:mid]
            lo = mid + 1
        else:
            hi = mid - 1
    if not best:
        return ""
    # Do not end mid-word: back up to the last space unless that guts the quote.
    cut = best.rfind(" ")
    if cut >= MIN_QUOTE:
        best = best[:cut]
    return best


def build_anchor(
    page_text: str, quote: str, *, context: int = DEFAULT_CONTEXT
) -> TextAnchor | None:
    """Build an anchor for *quote* within *page_text*.

    Both arguments are normalized here, so callers may pass raw text.

    Returns:
        A :class:`TextAnchor`, or ``None`` when the quote is too short to
        anchor meaningfully or does not appear in the page at all. ``None`` is
        a real answer -- the viewer shows the page without a highlight and
        says the quote could not be located, which is honest. Anchoring to the
        nearest-looking sentence would not be.
    """
    page = normalize(page_text)
    want = normalize(quote)
    if not page or len(want) < MIN_QUOTE:
        return None

    exact = _longest_prefix_present(page, want)
    if len(exact) < MIN_QUOTE:
        return None

    hits = _occurrences(page, exact)
    if not hits:
        return None

    # Grow the context window until prefix+exact+suffix picks out one site.
    # A headline repeated in a "related stories" rail is the common case, and
    # a fixed 32 characters is often not enough to separate the two.
    #
    # The test has to be the one the resolver actually performs -- does
    # `prefix + exact + suffix` occur exactly once? -- not "do the candidate
    # windows differ from each other". Those come apart on a short page, where
    # widening the context makes every window clamp to the whole document, so
    # the windows become identical and a perfectly resolvable anchor reports
    # itself ambiguous.
    at = hits[0]
    width = max(0, context)
    unique = len(hits) == 1

    if not unique:
        probe = width
        while True:
            pre = page[max(0, at - probe): at]
            suf = page[at + len(exact): at + len(exact) + probe]
            if len(_occurrences(page, pre + exact + suf)) == 1:
                width, unique = probe, True
                break
            if probe >= MAX_CONTEXT:
                # Genuinely ambiguous even at full context (the page really
                # does repeat this passage in identical surroundings). Take
                # the first occurrence and say so, rather than implying
                # precision the anchor does not have.
                width = MAX_CONTEXT
                break
            probe = min(MAX_CONTEXT, probe * 2 if probe else 16)

    return TextAnchor(
        exact=exact,
        prefix=page[max(0, at - width): at],
        suffix=page[at + len(exact): at + len(exact) + width],
        start=at,
        end=at + len(exact),
        unique=unique,
    )


def resolve(page_text: str, anchor: TextAnchor) -> tuple[int, int] | None:
    """Find *anchor* in *page_text*. The reference implementation.

    The viewer's JavaScript resolver must agree with this function; the tests
    pin the behaviour so a change here is visible. Resolution order:

    1. `prefix + exact + suffix` -- the strongest signal.
    2. `exact` alone, choosing the occurrence nearest `start`. An edit earlier
       in the page shifts every offset, so "nearest" beats "equal to".
    3. The longest leading slice of `exact` still present, for a page that
       was edited inside the quoted sentence.

    Returns:
        ``(start, end)`` offsets into the normalized text, or ``None``.
    """
    page = normalize(page_text)
    exact = anchor.exact
    if not page or not exact:
        return None

    pre, suf = anchor.prefix, anchor.suffix
    if pre or suf:
        at = page.find(pre + exact + suf)
        if at != -1:
            return (at + len(pre), at + len(pre) + len(exact))

    hits = _occurrences(page, exact)
    if hits:
        if anchor.start >= 0:
            best = min(hits, key=lambda h: abs(h - anchor.start))
        else:
            best = hits[0]
        return (best, best + len(exact))

    shrunk = _longest_prefix_present(page, exact)
    if len(shrunk) >= MIN_QUOTE:
        at = page.find(shrunk)
        if at != -1:
            return (at, at + len(shrunk))
    return None
