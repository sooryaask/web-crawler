"""Keeping the evidence a report's claims rest on.

A finished research run currently keeps a question, a list of sources, and a
report whose every claim cites a URL and a headline. What it does not keep is
a single sentence of what those pages actually said. `CrawlConnector` fetches
the page, `HtmlExtractor` pulls a body out of it, the body rides along inside
`Finding.body` for the length of the process, and then `render_manifest`
serialises source, authority, title, url and dates -- and the text is gone.

That is fine for a report you read once and fine for a link you click today.
It is not fine for provenance. "The Bank of England said X, see this URL" is
unverifiable the moment the page is edited, reorganised or withdrawn, and
those are ordinary events on a regulator's site. The citation outlives the
evidence.

This module keeps the bytes. For every page a run fetches it writes the HTML
as served into `<run_dir>/evidence/pages/<id>.html`, and records in
`evidence/index.json` which finding came from which file, together with
:mod:`crawler.anchor` anchors locating each finding's title and summary inside
that page. `viewer.py` turns the pair into a reader: click a claim, see the
sentence highlighted in the page as it was when the claim was made.

What this is not
----------------
Not a web archive. There is no attempt to capture CSS, images, scripts or
subresources, so an archived page renders as unstyled HTML. That is a
deliberate limit: the goal is to preserve *what the page said*, and the
machinery needed to faithfully reproduce how it looked is an order of
magnitude more code for a different purpose. The viewer displays archived
pages with that stated.

Budgets
-------
HTML is small individually and large in aggregate: a 500-page run at ~100 KB a
page is ~50 MB. Both a per-page and a run-total cap apply, and reaching the
total stops archiving rather than failing the run -- a crawl that completed
with partial evidence is worth more than one that died with none. The index
records how many pages were skipped and why, so a run never silently claims
evidence it does not hold.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Iterable

from crawler.anchor import TextAnchor, build_anchor

__all__ = [
    "EVIDENCE_DIR",
    "ArchivedPage",
    "Archive",
    "page_id",
    "html_to_text",
]

EVIDENCE_DIR: Final[str] = "evidence"
DEFAULT_MAX_TOTAL_MB: Final[float] = 64.0
DEFAULT_MAX_PAGE_MB: Final[float] = 2.0

_SCRIPTY: Final[re.Pattern[str]] = re.compile(
    r"<(script|style|noscript|template)\b[^>]*>.*?</\1\s*>", re.I | re.S
)
_TAG: Final[re.Pattern[str]] = re.compile(r"<[^>]+>")
_BLOCK_END: Final[re.Pattern[str]] = re.compile(
    r"</(p|div|li|h[1-6]|section|article|tr|blockquote)\s*>|<br\s*/?>", re.I
)


def page_id(url: str) -> str:
    """A stable, filesystem-safe id for a URL.

    Sixteen hex characters of SHA-256. Not a secret and not a hash of content:
    it only has to be stable across runs so a later run can tell it already
    holds a page, and short enough to read in a directory listing.
    """
    return hashlib.sha256(url.encode("utf-8", "replace")).hexdigest()[:16]


def html_to_text(html: str) -> str:
    """Plain text of *html*, close to what a browser would expose.

    Anchors are built against this and resolved in the browser against the
    real DOM, so the two only have to agree after
    :func:`crawler.anchor.normalize` collapses whitespace. Block ends become
    spaces so that `</p><p>` does not weld the last word of one paragraph to
    the first word of the next and invent a phrase that exists in neither.

    Site chrome is dropped. That is not tidying -- it decides where a
    highlight lands. A page's headline is usually also in its breadcrumb, so
    with the nav included the first occurrence of the title is the crumb, and
    the viewer confidently highlights a navigation link instead of the
    heading the claim came from. Dropping chrome removes that occurrence
    entirely, so the anchor's prefix is the real text preceding the real
    heading and the browser-side resolver lands on the content.

    Only semantic elements and ARIA roles are used for this. Class-name
    heuristics ("sidebar", "menu") guess wrong on exactly the bespoke sites
    worth archiving.

    `selectolax` does this properly and is already a dependency, so it is used
    when the page parses. This regex path is the fallback for a fragment that
    does not.
    """
    try:
        from selectolax.lexbor import LexborHTMLParser

        tree = LexborHTMLParser(html)
        for tag in ("script", "style", "noscript", "template",
                    "nav", "header", "footer", "aside"):
            for node in tree.css(tag):
                node.decompose()
        for role in ("navigation", "banner", "contentinfo", "search", "complementary"):
            for node in tree.css(f'[role="{role}"]'):
                node.decompose()
        body = tree.body or tree.root
        if body is not None:
            text = body.text(separator=" ")
            if text and text.strip():
                return text
    except Exception:
        pass
    stripped = _SCRIPTY.sub(" ", html)
    stripped = _BLOCK_END.sub(" ", stripped)
    return _TAG.sub(" ", stripped)


@dataclass(frozen=True, slots=True)
class ArchivedPage:
    id: str
    url: str
    final_url: str
    status: int
    fetched_at: str
    content_type: str
    path: str          # relative to the run dir, e.g. "evidence/pages/ab12.html"
    bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "url": self.url, "final_url": self.final_url,
            "status": self.status, "fetched_at": self.fetched_at,
            "content_type": self.content_type, "path": self.path,
            "bytes": self.bytes,
        }


@dataclass
class Archive:
    """Collects page bytes and finding anchors for one run.

    Usage is two-phase, because a finding is only built after its page is
    extracted:

        arc = Archive(run_dir)
        hit = arc.save_page(page)            # during the crawl
        arc.record(finding, page_url=page.url)   # when the finding exists
        arc.write()                          # at run teardown
    """

    run_dir: Path
    enabled: bool = True
    max_total_mb: float = DEFAULT_MAX_TOTAL_MB
    max_page_mb: float = DEFAULT_MAX_PAGE_MB

    pages: dict[str, ArchivedPage] = field(default_factory=dict)
    entries: list[dict[str, Any]] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    _text: dict[str, str] = field(default_factory=dict, repr=False)
    _bytes: int = 0

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)

    # -- paths ---------------------------------------------------------

    @property
    def root(self) -> Path:
        return self.run_dir / EVIDENCE_DIR

    @property
    def pages_dir(self) -> Path:
        return self.root / "pages"

    def _skip(self, why: str) -> None:
        self.skipped[why] = self.skipped.get(why, 0) + 1

    # -- phase one: bytes ----------------------------------------------

    def save_page(self, page: Any) -> ArchivedPage | None:
        """Write one fetched page's HTML. Returns None when it was not kept."""
        if not self.enabled:
            return None
        url = getattr(page, "url", "") or ""
        text = getattr(page, "text", "") or ""
        if not url or not text:
            self._skip("empty")
            return None

        ctype = (getattr(page, "content_type", "") or "").lower()
        if "html" not in ctype and "xml" not in ctype:
            self._skip("not-html")
            return None

        pid = page_id(url)
        if pid in self.pages:
            return self.pages[pid]

        raw = text.encode("utf-8", "replace")
        if len(raw) > self.max_page_mb * 1024 * 1024:
            self._skip("page-too-large")
            return None
        if self._bytes + len(raw) > self.max_total_mb * 1024 * 1024:
            # Stop, do not fail. A run that finished with partial evidence is
            # worth more than one that died holding none.
            self._skip("run-budget-reached")
            return None

        rel = f"{EVIDENCE_DIR}/pages/{pid}.html"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / rel).write_bytes(raw)
        self._bytes += len(raw)

        fetched = getattr(page, "fetched_at", None)
        hit = ArchivedPage(
            id=pid,
            url=url,
            final_url=getattr(page, "final_url", "") or url,
            status=int(getattr(page, "status", 0) or 0),
            fetched_at=(fetched.isoformat() if isinstance(fetched, datetime)
                        else str(fetched or "")),
            content_type=ctype or "text/html",
            path=rel,
            bytes=len(raw),
        )
        self.pages[pid] = hit
        self._text[pid] = html_to_text(text)
        return hit

    # -- phase two: anchors --------------------------------------------

    def record(self, finding: Any, *, page_url: str | None = None) -> dict[str, Any]:
        """Index one finding, anchoring its quotable text into its page.

        A finding with no archived page is still indexed -- an API finding has
        no HTML and never will, and the viewer shows its endpoint instead.
        Leaving it out would make the viewer's list disagree with the report's.
        """
        url = page_url or getattr(finding, "url", "") or ""
        pid = page_id(url) if url else ""
        held = pid in self.pages
        text = self._text.get(pid, "")

        anchors: dict[str, Any] = {}
        if held and text:
            for name in ("title", "summary"):
                quote = (getattr(finding, name, "") or "").strip()
                a = build_anchor(text, quote) if quote else None
                if a is not None:
                    anchors[name] = a.to_dict()

        entry = {
            "source_key": str(getattr(finding, "source_key", "")),
            "url": str(getattr(finding, "url", "") or ""),
            "title": str(getattr(finding, "title", "") or ""),
            "published": getattr(finding, "published", None),
            "summary": str(getattr(finding, "summary", "") or "")[:600],
            "page_id": pid if held else "",
            "anchors": anchors,
            # Why a finding has no highlight, stated per finding rather than
            # left for the reader to infer from an empty panel.
            "evidence": (
                "archived" if held and anchors
                else "archived-no-anchor" if held
                else "api" if getattr(finding, "raw_endpoint", "") else "link-only"
            ),
            "endpoint": str(getattr(finding, "raw_endpoint", "") or ""),
        }
        self.entries.append(entry)
        return entry

    def record_all(self, findings: Iterable[Any]) -> None:
        for f in findings:
            self.record(f)

    # -- output --------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        anchored = sum(1 for e in self.entries if e["anchors"])
        return {
            "pages_archived": len(self.pages),
            "bytes": self._bytes,
            "findings_indexed": len(self.entries),
            "findings_anchored": anchored,
            "skipped": dict(self.skipped),
            "max_total_mb": self.max_total_mb,
            "budget_reached": "run-budget-reached" in self.skipped,
        }

    def write(self) -> Path | None:
        """Write `evidence/index.json`. Returns its path, or None if disabled."""
        if not self.enabled:
            return None
        self.root.mkdir(parents=True, exist_ok=True)
        index = self.root / "index.json"
        index.write_text(
            json.dumps(
                {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "note": (
                        "HTML as served, without CSS, images or scripts. "
                        "Anchors locate a finding's text inside its page; see "
                        "crawler/anchor.py for the resolution contract."
                    ),
                    "summary": self.summary(),
                    "pages": [p.to_dict() for p in self.pages.values()],
                    "findings": self.entries,
                },
                indent=2,
                sort_keys=True,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        return index
