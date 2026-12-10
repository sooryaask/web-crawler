"""Reading a run's evidence: click a claim, see the sentence it rests on.

`report.md` cites a URL and a headline for every claim. That is a pointer to a
*document*: the reader still has to open it, find the passage, and trust that
the page has not changed since. :mod:`crawler.archive` removed the second half
of that problem by keeping the bytes; this module removes the first. It
generates `viewer.html` into a run directory -- findings on the left, the
archived page on the right, the quoted sentence highlighted in it.

Everything here is in service of one rule: **the viewer must never claim more
provenance than the run actually holds.** A tool that confidently highlights
the wrong sentence is worse than one that says it lost the thread, because the
reader has no way to tell the difference. So each of `archive.py`'s four
evidence states gets its own visible treatment, a resolver failure is reported
as a failure, and an ambiguous anchor is labelled ambiguous rather than
quietly resolved to its first hit.

Why the page is embedded rather than linked
-------------------------------------------
The iframe is fed from `srcdoc`, with the sanitized HTML carried inside
`viewer.html` itself. The obvious alternative -- `src="evidence/pages/x.html"`
-- cannot work for the thing this viewer exists to do. A run directory is
opened from the filesystem, and Chrome gives every `file://` document its own
opaque origin, so the parent could not reach `contentDocument` to walk the
text and place a highlight. A `srcdoc` document inherits the embedder's
origin, so it stays reachable. The cost is that `viewer.html` carries the
pages it shows, which is why there is an embed budget below.

Why the resolver is reimplemented in JavaScript
-----------------------------------------------
:func:`crawler.anchor.resolve` is the reference implementation and cannot be
the one that runs: the offsets a browser would need are offsets into *its*
idea of the page's text, and that never matches Python's exactly (see the
`anchor` module docstring). So the resolver is ported, and the port is pinned
by tests rather than by hope -- the fold table, the whitespace class, the
chrome skip-list and `MIN_QUOTE` are all generated from the Python side at
generation time, so they cannot drift from it by being edited in one place.

The one divergence is deliberate: the DOM walker skips `display:none`
subtrees, which `html_to_text` cannot see and therefore includes. It is the
right divergence. Text inside a hidden subtree cannot be *shown* to anybody,
so resolving onto it would scroll to nothing and highlight nothing, with no
explanation -- the one outcome worse than "could not locate".

Security
--------
The archived HTML came from an arbitrary site and is rendered into a page the
reader opens locally. Three independent controls, in order of how much they
are trusted:

1. The iframe is sandboxed without `allow-scripts`, so nothing in the
   archived page executes. This is the control that matters.
2. `<script>` elements, `on*` handlers, `javascript:` URLs, `<base>` and
   `<meta http-equiv="refresh">` are removed here, at generation time,
   because a `sandbox` attribute is one typo from absent.
3. An injected CSP stops the archived markup from fetching its own images,
   fonts and stylesheets, which would otherwise announce to the origin site
   that someone is reading the archive.

Archived content reaches the viewer's own DOM nowhere: the UI is built with
`createElement` and `textContent`, and every string from the manifest or the
index travels inside a JSON block whose `<`, `>` and `&` are escaped.
"""

from __future__ import annotations

import argparse
import html as _html
import json
import re
import sys
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from crawler.anchor import MIN_QUOTE, _FOLD
from crawler.archive import EVIDENCE_DIR

__all__ = [
    "VIEWER_NAME",
    "CHROME_TAGS",
    "CHROME_ROLES",
    "EVIDENCE_STATES",
    "DEFAULT_MAX_EMBED_MB",
    "DEFAULT_MAX_PAGE_EMBED_MB",
    "Row",
    "ViewerData",
    "sanitize_archived_html",
    "skip_selector",
    "whitespace_class",
    "resolver_js",
    "collect",
    "render",
    "build",
    "main",
]

VIEWER_NAME: Final[str] = "viewer.html"

# The chrome `archive.py:html_to_text` decomposes before taking the page's
# text. The browser-side walker MUST skip exactly these, and the reason is not
# tidiness: a page's headline is usually also in its breadcrumb, so with the
# nav included the first occurrence of a finding's title is the crumb. An
# anchor built against chrome-stripped text has a prefix that does not exist
# in a chrome-included DOM string, step 1 of resolution misses, step 2 picks
# the occurrence nearest `start` -- and the viewer highlights a navigation
# link while looking certain about it.
#
# These are restated here rather than imported because `archive.py` keeps them
# inline in `html_to_text` and is a frozen contract. `tests/test_viewer.py`
# pins the two lists against each other by reading that function's source, so
# they cannot drift apart silently.
CHROME_TAGS: Final[tuple[str, ...]] = (
    "script", "style", "noscript", "template",
    "nav", "header", "footer", "aside",
)
CHROME_ROLES: Final[tuple[str, ...]] = (
    "navigation", "banner", "contentinfo", "search", "complementary",
)

EVIDENCE_STATES: Final[tuple[str, ...]] = (
    "archived", "archived-no-anchor", "api", "link-only",
)

# A run may hold 64 MB of pages (`archive.DEFAULT_MAX_TOTAL_MB`), and a
# browser asked to parse a 64 MB document does not degrade gracefully. Pages
# past the budget are still *held* by the run; the viewer says so and gives
# their path instead of pretending they are not there.
DEFAULT_MAX_EMBED_MB: Final[float] = 24.0
DEFAULT_MAX_PAGE_EMBED_MB: Final[float] = 2.0

HIGHLIGHT_NAME: Final[str] = "evidence"
_RESOLVER_ID: Final[str] = "anchor-resolver"
_DATA_ID: Final[str] = "viewer-data"

# Injected into every archived page. `default-src 'none'` blocks the images,
# fonts, stylesheets and frames the markup still references -- the archive
# never kept them, so every such request would be a live call to the origin
# site telling it someone is reading the archive. Inline styles are allowed
# because the page's own `<style>` blocks survived archiving and are part of
# what it said, and because the highlight rule is injected as a stylesheet.
_PAGE_CSP: Final[str] = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
    "font-src data:; form-action 'none'"
)

_SCRIPT_EL: Final[re.Pattern[str]] = re.compile(
    r"<script\b[^>]*>.*?(?:</script\s*>|\Z)", re.I | re.S
)
_HANDLER_ATTR: Final[re.Pattern[str]] = re.compile(
    r"""\son[a-z0-9_\-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]*)""", re.I
)
# Handler stripping is applied only inside start tags. Run loose over the whole
# document it also eats prose: a regulator's page about markup containing the
# words "the onclick= attribute" would come back with the words removed, which
# corrupts both the reading and any anchor that quoted the sentence.
_START_TAG: Final[re.Pattern[str]] = re.compile(r"<[a-zA-Z][^>]*>")
_META_REFRESH: Final[re.Pattern[str]] = re.compile(
    r"""<meta\b[^>]*http-equiv\s*=\s*['"]?refresh['"]?[^>]*>""", re.I
)
_BASE_EL: Final[re.Pattern[str]] = re.compile(r"<base\b[^>]*>", re.I)
_HEAD_OPEN: Final[re.Pattern[str]] = re.compile(r"<head\b[^>]*>", re.I)
_HTML_OPEN: Final[re.Pattern[str]] = re.compile(r"<html\b[^>]*>", re.I)
_DOCTYPE: Final[re.Pattern[str]] = re.compile(r"<!doctype[^>]*>", re.I)
_ACTIVE_URL: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:javascript|vbscript|data)\s*:", re.I
)
_URL_ATTRS: Final[frozenset[str]] = frozenset(
    {"href", "src", "action", "formaction", "xlink:href", "srcset", "data"}
)


# --------------------------------------------------------------------------
# Generated resolver inputs
# --------------------------------------------------------------------------


def skip_selector() -> str:
    """The CSS selector matching every subtree `html_to_text` decomposes.

    A single selector so the browser side can ask `closest()` once per text
    node and get the whole ancestor chain tested for free. Attribute-value
    matching is case-sensitive in both lexbor's CSS and the DOM's, so
    `role="NAVIGATION"` is skipped by neither -- which is parity, not a bug.
    """
    parts = list(CHROME_TAGS) + [f'[role="{r}"]' for r in CHROME_ROLES]
    return ", ".join(parts)


def whitespace_class() -> str:
    """A JS character class matching exactly what Python's `\\s` matches.

    Derived from `re` rather than written out, because the two languages do
    not agree: Python's `\\s` includes U+0085 and the C1 information
    separators, JavaScript's does not, and JavaScript's includes U+FEFF,
    which `_FOLD` has already deleted by the time whitespace is considered.
    Restating the set by hand is how a viewer ends up collapsing whitespace
    one character differently from the anchors it is resolving.

    Nothing above U+3000 is whitespace to Python, so the scan stops there.
    """
    points = [cp for cp in range(0x3001) if re.fullmatch(r"\s", chr(cp))]
    out: list[str] = []
    i = 0
    while i < len(points):
        j = i
        while j + 1 < len(points) and points[j + 1] == points[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"\\u{points[i]:04x}-\\u{points[j]:04x}")
        else:
            out.extend(f"\\u{p:04x}" for p in points[i:j + 1])
        i = j + 1
    return "[" + "".join(out) + "]"


def _fold_table_js() -> str:
    """`crawler.anchor._FOLD` as a JS object literal that is also valid JSON.

    Generated, never transcribed. A character added to `_FOLD` appears here
    the next time a viewer is built, and `tests/test_viewer.py` parses this
    back out and compares it to `_FOLD` so a hand-written table would fail.
    """
    table = {chr(cp): rep for cp, rep in _FOLD.items()}
    return json.dumps(table, ensure_ascii=True, sort_keys=True)


# --------------------------------------------------------------------------
# Sanitizing the archived HTML
# --------------------------------------------------------------------------


def _is_active_url(value: str) -> bool:
    return bool(_ACTIVE_URL.match(value or ""))


def _sanitize_with_lexbor(html: str) -> str | None:
    """Parse-based sanitization. Returns None if the page will not parse."""
    try:
        from selectolax.lexbor import LexborHTMLParser

        tree = LexborHTMLParser(html)
        for node in tree.css("script"):
            node.decompose()
        for node in tree.css("base"):
            node.decompose()
        for node in tree.css("meta"):
            equiv = (node.attributes.get("http-equiv") or "").strip().lower()
            if equiv == "refresh":
                node.decompose()
        for node in tree.css("*"):
            attrs = dict(node.attributes)
            for name, value in attrs.items():
                low = name.lower()
                if low.startswith("on"):
                    del node.attrs[name]
                elif low in _URL_ATTRS and _is_active_url(value or ""):
                    node.attrs[name] = ""
        # Clicks must not navigate the frame to the live page: the reader is
        # looking at a snapshot and the frame would silently replace it with
        # today's page. `target="_blank"` plus a sandbox without
        # `allow-popups` makes every link inert while leaving it visibly a
        # link, with its real URL still on hover.
        for node in tree.css("a[href], area[href]"):
            node.attrs["target"] = "_blank"
            node.attrs["rel"] = "noopener noreferrer"
        out = tree.html
        return out if out else None
    except Exception:
        return None


def _strip_handler_attrs(html: str) -> str:
    """Remove `on*=` attributes, touching nothing outside a start tag."""
    return _START_TAG.sub(lambda m: _HANDLER_ATTR.sub("", m.group(0)), html)


def _sanitize_with_regex(html: str) -> str:
    """Fallback for a fragment that will not parse. Deliberately blunt."""
    out = _SCRIPT_EL.sub("", html)
    out = _META_REFRESH.sub("", out)
    out = _BASE_EL.sub("", out)
    return _strip_handler_attrs(out)


def _inject_csp(html: str) -> str:
    """Put the CSP meta in the document's head, keeping the doctype first.

    Prepending it would push `<!DOCTYPE html>` off the front of the document
    and drop the page into quirks mode, which is a different rendering of the
    evidence than the one that was served.
    """
    meta = f'<meta http-equiv="Content-Security-Policy" content="{_PAGE_CSP}">'
    for pattern in (_HEAD_OPEN, _HTML_OPEN, _DOCTYPE):
        m = pattern.search(html)
        if m:
            return html[: m.end()] + meta + html[m.end():]
    return meta + html


def sanitize_archived_html(html: str) -> str:
    """Strip everything executable from an archived page, then add the CSP.

    Defence in depth, not the primary control -- the iframe's missing
    `allow-scripts` is. Belt and braces are warranted here precisely because
    the braces are a single HTML attribute: lose it in an edit and this
    function is all that stands between arbitrary archived markup and the
    reader's browser.

    What is deliberately *kept*: `<style>` blocks, `style` attributes, and the
    markup's own structure. Those are what the page said. Stripping them would
    make the snapshot a cleaner read and a worse record, and the module
    docstring's rule is that the viewer never claims more than it holds --
    which cuts both ways.
    """
    out = _sanitize_with_lexbor(html)
    if out is None:
        out = _sanitize_with_regex(html)
    else:
        # The parser lowercases attribute names and normalises quoting, so the
        # regex pass over its output is cheap, and it catches what the
        # attribute walk cannot reach -- `css("*")` does not descend into a
        # `<template>`'s content, and a handler inside one renders the moment
        # anything clones it.
        out = _SCRIPT_EL.sub("", out)
        out = _strip_handler_attrs(out)
    return _inject_csp(out)


# --------------------------------------------------------------------------
# Reading a run
# --------------------------------------------------------------------------

_TIER_LABELS: Final[dict[str, str]] = {
    "primary_gov": "Government & regulators",
    "primary_filing": "Company filings",
    "primary_ip": "Patents & IP",
    "primary_company": "Company sources",
    "verified_news": "Verified news",
    "market_data": "Market data",
    "aggregator": "Other",
    "unknown": "Other",
}
_TIER_RANK: Final[dict[str, int]] = {
    k: i for i, k in enumerate(
        ("primary_gov", "primary_filing", "primary_ip", "primary_company",
         "verified_news", "market_data", "aggregator", "unknown")
    )
}

# Mirrors `report.TIER_HEADINGS` by value rather than by import. `report.py`
# keys that dict on `Authority` members, and the viewer only ever sees the
# serialised string a manifest carries -- a manifest written by an older
# version may name a tier this build does not have, and "Other" is a better
# answer there than a crash.


@dataclass(slots=True)
class Row:
    """One finding as the viewer shows it."""

    title: str
    url: str
    source_key: str
    source_label: str
    authority: str
    tier: str
    published: str
    summary: str
    evidence: str
    endpoint: str = ""
    page_id: str = ""
    anchors: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "source_key": self.source_key,
            "source_label": self.source_label,
            "authority": self.authority,
            "tier": self.tier,
            "published": self.published,
            "summary": self.summary,
            "evidence": self.evidence,
            "endpoint": self.endpoint,
            "page_id": self.page_id,
            "anchors": self.anchors,
        }


@dataclass(slots=True)
class ViewerData:
    """Everything `viewer.html` needs, before it becomes a document."""

    run: dict[str, Any]
    rows: list[Row]
    pages: dict[str, dict[str, Any]]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        groups: dict[tuple[int, str, str], dict[str, Any]] = {}
        for i, row in enumerate(self.rows):
            key = (_TIER_RANK.get(row.authority, 99), row.source_label, row.source_key)
            g = groups.setdefault(key, {
                "source_key": row.source_key,
                "label": row.source_label,
                "tier": row.tier,
                "authority": row.authority,
                "rows": [],
            })
            g["rows"].append(i)
        return {
            "run": self.run,
            "notes": self.notes,
            "rows": [r.to_dict() for r in self.rows],
            "pages": self.pages,
            "groups": [groups[k] for k in sorted(groups)],
        }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _published(value: Any) -> str:
    if not value:
        return ""
    return str(value)[:10]


def collect(
    run_dir: Path,
    *,
    max_embed_mb: float = DEFAULT_MAX_EMBED_MB,
    max_page_embed_mb: float = DEFAULT_MAX_PAGE_EMBED_MB,
) -> ViewerData:
    """Join `evidence/index.json` with `manifest.json` into viewer data.

    The index knows which page an entry came from and where the quote sits in
    it; the manifest knows the authority tier and the source's human label.
    Neither alone is enough, and the index is the one that may be absent: a
    run from before the archive existed has a manifest and nothing else, and
    gets a findings list where every row is honestly marked link-only.
    """
    run_dir = Path(run_dir)
    manifest = _read_json(run_dir / "manifest.json")
    index_path = run_dir / EVIDENCE_DIR / "index.json"
    index = _read_json(index_path) if index_path.exists() else {}

    labels: dict[str, str] = {}
    for s in manifest.get("sources") or []:
        if isinstance(s, dict) and s.get("source_key"):
            labels[str(s["source_key"])] = str(s.get("label") or s["source_key"])

    # Keyed on normalised URL: the manifest and the index are both written from
    # the same finding objects, so the URL is the join column.
    meta: dict[str, dict[str, Any]] = {}
    for f in manifest.get("findings") or []:
        if isinstance(f, dict) and f.get("url"):
            meta[str(f["url"])] = f

    notes: list[str] = []
    rows: list[Row] = []
    pages: dict[str, dict[str, Any]] = {}

    entries = index.get("findings") if index else None
    if not isinstance(entries, list) or not entries:
        if index:
            notes.append(
                "This run's evidence index holds no findings, so nothing below "
                "has an archived page."
            )
        else:
            notes.append(
                "No evidence/index.json in this run directory: it predates the "
                "evidence archive, or archiving was switched off. Every row "
                "below is link-only -- the URL is all this run kept."
            )
        entries = [
            {
                "source_key": f.get("source_key", ""),
                "url": f.get("url", ""),
                "title": f.get("title", ""),
                "published": f.get("published"),
                "summary": "",
                "page_id": "",
                "anchors": {},
                "evidence": "link-only",
                "endpoint": "",
            }
            for f in (manifest.get("findings") or [])
            if isinstance(f, dict)
        ]

    page_meta = {
        str(p.get("id")): p
        for p in (index.get("pages") or [])
        if isinstance(p, dict) and p.get("id")
    }

    budget = int(max_embed_mb * 1024 * 1024)
    page_cap = int(max_page_embed_mb * 1024 * 1024)
    used = 0
    omitted = 0

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        url = str(entry.get("url") or "")
        m = meta.get(url, {})
        source_key = str(entry.get("source_key") or m.get("source_key") or "")
        authority = str(m.get("authority") or "unknown")
        state = str(entry.get("evidence") or "link-only")
        if state not in EVIDENCE_STATES:
            state = "link-only"
        pid = str(entry.get("page_id") or "")

        if pid and pid not in pages:
            p = page_meta.get(pid, {})
            rel = str(p.get("path") or f"{EVIDENCE_DIR}/pages/{pid}.html")
            src = run_dir / rel
            record: dict[str, Any] = {
                "id": pid,
                "path": rel,
                "url": str(p.get("url") or url),
                "final_url": str(p.get("final_url") or p.get("url") or url),
                "fetched_at": str(p.get("fetched_at") or ""),
                "status": int(p.get("status") or 0),
                "bytes": int(p.get("bytes") or 0),
                "html": "",
                "embedded": False,
                "reason": "",
            }
            if not src.exists():
                record["reason"] = "missing"
            else:
                raw = src.read_text(encoding="utf-8", errors="replace")
                clean = sanitize_archived_html(raw)
                size = len(clean.encode("utf-8", "replace"))
                if size > page_cap:
                    record["reason"] = "page-too-large"
                elif used + size > budget:
                    record["reason"] = "viewer-budget-reached"
                else:
                    record["html"] = clean
                    record["embedded"] = True
                    used += size
            if not record["embedded"]:
                omitted += 1
            pages[pid] = record

        anchors = entry.get("anchors")
        rows.append(Row(
            title=str(entry.get("title") or m.get("title") or url or "(untitled)"),
            url=url,
            source_key=source_key,
            source_label=labels.get(source_key, source_key or "Unattributed"),
            authority=authority,
            tier=_TIER_LABELS.get(authority, "Other"),
            published=_published(entry.get("published") or m.get("published")),
            summary=str(entry.get("summary") or ""),
            evidence=state,
            endpoint=str(entry.get("endpoint") or ""),
            page_id=pid,
            anchors=anchors if isinstance(anchors, dict) else {},
        ))

    if omitted:
        notes.append(
            f"{omitted} archived page(s) are held by the run but not embedded "
            "in this viewer (too large, or past the viewer's embed budget). "
            "Their paths are shown instead; open them directly."
        )

    skipped = ((index.get("summary") or {}).get("skipped") or {}) if index else {}
    if isinstance(skipped, dict) and skipped:
        detail = ", ".join(f"{v} {k}" for k, v in sorted(skipped.items()))
        notes.append(
            f"The archive itself skipped pages while the run was going: {detail}. "
            "Findings from those pages have no archived HTML."
        )

    run = {
        "dir": str(run_dir),
        "id": run_dir.name,
        "question": str(manifest.get("question") or ""),
        "started_at": str(manifest.get("started_at") or ""),
        "finished_at": str(manifest.get("finished_at") or ""),
        "archive_created_at": str(index.get("created_at") or "") if index else "",
        "has_evidence": bool(index),
        "report": "report.md" if (run_dir / "report.md").exists() else "",
        "summary": (index.get("summary") or {}) if index else {},
    }
    return ViewerData(run=run, rows=rows, pages=pages, notes=notes)


# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------


def _json_block(data: dict[str, Any]) -> str:
    """Serialise for a `<script type="application/json">` block.

    `<`, `>` and `&` become `\\uXXXX` escapes. JSON parses those back to the
    original characters, so nothing is lost, and no archived page -- or page
    title -- can close the script element it is sitting in. This is the only
    route by which run data reaches the document, which is why it is the only
    escaping rule that has to hold.
    """
    raw = json.dumps(data, ensure_ascii=True, sort_keys=True, default=str)
    return (raw.replace("<", "\\u003c")
               .replace(">", "\\u003e")
               .replace("&", "\\u0026"))


_CSS: Final[str] = """
:root{
  color-scheme: dark;
  --bg:#101214; --panel:#15181b; --line:#262b30; --ink:#dfe3e7;
  --dim:#8d969e; --accent:#7fb2ff; --warn:#e4b363; --bad:#e07a68;
  --ok:#7fc8a9; --mark:#ffd54a;
}
*{box-sizing:border-box}
/* The UA's `[hidden]{display:none}` loses to any author rule that sets
   display -- `#placeholder{display:flex}` is enough -- and the panel then
   stays over the archived page forever. */
[hidden]{display:none!important}
html,body{height:100%;margin:0}
body{
  background:var(--bg); color:var(--ink);
  font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  display:flex; flex-direction:column;
}
a{color:var(--accent)}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px}

header.top{
  border-bottom:1px solid var(--line); padding:10px 14px; background:var(--panel);
  display:flex; gap:14px; align-items:baseline; flex-wrap:wrap;
}
header.top h1{font-size:14px;font-weight:600;margin:0}
header.top .meta{color:var(--dim);font-size:12px}

.notes{padding:0;margin:0;list-style:none;background:#1a1510;border-bottom:1px solid var(--line)}
.notes li{padding:7px 14px;color:var(--warn);font-size:12px;border-top:1px solid #241c12}
.notes li:first-child{border-top:0}

main{display:flex;flex:1;min-height:0}
#list{
  width:380px; min-width:280px; max-width:46%; overflow:auto;
  border-right:1px solid var(--line); background:var(--panel);
}
#right{flex:1;min-width:0;display:flex;flex-direction:column}

.group{border-bottom:1px solid var(--line)}
.group>.ghead{
  padding:8px 12px; background:#11151a; position:sticky; top:0; z-index:2;
  border-bottom:1px solid var(--line);
}
.ghead .label{font-weight:600}
.ghead .tier{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.04em}

.row{padding:9px 12px;border-top:1px solid #1d2126;cursor:pointer}
.row:first-child{border-top:0}
.row:hover{background:#1a1f24}
.row[aria-selected="true"]{background:#1e2832;box-shadow:inset 3px 0 0 var(--accent)}
.row .t{display:block}
.row .sub{color:var(--dim);font-size:12px;margin-top:3px;display:flex;gap:8px;flex-wrap:wrap}

.badge{
  font-size:10px;text-transform:uppercase;letter-spacing:.05em;
  border:1px solid var(--line);border-radius:3px;padding:1px 5px;color:var(--dim);
}
.badge.archived{color:var(--ok);border-color:#2b4a3d}
.badge.no-anchor{color:var(--warn);border-color:#4a3c22}
.badge.api{color:var(--accent);border-color:#2b3c52}
.badge.link-only{color:var(--bad);border-color:#4a2c25}
.badge.ambiguous{color:var(--warn);border-color:#4a3c22}

#detail{
  border-bottom:1px solid var(--line); padding:10px 14px; background:var(--panel);
}
#detail h2{margin:0 0 4px;font-size:14px}
#detail .kv{color:var(--dim);font-size:12px;display:flex;gap:14px;flex-wrap:wrap}
#detail .kv b{color:var(--ink);font-weight:600}
#status{margin-top:7px;font-size:12px;padding:6px 9px;border-radius:4px;border:1px solid var(--line)}
#status.ok{color:var(--ok);border-color:#2b4a3d;background:#131d18}
#status.warn{color:var(--warn);border-color:#4a3c22;background:#1d1811}
#status.bad{color:var(--bad);border-color:#4a2c25;background:#1d1413}

#frameWrap{flex:1;min-height:0;position:relative;background:#f7f7f5}
#page{width:100%;height:100%;border:0;background:#fff}
#placeholder{
  position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
  background:var(--bg);color:var(--dim);padding:28px;
}
#placeholder .inner{max-width:52ch}
#placeholder h3{color:var(--ink);font-size:13px;margin:0 0 8px}
#placeholder p{margin:0 0 8px}
#placeholder dl{margin:10px 0 0}
#placeholder dt{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.04em}
#placeholder dd{margin:2px 0 10px;word-break:break-all}
footer.hint{
  border-top:1px solid var(--line);padding:6px 14px;color:var(--dim);font-size:11px;
  background:var(--panel);
}
"""


_RESOLVER_TEMPLATE: Final[str] = r"""
/* The browser half of crawler/anchor.py.
 *
 * Every constant below is generated from the Python side when the viewer is
 * built -- the fold table from anchor._FOLD, the whitespace class from the
 * `re` module's own idea of \s, the skip selector from the subtrees
 * archive.html_to_text decomposes, MIN_QUOTE from anchor.MIN_QUOTE. None of
 * it is transcribed, because a transcription is a thing that drifts.
 */
const FOLD = __FOLD__;
const MIN_QUOTE = __MIN_QUOTE__;
const SKIP_SELECTOR = __SKIP_SELECTOR__;
const WS = new RegExp(__WS_CLASS__);
const HL_NAME = __HL_NAME__;

function isSpace(ch) { return WS.test(ch); }
function folded(ch) {
  return Object.prototype.hasOwnProperty.call(FOLD, ch) ? FOLD[ch] : ch;
}

/* crawler.anchor.normalize, character for character: NFC, then the fold
 * table, then every whitespace run to one space, then trim. Case is
 * PRESERVED -- folding it would let a claim about "US" anchor to the word
 * "us". */
function normalizeText(s) {
  if (!s) return "";
  const src = String(s).normalize("NFC");
  let out = "";
  let pending = false;
  for (let i = 0; i < src.length; i++) {
    const rep = folded(src[i]);
    for (let k = 0; k < rep.length; k++) {
      const c = rep[k];
      if (isSpace(c)) { pending = out.length > 0; continue; }
      if (pending) { out += " "; pending = false; }
      out += c;
    }
  }
  return out;
}

/* NFC can change a text node's length, and Range offsets are offsets into the
 * node's RAW data. This maps normalized offsets back to raw ones by consuming
 * one composition cluster at a time; a cluster is short, so the window is
 * bounded. Returns null when NFC changed nothing, which is the common case
 * and means offsets are already equal. */
function nfcOffsetMap(raw, nfc) {
  if (raw === nfc) return null;
  const map = new Int32Array(nfc.length + 1);
  let r = 0, o = 0;
  while (o < nfc.length && r < raw.length) {
    let matched = false;
    for (let k = 1; k <= 8 && r + k <= raw.length; k++) {
      const piece = raw.slice(r, r + k).normalize("NFC");
      if (piece.length && nfc.startsWith(piece, o)) {
        for (let j = 0; j < piece.length; j++) map[o + j] = r;
        o += piece.length; r += k; matched = true;
        break;
      }
    }
    if (!matched) return null;   /* cannot align: fall back to raw offsets */
  }
  for (let j = o; j <= nfc.length; j++) map[j] = Math.min(r, raw.length);
  return map;
}

function hiddenCacheFor(win) {
  const cache = new WeakMap();
  return function isHidden(el) {
    for (let e = el; e && e.nodeType === 1; e = e.parentElement) {
      let v = cache.get(e);
      if (v === undefined) {
        let display = "";
        try { display = (win.getComputedStyle(e) || {}).display || ""; }
        catch (err) { display = ""; }
        v = display === "none";
        cache.set(e, v);
      }
      if (v) return true;
    }
    return false;
  };
}

/* The concatenated normalized text of a document, plus a map from each
 * character of it back to the (textNode, offset) it came from.
 *
 * The join is the fiddly part and it is NOT a guess. archive.html_to_text
 * takes `body.text(separator=" ")`, which is exactly " " joined over every
 * text node's data -- verified against all 23 pages of runs/evidence-demo.
 * So a node boundary is whitespace here too, which is what stops `</p><p>`
 * from welding the last word of one paragraph to the first of the next and
 * inventing a phrase that exists in neither.
 *
 * Skipped: the subtrees html_to_text decomposes (SKIP_SELECTOR), and
 * display:none subtrees, which it cannot see. The second is a deliberate
 * divergence -- see the module docstring in crawler/viewer.py. */
function buildIndex(doc, win) {
  const out = { text: "", nodes: [], offsets: [] };
  const root = doc.body || doc.documentElement;
  if (!root) return out;
  const isHidden = hiddenCacheFor(win);
  const walker = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: function (node) {
      const el = node.parentElement;
      if (!el) return NodeFilter.FILTER_REJECT;
      try { if (el.closest(SKIP_SELECTOR)) return NodeFilter.FILTER_REJECT; }
      catch (err) { /* ancient engine: fall through and keep the node */ }
      if (isHidden(el)) return NodeFilter.FILTER_REJECT;
      return NodeFilter.FILTER_ACCEPT;
    }
  });
  let text = "";
  let pending = false;
  let first = true;
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    if (!first) pending = text.length > 0;   /* the separator between nodes */
    first = false;
    const raw = n.data || "";
    const nfc = raw.normalize("NFC");
    const map = nfcOffsetMap(raw, nfc);
    for (let i = 0; i < nfc.length; i++) {
      const rep = folded(nfc[i]);
      const at = map ? map[i] : i;
      for (let k = 0; k < rep.length; k++) {
        const c = rep[k];
        if (isSpace(c)) { pending = text.length > 0; continue; }
        if (pending) {
          text += " "; out.nodes.push(n); out.offsets.push(at); pending = false;
        }
        text += c; out.nodes.push(n); out.offsets.push(at);
      }
    }
  }
  out.text = text;
  return out;
}

function occurrences(hay, needle, limit) {
  const out = [];
  const cap = limit || 64;
  let i = hay.indexOf(needle);
  while (i !== -1 && out.length < cap) { out.push(i); i = hay.indexOf(needle, i + 1); }
  return out;
}

/* crawler.anchor._longest_prefix_present: binary search for the longest
 * leading slice of `quote` still in `page`, then back up to a word boundary
 * unless that guts the quote. */
function longestPrefixPresent(page, quote) {
  if (quote && page.indexOf(quote) !== -1) return quote;
  let lo = MIN_QUOTE, hi = quote.length, best = "";
  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (page.indexOf(quote.slice(0, mid)) !== -1) { best = quote.slice(0, mid); lo = mid + 1; }
    else { hi = mid - 1; }
  }
  if (!best) return "";
  const cut = best.lastIndexOf(" ");
  if (cut >= MIN_QUOTE) best = best.slice(0, cut);
  return best;
}

/* crawler.anchor.resolve, in the same order and with the same tie-breaks.
 * Returns {start, end, stage} in normalized-text offsets, or null. Null is a
 * real answer: the caller says "could not locate" and highlights nothing. */
function resolveAnchor(page, anchor) {
  const exact = (anchor && anchor.exact) || "";
  if (!page || !exact) return null;
  const pre = anchor.prefix || "";
  const suf = anchor.suffix || "";

  /* Stage 1: prefix + exact + suffix -- the strongest signal. */
  if (pre || suf) {
    const at = page.indexOf(pre + exact + suf);
    if (at !== -1) {
      return { start: at + pre.length, end: at + pre.length + exact.length, stage: 1 };
    }
  }

  /* Stage 2: exact alone, choosing the occurrence nearest `start`. An edit
   * earlier in the page shifts every offset, so "nearest" beats "equal to". */
  const hits = occurrences(page, exact);
  if (hits.length) {
    let best = hits[0];
    const want = (typeof anchor.start === "number") ? anchor.start : -1;
    if (want >= 0) {
      for (let i = 1; i < hits.length; i++) {
        if (Math.abs(hits[i] - want) < Math.abs(best - want)) best = hits[i];
      }
    }
    return { start: best, end: best + exact.length, stage: 2 };
  }

  /* Stage 3: the longest leading slice of exact still present, for a page
   * edited inside the quoted sentence. */
  const shrunk = longestPrefixPresent(page, exact);
  if (shrunk.length >= MIN_QUOTE) {
    const at = page.indexOf(shrunk);
    if (at !== -1) return { start: at, end: at + shrunk.length, stage: 3 };
  }
  return null;
}

/* A Range across a located span. Never wraps the match in an element: the
 * archived page has to render as it was served, and splitting a text node to
 * hang a <mark> on it is an edit to the evidence. */
function rangeFor(doc, idx, span) {
  if (span.start < 0 || span.end > idx.nodes.length || span.end <= span.start) return null;
  const startNode = idx.nodes[span.start];
  const endNode = idx.nodes[span.end - 1];
  if (!startNode || !endNode) return null;
  const range = doc.createRange();
  range.setStart(startNode, Math.min(idx.offsets[span.start], startNode.length));
  range.setEnd(endNode, Math.min(idx.offsets[span.end - 1] + 1, endNode.length));
  return range;
}
"""


_UI_TEMPLATE: Final[str] = r"""
const DATA = JSON.parse(document.getElementById(__DATA_ID__).textContent);
const ROWS = DATA.rows || [];
const PAGES = DATA.pages || {};

const listEl = document.getElementById("list");
const frame = document.getElementById("page");
const frameWrap = document.getElementById("frameWrap");
const placeholder = document.getElementById("placeholder");
const detailEl = document.getElementById("detail");
const statusEl = document.getElementById("status");
const titleEl = document.getElementById("dTitle");
const kvEl = document.getElementById("dKv");

let selected = -1;
let loadedPage = null;
let pendingRow = -1;

const STATE_BADGE = {
  "archived": ["archived", "archived"],
  "archived-no-anchor": ["no-anchor", "page, no quote"],
  "api": ["api", "api response"],
  "link-only": ["link-only", "link only"]
};

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
}

function setStatus(kind, text) {
  statusEl.className = kind;
  statusEl.textContent = text;
  statusEl.hidden = !text;
}

/* ---- the list ---- */

function buildList() {
  (DATA.groups || []).forEach(function (g) {
    const box = el("div", "group");
    const head = el("div", "ghead");
    head.appendChild(el("div", "label", g.label || g.source_key));
    head.appendChild(el("div", "tier", (g.tier || "Other") + " · " + g.rows.length));
    box.appendChild(head);
    g.rows.forEach(function (i) {
      const row = ROWS[i];
      const node = el("div", "row");
      node.setAttribute("role", "option");
      node.setAttribute("aria-selected", "false");
      node.dataset.idx = String(i);
      node.appendChild(el("span", "t", row.title));
      const sub = el("div", "sub");
      const badge = STATE_BADGE[row.evidence] || STATE_BADGE["link-only"];
      sub.appendChild(el("span", "badge " + badge[0], badge[1]));
      if (row.published) sub.appendChild(el("span", null, row.published));
      if (ambiguous(row)) sub.appendChild(el("span", "badge ambiguous", "ambiguous"));
      node.appendChild(sub);
      node.addEventListener("click", function () { select(i); });
      box.appendChild(node);
    });
    listEl.appendChild(box);
  });
}

function ambiguous(row) {
  const a = pickAnchor(row);
  return !!(a && a.unique === false);
}

/* Prefer the title anchor: it is the text the report's citation shows, so it
 * is the sentence the reader is checking. The summary anchor is the fallback
 * for a finding whose title did not appear in its own page. */
function pickAnchor(row) {
  const a = row.anchors || {};
  return a.title || a.summary || null;
}

/* ---- selection ---- */

function select(i) {
  if (i < 0 || i >= ROWS.length) return;
  selected = i;
  Array.prototype.forEach.call(listEl.querySelectorAll(".row"), function (n) {
    n.setAttribute("aria-selected", n.dataset.idx === String(i) ? "true" : "false");
  });
  const node = listEl.querySelector('.row[data-idx="' + i + '"]');
  if (node) node.scrollIntoView({ block: "nearest" });
  show(ROWS[i]);
}

function describe(row, page) {
  titleEl.textContent = row.title;
  kvEl.textContent = "";
  const add = function (k, v, href) {
    const wrap = el("span");
    wrap.appendChild(el("b", null, k + " "));
    if (href) {
      const a = el("a", null, v);
      a.href = href;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      wrap.appendChild(a);
    } else {
      wrap.appendChild(el("span", null, v));
    }
    kvEl.appendChild(wrap);
  };
  add("source", (row.source_label || row.source_key) + " · " + (row.tier || "Other"));
  if (page && page.fetched_at) add("snapshot taken", page.fetched_at);
  if (row.published) add("published", row.published);
  if (row.url) add("live page", row.url, row.url);
  if (page && page.status && page.status !== 200) add("archived status", String(page.status));
}

function showPlaceholder(heading, paras, pairs) {
  frame.hidden = true;
  /* Dropping srcdoc fires a load for about:blank. Without this the handler
   * would then "resolve" against a blank document and replace the honest
   * explanation below with "could not locate". */
  pendingRow = -1;
  frame.removeAttribute("srcdoc");
  loadedPage = null;
  placeholder.hidden = false;
  const inner = placeholder.querySelector(".inner");
  inner.textContent = "";
  inner.appendChild(el("h3", null, heading));
  (paras || []).forEach(function (p) { inner.appendChild(el("p", null, p)); });
  if (pairs && pairs.length) {
    const dl = el("dl");
    pairs.forEach(function (kv) {
      dl.appendChild(el("dt", null, kv[0]));
      const dd = el("dd");
      if (kv[2]) {
        const a = el("a", null, kv[1]);
        a.href = kv[2];
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        dd.appendChild(a);
      } else {
        dd.textContent = kv[1];
      }
      dl.appendChild(dd);
    });
    inner.appendChild(dl);
  }
}

function show(row) {
  const page = row.page_id ? PAGES[row.page_id] : null;
  describe(row, page);

  /* An api finding has no archived HTML and never will -- it came from a JSON
   * response, not a fetched page. An empty frame would read as a page that
   * failed to load. */
  if (row.evidence === "api") {
    setStatus("warn", "No archived page: this finding came from a JSON API, not a "
      + "fetched HTML page, so there is no document to highlight in.");
    showPlaceholder("API response, not a page", [
      "This finding was returned by an API. The run kept the endpoint it was "
      + "read from and the permalink the provider gave, which is all the "
      + "provenance there is for it."
    ], [
      ["endpoint", row.endpoint || "(not recorded)", ""],
      ["permalink", row.url || "(none)", row.url || ""]
    ]);
    return;
  }

  if (row.evidence === "link-only") {
    setStatus("bad", "Nothing archived: this run kept only the URL for this finding.");
    showPlaceholder("Link only", [
      "No page was archived for this finding, so there is nothing to show and "
      + "nothing to highlight. The live page may since have changed or gone."
    ], [["url", row.url || "(none)", row.url || ""]]);
    return;
  }

  if (!page) {
    setStatus("bad", "This finding names an archived page that is not in the index.");
    showPlaceholder("Page not found in this run", [
      "The evidence index says this finding came from an archived page, but "
      + "that page is not recorded. Nothing is shown rather than something "
      + "approximate."
    ], [["url", row.url || "(none)", row.url || ""]]);
    return;
  }

  if (!page.embedded) {
    const why = page.reason === "missing"
      ? "its file is missing from the run directory"
      : page.reason === "page-too-large"
        ? "it is larger than this viewer embeds"
        : "the viewer's embed budget was reached before it";
    setStatus("warn", "The run holds this page but the viewer does not embed it: " + why + ".");
    showPlaceholder("Page held, not embedded", [
      "The archived HTML is in the run directory. It is not inside this "
      + "viewer.html, so it cannot be shown or highlighted here. Open the file "
      + "directly."
    ], [
      ["path", page.path, ""],
      ["snapshot taken", page.fetched_at || "(not recorded)", ""],
      ["live page", row.url || "(none)", row.url || ""]
    ]);
    return;
  }

  placeholder.hidden = true;
  frame.hidden = false;
  pendingRow = ROWS.indexOf(row);
  if (loadedPage === page.id) {
    locate(row, page);
  } else {
    setStatus("", "");
    loadedPage = page.id;
    frame.srcdoc = page.html;     /* resolution continues in the load handler */
  }
}

frame.addEventListener("load", function () {
  if (pendingRow < 0) return;
  locate(ROWS[pendingRow], PAGES[ROWS[pendingRow].page_id]);
});

/* ---- highlighting ---- */

function ensureFrameStyle(doc) {
  if (doc.getElementById("evidence-viewer-style")) return;
  const s = doc.createElement("style");
  s.id = "evidence-viewer-style";
  s.textContent =
    "::highlight(" + HL_NAME + "){background:#ffd54a;color:#111}" +
    ".evidence-viewer-outline{outline:3px solid #ffd54a!important;outline-offset:2px}";
  (doc.head || doc.documentElement).appendChild(s);
}

function blockOf(node) {
  const INLINE = { inline: 1, "inline-block": 1, "inline-flex": 1, contents: 1, "ruby-text": 1 };
  let e = node.nodeType === 1 ? node : node.parentElement;
  const doc = node.ownerDocument;
  const win = doc.defaultView;
  while (e && e.parentElement) {
    let d = "";
    try { d = (win.getComputedStyle(e) || {}).display || ""; } catch (err) { d = ""; }
    if (!INLINE[d]) return e;
    e = e.parentElement;
  }
  return e;
}

function centre(win, range) {
  const rect = range.getBoundingClientRect();
  if (rect && (rect.height || rect.width)) {
    win.scrollTo({
      top: Math.max(0, win.scrollY + rect.top - win.innerHeight / 2),
      left: 0,
      behavior: "smooth"
    });
    return true;
  }
  const block = blockOf(range.startContainer);
  if (block && block.scrollIntoView) {
    block.scrollIntoView({ block: "center" });
    return true;
  }
  return false;
}

function locate(row, page) {
  let doc = null, win = null;
  try { doc = frame.contentDocument; win = frame.contentWindow; } catch (err) { doc = null; }
  if (!doc || !win) {
    setStatus("bad", "This browser will not let the viewer read the archived frame, "
      + "so no quote can be located. The page itself is shown unchanged.");
    return;
  }
  ensureFrameStyle(doc);
  try { win.CSS.highlights.delete(HL_NAME); } catch (err) { /* nothing set yet */ }
  Array.prototype.forEach.call(
    doc.querySelectorAll(".evidence-viewer-outline"),
    function (n) { n.classList.remove("evidence-viewer-outline"); }
  );

  const anchor = pickAnchor(row);
  if (row.evidence === "archived-no-anchor" || !anchor) {
    setStatus("warn", "Page archived, quote not located. When this claim was "
      + "recorded the run could not find its text in this page, so nothing is "
      + "highlighted -- an approximate highlight would be a guess.");
    return;
  }

  const idx = buildIndex(doc, win);
  const span = resolveAnchor(idx.text, anchor);
  if (!span) {
    setStatus("bad", "Could not locate this passage in the archived page. The "
      + "anchor resolved when the run recorded it, so the browser's reading of "
      + "the page differs from the extractor's. Nothing is highlighted rather "
      + "than something nearby.");
    return;
  }

  const range = rangeFor(doc, idx, span);
  if (!range) {
    setStatus("bad", "Located the passage but could not build a range over it. "
      + "Nothing is highlighted.");
    return;
  }

  let precise = false;
  try {
    if (win.CSS && win.CSS.highlights && win.Highlight) {
      win.CSS.highlights.set(HL_NAME, new win.Highlight(range));
      precise = true;
    }
  } catch (err) { precise = false; }

  if (!precise) {
    const block = blockOf(range.startContainer);
    if (block && block.classList) block.classList.add("evidence-viewer-outline");
  }
  centre(win, range);

  const bits = [];
  bits.push(precise
    ? "Quote highlighted in the archived page."
    : "Precise highlighting is unavailable in this browser (no CSS Custom "
      + "Highlight API), so the passage's block is outlined and scrolled to "
      + "instead.");
  if (span.stage === 2) {
    bits.push("Matched on the quote alone -- the surrounding text has changed "
      + "since the anchor was built.");
  } else if (span.stage === 3) {
    bits.push("Only the opening of the quote is still present; the highlight "
      + "covers that much and no more.");
  }
  if (anchor.unique === false) {
    bits.push("Ambiguous: this passage appears more than once in identical "
      + "surroundings. The first occurrence is shown.");
  }
  setStatus(precise && span.stage === 1 && anchor.unique !== false ? "ok" : "warn",
            bits.join(" "));
}

/* ---- keyboard ---- */

document.addEventListener("keydown", function (e) {
  const t = e.target;
  if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  let delta = 0;
  if (e.key === "j" || e.key === "ArrowDown") delta = 1;
  else if (e.key === "k" || e.key === "ArrowUp") delta = -1;
  else return;
  e.preventDefault();
  const next = selected < 0 ? (delta > 0 ? 0 : ROWS.length - 1) : selected + delta;
  if (next >= 0 && next < ROWS.length) select(next);
});

buildList();
if (ROWS.length) select(0);
"""


def resolver_js() -> str:
    """The resolver block's source, with the Python-derived constants filled in."""
    return (_RESOLVER_TEMPLATE
            .replace("__FOLD__", _fold_table_js())
            .replace("__MIN_QUOTE__", str(MIN_QUOTE))
            .replace("__SKIP_SELECTOR__", json.dumps(skip_selector()))
            .replace("__WS_CLASS__", json.dumps(whitespace_class()))
            .replace("__HL_NAME__", json.dumps(HIGHLIGHT_NAME)))


def _ui_js() -> str:
    return _UI_TEMPLATE.replace("__DATA_ID__", json.dumps(_DATA_ID))


def render(data: ViewerData) -> str:
    """The whole document, as a string.

    Only four values are written into the viewer's own markup -- the run's
    question, its id, and the report link -- and all four go through
    `html.escape`. Everything else, archived HTML included, reaches the page
    through the JSON block and is put into the DOM with `textContent`, so a
    title containing `</script>` is a string and never markup.
    """
    d = data.to_dict()
    run = d["run"]
    question = run.get("question") or run.get("id") or "run"

    def esc(value: Any) -> str:
        return _html.escape(str(value), quote=True)

    meta_bits = [f"run <code>{esc(run.get('id'))}</code>"]
    if run.get("finished_at"):
        meta_bits.append(f"finished {esc(run['finished_at'])}")
    if run.get("archive_created_at"):
        meta_bits.append(f"archive written {esc(run['archive_created_at'])}")
    summary = run.get("summary") or {}
    if summary.get("pages_archived") is not None:
        meta_bits.append(
            f"{esc(summary.get('pages_archived'))} pages, "
            f"{esc(summary.get('findings_anchored'))}/"
            f"{esc(summary.get('findings_indexed'))} findings anchored"
        )
    if run.get("report"):
        meta_bits.append(f'<a href="{esc(run["report"])}">report.md</a>')

    notes = list(d["notes"])
    notes.append(
        "Archived pages are the HTML as served, with no CSS, images or scripts "
        "kept, so they render unstyled. That is the archive's design, not a "
        "broken page. Scripts are stripped and the frame is sandboxed."
    )
    notes.append(
        "Every page on the right is a snapshot taken at the time shown, not the "
        "live page. Follow the live link to see what it says now."
    )
    note_html = "\n".join(f"  <li>{esc(n)}</li>" for n in notes)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidence - {esc(question)}</title>
<style>{_CSS}</style>
</head>
<body>
<header class="top">
  <h1>{esc(question)}</h1>
  <div class="meta">{" &middot; ".join(meta_bits)}</div>
</header>
<ul class="notes">
{note_html}
</ul>
<main>
  <div id="list" role="listbox" aria-label="Findings"></div>
  <div id="right">
    <div id="detail">
      <h2 id="dTitle">Select a finding</h2>
      <div class="kv" id="dKv"></div>
      <div id="status" hidden></div>
    </div>
    <div id="frameWrap">
      <!-- sandbox: no allow-scripts, so nothing in the archived page runs.
           allow-same-origin is present because the resolver has to reach
           contentDocument to walk the text; with scripts denied there is
           nothing inside the frame that could use the shared origin, which is
           what makes the pair safe here. srcdoc rather than src so the frame
           inherits this document's origin even under file://. -->
      <iframe id="page" title="Archived page" hidden
              sandbox="allow-same-origin" referrerpolicy="no-referrer"></iframe>
      <div id="placeholder"><div class="inner"></div></div>
    </div>
    <footer class="hint">j / k or arrow keys move between findings.</footer>
  </div>
</main>
<script id="{_DATA_ID}" type="application/json">{_json_block(d)}</script>
<script id="{_RESOLVER_ID}">{resolver_js()}</script>
<script id="viewer-ui">{_ui_js()}</script>
</body>
</html>
"""


def build(
    run_dir: Path,
    *,
    out: Path | None = None,
    max_embed_mb: float = DEFAULT_MAX_EMBED_MB,
    max_page_embed_mb: float = DEFAULT_MAX_PAGE_EMBED_MB,
) -> Path:
    """Generate the viewer for *run_dir*. Returns the path written."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"not a run directory: {run_dir}")
    data = collect(
        run_dir,
        max_embed_mb=max_embed_mb,
        max_page_embed_mb=max_page_embed_mb,
    )
    path = Path(out) if out else run_dir / VIEWER_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(data), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="crawler.viewer",
        description="Build a self-contained evidence viewer for a run.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("run_dir", help="a run directory, e.g. runs/research-2026...Z")
    p.add_argument("-o", "--out", default=None,
                   help=f"output path (default: <run_dir>/{VIEWER_NAME})")
    p.add_argument("--open", dest="open_it", action="store_true",
                   help="open the viewer in a browser instead of only printing "
                        "its path")
    p.add_argument("--max-embed-mb", type=float, default=DEFAULT_MAX_EMBED_MB,
                   help="total archived HTML to embed; pages past this are "
                        "listed with their path instead")
    p.add_argument("--max-page-embed-mb", type=float,
                   default=DEFAULT_MAX_PAGE_EMBED_MB,
                   help="largest single page to embed")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        path = build(
            Path(args.run_dir),
            out=Path(args.out) if args.out else None,
            max_embed_mb=args.max_embed_mb,
            max_page_embed_mb=args.max_page_embed_mb,
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(path)
    if args.open_it:
        webbrowser.open(path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
