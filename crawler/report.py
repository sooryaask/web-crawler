"""Report synthesis: a finished research run -> markdown a human can audit.

The reader of this output is deciding whether to BELIEVE something. That single
fact determines every layout decision in this module, and it is why the
ordering here is not the obvious one.

Why reachability comes before findings
--------------------------------------
The conventional shape for a research report is conclusions first, method and
caveats in an appendix. That shape is actively misleading for a crawl, because
the evidence a run *did not* gather is invisible in the findings themselves. A
report that leads with eight confident items and buries "4 of 12 sources
returned nothing, including both primary filings sources" below them is
deceptive even when every individual sentence in it is true: the reader
calibrates their confidence on what they see, and they cannot discount a gap
they have not been shown yet. So `## What was and was not reachable` is section
two, before a single finding. A reader must know the SHAPE of the evidence
before reading conclusions drawn from it.

Why authority wins on dedupe
----------------------------
When five outlets report the same filing, the filing is the evidence and the
outlets are hearsay. Collapsing those five into one and keeping the *primary*
record -- the regulator, the filing, the patent -- is the entire point of
carrying an authority tier around. Keeping the news write-up and dropping the
8-K would quietly convert a primary citation into a secondary one, which is the
one transformation a provenance-first tool must never make. Dropped URLs are
kept in `fields["also_reported_by"]` so corroboration is still visible: they
are evidence that several parties agree, just not better evidence.

Why titles get escaped
----------------------
A single `|` inside a title silently destroys a markdown table -- the cell
splits, every subsequent column shifts left, and the row renders as plausible
nonsense with the retrieval timestamp under the "Authority" heading. It does
not error; it misattributes provenance. Since titles are attacker- and
CMS-controlled text landing in a provenance table, every cell goes through
`_md_text` and every URL through `_md_url`.

Everything here is pure except `write()`. No network, no model calls, and no
`datetime.now()` on a render path -- the run's own timestamps are inputs, so
`render()` on the same `RunSummary` is byte-identical every time.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from crawler.connectors.base import ConnectorResult, Finding
from crawler.dedupe import hamming, simhash
from crawler.sources import BY_KEY, Authority
from crawler.urls import normalize
from crawler.validate import parse_date

__all__ = [
    "RunSummary",
    "render",
    "render_manifest",
    "write",
    "dedupe_findings",
    "caveats",
    "TIER_HEADINGS",
    "NO_CAVEATS_LINE",
    "TITLE_HAMMING_THRESHOLD",
    "TITLE_SHINGLE_SIZE",
    "TITLE_MIN_TOKENS",
]


# --------------------------------------------------------------------------
# Presentation constants
# --------------------------------------------------------------------------

TIER_HEADINGS: dict[Authority, str] = {
    Authority.PRIMARY_GOV: "Government & regulators",
    Authority.PRIMARY_FILING: "Company filings",
    Authority.PRIMARY_IP: "Patents & IP",
    Authority.PRIMARY_COMPANY: "Company sources",
    Authority.VERIFIED_NEWS: "Verified news",
    Authority.MARKET_DATA: "Market data",
    Authority.AGGREGATOR: "Other",
    Authority.UNKNOWN: "Other",
}
"""Human tier headings. AGGREGATOR and UNKNOWN deliberately share "Other":
the distinction matters to the router and not at all to a reader, and two
near-empty sections read worse than one."""

SUMMARY_CHARS = 400
"""Summary trim target. Trimmed at a word boundary at or before this."""

STALE_DAYS = 1096
"""~3 years (3 * 365.25, rounded up). Only consulted when the question implies
currency -- see `_implies_currency`."""

FLAG_RATE_CAVEAT = 0.2
MIN_DISTINCT_SOURCES = 2

NO_CAVEATS_LINE = (
    "- **None.** Every attempted source returned, validation found no "
    "systematic defect, and the findings above span more than one source "
    "including at least one primary record."
)
"""Printed when nothing fired. An empty `## Caveats` section is ambiguous --
it reads as "not computed" exactly as easily as "nothing to report", and the
difference matters to someone deciding how much to trust the page."""


# --------------------------------------------------------------------------
# Title near-duplicate matching -- calibration notes
# --------------------------------------------------------------------------

TITLE_SIMHASH_BITS = 64
TITLE_SHINGLE_SIZE = 1
TITLE_HAMMING_THRESHOLD = 12
TITLE_MIN_TOKENS = 4

# `shingle_size=1` -- i.e. bag-of-words, not the module default of 4 -- because
# headlines are 6-12 tokens long and `dedupe._shingles` collapses to a SINGLE
# shingle (the whole string) once `len(words) <= size`. At the default, a
# four-word title's fingerprint is one blake2b digest, so SimHash stops being
# locality-sensitive at all and two near-identical short titles land ~32 bits
# apart. Measured on a 22-pair headline set: at shingle_size=4 a true-duplicate
# pair ("Northvolt opens battery gigafactory in Gdansk" / "... in Gdansk,
# Poland") scored 12 while a DIFFERENT-story pair scored 4. Unigrams invert
# that: inserting one word perturbs 1 vote of 8 rather than 2 shingles of 6.
#
# Threshold 12 of 64 bits (~19%) was picked from that set's separation:
#   true duplicates      : 0,0,8,8,9,10,10,12,12,16  (11 of 12 at <= 12)
#   different stories    : 10,15,17,18,19,22,25,28,34,39
# 12 captures every true duplicate except one 5-word outlier ("Apple announces
# new London campus" vs "... announces A new ...", d=16 -- one inserted word in
# six is simply a large edit) and leaves a 3-bit margin below the nearest
# unvetoed different-story pair ("UK inflation falls to 2.1% in November" /
# "UK unemployment rises to 4.6% in November", d=15). Pushing the threshold to
# 15 to catch that outlier would merge inflation with unemployment, so the
# outlier stays: a duplicate we fail to collapse costs a redundant row, while a
# false merge silently deletes a finding and misattributes its provenance.
#
# The 10 in the different-story row is "Revolut granted UK banking licence
# after three-year wait" vs the same sentence about Monzo. No threshold
# separates that from a real duplicate -- one token differs out of nine -- and
# it is the single most damaging error available here (two companies' stories
# fused, one company's URL cited for the other's event). Hence the veto below,
# which fired on 6 of 10 different-story pairs and 0 of 12 true duplicates.

_TOKEN_RE = re.compile(r"[^\W\d_][\w'’‐-―-]*", re.UNICODE)
_SIMHASH_TOKEN_RE = re.compile(r"[0-9a-z]+")  # mirrors dedupe._tokenize


def _proper_noun_veto(a: str, b: str) -> bool:
    """True when each title carries a capitalised word the other lacks.

    SimHash measures token overlap, so it cannot tell "X did this" from "Y did
    this" when X and Y are one token of nine. But a named entity present in one
    headline and absent from the other is close to a proof that they are
    different stories -- different company, different regulator, different
    city. The test is MUTUAL on purpose: a suffix or detail appearing on only
    one side ("... in Gdansk, Poland", "..., ONS says", "... | Financial
    Times") is normal duplicate variation and must not veto, whereas
    Revolut-vs-Monzo is exclusive on both sides.

    Comparison is against the other title's full lowercased token set, not just
    its capitalised ones, so Title Case vs sentence case ("Series" vs "series")
    is not mistaken for a distinct entity.
    """
    toks_a = {t.lower() for t in _TOKEN_RE.findall(a)}
    toks_b = {t.lower() for t in _TOKEN_RE.findall(b)}
    caps_a = {t.lower() for t in _TOKEN_RE.findall(a) if t[:1].isupper()}
    caps_b = {t.lower() for t in _TOKEN_RE.findall(b) if t[:1].isupper()}
    return bool(caps_a - toks_b) and bool(caps_b - toks_a)


def _title_fp(title: str) -> int | None:
    """SimHash fingerprint of a title, or None when it is too short to match.

    The floor is not cosmetic. `simhash` returns 0 for text with no tokens, so
    without it every empty-titled finding would sit at Hamming distance 0 from
    every other empty-titled finding and the whole set would collapse into one
    row. Below ~4 tokens the fingerprint is a majority vote of three or fewer
    hashes, which is noise rather than a content signature, so those titles are
    matched on URL only.
    """
    if not isinstance(title, str):
        return None
    if len(_SIMHASH_TOKEN_RE.findall(title.lower())) < TITLE_MIN_TOKENS:
        return None
    return simhash(title, bits=TITLE_SIMHASH_BITS, shingle_size=TITLE_SHINGLE_SIZE)


# --------------------------------------------------------------------------
# The run summary
# --------------------------------------------------------------------------


@dataclass
class RunSummary:
    """Everything the report layer needs, and nothing it has to go fetch.

    Deliberately a plain data bag of already-serialized pieces (`crawl_stats`,
    `validation` as dicts) rather than live objects: the report must be
    renderable from a persisted run directory long after the crawler objects
    are gone.
    """

    question: str
    brief: dict[str, Any] = field(default_factory=dict)
    results: list[ConnectorResult] = field(default_factory=list)
    crawl_stats: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    tier2_verdict: str | None = None
    started_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    finished_at: datetime | None = None

    # -- derived, all pure -------------------------------------------------

    @property
    def reference_time(self) -> datetime:
        """The "now" the report reasons against: the run's own clock.

        Never `datetime.now()`. Staleness judged against wall-clock time would
        make `render()` non-deterministic and would also silently re-date an
        archived run every time someone re-rendered it.
        """
        return _as_utc(self.finished_at or self.started_at)

    @property
    def elapsed_s(self) -> float | None:
        if self.finished_at is None:
            return None
        return (_as_utc(self.finished_at) - _as_utc(self.started_at)).total_seconds()

    def all_findings(self) -> list[Finding]:
        """Every finding from every ok-or-not result, input order preserved."""
        out: list[Finding] = []
        for r in self.results or ():
            for f in getattr(r, "findings", None) or ():
                if isinstance(f, Finding):
                    out.append(f)
        return out


# --------------------------------------------------------------------------
# Small, total helpers -- none of these may raise on junk input
# --------------------------------------------------------------------------


def _as_utc(dt: Any) -> datetime:
    if not isinstance(dt, datetime):
        return datetime(1970, 1, 1, tzinfo=timezone.utc)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _stamp(dt: Any) -> str:
    """`2026-12-07T09:30:00Z`. Z-suffixed because a report is read by humans
    who should not have to work out what `+00:00` means."""
    return _as_utc(dt).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(dt: datetime) -> str:
    return _as_utc(dt).astimezone(timezone.utc).strftime("%Y-%m-%d")


def _authority_of(value: Any) -> Authority:
    """Coerce whatever is in `Finding.authority` to an `Authority`."""
    if isinstance(value, Authority):
        return value
    try:
        return Authority(value)
    except (ValueError, TypeError):
        return Authority.UNKNOWN


def _tier_heading(a: Authority) -> str:
    """Human tier label, used for both section headings and table cells.

    One function on purpose: if a table said "primary_filing" while the heading
    above it said "Company filings", the reader has to learn a mapping to check
    a citation, and the whole point of the table is that they should not have
    to.
    """
    return TIER_HEADINGS.get(a, "Other")


_FLANKING_UNDERSCORE_RE = re.compile(r"(?<!\w)_|_(?!\w)")


def _md_text(value: Any, *, fallback: str = "") -> str:
    r"""Escape text for inline markdown AND for a table cell.

    `|` is the load-bearing one: unescaped, it ends the cell, shifts every
    later column left and silently files a retrieval timestamp under
    "Authority". The rest (`\`, `[`, `]`, `` ` ``, `*`, `<`, `>`) are escaped
    so a CMS- or attacker-controlled title cannot inject a link, a code span,
    emphasis or raw HTML into a provenance table. Newlines collapse to spaces
    because a table cell cannot contain one.

    `_` is the exception, and conditionally so. CommonMark's flanking rules
    already refuse intraword `_` as an emphasis delimiter, so `some_blog` and
    `COMPANIES_HOUSE_KEY` need no escape -- and blanket-escaping them turns
    every identifier in the raw markdown into `some\_blog`, which is both ugly
    and un-greppable. Only an underscore that could actually open or close
    emphasis (one not surrounded by word characters) gets a backslash.
    """
    if value is None:
        return fallback
    text = value if isinstance(value, str) else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return fallback
    text = text.replace("\\", "\\\\")
    for ch in ("|", "[", "]", "`", "*", "<", ">"):
        text = text.replace(ch, "\\" + ch)
    return _FLANKING_UNDERSCORE_RE.sub(r"\\_", text)


def _md_code(value: Any) -> str:
    r"""Render a literal (env var, verdict) as a backticked code span.

    Deliberately NOT routed through `_md_text`: markdown does not process
    backslash escapes inside a code span, so `COMPANIES\_HOUSE\_KEY` renders
    with the backslashes visible and hands the reader a variable name that does
    not exist. The credential list is the one part of this report that is a
    copy-paste instruction, so it is the worst possible place to be subtly
    wrong.

    Only `|` is escaped, because GFM splits table cells on pipes *before*
    inline parsing -- a pipe inside a code span still ends the cell. A value
    containing a backtick cannot be a code span at all, so it falls back to
    escaped text rather than emitting a broken one.
    """
    text = re.sub(r"\s+", " ", str(value if value is not None else "")).strip()
    if not text:
        return ""
    if "`" in text:
        return _md_text(text)
    return "`" + text.replace("|", "\\|") + "`"


def _md_url(value: Any) -> str:
    """Make a URL safe as both a link target and a table cell.

    Percent-encoding rather than backslash-escaping, because a backslash inside
    a URL would be carried into the href and break the link. Angle-bracket link
    targets (`[t](<url>)`) handle parens and spaces, so only the characters that
    break the *table* or the angle brackets themselves need encoding.
    """
    if not isinstance(value, str):
        return ""
    url = value.strip()
    return (
        url.replace("|", "%7C")
        .replace("<", "%3C")
        .replace(">", "%3E")
        .replace(" ", "%20")
    )


def _link(title: Any, url: Any) -> str:
    text = _md_text(title, fallback="(untitled)")
    href = _md_url(url)
    if not href:
        return text
    return f"[{text}](<{href}>)"


def _trim(text: Any, limit: int = SUMMARY_CHARS) -> str:
    """Trim to <= `limit` chars at a word boundary, with an ellipsis."""
    if not isinstance(text, str):
        return ""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= limit:
        return clean
    cut = clean[: limit + 1]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    else:
        cut = clean[:limit]
    return cut.rstrip(" ,.;:-–—") + "…"


def _source_label(source_key: Any) -> str:
    src = BY_KEY.get(source_key) if isinstance(source_key, str) else None
    if src is not None:
        return src.label
    return str(source_key) if source_key else "(unknown source)"


def _result_authority(result: ConnectorResult) -> Authority:
    """Authority tier for a whole connector result.

    The registry is the authority of record; a result from a source outside the
    registry falls back to whatever its findings claim, and to UNKNOWN if it
    returned none. Over-claiming a tier for an unknown source is the one error
    that would make the reachability table worse than no table.
    """
    src = BY_KEY.get(getattr(result, "source_key", "") or "")
    if src is not None:
        return src.authority
    for f in getattr(result, "findings", None) or ():
        return _authority_of(getattr(f, "authority", None))
    return Authority.UNKNOWN


def _published(finding: Finding) -> tuple[datetime | None, str]:
    """`(parsed, display)` for a finding's publication date.

    An unparseable string is shown verbatim and marked as unparsed rather than
    dropped. Silently printing "undated" for a date we simply failed to read
    would hide a parser bug behind a plausible-looking report.
    """
    raw = getattr(finding, "published", None)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, "undated"
    dt = parse_date(raw)
    if dt is None:
        return None, f'date not parsed ("{_md_text(raw)}")'
    return _as_utc(dt), _day(dt)


def _finding_sort_key(finding: Finding) -> tuple[int, float, str, str]:
    """Newest first, undated last, then stable by url/title.

    The explicit `(dated, -timestamp)` leading pair is what puts undated items
    after dated ones instead of at an arbitrary position, and the url/title
    tail makes two same-day findings order deterministically rather than by
    whatever order the connectors happened to finish in.
    """
    dt, _ = _published(finding)
    if dt is None:
        return (1, 0.0, _norm_url(getattr(finding, "url", "")), str(getattr(finding, "title", "")))
    return (0, -dt.timestamp(), _norm_url(getattr(finding, "url", "")), str(getattr(finding, "title", "")))


def _norm_url(url: Any) -> str:
    """Canonical form for identity comparison; raw string if un-normalizable."""
    if not isinstance(url, str):
        return ""
    try:
        return normalize(url, url) or url.strip()
    except Exception:  # pragma: no cover - normalize is defensive already
        return url.strip()


# --------------------------------------------------------------------------
# Dedupe
# --------------------------------------------------------------------------


def dedupe_findings(findings: Iterable[Finding]) -> list[Finding]:
    """Collapse the same story reported by several sources.

    Two matchers:

    * **identical normalized URL** -- `urls.normalize` already folds the
      case, default ports, tracking parameters and fragments that make one
      document look like five.
    * **near-identical title** -- `dedupe.simhash` + `hamming` under
      `TITLE_HAMMING_THRESHOLD`, with `_proper_noun_veto` as a guard. See the
      calibration block at the top of this module.

    THE SURVIVOR IS THE BEST AUTHORITY. Candidates are visited in
    `Authority.rank` order (ties by input position), and a collision is always
    resolved in favour of the already-kept -- therefore better-ranked -- item.
    Preferring the regulator's filing over the newspaper that reported on it is
    the whole reason this function exists; collapsing in arrival order would
    turn primary citations into secondary ones at random.

    Inputs are never mutated: a survivor that absorbed duplicates is returned
    as a `dataclasses.replace` copy whose `fields["also_reported_by"]` lists
    the dropped URLs. Corroboration stays visible -- it is weaker evidence than
    a primary record, not worthless.

    Returned in input order of the survivors, so the caller's own sort (or
    `render`'s) decides presentation.
    """
    items = [f for f in (findings or ()) if isinstance(f, Finding)]
    if not items:
        return []

    order = sorted(
        range(len(items)),
        key=lambda i: (_authority_of(items[i].authority).rank, i),
    )

    kept: list[int] = []
    fps: dict[int, int | None] = {}
    by_url: dict[str, int] = {}
    absorbed: dict[int, list[str]] = {}

    for i in order:
        f = items[i]
        url_key = _norm_url(f.url)

        target = by_url.get(url_key) if url_key else None

        if target is None:
            fp = _title_fp(getattr(f, "title", "") or "")
            fps[i] = fp
            if fp is not None:
                for j in kept:
                    other = fps.get(j)
                    if other is None:
                        continue
                    if hamming(other, fp) > TITLE_HAMMING_THRESHOLD:
                        continue
                    if _proper_noun_veto(items[j].title or "", f.title or ""):
                        continue
                    target = j
                    break

        if target is not None:
            bucket = absorbed.setdefault(target, [])
            # Carry across anything the dropped item had itself absorbed, so
            # repeated dedupe passes converge instead of losing provenance.
            for u in [f.url, *_also_reported(f)]:
                if isinstance(u, str) and u and u not in bucket:
                    bucket.append(u)
            continue

        kept.append(i)
        if url_key:
            by_url[url_key] = i

    out: list[Finding] = []
    for i in sorted(kept):
        f = items[i]
        extra = [u for u in absorbed.get(i, ()) if _norm_url(u) != _norm_url(f.url)]
        prior = [u for u in _also_reported(f) if u not in extra]
        merged = prior + extra
        if merged:
            out.append(replace(f, fields={**(f.fields or {}), "also_reported_by": merged}))
        else:
            out.append(f)
    return out


def _also_reported(finding: Finding) -> list[str]:
    raw = (getattr(finding, "fields", None) or {}).get("also_reported_by")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple)):
        return [u for u in raw if isinstance(u, str) and u]
    return []


# --------------------------------------------------------------------------
# Caveats
# --------------------------------------------------------------------------

_CURRENCY_RE = re.compile(
    r"\b("
    r"current|currently|latest|newest|recent|recently|today|todays|now|"
    r"nowadays|present|ongoing|emerging|trend|trends|trending|"
    r"up[-\s]?to[-\s]?date|so far|right now|these days|at the moment|"
    r"state of (?:the|play)|as (?:of|it stands)|"
    r"this (?:year|quarter|month|week)"
    r")\b",
    re.I,
)


def _implies_currency(question: Any) -> bool:
    """Does the question ask about the present rather than the record?

    Gated deliberately. "What did Apple file in 2019?" is answered perfectly
    well by a 2019 document, and flagging that as stale evidence would be a
    false alarm -- and a caveat section that cries wolf is one nobody reads.
    Note the absence of a bare year pattern for exactly that reason.
    """
    return bool(isinstance(question, str) and _CURRENCY_RE.search(question))


def caveats(summary: RunSummary, findings: Sequence[Finding] | None = None) -> list[str]:
    """Generated, never boilerplate -- each bullet points at a real defect.

    Emitted in a fixed order (coverage, then review verdict, then extraction
    quality, then corroboration, then age) so the output is deterministic and
    so the most load-bearing gap -- a source that returned nothing -- is read
    first. Returns `[]` when nothing fired; `render` turns that into
    `NO_CAVEATS_LINE` rather than an empty section.
    """
    kept = list(findings) if findings is not None else dedupe_findings(summary.all_findings())
    out: list[str] = []

    # 1. Sources that did not return. The biggest hole and the least visible.
    failed = sorted(
        (r for r in (summary.results or ()) if not getattr(r, "ok", False)),
        key=lambda r: (_result_authority(r).rank, str(getattr(r, "source_key", ""))),
    )
    for r in failed:
        label = _source_label(getattr(r, "source_key", ""))
        reason = _md_text(getattr(r, "reason", "") or "no reason recorded")
        # Registry notes are written as prose and already end in a full stop,
        # so appending one produced "Reuters Connect.. Nothing from...".
        reason = reason.rstrip().rstrip(".")
        tier = _tier_heading(_result_authority(r))
        bit = (
            f"- **Source returned nothing: {_md_text(label)}** ({tier}) — {reason}. "
            f"Nothing from this source is represented in the findings above."
        )
        key = _md_code(getattr(r, "needs_key", "") or "")
        if key:
            bit += f" Set {key} to include it."
        out.append(bit)

    # 2. Tier 2 semantic review. Quote the verdict rather than paraphrase it:
    #    a paraphrase of "FAIL" is the one place a report could soften a
    #    judgement it did not make.
    verdict = summary.tier2_verdict
    if isinstance(verdict, str) and verdict.strip().upper() in {"WARN", "FAIL", "SKIPPED", "ERROR"}:
        v = verdict.strip().upper()
        explain = {
            "WARN": "the reviewer found real but non-blocking extraction issues",
            "FAIL": "the reviewer judged a required field systematically wrong "
                    "for at least one host or template",
            "SKIPPED": "no semantic review ran at all, so only the mechanical "
                       "Tier 1 checks stand behind these fields",
            "ERROR": "the review did not produce a parseable verdict, so treat "
                     "it as absent rather than as a pass",
        }[v]
        quoted = _md_code('"' + v + '"')
        out.append(
            f"- **Tier 2 extraction review returned {quoted}** — {explain}. "
            f"Field-level detail in `verdict.md`."
        )

    val = summary.validation if isinstance(summary.validation, dict) else {}

    # 3. Structural failures: a field that was never populated anywhere. Per-
    #    record validation cannot see these (it only inspects present values),
    #    so they are invisible in flag_rate.
    structural = val.get("structural_failures")
    if isinstance(structural, (list, tuple)):
        for entry in structural:
            if isinstance(entry, dict):
                detail = entry.get("detail") or (
                    f"{entry.get('field')!r} was never populated on "
                    f"{entry.get('host')}"
                )
            else:
                detail = str(entry)
            out.append(
                f"- **Field never populated:** {_md_text(detail)}. Any claim "
                f"resting on that field is unsupported."
            )

    # 4. Flag rate.
    rate = val.get("flag_rate")
    if isinstance(rate, (int, float)) and not isinstance(rate, bool) and rate > FLAG_RATE_CAVEAT:
        total = val.get("total_records")
        flagged = val.get("total_flagged")
        counts = (
            f" ({flagged} of {total} records)"
            if isinstance(total, int) and isinstance(flagged, int)
            else ""
        )
        out.append(
            f"- **High validation flag rate: {float(rate):.0%}{counts}** — above the "
            f"{FLAG_RATE_CAVEAT:.0%} threshold. Extracted text on these pages is "
            f"unreliable often enough that individual fields should be spot-checked "
            f"against the source URL."
        )

    # 5/6. Corroboration and primacy.
    distinct = sorted({str(getattr(f, "source_key", "")) for f in kept})
    if kept and len(distinct) < MIN_DISTINCT_SOURCES:
        only = _md_text(_source_label(distinct[0])) if distinct else "one source"
        out.append(
            f"- **Single-source evidence:** every finding came from {only}. "
            f"Nothing here is corroborated, so a defect or bias in that one "
            f"source is a defect in this whole report."
        )

    if kept and not any(_authority_of(f.authority).is_primary for f in kept):
        out.append(
            "- **No primary sources.** Nothing here is a filing, statute, "
            "registry record or company statement — every finding is "
            "second-hand reporting about one. Verify anything load-bearing "
            "against the primary record."
        )

    # 7. Age, only when the question is about the present.
    if kept and _implies_currency(summary.question):
        cutoff = summary.reference_time - timedelta(days=STALE_DAYS)
        stale = []
        for f in kept:
            dt, _ = _published(f)
            if dt is not None and dt < cutoff:
                stale.append(dt)
        if stale:
            out.append(
                f"- **Stale evidence for a present-tense question:** "
                f"{len(stale)} of {len(kept)} findings predate {_day(cutoff)} "
                f"(oldest {_day(min(stale))}). The question asks about the "
                f"current state; these do not establish it."
            )

    return out


# --------------------------------------------------------------------------
# Section renderers
# --------------------------------------------------------------------------


def _render_header(summary: RunSummary, raw_n: int, kept_n: int) -> list[str]:
    results = list(summary.results or ())
    ok_n = sum(1 for r in results if getattr(r, "ok", False))
    elapsed = summary.elapsed_s
    if elapsed is None:
        when = f"started {_stamp(summary.started_at)}, no finish time recorded"
    else:
        when = f"{_stamp(summary.started_at)} → {_stamp(summary.finished_at)}, {elapsed:.1f}s"
    dedup_note = f"{kept_n} findings" if raw_n == kept_n else f"{kept_n} findings ({raw_n} before dedupe)"
    requests = sum(int(getattr(r, "requests_made", 0) or 0) for r in results)
    return [
        f"# {_md_text(summary.question, fallback='(no question recorded)')}",
        "",
        f"_Run {when} · {len(results)} sources attempted, {ok_n} returned "
        f"· {requests} requests · {dedup_note}._",
        "",
    ]


def _render_reachability(summary: RunSummary) -> list[str]:
    """Section 2 -- before the findings, on purpose. See the module docstring."""
    results = sorted(
        (r for r in (summary.results or ())),
        key=lambda r: (
            _result_authority(r).rank,
            _source_label(getattr(r, "source_key", "")).lower(),
            str(getattr(r, "source_key", "")),
        ),
    )
    lines = ["## What was and was not reachable", ""]

    if not results:
        lines += [
            "_No sources were attempted. This report rests on no evidence at all._",
            "",
        ]
        return lines

    produced = [r for r in results if getattr(r, "ok", False) and getattr(r, "count", 0)]
    empty_ok = [r for r in results if getattr(r, "ok", False) and not getattr(r, "count", 0)]
    failed = [r for r in results if not getattr(r, "ok", False)]
    lines += [
        f"{len(results)} sources attempted: **{len(produced)} returned findings**, "
        f"{len(empty_ok)} returned successfully but empty, "
        f"**{len(failed)} could not be reached**.",
        "",
        "| Source | Authority | Outcome |",
        "| --- | --- | --- |",
    ]
    for r in results:
        label = _md_text(_source_label(getattr(r, "source_key", "")))
        tier = _md_text(_tier_heading(_result_authority(r)))
        lines.append(f"| {label} | {tier} | {_outcome(r)} |")
    lines.append("")

    blocked = [
        r for r in failed
        if str(getattr(r, "needs_key", "") or "").strip()
    ]
    if blocked:
        lines += [
            f"**{len(blocked)} of those failures are credential-shaped, not refusals.** "
            f"Set the variable and re-run to widen the evidence base:",
            "",
        ]
        for r in blocked:
            key = str(r.needs_key).strip()
            signup = str(getattr(r, "signup", "") or "").strip()
            where = (
                f" — sign up: {_md_text(signup)}"
                if signup
                else " — no signup URL on record"
            )
            lines.append(
                f"- {_md_code(key)} for **{_md_text(_source_label(r.source_key))}**{where}"
            )
        lines.append("")
    return lines


def _outcome(result: ConnectorResult) -> str:
    """One table cell describing what a source actually did.

    Returns markdown that is ALREADY escaped (the credential name is a code
    span, and `reason` is connector-supplied text), so the caller must drop it
    into the row verbatim. Escaping it again would backslash the code span's
    own backticks and print them.
    """
    n = int(getattr(result, "count", 0) or 0)
    reason = _md_text(getattr(result, "reason", "") or "")
    tail = f" — {reason}" if reason else ""
    if getattr(result, "ok", False):
        if n:
            return f"{n} finding{'s' if n != 1 else ''}{tail}"
        return f"reached, 0 findings{tail}"
    key = str(getattr(result, "needs_key", "") or "").strip()
    if key:
        return (
            f"not reached — no credential in {_md_code(key)}"
            + (f" ({reason})" if reason else "")
        )
    return "not reached — " + (reason or "no reason recorded")


def _render_findings(findings: Sequence[Finding]) -> list[str]:
    lines = ["## Findings", ""]
    if not findings:
        lines += [
            "_No findings were retrieved. See **What was and was not reachable** "
            "above for why; do not read this absence as evidence that nothing "
            "exists._",
            "",
        ]
        return lines

    # Group by HEADING, not by tier, so AGGREGATOR and UNKNOWN share one
    # section; order groups by the best (lowest) rank they contain.
    groups: dict[str, list[Finding]] = {}
    rank: dict[str, int] = {}
    for f in findings:
        a = _authority_of(f.authority)
        h = _tier_heading(a)
        groups.setdefault(h, []).append(f)
        rank[h] = min(rank.get(h, a.rank), a.rank)

    for heading in sorted(groups, key=lambda h: (rank[h], h)):
        bucket = sorted(groups[heading], key=_finding_sort_key)
        lines += [f"### {heading}", ""]
        for f in bucket:
            _, when = _published(f)
            label = _md_text(_source_label(getattr(f, "source_key", "")))
            lines.append(f"- **{_link(getattr(f, 'title', ''), getattr(f, 'url', ''))}**")
            lines.append(f"  {_md_text(when)} · {label}")
            body = _trim(getattr(f, "summary", "") or "")
            if body:
                lines.append(f"  {_md_text(body)}")
            also = _also_reported(f)
            if also:
                lines.append(
                    f"  _Also reported by {len(also)} other "
                    f"source{'s' if len(also) != 1 else ''}; see Provenance._"
                )
            lines.append("")
    return lines


def _render_provenance(findings: Sequence[Finding]) -> list[str]:
    lines = [
        "## Provenance",
        "",
        "Every claim in this report traces to exactly one row here. Open the URL "
        "to check it.",
        "",
    ]
    if not findings:
        lines += ["_Nothing was retrieved, so there is nothing to trace._", ""]
        return lines

    lines += [
        "| # | Source | Title | URL | Authority | Retrieved (UTC) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    ordered = sorted(findings, key=_finding_sort_key)
    extras: list[tuple[int, str, list[str]]] = []
    for n, f in enumerate(ordered, 1):
        lines.append(
            "| {n} | {src} | {title} | {url} | {tier} | {ts} |".format(
                n=n,
                src=_md_text(_source_label(getattr(f, "source_key", ""))),
                title=_md_text(getattr(f, "title", ""), fallback="(untitled)"),
                url=_md_url(getattr(f, "url", "")) or "(no url)",
                tier=_md_text(_tier_heading(_authority_of(getattr(f, "authority", None)))),
                ts=_stamp(getattr(f, "retrieved_at", None)),
            )
        )
        also = _also_reported(f)
        if also:
            extras.append((n, _md_text(getattr(f, "title", ""), fallback="(untitled)"), also))
    lines.append("")

    if extras:
        lines += [
            "### Collapsed duplicates",
            "",
            "These URLs reported the same story as a row above and were folded "
            "into it. They are corroboration, not independent evidence.",
            "",
        ]
        for n, title, also in extras:
            lines.append(f"- Row {n} ({title}) was also reported by:")
            for u in also:
                lines.append(f"  - {_md_url(u)}")
        lines.append("")
    return lines


def _render_caveats(summary: RunSummary, findings: Sequence[Finding]) -> list[str]:
    lines = ["## Caveats", ""]
    items = caveats(summary, findings)
    lines += items if items else [NO_CAVEATS_LINE]
    lines.append("")
    return lines


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def render(summary: RunSummary) -> str:
    """The whole report, as markdown. Pure; never raises on partial input.

    Section order is `# question`, reachability, findings, provenance, caveats.
    Reachability is second for the reason in the module docstring: the reader
    must see the holes in the evidence before the conclusions drawn from it.
    """
    raw = summary.all_findings()
    kept = dedupe_findings(raw)
    parts: list[str] = []
    parts += _render_header(summary, len(raw), len(kept))
    parts += _render_reachability(summary)
    parts += _render_findings(kept)
    parts += _render_provenance(kept)
    parts += _render_caveats(summary, kept)
    # Collapse runs of blank lines so section spacing is uniform regardless of
    # which branches fired -- otherwise "deterministic" output still differs
    # cosmetically between an empty and a populated section.
    text = "\n".join(parts)
    return re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n"


def render_manifest(summary: RunSummary) -> dict[str, Any]:
    """The same run, for machines. JSON-serializable all the way down.

    Mirrors the markdown rather than duplicating its prose: per-source outcomes
    so a pipeline can detect a degraded run, and full per-finding provenance so
    a downstream consumer never has to parse the table out of the report.
    """
    raw = summary.all_findings()
    kept = dedupe_findings(raw)
    return {
        "question": summary.question,
        "brief": _jsonable(summary.brief or {}),
        "started_at": _stamp(summary.started_at),
        "finished_at": _stamp(summary.finished_at) if summary.finished_at else None,
        "elapsed_s": summary.elapsed_s,
        "counts": {
            "sources_attempted": len(summary.results or ()),
            "sources_ok": sum(1 for r in (summary.results or ()) if getattr(r, "ok", False)),
            "findings_raw": len(raw),
            "findings_deduped": len(kept),
            "findings_primary": sum(
                1 for f in kept if _authority_of(f.authority).is_primary
            ),
            "distinct_sources": len({str(getattr(f, "source_key", "")) for f in kept}),
        },
        "sources": [
            {
                "source_key": str(getattr(r, "source_key", "")),
                "label": _source_label(getattr(r, "source_key", "")),
                "authority": _result_authority(r).value,
                "authority_rank": _result_authority(r).rank,
                "ok": bool(getattr(r, "ok", False)),
                "count": int(getattr(r, "count", 0) or 0),
                "reason": str(getattr(r, "reason", "") or ""),
                "needs_key": str(getattr(r, "needs_key", "") or ""),
                "signup": str(getattr(r, "signup", "") or ""),
                "requests_made": int(getattr(r, "requests_made", 0) or 0),
                "elapsed_s": float(getattr(r, "elapsed_s", 0.0) or 0.0),
            }
            for r in sorted(
                (summary.results or ()),
                key=lambda r: (
                    _result_authority(r).rank,
                    str(getattr(r, "source_key", "")),
                ),
            )
        ],
        "findings": [
            {
                "source_key": str(getattr(f, "source_key", "")),
                "authority": _authority_of(f.authority).value,
                "authority_rank": _authority_of(f.authority).rank,
                "is_primary": _authority_of(f.authority).is_primary,
                "title": str(getattr(f, "title", "") or ""),
                "url": str(getattr(f, "url", "") or ""),
                "published": (
                    f.published if isinstance(f.published, str) else
                    (_stamp(f.published) if isinstance(f.published, datetime) else None)
                ),
                "published_parsed": (
                    _stamp(_published(f)[0]) if _published(f)[0] is not None else None
                ),
                "retrieved_at": _stamp(getattr(f, "retrieved_at", None)),
                "also_reported_by": _also_reported(f),
            }
            for f in sorted(kept, key=_finding_sort_key)
        ],
        "crawl_stats": _jsonable(summary.crawl_stats),
        "validation": _jsonable(summary.validation),
        "tier2_verdict": summary.tier2_verdict,
        "caveats": caveats(summary, kept),
    }


def write(summary: RunSummary, run_dir: Path) -> dict[str, Path]:
    """Write `report.md` and `manifest.json` into `run_dir`; return the paths.

    The only I/O in this module. `sort_keys` on the JSON for the same reason
    everything else here sorts: two runs with identical inputs must produce
    identical bytes, and dict insertion order is not an input.
    """
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    report = path / "report.md"
    manifest = path / "manifest.json"
    report.write_text(render(summary), encoding="utf-8")
    manifest.write_text(
        json.dumps(render_manifest(summary), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return {"report": report, "manifest": manifest}


def _jsonable(value: Any) -> Any:
    """Coerce arbitrary intake/stats payloads into JSON-safe structures.

    `brief` is whatever the intake stage collected and `validation` is whatever
    `ValidationReport.to_dict` produced; neither is this module's to validate.
    A manifest that raises `TypeError` at `json.dumps` time would lose the whole
    run, so anything exotic degrades to its `repr` instead.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, datetime):
        return _stamp(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, Path):
        return str(value)
    return str(value)
