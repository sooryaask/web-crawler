"""Tier 1 validation: deterministic, every record, in-process, zero cost.

Three tiers guard extraction quality. This is the first:

  Tier 1 (here)  deterministic checks on EVERY record, inline, free
  Tier 2         one LLM subagent per crawl RUN, semantic judgement
  Tier 3         selector-repair agent, fires only on a failure spike

The split exists because mechanical and semantic correctness need different
tools. Tier 1 can prove a field is absent, malformed, mojibake, or verbatim
boilerplate. It fundamentally cannot tell you that a well-formed 80-character
string is the cookie banner rather than the headline -- that needs Tier 2.

Tier 1 must stay cheap enough to run on every record at full crawl speed, so
everything here is pure string/regex work with no I/O and no model calls.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from crawler.contracts import Record

# --------------------------------------------------------------------------
# Flag vocabulary -- stable strings, because Tier 2 and the tests match on them
# --------------------------------------------------------------------------

MISSING = "missing:{f}"
EMPTY = "empty:{f}"
TOO_SHORT = "too_short:{f}"
TOO_LONG = "too_long:{f}"
MOJIBAKE = "mojibake:{f}"
TAG_LEAK = "html_tag_leak:{f}"
BOILERPLATE = "boilerplate:{f}"
UNPARSEABLE_DATE = "unparseable_date:{f}"
IMPLAUSIBLE_DATE = "implausible_date:{f}"
WRONG_TYPE = "wrong_type:{f}"
PAYWALL = "paywall_truncated:{f}"
CONTROL_CHARS = "control_chars:{f}"
WHITESPACE_ONLY = "whitespace_only:{f}"

# --------------------------------------------------------------------------
# Detector patterns
# --------------------------------------------------------------------------

# Mojibake: UTF-8 bytes decoded as latin-1/cp1252.
#
# A multi-byte UTF-8 character mis-decoded one byte at a time leaves a
# signature: a Latin lead character (U+00C2/C3 for the Latin-1 supplement,
# U+00E2 for U+20xx punctuation) immediately followed by a character from the
# continuation range. Its presence means the DECODER was wrong upstream, not
# that the source was broken -- so this flag points at fetcher encoding
# handling, not at the site.
#
# The continuation class is DERIVED, not hand-typed: latin-1 maps bytes
# 0x80-0xBF to U+0080-U+00BF, while cp1252 remaps 0x80-0x9F to assorted
# punctuation (0x92 -> U+2019, 0x99 -> U+2122, 0x80 -> U+20AC, ...). Hand-
# listing those is how this detector silently misses the most common real
# cases, so we generate both sets from the codecs themselves.
_CONT_LATIN1 = bytes(range(0x80, 0xC0)).decode("latin-1")
_CONT_CP1252 = bytes(range(0x80, 0xA0)).decode("cp1252", errors="replace")
_CONT_CLASS = "[" + re.escape(_CONT_LATIN1 + _CONT_CP1252) + "]"
_UTF8_LEADS = "[\u00c2\u00c3\u00c4\u00c5\u00ce\u00cf\u00d0\u00d1\u00e0\u00e2\u00e3\u00ef]"

_MOJIBAKE_RE = re.compile(
    _UTF8_LEADS + _CONT_CLASS      # the classic two-character signature
    + "|\u00ef\u00bb\u00bf"      # UTF-8 BOM read as latin-1
    + "|\ufeff"                    # a stray BOM mid-document
    + "|\ufffd"                    # U+FFFD: a decode already gave up
)

_TAG_LEAK_RE = re.compile(
    r"</?(?:div|span|p|a|script|style|br|img|ul|li|ol|h[1-6]|table|tr|td|"
    r"section|article|nav|header|footer|iframe|form|input|button)\b[^>]*>",
    re.I,
)

_ENTITY_LEAK_RE = re.compile(r"&(?:nbsp|amp|quot|lt|gt|#\d{2,5});")

# Text that is almost certainly chrome rather than content. Matched against a
# normalized, casefolded field value; a short field that is ONLY this is junk.
_BOILERPLATE_PHRASES = (
    "accept all cookies", "accept cookies", "we use cookies",
    "cookie policy", "cookie settings", "manage preferences",
    "privacy policy", "terms of service", "terms and conditions",
    "all rights reserved", "skip to main content", "skip to content",
    "enable javascript", "javascript is disabled",
    "please enable javascript", "turn on javascript",
    "subscribe to continue", "sign in to continue", "create an account",
    "page not found", "404 not found", "not found",
    "access denied", "forbidden", "are you a robot",
    "loading...", "please wait", "an error occurred",
    "share this article", "read more", "related articles",
    "newsletter signup", "sign up for our newsletter",
    "menu", "navigation", "main menu", "search",
)

# Phrases that mark a body truncated at a paywall boundary. Distinct from
# boilerplate: the text IS the article, it just stops early. Worth its own flag
# because the fix is different (you cannot select your way out of a paywall).
_PAYWALL_PHRASES = (
    "subscribe to read", "subscribe to continue reading",
    "to continue reading", "continue reading your article",
    "this article is for subscribers", "subscribers only",
    "already a subscriber", "start your free trial",
    "register to read", "sign up to read", "unlock this article",
)

# How much text may follow a paywall phrase before the body is evidently not
# truncated, and how long a body may be before it is evidently complete. A
# real teaser is one or two paragraphs; 3,000 characters is generous for one.
_PAYWALL_TAIL_CHARS = 300
_PAYWALL_TAIL_RATIO = 0.12
_PAYWALL_MAX_BODY = 3_000

_DATE_FORMATS = (
    "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d",
    "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y", "%m/%d/%Y",
)


# --------------------------------------------------------------------------
# Field specification
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """What a field must look like for a record to count as cleanly extracted."""

    name: str
    required: bool = False
    min_len: int = 0
    max_len: int = 100_000
    kind: str = "text"  # "text" | "date" | "url" | "list"
    check_boilerplate: bool = True


# Defaults tuned for article-shaped pages. A headline under 10 chars is almost
# always a nav label; over 300 and you have grabbed a paragraph.
ARTICLE_SPEC: tuple[FieldSpec, ...] = (
    FieldSpec("headline", required=True, min_len=10, max_len=300),
    FieldSpec("published", kind="date"),
    FieldSpec("author", min_len=2, max_len=200),
    FieldSpec("body", min_len=200, max_len=200_000),
    FieldSpec("description", min_len=20, max_len=2000),
    FieldSpec("canonical", kind="url", check_boilerplate=False),
    FieldSpec("image", kind="url", check_boilerplate=False),
)

GENERIC_SPEC: tuple[FieldSpec, ...] = (
    FieldSpec("headline", required=True, min_len=3, max_len=300),
)

# Listing/product pages. Headlines here are category and product names
# ("Books", "Travel"), which are legitimately short -- applying ARTICLE_SPEC's
# 10-char floor to them reports a false positive on every category page, which
# is exactly what a live run against books.toscrape.com showed.
PRODUCT_SPEC: tuple[FieldSpec, ...] = (
    FieldSpec("headline", required=True, min_len=2, max_len=300),
    FieldSpec("body", min_len=40, max_len=200_000),
    FieldSpec("description", min_len=20, max_len=4000),
    FieldSpec("price", min_len=1, max_len=40, check_boilerplate=False),
    FieldSpec("canonical", kind="url", check_boilerplate=False),
    FieldSpec("image", kind="url", check_boilerplate=False),
)

SPECS: dict[str, tuple[FieldSpec, ...]] = {
    "article": ARTICLE_SPEC,
    "product": PRODUCT_SPEC,
    "generic": GENERIC_SPEC,
}
"""Named specs for the CLI.

Choosing the right one matters more than it looks: the spec IS the definition
of "correctly extracted", so a mismatched spec produces a wall of false
positives that trains you to ignore the validator.
"""


# --------------------------------------------------------------------------
# Single-record validation
# --------------------------------------------------------------------------


def _norm(s: str) -> str:
    """Collapse whitespace and normalize unicode for comparison purposes."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def _looks_boilerplate(value: str) -> str | None:
    """Return the matched phrase if `value` is essentially just chrome.

    A long article mentioning "privacy policy" in passing is fine; a 40-char
    field that IS "Privacy Policy" is not. So the match only counts when the
    phrase dominates the field.
    """
    low = _norm(value).casefold()
    if not low:
        return None
    for phrase in _BOILERPLATE_PHRASES:
        if low == phrase:
            return phrase
        # phrase dominates a short field
        if phrase in low and len(low) < max(60, len(phrase) * 3):
            return phrase
    return None


def _looks_paywalled(value: str) -> str | None:
    """The phrase that shows this body was cut off at a paywall, or None.

    Matching the phrase anywhere in the body is not enough, and produced a
    false positive on an Apple Newsroom press release about Apple Arcade:
    "this offer is available to new subscribers only" is a subscription
    product's own marketing, and 1,515 characters of article followed it.

    Truncation means the text *stops* at the wall, so two things must hold:

    * **The phrase is at the end.** If a quarter of the article comes after
      it, nothing was truncated there. A little trailing footer is allowed,
      because extractors pick up some site chrome after the wall.
    * **The body is short.** A long body is an article that was delivered,
      whatever its footer invites you to subscribe to. Without this, any
      full-length piece ending in a newsletter plug would flag.

    Both are needed. Position alone misreads a footer on a complete article;
    length alone misreads a genuinely short one.
    """
    low = _norm(value).casefold()
    n = len(low)
    if not n or n > _PAYWALL_MAX_BODY:
        return None

    # The phrase that ends latest, not the first one listed. A teaser often
    # names the wall twice -- "Subscribers only ... Already a subscriber?" --
    # and the one the text actually stops at is the later. Choosing by tuple
    # order instead would make the reported phrase depend on how
    # `_PAYWALL_PHRASES` happens to be written.
    best: tuple[int, str] | None = None
    for phrase in _PAYWALL_PHRASES:
        at = low.rfind(phrase)
        if at != -1 and (best is None or at + len(phrase) > best[0]):
            best = (at + len(phrase), phrase)
    if best is None:
        return None

    # On a body shorter than the tail allowance this test cannot fail, which
    # is the right answer: a couple of hundred characters mentioning a
    # paywall is a teaser wherever the phrase sits in it.
    allowed_tail = max(_PAYWALL_TAIL_CHARS, int(n * _PAYWALL_TAIL_RATIO))
    return best[1] if n - best[0] <= allowed_tail else None


def parse_date(value: Any) -> datetime | None:
    """Best-effort date parse. Returns tz-aware UTC or None; never raises."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:  # fromisoformat covers the overwhelming majority of real-world cases
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(raw, fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def validate_record(
    record: Record, spec: Iterable[FieldSpec] = ARTICLE_SPEC
) -> list[str]:
    """Append flags to `record.flags` in place and also return them.

    Mutating in place is deliberate: the orchestrator persists the record right
    after extraction, and the flags need to land in the same row.
    """
    flags: list[str] = []
    fields = record.fields

    for fs in spec:
        present = fs.name in fields
        value = fields.get(fs.name)

        if not present or value is None:
            if fs.required:
                flags.append(MISSING.format(f=fs.name))
            continue

        if fs.kind == "date":
            dt = parse_date(value)
            if dt is None:
                flags.append(UNPARSEABLE_DATE.format(f=fs.name))
            else:
                # A 1970 epoch default or a far-future date means a parsing or
                # timezone bug, not real metadata.
                year = dt.year
                if year < 1995 or year > datetime.now(timezone.utc).year + 2:
                    flags.append(IMPLAUSIBLE_DATE.format(f=fs.name))
            continue

        if fs.kind == "list":
            if not isinstance(value, (list, tuple)):
                flags.append(WRONG_TYPE.format(f=fs.name))
            elif not value and fs.required:
                flags.append(EMPTY.format(f=fs.name))
            continue

        if not isinstance(value, str):
            flags.append(WRONG_TYPE.format(f=fs.name))
            continue

        if value == "":
            flags.append(EMPTY.format(f=fs.name))
            continue
        if not value.strip():
            flags.append(WHITESPACE_ONLY.format(f=fs.name))
            continue

        text = _norm(value)

        if _MOJIBAKE_RE.search(value):
            flags.append(MOJIBAKE.format(f=fs.name))
        if _TAG_LEAK_RE.search(value) or _ENTITY_LEAK_RE.search(value):
            flags.append(TAG_LEAK.format(f=fs.name))
        if any(ch in value for ch in "\x00\x01\x02\x03\x04\x05\x06\x07\x0b\x0c"):
            flags.append(CONTROL_CHARS.format(f=fs.name))
        if len(text) < fs.min_len:
            flags.append(TOO_SHORT.format(f=fs.name))
        if len(text) > fs.max_len:
            flags.append(TOO_LONG.format(f=fs.name))
        if fs.check_boilerplate and _looks_boilerplate(text):
            flags.append(BOILERPLATE.format(f=fs.name))
        if fs.name == "body" and _looks_paywalled(text):
            flags.append(PAYWALL.format(f=fs.name))
        if fs.kind == "url" and not re.match(r"^https?://", text):
            flags.append(WRONG_TYPE.format(f=fs.name))

    for f in flags:
        if f not in record.flags:
            record.flags.append(f)
    return flags


# --------------------------------------------------------------------------
# Run-level aggregation -- the input Tier 2 reads
# --------------------------------------------------------------------------


@dataclass
class HostStats:
    host: str
    pages: int = 0
    flagged: int = 0
    null_counts: Counter[str] = field(default_factory=Counter)
    flag_counts: Counter[str] = field(default_factory=Counter)
    sources: Counter[str] = field(default_factory=Counter)
    consecutive_failures: int = 0
    max_consecutive_failures: int = 0

    def null_rate(self, fieldname: str) -> float:
        return self.null_counts[fieldname] / self.pages if self.pages else 0.0


class ValidationReport:
    """Accumulates Tier 1 results across a run and decides when Tier 3 fires."""

    def __init__(
        self,
        spec: Iterable[FieldSpec] = ARTICLE_SPEC,
        *,
        repair_null_rate: float = 0.8,
        repair_min_pages: int = 20,
    ) -> None:
        self.spec = tuple(spec)
        self.repair_null_rate = repair_null_rate
        self.repair_min_pages = repair_min_pages
        self.hosts: dict[str, HostStats] = {}
        self.flagged: list[Record] = []
        self.clean_by_template: dict[str, list[Record]] = defaultdict(list)
        self.total = 0
        self.repair_triggered: set[str] = set()

    def add(self, record: Record) -> list[str]:
        flags = validate_record(record, self.spec)
        self.total += 1
        hs = self.hosts.setdefault(record.host, HostStats(record.host))
        hs.pages += 1
        hs.sources[record.source] += 1

        for fs in self.spec:
            v = record.fields.get(fs.name)
            if v is None or (isinstance(v, str) and not v.strip()):
                hs.null_counts[fs.name] += 1

        if flags:
            hs.flagged += 1
            hs.consecutive_failures += 1
            hs.max_consecutive_failures = max(
                hs.max_consecutive_failures, hs.consecutive_failures
            )
            for f in flags:
                hs.flag_counts[f] += 1
            # Cap retained flagged records so a pathological run cannot grow
            # unboundedly; Tier 2 gets all of them up to this ceiling.
            if len(self.flagged) < 500:
                self.flagged.append(record)
        else:
            hs.consecutive_failures = 0
            if len(self.clean_by_template[record.template]) < 50:
                self.clean_by_template[record.template].append(record)
        return flags

    # -- Tier 3 trigger ---------------------------------------------------

    def structural_findings(self, *, min_pages: int | None = None) -> list[dict[str, Any]]:
        """Fields that are null on EVERY page of a host.

        This closes a false negative that per-record validation cannot reach.
        `validate_record` only inspects a field when a value is PRESENT, so a
        selector that matches nothing produces no value, no flag, and a
        flag_rate of 0.0 -- a host with two-thirds of its spec empty looked
        perfectly clean. A 100% null rate is not a per-record defect at all; it
        is a property of the host, and it almost always means a broken selector
        rather than genuinely absent data.
        """
        floor = self.repair_min_pages if min_pages is None else min_pages
        out: list[dict[str, Any]] = []
        for host, hs in sorted(self.hosts.items()):
            if hs.pages < floor:
                continue
            for fs in self.spec:
                if hs.null_rate(fs.name) >= 1.0:
                    out.append({
                        "host": host,
                        "field": fs.name,
                        "pages": hs.pages,
                        "null_rate": 1.0,
                        "required": fs.required,
                        "detail": (
                            f"{fs.name!r} was never populated across {hs.pages} "
                            f"pages on {host}; selector is almost certainly broken"
                        ),
                    })
        return out

    def should_repair(self, host: str) -> bool:
        """True when a host's extraction has collapsed -- i.e. a redesign.

        Two independent triggers:

        1. A sustained run of per-record failures on a REQUIRED field. The
           consecutive-failure conjunct keeps a handful of odd pages (a photo
           gallery, a video stub) from firing an expensive repair agent.
        2. A spec field -- required or not -- at a 100% null rate. This needs
           no consecutive-failure evidence, because there are no per-record
           failures to count: an empty field never reaches the per-record
           checks at all. Omitting this made the detector silent on exactly the
           case it exists for.
        """
        hs = self.hosts.get(host)
        if not hs or hs.pages < self.repair_min_pages:
            return False
        if host in self.repair_triggered:
            return False

        # Trigger 2: wholesale collapse. A 100% null rate on a REQUIRED field
        # is unambiguous. A 100% null rate on an optional one is not: Apple's
        # newsroom genuinely publishes no author (its JSON-LD carries an @id
        # reference with no inline name), so firing a repair agent for a field
        # the site simply does not have would be a false positive. The
        # discriminator is BREADTH -- one absent field is a property of the
        # site, while most of the spec being empty is a property of our
        # selectors. Every 100%-null field is still reported to Tier 2 via
        # `structural_findings`; this gate only decides whether to spend a
        # repair agent.
        dead = [fs for fs in self.spec if hs.null_rate(fs.name) >= 1.0]
        if any(fs.required for fs in dead):
            return True
        if dead and len(dead) >= max(2, (len(self.spec) + 1) // 2):
            return True

        # Trigger 1: sustained per-record failure on a required field.
        if hs.max_consecutive_failures < self.repair_min_pages:
            return False
        return any(
            hs.null_rate(fs.name) >= self.repair_null_rate
            for fs in self.spec
            if fs.required
        )

    def mark_repair_triggered(self, host: str) -> None:
        self.repair_triggered.add(host)

    # -- Sampling for Tier 2 ---------------------------------------------

    def stratified_sample(self, per_template: int = 6, cap: int = 30) -> list[Record]:
        """A spread of CLEAN records across templates.

        Stratifying by template matters: 30 records from one page type tells
        you nothing about the other four, and template is the unit at which
        selectors break.
        """
        out: list[Record] = []
        for template, records in sorted(self.clean_by_template.items()):
            step = max(1, len(records) // per_template)
            out.extend(records[::step][:per_template])
            if len(out) >= cap:
                break
        return out[:cap]

    # -- Serialization ----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total,
            "total_flagged": sum(h.flagged for h in self.hosts.values()),
            "flag_rate": (
                sum(h.flagged for h in self.hosts.values()) / self.total
                if self.total
                else 0.0
            ),
            "spec_fields": [fs.name for fs in self.spec],
            "structural_failures": self.structural_findings(),
            "hosts": {
                host: {
                    "pages": hs.pages,
                    "flagged": hs.flagged,
                    "flag_rate": hs.flagged / hs.pages if hs.pages else 0.0,
                    "null_rates": {
                        fs.name: round(hs.null_rate(fs.name), 4) for fs in self.spec
                    },
                    "top_flags": dict(hs.flag_counts.most_common(10)),
                    "sources": dict(hs.sources),
                    "max_consecutive_failures": hs.max_consecutive_failures,
                }
                for host, hs in sorted(self.hosts.items())
            },
        }

    def write(self, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "validation.json"
        payload = self.to_dict()
        payload["flagged_records"] = [
            {"url": r.url, "host": r.host, "template": r.template,
             "source": r.source, "flags": r.flags, "fields": _trim(r.fields)}
            for r in self.flagged
        ]
        payload["clean_sample"] = [
            {"url": r.url, "host": r.host, "template": r.template,
             "source": r.source, "fields": _trim(r.fields)}
            for r in self.stratified_sample()
        ]
        path.write_text(json.dumps(payload, indent=2, default=str))
        return path


def _trim(fields: dict[str, Any], limit: int = 600) -> dict[str, Any]:
    """Truncate long values so the report stays readable and token-cheap.

    The marker is deliberately unmistakable as a REPORT artifact. An earlier
    "... [+630 chars]" suffix was indistinguishable from a body genuinely
    truncated at a paywall, so a Tier 2 reviewer flagged apparent truncation on
    every single record. The report must never introduce a defect signature of
    its own.
    """
    out: dict[str, Any] = {}
    for k, v in fields.items():
        if isinstance(v, str) and len(v) > limit:
            out[k] = v[:limit] + (
                f"<<REPORT-SIDE SAMPLE TRUNCATION; stored value is complete, "
                f"full length {len(v)} chars>>"
            )
        else:
            out[k] = v
    return out
