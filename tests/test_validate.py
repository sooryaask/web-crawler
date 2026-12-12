"""Tier 1 negative tests.

Every detector gets a record engineered to trip it, plus a clean record that
must NOT trip anything. A validator nobody has tested against known failures
is just a source of false confidence.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from crawler.contracts import Record
from crawler.validate import (
    ARTICLE_SPEC,
    GENERIC_SPEC,
    PRODUCT_SPEC,
    FieldSpec,
    ValidationReport,
    parse_date,
    validate_record,
)

GOOD_BODY = (
    "Apple today announced a new generation of its silicon architecture, "
    "delivering substantial gains in performance per watt across the lineup. "
    "The company said the new chips would ship in products later this year, "
    "and that developers can begin testing against them immediately. "
) * 3


def rec(**fields) -> Record:
    base = {
        "headline": "Apple announces new silicon architecture",
        "published": "2026-03-14T09:30:00Z",
        "author": "Apple Newsroom",
        "body": GOOD_BODY,
        "description": "A substantial generational gain in performance per watt.",
        "canonical": "https://www.apple.com/newsroom/story/",
    }
    base.update(fields)
    return Record(url="https://www.apple.com/newsroom/story/", host="www.apple.com",
                  fields=base, template="article")


def flags_for(**fields) -> list[str]:
    return validate_record(rec(**fields))


# -- the clean baseline ---------------------------------------------------

def test_clean_record_raises_nothing():
    r = rec()
    assert validate_record(r) == []
    assert r.clean


# -- each detector, one at a time ----------------------------------------

def test_missing_required_headline():
    assert "missing:headline" in flags_for(headline=None)


def test_empty_and_whitespace_only():
    assert "empty:headline" in flags_for(headline="")
    assert "whitespace_only:headline" in flags_for(headline="   \n\t ")


def _mojibake(text: str, codec: str = "cp1252") -> str:
    """Reproduce the real bug rather than hand-typing its symptoms.

    This is exactly what happens in production: a response is UTF-8, something
    upstream decodes it as cp1252/latin-1, and the bytes come apart one at a
    time. Generating it from the codecs keeps this test honest -- and keeps the
    source file pure ASCII, so the literals cannot be mangled in transit.
    """
    return text.encode("utf-8").decode(codec, errors="replace")


@pytest.mark.parametrize("codec", ["cp1252", "latin-1"])
@pytest.mark.parametrize("original", [
    "l'architecture \u00e0 venir",   # a-grave
    "caf\u00e9 cr\u00e8me",          # e-acute, e-grave
    "\u201cquoted\u201d",            # curly double quotes
    "na\u00efve",                     # i-diaeresis
])
def test_mojibake_detected(original, codec):
    """UTF-8 decoded as cp1252/latin-1 -- points at the fetcher, not the site."""
    assert "mojibake:headline" in flags_for(headline=_mojibake(original, codec))


@pytest.mark.parametrize("good", [
    "l'architecture \u00e0 venir",
    "caf\u00e9 cr\u00e8me",
    "\u201cquoted\u201d",
    "na\u00efve",
    "Apple annonce l'architecture",
])
def test_correctly_decoded_accents_are_not_mojibake(good):
    """The false positive that matters: correct non-English text must pass."""
    headline = good + " and further detail besides"
    assert not any(f.startswith("mojibake") for f in flags_for(headline=headline))


def test_replacement_char_flagged():
    assert "mojibake:headline" in flags_for(headline="Apple announces \ufffd silicon")


def test_html_tag_leak_detected():
    """Selector grabbed markup instead of text."""
    assert "html_tag_leak:body" in flags_for(
        body="<div class='para'>" + GOOD_BODY + "</div>"
    )
    assert "html_tag_leak:headline" in flags_for(
        headline="Apple announces&nbsp;new silicon architecture"
    )


def test_prose_with_angle_brackets_is_not_a_tag_leak():
    """Guard against the obvious false positive: maths and arrows in prose."""
    body = GOOD_BODY + " Throughput rose when a < b and latency -> 0."
    assert not any(f.startswith("html_tag_leak") for f in flags_for(body=body))


def test_boilerplate_headline_detected():
    """The signature failure: a populated, well-formed, WRONG field."""
    assert "boilerplate:headline" in flags_for(headline="Accept all cookies")
    assert "boilerplate:headline" in flags_for(headline="Page not found")
    assert "boilerplate:headline" in flags_for(headline="Skip to main content")


def test_boilerplate_mention_in_long_prose_is_fine():
    body = GOOD_BODY + " See our privacy policy for details about data use."
    assert not any(f.startswith("boilerplate") for f in flags_for(body=body))


def test_paywall_truncation_flagged_separately_from_boilerplate():
    """Distinct flag because you cannot select your way out of a paywall."""
    f = flags_for(body="The chip was announced today. Subscribe to continue reading.")
    assert "paywall_truncated:body" in f


def test_length_bounds():
    assert "too_short:headline" in flags_for(headline="Apple")
    assert "too_long:headline" in flags_for(headline="A" * 400)
    assert "too_short:body" in flags_for(body="Too short.")


def test_date_failures():
    assert "unparseable_date:published" in flags_for(published="last Tuesday")
    assert "implausible_date:published" in flags_for(published="1970-01-01T00:00:00Z")
    assert "implausible_date:published" in flags_for(published="2099-01-01T00:00:00Z")


def test_wrong_types():
    assert "wrong_type:headline" in flags_for(headline=12345)
    assert "wrong_type:canonical" in flags_for(canonical="/relative/path")


def test_control_chars():
    assert "control_chars:headline" in flags_for(
        headline="Apple announces\x00 new silicon"
    )


def test_optional_missing_field_is_not_flagged():
    """Absent optional fields are normal, not errors."""
    f = flags_for(author=None, image=None)
    assert not any(x.startswith("missing") for x in f)


def test_flags_are_not_duplicated_on_revalidation():
    r = rec(headline="Accept all cookies")
    validate_record(r)
    first = list(r.flags)
    validate_record(r)
    assert r.flags == first


# -- date parsing --------------------------------------------------------

@pytest.mark.parametrize("raw", [
    "2026-03-14T09:30:00Z",
    "2026-03-14T09:30:00+00:00",
    "2026-03-14T09:30:00.123456+01:00",
    "2026-03-14",
    "14 March 2026",
    "March 14, 2026",
    "03/14/2026",
])
def test_parse_date_formats_all_tz_aware(raw):
    dt = parse_date(raw)
    assert dt is not None, raw
    assert dt.tzinfo is not None, raw


def test_parse_date_never_raises():
    for bad in ["", "   ", "not a date", None, 42, [], {}]:
        assert parse_date(bad) is None


# -- run-level aggregation ----------------------------------------------

def test_report_counts_and_null_rates():
    report = ValidationReport()
    for i in range(10):
        report.add(rec())
    for i in range(5):
        r = rec(headline=None)
        r.url = f"https://www.apple.com/n/{i}"
        report.add(r)

    d = report.to_dict()
    assert d["total_records"] == 15
    assert d["total_flagged"] == 5
    host = d["hosts"]["www.apple.com"]
    assert host["pages"] == 15
    assert host["null_rates"]["headline"] == pytest.approx(5 / 15, abs=1e-3)
    assert "missing:headline" in host["top_flags"]


def test_repair_trigger_requires_sustained_failure():
    """A few odd pages must NOT fire an expensive repair agent."""
    report = ValidationReport(GENERIC_SPEC, repair_null_rate=0.8, repair_min_pages=20)

    # 19 clean, 3 bad -> interleaved, nowhere near a sustained collapse
    for i in range(19):
        report.add(rec())
    for i in range(3):
        r = rec(headline=None)
        r.url = f"https://www.apple.com/n/{i}"
        report.add(r)
    assert not report.should_repair("www.apple.com")


def test_one_absent_optional_field_does_not_fire_repair():
    """Apple genuinely publishes no author. A site lacking ONE field is not a
    broken selector, and must not cost a repair agent."""
    report = ValidationReport(ARTICLE_SPEC, repair_min_pages=20)
    for i in range(30):
        r = rec(author=None)          # everything else populated
        r.url = f"https://www.apple.com/n/{i}"
        report.add(r)

    assert report.hosts["www.apple.com"].null_rate("author") == 1.0
    assert not report.should_repair("www.apple.com"), (
        "one absent optional field is a property of the site, not of our selectors"
    )
    # ...but it IS still reported for Tier 2 to judge.
    findings = report.structural_findings()
    assert any(f["field"] == "author" for f in findings)


def test_most_of_the_spec_empty_does_fire_repair():
    """The books.toscrape case: 4 of 6 spec fields never populated at all.
    Tier 1 scored this flag_rate 0.0 before the fix -- the false negative that
    the Tier 2 reviewer caught."""
    report = ValidationReport(PRODUCT_SPEC, repair_min_pages=20)
    for i in range(30):
        r = Record(
            url=f"https://books.toscrape.com/c/{i}",
            host="books.toscrape.com",
            fields={"headline": "Mystery", "body": "x" * 100},
            template="listing",
        )
        report.add(r)

    hs = report.hosts["books.toscrape.com"]
    assert hs.flagged == 0, "per-record checks see nothing wrong -- that is the hole"
    for f in ("description", "price", "canonical", "image"):
        assert hs.null_rate(f) == 1.0

    findings = report.structural_findings()
    assert {f["field"] for f in findings} == {"description", "price", "canonical", "image"}
    assert report.should_repair("books.toscrape.com"), (
        "two-thirds of the spec empty is a broken selector, not a sparse site"
    )


def test_structural_failures_appear_in_the_report_tier2_reads():
    report = ValidationReport(PRODUCT_SPEC, repair_min_pages=5)
    for i in range(10):
        r = Record(url=f"https://x/{i}", host="x", fields={"headline": "Hello there"})
        report.add(r)
    d = report.to_dict()
    assert d["structural_failures"], (
        "a 100%-null field must be visible to Tier 2 even when flag_rate is 0"
    )
    assert d["flag_rate"] == 0.0  # the whole point: no per-record flag fired


def test_repair_trigger_fires_on_sustained_collapse():
    """A redesign: 25 consecutive pages with the required field gone."""
    report = ValidationReport(repair_null_rate=0.8, repair_min_pages=20)
    for i in range(25):
        r = rec(headline=None)
        r.url = f"https://www.apple.com/n/{i}"
        report.add(r)
    assert report.should_repair("www.apple.com")

    report.mark_repair_triggered("www.apple.com")
    assert not report.should_repair("www.apple.com"), "must not re-fire"


def test_stratified_sample_spreads_across_templates():
    report = ValidationReport()
    for template in ("article", "index", "product"):
        for i in range(20):
            r = rec()
            r.template = template
            r.url = f"https://www.apple.com/{template}/{i}"
            report.add(r)

    sample = report.stratified_sample(per_template=4, cap=30)
    seen = {r.template for r in sample}
    assert seen == {"article", "index", "product"}, (
        "sampling one template would hide breakage in the others"
    )


def test_write_emits_readable_json(tmp_path: Path):
    report = ValidationReport()
    report.add(rec())
    report.add(rec(headline="Accept all cookies"))
    path = report.write(tmp_path)

    data = json.loads(path.read_text())
    assert data["total_records"] == 2
    assert len(data["flagged_records"]) == 1
    assert data["flagged_records"][0]["flags"] == ["boilerplate:headline"]
    assert len(data["clean_sample"]) == 1


def test_long_values_trimmed_in_report(tmp_path: Path):
    report = ValidationReport()
    r = rec(body="x" * 5000)
    report.add(r)
    data = json.loads(report.write(tmp_path).read_text())
    blob = json.dumps(data)
    assert "REPORT-SIDE SAMPLE TRUNCATION" in blob
    assert "full length 5000" in blob


def test_truncation_marker_is_not_mistakable_for_a_paywall(tmp_path: Path):
    """A Tier 2 reviewer flagged apparent paywall truncation on every record
    because the report's own ellipsis looked like truncated content. The
    report must not introduce a defect signature of its own."""
    report = ValidationReport()
    report.add(rec(body="y" * 5000))
    blob = json.dumps(json.loads(report.write(tmp_path).read_text()))
    assert "... [+" not in blob, "ambiguous ellipsis marker is back"
    assert "chars]" not in blob


def test_custom_spec_is_honoured():
    spec = (FieldSpec("sku", required=True, min_len=3),)
    r = Record(url="https://x/", host="x", fields={"sku": "AB"})
    f = validate_record(r, spec)
    assert "too_short:sku" in f


# -- paywall detection: truncation, not mere mention -----------------------

# Lifted verbatim from the Apple Newsroom press release that produced the
# false positive, so the regression is pinned to the text that caused it.
_APPLE_ARCADE_TAIL = (
    "Apple Arcade is available on iPhone, iPad, Mac, Apple TV and Apple Vision "
    "Pro. Games require hardware and software compatibility. Some content may "
    "not be available in all areas. This offer is available to new subscribers "
    "only. One subscription covers one Family Sharing group. The offer is good "
    "for three months and renews automatically until cancelled. Terms apply. "
) + ("Players can explore the snowy valley, trade gifts with neighbours and "
     "uncover the hidden workshop in this season's update. ") * 12


def test_a_subscription_products_own_marketing_is_not_a_paywall():
    """Regression: 'subscribers only' matched anywhere in the body, so an
    Apple Arcade press release flagged as truncated with 27% of the article
    still to come."""
    from crawler.validate import _looks_paywalled

    assert "subscribers only" in _APPLE_ARCADE_TAIL.casefold()
    assert _looks_paywalled(_APPLE_ARCADE_TAIL) is None


def test_a_genuine_teaser_cut_off_at_the_wall_still_flags():
    from crawler.validate import _looks_paywalled

    teaser = (
        "The committee met on Tuesday to consider the outlook for inflation. "
        "Officials signalled that rates would stay restrictive into next year. "
        "Subscribe to continue reading."
    )
    assert _looks_paywalled(teaser) == "subscribe to continue reading"


def test_a_little_site_chrome_after_the_wall_is_tolerated():
    from crawler.validate import _looks_paywalled

    teaser = (
        "Officials signalled that rates would stay restrictive into next year. "
        "Subscribe to read. "
        "Already a subscriber? Sign in. Contact us. Privacy policy. Cookies."
    )
    assert _looks_paywalled(teaser) is not None


def test_a_full_length_article_ending_in_a_subscription_plug_does_not_flag():
    """A long body is an article that was delivered, whatever its footer says."""
    from crawler.validate import _looks_paywalled

    article = ("The committee weighed the evidence carefully in its meeting. " * 90
               + "Start your free trial.")
    assert len(article) > 3_000
    assert _looks_paywalled(article) is None


def test_the_phrase_must_be_near_the_end():
    from crawler.validate import _looks_paywalled

    body = ("Subscribers only. "
            + "Then the article continues at length for many more words. " * 20)
    assert _looks_paywalled(body) is None


def test_the_last_mention_is_the_one_that_counts():
    """A teaser often names the wall twice: the pitch, then the sign-in link."""
    from crawler.validate import _looks_paywalled

    teaser = ("Subscribers only. The committee met on Tuesday to consider the "
              "outlook for inflation and signalled a longer pause. "
              "Already a subscriber?")
    assert _looks_paywalled(teaser) == "already a subscriber"


def test_an_empty_body_does_not_flag():
    from crawler.validate import _looks_paywalled

    assert _looks_paywalled("") is None
    assert _looks_paywalled("   ") is None
