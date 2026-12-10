"""Tests for quote anchoring.

The property that matters is not "the anchor resolves" but "the anchor
resolves to the RIGHT text, or admits it could not". A provenance tool that
confidently highlights the wrong sentence is worse than one that says it lost
the thread, so most of these tests are about the second half of that.
"""

from __future__ import annotations

import pytest

from crawler.anchor import (
    MAX_CONTEXT,
    MIN_QUOTE,
    TextAnchor,
    _FOLD,
    build_anchor,
    normalize,
    resolve,
)


# --- the normalization contract -------------------------------------------

@pytest.mark.parametrize(
    "raw, want",
    [
        ("a   b\n\tc", "a b c"),
        (" leading nbsp ", "leading nbsp"),
        ("“quoted”", '"quoted"'),
        ("it’s", "it's"),
        ("en–dash em—dash", "en-dash em-dash"),
        ("and so on…", "and so on..."),
        ("soft­hyphen", "softhyphen"),
        ("zero​width", "zerowidth"),
        ("﻿bom", "bom"),
        ("  trimmed  ", "trimmed"),
    ],
)
def test_normalize_applies_the_documented_contract(raw, want):
    assert normalize(raw) == want


def test_normalize_preserves_case():
    """Folding case would let a claim about 'US' anchor to the word 'us'."""
    assert normalize("The US and us") == "The US and us"


def test_normalize_is_idempotent():
    s = "The “Bank’s” view — yes…"
    assert normalize(normalize(s)) == normalize(s)


# --- building --------------------------------------------------------------

def test_a_quote_too_short_to_mean_anything_gets_no_anchor():
    assert build_anchor("the cat sat on the mat", "the") is None


def test_a_quote_absent_from_the_page_gets_no_anchor():
    """None is a real answer. Anchoring to the nearest-looking sentence is not."""
    assert build_anchor("Completely unrelated page text here.", "a quoted sentence") is None


def test_empty_page_gets_no_anchor():
    assert build_anchor("", "a reasonably long quotation") is None


def test_a_unique_quote_anchors_with_context():
    page = "Opening words. The MPC voted 7-2 to hold Bank Rate. Closing words."
    a = build_anchor(page, "The MPC voted 7-2 to hold Bank Rate")
    assert a is not None and a.unique
    assert a.exact == "The MPC voted 7-2 to hold Bank Rate"
    assert a.prefix.endswith("Opening words. ")
    assert a.suffix.startswith(". Closing words.")  # the quote excluded its full stop
    assert page[a.start:a.end] == a.exact


def test_a_repeated_quote_on_a_short_page_is_still_unique_with_context():
    """Regression: the uniqueness test used to compare candidate context
    windows against each other. On a short page every window clamps to the
    whole document, so the windows came out identical and a perfectly
    resolvable anchor reported itself ambiguous."""
    page = ("Latest news. The Bank raised Bank Rate to 4.75%. "
            "Related: The Bank raised Bank Rate to 4.75%. Ends.")
    a = build_anchor(page, "The Bank raised Bank Rate to 4.75%")
    assert a is not None
    assert a.unique, "context should separate the two occurrences"
    assert resolve(page, a) == (a.start, a.end)


def test_a_genuinely_ambiguous_quote_says_so():
    page = "A B C. " * 40
    a = build_anchor(page, "A B C. A B C.")
    assert a is not None
    assert a.unique is False
    assert len(a.prefix) <= MAX_CONTEXT and len(a.suffix) <= MAX_CONTEXT


def test_a_truncated_quote_falls_back_to_its_longest_present_prefix():
    """Summaries get cut with an ellipsis, and extracted text often carries a
    fragment of the next element. Both leave a head that matches."""
    page = "Intro. The Bank raised Bank Rate to 4.75% today. Outro."
    a = build_anchor(page, "The Bank raised Bank Rate to 4.75% and signalled more")
    assert a is not None
    assert a.exact in page
    assert len(a.exact) >= MIN_QUOTE


def test_the_fallback_does_not_end_mid_word():
    page = "Intro. The committee considered inflation carefully. Outro."
    a = build_anchor(page, "The committee considered inflationary pressure")
    assert a is not None
    assert not page[a.end:a.end + 1].isalpha() or a.exact.endswith("inflation")


def test_building_normalizes_both_sides():
    page = "He said “we’ll   review it” next."
    a = build_anchor(page, '"we\'ll review it"')
    assert a is not None and a.exact == '"we\'ll review it"'


# --- resolving -------------------------------------------------------------

def test_resolve_finds_the_quote_by_context_first():
    page = "Alpha. The rate is 4.75%. Beta. The rate is 4.75%. Gamma."
    a = build_anchor(page, "The rate is 4.75%")
    got = resolve(page, a)
    assert got == (a.start, a.end)
    assert normalize(page)[got[0]:got[1]] == a.exact


def test_resolve_survives_text_inserted_above_the_quote():
    """The reason the anchor is quote-first rather than offset-first: an edit
    anywhere earlier shifts every offset, and the quote does not care."""
    page = "Intro. The MPC voted 7-2 to hold Bank Rate. Outro."
    a = build_anchor(page, "The MPC voted 7-2 to hold Bank Rate")
    edited = "BREAKING: a new paragraph was added at the very top. " + page
    got = resolve(edited, a)
    assert got is not None
    assert normalize(edited)[got[0]:got[1]] == a.exact
    assert got[0] != a.start, "offsets must have moved, proving they were not used"


def test_resolve_prefers_the_occurrence_nearest_the_recorded_offset():
    a = TextAnchor(exact="the rate", prefix="", suffix="", start=40, unique=False)
    page = "the rate " + ("x" * 30) + " the rate here"
    got = resolve(page, a)
    assert got is not None and got[0] > 30


def test_resolve_returns_none_when_the_quote_is_gone():
    a = build_anchor("Intro. The MPC voted to hold Bank Rate. Outro.",
                     "The MPC voted to hold Bank Rate")
    assert resolve("A completely different page about something else.", a) is None


def test_resolve_shrinks_to_a_surviving_head_when_the_sentence_was_edited():
    a = build_anchor("Intro. The committee considered inflation carefully today. End.",
                     "The committee considered inflation carefully today")
    edited = "Intro. The committee considered inflation only briefly. End."
    got = resolve(edited, a)
    assert got is not None
    assert normalize(edited)[got[0]:got[1]].startswith("The committee considered inflation")


def test_round_trip_lands_on_the_exact_text():
    page = ("The Financial Policy Committee met on 2 October 2026. "
            "It judged risks to be elevated. Bank Rate was held at 4.75%.")
    for quote in ("It judged risks to be elevated",
                  "Bank Rate was held at 4.75%",
                  "The Financial Policy Committee met on 2 October 2026"):
        a = build_anchor(page, quote)
        assert a is not None, quote
        got = resolve(page, a)
        assert got is not None and normalize(page)[got[0]:got[1]] == a.exact


# --- serialisation ---------------------------------------------------------

def test_anchor_survives_a_json_round_trip():
    import json

    a = build_anchor("Intro. A sentence worth quoting here. Outro.",
                     "A sentence worth quoting here")
    back = TextAnchor.from_dict(json.loads(json.dumps(a.to_dict())))
    assert back == a


def test_from_dict_tolerates_a_partial_record():
    a = TextAnchor.from_dict({"exact": "something quoted"})
    assert a.exact == "something quoted" and a.start == -1 and a.unique is True


def test_every_folded_character_actually_changes_something():
    """_FOLD is the shared contract with the viewer's JavaScript. An entry
    that is a no-op here would be a silent disagreement there."""
    for code, repl in _FOLD.items():
        ch = chr(code)
        assert normalize(f"a{ch}b") != f"a{ch}b" or repl == ch
