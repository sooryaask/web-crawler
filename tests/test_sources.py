"""Source registry, authority classification, and the robots-scope rule.

The tests that matter most here are the NEGATIVE ones. This registry is what
stops the research pipeline pointing at a source that forbids it, so the
important assertions are the ones proving a blocked source stays blocked no
matter what else changes.
"""

from __future__ import annotations

import pytest

from crawler.sources import (
    BY_KEY,
    REGISTRY,
    Access,
    Authority,
    authority_of,
    available,
    classify,
    present_keys,
    robots_governs,
    unavailable,
)

BLOCKED_KEYS = {"wsj", "reuters", "tracxn", "linkedin"}
ALL_ENV = {s.env_key for s in REGISTRY if s.env_key}


# -- registry integrity --------------------------------------------------

def test_every_entry_is_well_formed():
    for s in REGISTRY:
        assert s.key and s.label and s.hosts, s.key
        assert isinstance(s.authority, Authority), s.key
        assert isinstance(s.access, Access), s.key
        if s.needs_key and s.access is not Access.BLOCKED:
            assert s.env_key, f"{s.key} needs a key but names no env var"
            assert s.signup, f"{s.key} needs a key but says nowhere to get one"


def test_keys_are_unique():
    keys = [s.key for s in REGISTRY]
    assert len(keys) == len(set(keys))


def test_every_entry_records_what_was_measured():
    """An access claim with no measurement behind it is a guess."""
    for s in REGISTRY:
        assert s.measured or s.note, f"{s.key} records neither a measurement nor a note"


# -- the safety property -------------------------------------------------

@pytest.mark.parametrize("key", sorted(BLOCKED_KEYS))
def test_blocked_sources_are_never_available(key):
    """No credential, present or absent, may make these reachable."""
    src = BY_KEY[key]
    assert src.access is Access.BLOCKED
    for keys in (set(), ALL_ENV, {src.env_key} if src.env_key else set()):
        assert src not in available(keys_present=keys), (
            f"{key} became available with keys={keys}"
        )
        assert src in unavailable(keys_present=keys)


def test_blocked_is_never_usable_now():
    for s in REGISTRY:
        if s.access is Access.BLOCKED:
            assert not s.usable_now


def test_linkedin_is_blocked_and_says_why():
    s = BY_KEY["linkedin"]
    assert s.access is Access.BLOCKED
    low = s.note.lower()
    assert "robots" in low and ("terms" in low or "agreement" in low), (
        "LinkedIn is blocked on two independent grounds; both should be recorded"
    )


# -- robots scope --------------------------------------------------------

def test_robots_governs_crawl_and_open_routes():
    assert robots_governs(BY_KEY["google_patents"])   # CRAWL
    assert robots_governs(BY_KEY["boe"])              # CRAWL
    assert robots_governs(BY_KEY["govuk"])            # OPEN_API over a web host


def test_robots_does_not_govern_a_keyed_api_route():
    """The narrow, documented exception: a blanket Disallow on an API host does
    not forbid the API the provider issues keys for."""
    assert not robots_governs(BY_KEY["adzuna"])
    assert not robots_governs(BY_KEY["companies_house"])
    assert not robots_governs(BY_KEY["crunchbase"])


def test_the_exception_never_reaches_a_blocked_source():
    """The guard rail. If this ever fails, the exception has escaped its scope
    and a forbidden source could be argued into reach."""
    for key in BLOCKED_KEYS:
        assert robots_governs(BY_KEY[key]), (
            f"{key} must remain governed by robots so it stays unreachable"
        )


# -- classification ------------------------------------------------------

@pytest.mark.parametrize("url,key", [
    ("https://data.sec.gov/submissions/CIK0000320193.json", "sec_edgar"),
    ("https://www.sec.gov/Archives/edgar/data/320193/x.htm", "sec_edgar"),
    ("https://www.gov.uk/government/statistics", "govuk"),
    ("https://patents.google.com/patent/US11000000B2/en", "google_patents"),
    ("https://www.wsj.com/articles/x", "wsj"),
    ("https://app.dealroom.co/companies/x", "dealroom"),
])
def test_classify_known_hosts(url, key):
    src = classify(url)
    assert src is not None and src.key == key


def test_classify_unknown_host_is_none():
    assert classify("https://some-random-blog.example/post") is None


def test_classify_matches_a_subdomain_to_its_parent_entry():
    src = classify("https://beta.www.gov.uk/x")
    assert src is not None and src.key == "govuk"


@pytest.mark.parametrize("url,tier", [
    ("https://www.legislation.gov.uk/ukpga/2018/12", Authority.PRIMARY_GOV),
    ("https://ec.europa.eu/info/x", Authority.PRIMARY_GOV),
    ("https://arxiv.org/abs/2401.00001", Authority.PRIMARY_GOV),
    ("https://www.ox.ac.uk/news/x", Authority.PRIMARY_GOV),
    ("https://data.sec.gov/x.json", Authority.PRIMARY_FILING),
    ("https://patents.google.com/patent/X", Authority.PRIMARY_IP),
])
def test_authority_heuristics(url, tier):
    assert authority_of(url) == tier


def test_unknown_host_is_unknown_not_optimistic():
    """Over-claiming provenance is the failure mode that makes a research tool
    actively harmful, so an unrecognised host must not be promoted."""
    for url in ("https://totally-made-up-news.example/story",
                "https://blog.substack.com/p/x",
                "https://medium.com/@someone/x"):
        assert authority_of(url) == Authority.UNKNOWN


# -- ordering ------------------------------------------------------------

def test_authority_rank_orders_primary_before_secondary():
    assert Authority.PRIMARY_GOV.rank < Authority.PRIMARY_FILING.rank
    assert Authority.PRIMARY_FILING.rank < Authority.VERIFIED_NEWS.rank
    assert Authority.VERIFIED_NEWS.rank < Authority.MARKET_DATA.rank
    assert Authority.MARKET_DATA.rank < Authority.UNKNOWN.rank


def test_is_primary_flags_exactly_the_primary_tiers():
    primary = {Authority.PRIMARY_GOV, Authority.PRIMARY_FILING,
               Authority.PRIMARY_IP, Authority.PRIMARY_COMPANY}
    for a in Authority:
        assert a.is_primary == (a in primary), a


def test_available_is_sorted_best_provenance_first():
    got = available(keys_present=ALL_ENV)
    ranks = [s.authority.rank for s in got]
    assert ranks == sorted(ranks)


def test_a_free_key_unlocks_its_source():
    assert BY_KEY["companies_house"] not in available(keys_present=set())
    assert BY_KEY["companies_house"] in available(
        keys_present={"COMPANIES_HOUSE_KEY"})


def test_available_and_unavailable_partition_the_registry():
    for keys in (set(), {"NYT_API_KEY"}, ALL_ENV):
        a, u = available(keys_present=keys), unavailable(keys_present=keys)
        assert len(a) + len(u) == len(REGISTRY)
        assert not (set(a) & set(u))


def test_present_keys_reads_the_environment():
    assert present_keys(env={}) == set()
    assert present_keys(env={"NYT_API_KEY": "abc"}) == {"NYT_API_KEY"}
    assert present_keys(env={"NYT_API_KEY": "   "}) == set(), "blank is not set"


# -- multi-credential sources -------------------------------------------

MULTI = ("adzuna", "epo")


@pytest.mark.parametrize("key", MULTI)
def test_multi_credential_sources_declare_every_variable(key):
    s = BY_KEY[key]
    assert len(s.required_keys) >= 2, (
        f"{key} needs more than one credential; both must be declared so "
        f"available() cannot report it usable on a partial set"
    )
    assert s.env_key in s.required_keys


@pytest.mark.parametrize("key", MULTI)
def test_a_partial_credential_set_does_not_make_a_source_available(key):
    """The trap this closes: with only the primary variable set, `available()`
    said yes and the request then failed with HTTP 400 -- spending a live call
    to discover something already knowable."""
    s = BY_KEY[key]
    partial = {s.env_key}
    assert s.missing_keys(partial), "expected a missing second credential"
    assert s not in available(keys_present=partial)
    assert s in unavailable(keys_present=partial)

    full = set(s.required_keys)
    assert not s.missing_keys(full)
    assert s in available(keys_present=full)


def test_missing_keys_names_what_is_actually_absent():
    s = BY_KEY["adzuna"]
    assert s.missing_keys({"ADZUNA_APP_KEY"}) == ("ADZUNA_APP_ID",)
    assert s.missing_keys({"ADZUNA_APP_ID"}) == ("ADZUNA_APP_KEY",)
    assert s.missing_keys(set(s.required_keys)) == ()


def test_present_keys_sees_secondary_variables_too():
    """`present_keys` once scanned only primary env vars, so a set
    ADZUNA_APP_ID was invisible and the source could never become available."""
    got = present_keys(env={"ADZUNA_APP_KEY": "k", "ADZUNA_APP_ID": "i"})
    assert got == {"ADZUNA_APP_KEY", "ADZUNA_APP_ID"}


def test_single_credential_sources_are_unaffected():
    s = BY_KEY["companies_house"]
    assert s.required_keys == ("COMPANIES_HOUSE_KEY",)
    assert s in available(keys_present={"COMPANIES_HOUSE_KEY"})


# -- no credential may go over cleartext --------------------------------

def test_no_registry_api_base_is_plain_http():
    """A credentialled request over http puts Basic auth and bearer tokens on
    the wire in base64. The OPS docs still print http:// for EPO; the registry
    must not."""
    offenders = [s.key for s in REGISTRY
                 if s.api_base and s.api_base.startswith("http://")]
    assert not offenders, f"cleartext api_base: {offenders}"


# -- lookup-only sources ------------------------------------------------

def test_google_patents_records_that_search_has_no_permitted_route():
    """Verified live: robots allows /patent/<number> but denies /?q= and
    /xhr/query, so patent SEARCH is not reachable here. The registry must say
    so, or a planner will keep routing search questions to a dead end."""
    s = BY_KEY["google_patents"]
    low = (s.note + " " + s.measured).lower()
    assert "lookup only" in low or "lookup-only" in low
    assert "search" in low
    assert "/patent/" in low
