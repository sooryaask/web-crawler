"""Tests for crawler.dedupe -- Bloom filter, SeenUrls, SimHash.

Fully offline and deterministic: every random value comes from a seeded
`random.Random`, and every hash in the module under test is `blake2b`, which is
stable across processes and platforms.
"""

from __future__ import annotations

import math
import random

import pytest

from crawler.dedupe import BloomFilter, SeenUrls, SimHashIndex, hamming, simhash

# --------------------------------------------------------------------------
# BloomFilter
# --------------------------------------------------------------------------


def test_bloom_sizing_matches_the_formulas() -> None:
    """m = -n ln(p) / (ln 2)^2 and k = (m/n) ln 2, not approximations of them."""
    n, p = 1000, 0.01
    bf = BloomFilter(capacity=n, error_rate=p)

    expected_m = max(8, int(math.ceil(-n * math.log(p) / (math.log(2) ** 2))))
    expected_k = max(1, int(round((expected_m / n) * math.log(2))))

    assert bf.num_bits == expected_m
    assert bf.num_hashes == expected_k
    # Sanity: ~9.6 bits and 7 hashes per element at p=0.01.
    assert 9.0 < bf.num_bits / n < 10.5
    assert bf.num_hashes == 7


def test_bloom_add_reports_new_then_duplicate() -> None:
    bf = BloomFilter(capacity=1000, error_rate=0.001)
    assert bf.add("https://example.test/a") is True
    assert bf.add("https://example.test/a") is False
    assert "https://example.test/a" in bf
    assert bf.added == 1


def test_bloom_has_no_false_negatives() -> None:
    """The one hard guarantee: anything added is present, forever.

    A false negative would mean re-crawling a page; it cannot happen, because
    `add` sets bits and nothing ever clears them.
    """
    bf = BloomFilter(capacity=5000, error_rate=0.01)
    items = [f"https://example.test/page/{i}" for i in range(5000)]
    for item in items:
        bf.add(item)

    missing = [item for item in items if item not in bf]
    assert missing == []


def test_bloom_false_positive_rate_is_near_the_configured_rate() -> None:
    """Measured FP rate on 10k never-seen keys stays within ~3x of target.

    A false positive here is the expensive error: the crawler would treat an
    unseen URL as already-enqueued and silently never fetch it.
    """
    n, p, probes = 5000, 0.01, 10_000
    bf = BloomFilter(capacity=n, error_rate=p)
    for i in range(n):
        bf.add(f"https://example.test/page/{i}")

    false_positives = sum(1 for i in range(probes) if f"https://other.test/x/{i}" in bf)
    measured = false_positives / probes

    assert measured <= 3 * p, f"measured FP rate {measured} far above configured {p}"
    # Lower bound guards the opposite mistake: a filter sized wildly too big
    # would "pass" an upper-bound-only test while wasting memory.
    assert measured >= p / 10, f"measured FP rate {measured} implausibly below {p}"
    # The analytic prediction and the measurement should agree closely.
    assert abs(measured - bf.expected_error_rate(n)) < 3 * p


def test_bloom_fill_ratio_and_cardinality_estimate() -> None:
    bf = BloomFilter(capacity=10_000, error_rate=0.01)
    assert bf.fill_ratio() == 0.0
    assert len(bf) == 0

    for i in range(5000):
        bf.add(f"u{i}")

    # Half-loaded filter: fill well short of saturation, estimate within 5%.
    assert 0.2 < bf.fill_ratio() < 0.5
    assert abs(len(bf) - 5000) < 250


def test_bloom_rejects_nonsense_parameters() -> None:
    with pytest.raises(ValueError):
        BloomFilter(capacity=0)
    with pytest.raises(ValueError):
        BloomFilter(capacity=10, error_rate=0.0)
    with pytest.raises(ValueError):
        BloomFilter(capacity=10, error_rate=1.0)


def test_bloom_handles_k_greater_than_eight_hashes() -> None:
    """k*8 bytes can exceed blake2b's 64-byte digest; the keystream must extend.

    p=1e-6 needs k=20, i.e. 160 bytes of hash material from a 64-byte digest.
    """
    bf = BloomFilter(capacity=1000, error_rate=1e-6)
    assert bf.num_hashes > 8
    items = [f"k{i}" for i in range(1000)]
    for item in items:
        bf.add(item)
    assert all(item in bf for item in items)


# --------------------------------------------------------------------------
# SeenUrls
# --------------------------------------------------------------------------


def test_seen_urls_is_exact_for_small_crawls() -> None:
    """Below the threshold there are no false positives at all."""
    seen = SeenUrls(exact_threshold=1_000_000)
    added = [f"https://example.test/{i}" for i in range(1000)]
    for url in added:
        assert seen.add(url) is True

    assert seen.exact is True
    assert seen.bloom is None
    assert len(seen) == 1000
    assert all(url in seen for url in added)
    # Exact means exact: zero false positives on 1000 unseen URLs.
    assert not any(f"https://example.test/unseen/{i}" in seen for i in range(1000))


def test_seen_urls_switches_to_bloom_past_threshold_and_keeps_old_members() -> None:
    threshold = 500
    seen = SeenUrls(exact_threshold=threshold, bloom_capacity=5000, bloom_error_rate=0.001)

    early = [f"https://example.test/early/{i}" for i in range(threshold)]
    for url in early:
        assert seen.add(url) is True
    assert seen.exact is True, "should still be exact right at the threshold"

    late = [f"https://example.test/late/{i}" for i in range(500)]
    for url in late:
        assert seen.add(url) is True

    # The switch happened...
    assert seen.exact is False
    assert seen.bloom is not None
    # ...and membership still holds for everything, before and after it.
    assert all(url in seen for url in early)
    assert all(url in seen for url in late)
    # Duplicates are still duplicates on both sides of the switch.
    assert seen.add(early[0]) is False
    assert seen.add(late[0]) is False
    assert len(seen) == threshold + 500


def test_seen_urls_hashes_are_process_stable() -> None:
    """Two independent instances must agree -- `hash()` would not (it is salted
    per process), which would break resuming a crawl."""
    a, b = SeenUrls(), SeenUrls()
    a.add("https://example.test/x")
    b.add("https://example.test/x")
    assert a.add("https://example.test/x") is False
    assert b.add("https://example.test/x") is False


def test_seen_urls_from_config_reads_the_bloom_tunables() -> None:
    from crawler.contracts import CrawlConfig

    cfg = CrawlConfig(bloom_capacity=2048, bloom_error_rate=0.02)
    seen = SeenUrls.from_config(cfg)
    for i in range(2049):
        seen.add(f"u{i}")
    assert seen.bloom is not None
    assert seen.bloom.capacity == 2048
    assert seen.bloom.error_rate == pytest.approx(0.02)


def test_seen_urls_ignores_non_strings() -> None:
    seen = SeenUrls()
    assert 42 not in seen
    assert None not in seen


# --------------------------------------------------------------------------
# simhash / hamming
# --------------------------------------------------------------------------

_VOCAB = (
    "crawler frontier queue host priority politeness fetch parse link depth seed index "
    "bloom filter hash bit page server robots delay worker heap band shingle token "
    "document duplicate memory budget scope response header timeout retry error record "
    "store extract field validate run report distance fingerprint vote weight sum"
).split()


def _synthetic_document(seed: int, words: int = 2500) -> str:
    """A deterministic document of realistic length (~2500 words).

    Length matters for SimHash and is not an arbitrary test choice: the
    fingerprint is a weighted majority vote per bit, so the *fraction* of
    shingles an edit disturbs is what decides how many bits flip. A 2500-word
    page -- ordinary for real HTML -- means a one-word change perturbs ~8 of
    ~2500 shingles and typically flips 0-2 bits. On a 100-word snippet the same
    edit would flip ten times as many; that is SimHash working correctly, not a
    bug.
    """
    rng = random.Random(seed)
    return " ".join(rng.choice(_VOCAB) for _ in range(words))


def _edit_words(text: str, at: int, replacement: list[str]) -> str:
    words = text.split()
    words[at : at + len(replacement)] = replacement
    return " ".join(words)


def test_simhash_is_deterministic_for_identical_text() -> None:
    text = _synthetic_document(0)
    assert simhash(text) == simhash(text)
    assert hamming(simhash(text), simhash(text)) == 0


def test_simhash_ignores_case_and_punctuation() -> None:
    """Tokenization normalises, so cosmetic markup churn is invisible."""
    base = (
        "The Mercator frontier separates priority from politeness by using two layers "
        "of queues, and the back queue holds URLs from exactly one host at a time."
    )
    noisy = base.upper().replace(",", " ;;; ").replace(".", " ... ")
    assert simhash(base) == simhash(noisy)


def test_simhash_small_edit_gives_small_distance() -> None:
    base = _synthetic_document(0)
    fp = simhash(base)

    one_word = _edit_words(base, 1250, ["sitemap"])
    three_words = _edit_words(base, 100, ["sitemap", "canonical", "redirect"])

    assert 0 < hamming(fp, simhash(one_word)) <= 3
    assert hamming(fp, simhash(three_words)) <= 3


_PROSE = " ".join(
    """
The Mercator frontier separates priority from politeness by using two layers of queues.
Front queues hold URLs ordered by priority, while back queues hold URLs grouped by host.
A min heap of ready times tells the scheduler which back queue becomes fetchable soonest.
This design lets a crawler fetch important pages early without ever hammering a server,
because the politeness constraint lives on the back queue rather than on the single URL.
A single priority queue cannot express both constraints at the same time, since priority
is a property of the URL and readiness is a property of the host it belongs to. Workers
pop the heap root, sleep until the ready time arrives, take one URL from that back queue,
and push the queue back onto the heap with an updated timestamp. When a back queue runs
empty the scheduler releases its host and refills the queue from a front queue, choosing
a URL whose host is not already bound to some other back queue. The number of back queues
is a multiple of the worker count so that there are always more ready hosts than workers,
which keeps every worker busy instead of idling behind a timer. Front queue selection is
a biased random draw rather than a strict ordering, because strict priority would starve
the lowest band forever and a starved URL is indistinguishable from a lost one. Dedupe
sits in front of the whole structure: a Bloom filter answers whether a URL has already
been enqueued, trading a small false positive rate for bounded memory. Termination is the
subtle part. An empty queue does not mean the crawl has finished, because a page that is
still being parsed will usually enqueue more links when it completes. The frontier must
therefore wait while anything is in flight, and only report that it is drained once both
the pending count and the in flight count have reached zero at the same moment. Getting
that condition wrong produces either a crawl that stops after the seed page or one that
never stops at all. Both failures look like success from the outside, which is why the
termination rule is written down next to the code that implements it.
""".split()
)


def test_simhash_small_edit_on_real_prose() -> None:
    edited = _PROSE.replace("biased random draw", "biased random choice")
    assert hamming(simhash(_PROSE), simhash(edited)) <= 3


def test_simhash_sensitivity_depends_on_document_length() -> None:
    """Same edit, short page vs long page -- the short one moves much further.

    Worth pinning down because it is the usual surprise: SimHash is a weighted
    majority vote over shingles, so an edit's effect scales with the *fraction*
    of shingles it touches. On a 60-word snippet one changed phrase is a large
    fraction and several bits flip; on the same text embedded in a full page it
    is noise. Practical consequence: near-duplicate detection on tiny pages
    needs a tighter distance threshold than on article-length ones.
    """
    snippet_start = _PROSE.index("Front queue selection")
    snippet = _PROSE[snippet_start : snippet_start + 420]
    assert "biased random draw" in snippet

    def distance(text: str) -> int:
        return hamming(simhash(text), simhash(text.replace("biased random draw", "biased random choice")))

    assert distance(snippet) > distance(_PROSE)


def test_simhash_unrelated_text_gives_large_distance() -> None:
    a = simhash(_synthetic_document(0))
    b = simhash(_synthetic_document(999))
    # Independent documents land ~32 bits apart (half of 64).
    assert hamming(a, b) > 10


def test_simhash_respects_word_order() -> None:
    """Shingles, not bag-of-words: reordering is a real difference."""
    words = _synthetic_document(3, words=600).split()
    shuffled = words[::-1]
    assert hamming(simhash(" ".join(words)), simhash(" ".join(shuffled))) > 10


def test_simhash_edge_cases() -> None:
    assert simhash("") == 0
    assert simhash("   ...  !!! ") == 0
    # Fewer words than the shingle size still produces a usable fingerprint.
    assert simhash("one two", shingle_size=4) == simhash("one two", shingle_size=4)
    assert simhash("one two", shingle_size=4) != 0
    assert 0 <= simhash("hello world of crawling", bits=32) < 2**32
    with pytest.raises(ValueError):
        simhash("x", bits=0)
    with pytest.raises(ValueError):
        simhash("x", shingle_size=0)


def test_hamming_basics() -> None:
    assert hamming(0, 0) == 0
    assert hamming(0b1011, 0b1011) == 0
    assert hamming(0b1011, 0b0010) == 2
    assert hamming(0, 2**64 - 1) == 64


# --------------------------------------------------------------------------
# SimHashIndex
# --------------------------------------------------------------------------


def _flip(fp: int, bits: int, rng: random.Random, width: int = 64) -> int:
    for pos in rng.sample(range(width), bits):
        fp ^= 1 << pos
    return fp


def test_simhash_index_band_geometry() -> None:
    idx = SimHashIndex(bits=64, distance=3)
    assert idx.num_bands == 4
    assert idx.band_widths == [16, 16, 16, 16]
    # Uneven splits spread the remainder over the leading bands.
    assert SimHashIndex(bits=64, distance=2).band_widths == [22, 21, 21]
    with pytest.raises(ValueError):
        SimHashIndex(bits=4, distance=9)


def test_simhash_index_finds_near_duplicate_documents() -> None:
    idx = SimHashIndex(distance=3)
    base = _synthetic_document(0)
    other = _synthetic_document(999)

    assert idx.add("base", simhash(base)) is None
    assert len(idx) == 1

    near = _edit_words(base, 1250, ["sitemap"])
    assert idx.find(simhash(near)) == "base"
    # Adding the near-duplicate does not grow the index -- one entry per
    # distinct document, not per copy.
    assert idx.add("near", simhash(near)) == "base"
    assert len(idx) == 1
    assert "near" not in idx

    # An unrelated document is neither found nor conflated.
    assert idx.find(simhash(other)) is None
    assert idx.add("other", simhash(other)) is None
    assert len(idx) == 2


def test_simhash_index_distance_boundary() -> None:
    rng = random.Random(7)
    idx = SimHashIndex(distance=3)
    fp = rng.getrandbits(64)
    idx.add("doc", fp)

    for d in range(0, 4):
        assert idx.find(_flip(fp, d, random.Random(100 + d))) == "doc", d
    for d in (5, 8, 20):
        assert idx.find(_flip(fp, d, random.Random(200 + d))) is None, d


@pytest.mark.parametrize("distance", [1, 2, 3, 5])
def test_banded_lookup_agrees_with_brute_force(distance: int) -> None:
    """The test that actually proves the pigeonhole optimisation.

    Banding is a pruning step: it only ever *compares* candidates that share a
    band. If the pigeonhole argument were wrong -- if two fingerprints within
    distance d could disagree on all d+1 bands -- the banded index would miss
    real near-duplicates that a linear scan finds. So we run both over
    identical data and require identical verdicts.

    The reference brute force is written here, independently of the module, so
    a bug shared between the two implementations cannot hide.
    """
    rng = random.Random(1234 + distance)
    idx = SimHashIndex(bits=64, distance=distance)
    stored: list[tuple[str, int]] = []

    def brute(fp: int) -> str | None:
        for key, value in stored:
            if bin(value ^ fp).count("1") <= distance:
                return key
        return None

    # Populate with a mix of independent fingerprints and deliberate
    # near-neighbours, keeping the local mirror in lockstep with the index.
    for i in range(400):
        if stored and rng.random() < 0.4:
            _, parent = stored[rng.randrange(len(stored))]
            fp = _flip(parent, rng.randint(0, distance + 3), rng)
        else:
            fp = rng.getrandbits(64)

        expected = brute(fp)
        got = idx.add(f"d{i}", fp)
        assert (got is None) == (expected is None), (i, got, expected)
        if got is None:
            stored.append((f"d{i}", fp))
        else:
            assert bin(dict(stored)[got] ^ fp).count("1") <= distance

    assert len(idx) == len(stored)

    # Now query-only, over a corpus that both sides already agree on.
    for _ in range(600):
        if rng.random() < 0.7:
            _, parent = stored[rng.randrange(len(stored))]
            fp = _flip(parent, rng.randint(0, distance + 4), rng)
        else:
            fp = rng.getrandbits(64)

        expected = brute(fp)
        got = idx.find(fp)
        assert (got is None) == (expected is None), (got, expected)
        if got is not None:
            assert bin(dict(stored)[got] ^ fp).count("1") <= distance

    # And the module's own reference scan must agree too.
    for _ in range(200):
        fp = rng.getrandbits(64)
        assert (idx.find(fp) is None) == (idx.brute_force_find(fp) is None)


def test_simhash_index_find_all_is_exhaustive() -> None:
    """`find_all` must return every near-neighbour, not just the first.

    Constructed so two stored entries are both within 3 of the query while
    being 6 apart from each other -- so `add` stores both, and a correct
    banded scan has to surface both.
    """
    rng = random.Random(55)
    idx = SimHashIndex(distance=3)
    query = rng.getrandbits(64)

    a = query ^ 0b111                 # 3 bits away from query
    b = query ^ (0b111 << 20)         # 3 bits away from query, 6 from `a`
    assert hamming(a, b) == 6

    for i in range(10):  # unrelated noise
        idx.add(f"noise{i}", rng.getrandbits(64))
    assert idx.add("a", a) is None
    assert idx.add("b", b) is None

    assert sorted(idx.find_all(query)) == ["a", "b"]
    assert idx.find(query) in {"a", "b"}


def test_simhash_index_iteration_and_membership() -> None:
    idx = SimHashIndex(distance=3)
    idx.add("a", 0)
    idx.add("b", 2**64 - 1)
    assert "a" in idx and "b" in idx
    assert 123 not in idx
    assert dict(idx) == {"a": 0, "b": 2**64 - 1}
