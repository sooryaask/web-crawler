"""Deduplication for the crawler: exact URL dedupe (A4) and near-duplicate
content detection via SimHash (A5).

Two very different problems hide under the word "duplicate":

* **URL dedupe** -- "have I already enqueued this exact URL?" This is asked
  once per discovered link, which on a real crawl means tens of millions of
  times. It must be O(1) and it must not grow without bound. `SeenUrls` is the
  front door: exact while the crawl is small, probabilistic once it is big.

* **Content dedupe** -- "is this page *substantially* the same as one I already
  stored?" Exact hashing is useless here, because a session id in the footer or
  a rotating ad slot changes every byte-level hash. `simhash` + `SimHashIndex`
  answer this with a locality-sensitive fingerprint.

Pure stdlib on purpose: these are the structures worth understanding, not
worth outsourcing.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import TYPE_CHECKING, Iterable, Iterator

if TYPE_CHECKING:  # annotation only -- keeps this module dependency-free at runtime
    from crawler.contracts import CrawlConfig

__all__ = [
    "BloomFilter",
    "SeenUrls",
    "simhash",
    "hamming",
    "SimHashIndex",
]


# --------------------------------------------------------------------------
# A4 -- URL dedupe
# --------------------------------------------------------------------------

_BYTES_PER_HASH = 8
_BLAKE2B_MAX_DIGEST = 64


class BloomFilter:
    """A classic Bloom filter over a flat `bytearray` of bits.

    Sizing
    ------
    Given an expected element count `n` and a target false-positive rate `p`,
    the optimal bit-array size and hash count are::

        m = -n * ln(p) / (ln 2)^2        # bits
        k = (m / n) * ln 2               # hash functions

    `m` is the memory you are willing to spend; `k` is the number of bits each
    element sets. Both fall straight out of minimising the false-positive
    probability `(1 - e^(-k*n/m))^k`. For p = 0.01 this works out to about
    9.6 bits and 7 hashes per element -- roughly 1.2 MB per million URLs,
    versus ~100 MB for a Python `set` of URL strings.

    Error asymmetry -- THE thing to understand here
    -----------------------------------------------
    The two error directions are not symmetric, and for a crawler they are not
    even comparable in cost:

    * **False negatives are impossible.** If `add(x)` ran, every one of x's `k`
      bits is set, so `x in filter` is True forever. We can never re-crawl a
      page we already crawled because the filter "forgot" it.
    * **False positives happen at rate ~p**, and a false positive means a URL
      we have *never* seen is reported as already-seen. The crawler then
      **silently never fetches that page.** There is no error, no retry, no log
      line that says "I skipped this" -- the page simply does not exist as far
      as the dataset is concerned, and whatever subtree hangs below it is lost
      too.

    Because the damage is silent data loss rather than wasted work, the default
    error rate here is deliberately low (0.1%, not the 1-5% you often see in
    examples). Bits are cheap; an invisible hole in the crawl is not.

    Hashing
    -------
    We need `k` independent indices but calling `hashlib` `k` times per element
    would multiply the hashing cost by `k`. Instead we take ONE wide `blake2b`
    digest and slice it into `k` 8-byte chunks, each read as a big-endian
    integer and reduced mod `m`. The slices of a cryptographic digest are
    independent enough for Bloom purposes. `blake2b` caps out at a 64-byte
    digest, so for `k > 8` we extend the keystream with a handful of extra
    salted digests -- still O(1) hashing calls, not O(k).
    """

    __slots__ = ("_capacity", "_error_rate", "_m", "_k", "_bits", "_added", "_digests")

    def __init__(self, capacity: int = 1_000_000, error_rate: float = 0.001) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not 0.0 < error_rate < 1.0:
            raise ValueError("error_rate must be in (0, 1)")

        self._capacity = int(capacity)
        self._error_rate = float(error_rate)

        # m = -n ln(p) / (ln 2)^2 ;  k = (m / n) ln 2
        m = -self._capacity * math.log(self._error_rate) / (math.log(2) ** 2)
        self._m = max(8, int(math.ceil(m)))
        self._k = max(1, int(round((self._m / self._capacity) * math.log(2))))

        self._bits = bytearray((self._m + 7) // 8)
        self._added = 0
        # How many blake2b digests we must chain to produce k * 8 bytes.
        self._digests = max(1, -(-(self._k * _BYTES_PER_HASH) // _BLAKE2B_MAX_DIGEST))

    # -- geometry ---------------------------------------------------------

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def error_rate(self) -> float:
        """The *configured* target rate (see `expected_error_rate` for the rate
        implied by the actual integer m/k after rounding)."""
        return self._error_rate

    @property
    def num_bits(self) -> int:
        return self._m

    @property
    def num_hashes(self) -> int:
        return self._k

    @property
    def added(self) -> int:
        """Exact number of `add` calls that reported a new element."""
        return self._added

    def expected_error_rate(self, n: int | None = None) -> float:
        """Analytic false-positive rate at `n` elements: (1 - e^(-k n / m))^k."""
        n = self._capacity if n is None else n
        return (1.0 - math.exp(-self._k * n / self._m)) ** self._k

    # -- hashing ----------------------------------------------------------

    def _indices(self, s: str) -> list[int]:
        """The k bit positions for `s`, sliced out of one wide digest."""
        data = s.encode("utf-8", "surrogatepass")
        if self._digests == 1:
            size = min(_BLAKE2B_MAX_DIGEST, max(self._k * _BYTES_PER_HASH, 1))
            buf = hashlib.blake2b(data, digest_size=size).digest()
        else:
            chunks: list[bytes] = []
            for i in range(self._digests):
                chunks.append(
                    hashlib.blake2b(
                        data,
                        digest_size=_BLAKE2B_MAX_DIGEST,
                        salt=i.to_bytes(2, "little"),
                    ).digest()
                )
            buf = b"".join(chunks)

        m = self._m
        return [
            int.from_bytes(buf[i * _BYTES_PER_HASH : (i + 1) * _BYTES_PER_HASH], "big") % m
            for i in range(self._k)
        ]

    # -- API --------------------------------------------------------------

    def add(self, s: str) -> bool:
        """Insert `s`. Returns True if it was (probably) new, False if already
        present. The False answer inherits the filter's false-positive rate."""
        bits = self._bits
        new = False
        for idx in self._indices(s):
            byte, mask = idx >> 3, 1 << (idx & 7)
            if not bits[byte] & mask:
                bits[byte] |= mask
                new = True
        if new:
            self._added += 1
        return new

    def __contains__(self, s: object) -> bool:
        if not isinstance(s, str):
            return False
        bits = self._bits
        for idx in self._indices(s):
            if not bits[idx >> 3] & (1 << (idx & 7)):
                return False
        return True

    def update(self, items: Iterable[str]) -> int:
        """Add many; returns how many were new."""
        return sum(1 for item in items if self.add(item))

    # -- introspection ----------------------------------------------------

    def bits_set(self) -> int:
        return int.from_bytes(self._bits, "big").bit_count()

    def fill_ratio(self) -> float:
        """Fraction of the bit array that is set. Climbing past ~0.5 means the
        filter is at or over capacity and the real error rate is now worse than
        configured."""
        return self.bits_set() / self._m

    def __len__(self) -> int:
        """Approximate cardinality, estimated from the bit fill:

            n* = -(m / k) * ln(1 - X/m)        with X = bits set

        This is the Swamidass-Baldi estimator -- it inverts the expected fill
        for a given n. It is an estimate, not a counter: use `added` if you
        want the exact number of successful inserts.
        """
        x = self.bits_set()
        if x == 0:
            return 0
        if x >= self._m:  # saturated: the estimator diverges
            return self._capacity
        return int(round(-(self._m / self._k) * math.log(1.0 - x / self._m)))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"BloomFilter(capacity={self._capacity}, error_rate={self._error_rate}, "
            f"m={self._m}, k={self._k}, fill={self.fill_ratio():.3f})"
        )


_SEEN_HASH_MASK = (1 << 64) - 1


def _hash64(s: str) -> int:
    """Stable 64-bit digest of a string.

    Deliberately not `hash()`: CPython salts `hash(str)` per process, so a
    resumed crawl would compute different values for the same URL.
    """
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")


class SeenUrls:
    """The crawler's "have I enqueued this URL?" oracle.

    Hybrid on purpose. Small crawls -- which is almost every crawl anyone
    actually runs, and every crawl under test -- get **exact** answers, so a
    Bloom false positive can never silently drop a page from a 500-URL run.
    Only once the exact set passes `exact_threshold` entries (default 1M, about
    80 MB of 64-bit ints) do we start routing *new* insertions into a Bloom
    filter, which bounds memory from then on.

    The exact set is kept (not discarded) after the switch, and `__contains__`
    consults it first. That matters: the set stores 64-bit *truncated hashes*,
    not the URLs, so there is nothing to replay into the Bloom filter at
    switchover. Keeping it means everything added before the switch stays
    exactly known, and only post-switch URLs are subject to false positives.

    Storing truncated hashes rather than URL strings costs a 64-bit collision
    risk: with 1M URLs the birthday-bound collision probability is about
    3e-8 -- negligible next to the Bloom error rate it replaces.
    """

    __slots__ = ("_exact", "_threshold", "_bloom", "_bloom_capacity", "_bloom_error_rate")

    def __init__(
        self,
        *,
        exact_threshold: int = 1_000_000,
        bloom_capacity: int = 1_000_000,
        bloom_error_rate: float = 0.001,
    ) -> None:
        self._exact: set[int] = set()
        self._threshold = max(0, int(exact_threshold))
        self._bloom: BloomFilter | None = None
        self._bloom_capacity = int(bloom_capacity)
        self._bloom_error_rate = float(bloom_error_rate)

    @classmethod
    def from_config(cls, cfg: "CrawlConfig") -> "SeenUrls":
        """Build from a `CrawlConfig`.

        `CrawlConfig` has no `exact_threshold` knob, so we derive one:
        `min(1_000_000, bloom_capacity)`. The 1M cap bounds the exact set's
        memory (~80 MB of 64-bit ints) regardless of how large a Bloom filter
        was requested; capping at `bloom_capacity` too means a deliberately
        small Bloom filter still gets exercised instead of being dead config.
        Read with `getattr` so a partially-populated config object still works.
        """
        capacity = int(getattr(cfg, "bloom_capacity", 1_000_000) or 1_000_000)
        return cls(
            exact_threshold=min(1_000_000, capacity),
            bloom_capacity=capacity,
            bloom_error_rate=float(getattr(cfg, "bloom_error_rate", 0.001)),
        )

    # -- API --------------------------------------------------------------

    def add(self, url: str) -> bool:
        """Record `url`. True if newly seen, False if already seen."""
        h = _hash64(url) & _SEEN_HASH_MASK
        if h in self._exact:
            return False

        if self._bloom is not None:
            # Past the switch: the Bloom filter owns new insertions.
            return self._bloom.add(url)

        if len(self._exact) < self._threshold:
            self._exact.add(h)
            return True

        # Exactly at the threshold -- switch over. The existing exact set is
        # retained for lookups; it simply stops growing.
        self._bloom = BloomFilter(
            capacity=max(1, self._bloom_capacity),
            error_rate=self._bloom_error_rate,
        )
        return self._bloom.add(url)

    def __contains__(self, url: object) -> bool:
        if not isinstance(url, str):
            return False
        if (_hash64(url) & _SEEN_HASH_MASK) in self._exact:
            return True
        return self._bloom is not None and url in self._bloom

    def __len__(self) -> int:
        n = len(self._exact)
        if self._bloom is not None:
            n += self._bloom.added
        return n

    @property
    def exact(self) -> bool:
        """True while every answer is exact (no Bloom filter in play yet)."""
        return self._bloom is None

    @property
    def bloom(self) -> BloomFilter | None:
        return self._bloom

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        mode = "exact" if self.exact else "exact+bloom"
        return f"SeenUrls({mode}, n={len(self)})"


# --------------------------------------------------------------------------
# A5 -- near-duplicate content (Charikar SimHash)
# --------------------------------------------------------------------------

_WORD_RE = re.compile(r"[0-9a-z]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokens, punctuation stripped."""
    return _WORD_RE.findall(text.lower())


def _shingles(words: list[str], size: int) -> Counter[str]:
    """Frequency-counted `size`-word shingles (overlapping w-grams).

    Shingles rather than bare words because word *order* is most of what makes
    two pages the same page. Bag-of-words says a page and its own reversed
    paragraphs are identical; 4-word shingles do not.
    """
    if not words:
        return Counter()
    if len(words) <= size:
        return Counter([" ".join(words)])
    return Counter(" ".join(words[i : i + size]) for i in range(len(words) - size + 1))


def simhash(text: str, *, bits: int = 64, shingle_size: int = 4) -> int:
    """Charikar SimHash fingerprint of `text`.

    Unlike a cryptographic hash -- where flipping one input byte scrambles
    every output bit, by design -- SimHash is *locality sensitive*: similar
    inputs get fingerprints that are close in Hamming distance. That is the
    whole trick, and it is what lets us ask "near this?" instead of only
    "exactly this?".

    Algorithm:
      1. tokenize to lowercase words, punctuation dropped;
      2. build overlapping `shingle_size`-word shingles, counted by frequency;
      3. hash each shingle to `bits` bits (blake2b, truncated);
      4. for every bit position, accumulate +weight where that shingle's bit is
         1 and -weight where it is 0, weight being the shingle's frequency;
      5. the fingerprint bit is 1 exactly where the accumulated sum is > 0.

    Step 4/5 is a weighted majority vote per bit position, so a shingle that
    appears once can only move one vote: editing a sentence perturbs a handful
    of votes out of hundreds and usually flips no bits at all, while rewriting
    the document flips about half of them.

    Returns 0 for text with no tokens.
    """
    if bits <= 0:
        raise ValueError("bits must be positive")
    if shingle_size <= 0:
        raise ValueError("shingle_size must be positive")

    counts = _shingles(_tokenize(text), shingle_size)
    if not counts:
        return 0

    digest_size = (bits + 7) // 8
    votes = [0] * bits
    for shingle, weight in counts.items():
        h = int.from_bytes(
            hashlib.blake2b(shingle.encode("utf-8"), digest_size=digest_size).digest(), "big"
        )
        for i in range(bits):
            if (h >> i) & 1:
                votes[i] += weight
            else:
                votes[i] -= weight

    fp = 0
    for i in range(bits):
        if votes[i] > 0:
            fp |= 1 << i
    return fp


def hamming(a: int, b: int) -> int:
    """Hamming distance between two fingerprints.

    `int.bit_count()` (3.8+ as `int.bit_count`, exposed since 3.10) is a single
    C-level popcount -- vastly faster than `bin(x).count("1")`, and this runs
    once per candidate pair in the hot dedupe path.
    """
    return (a ^ b).bit_count()


class SimHashIndex:
    """Near-duplicate index over SimHash fingerprints, using banded lookup.

    Answers "have I seen a document within Hamming distance `distance` of this
    fingerprint?" without scanning every fingerprint ever stored.

    Why banding is CORRECT (pigeonhole)
    -----------------------------------
    Split each `bits`-bit fingerprint into `distance + 1` disjoint bands and
    index the fingerprint under each band's value. Now suppose two
    fingerprints are within Hamming distance d = `distance`. They differ in at
    most d bit positions. Each differing bit lives in exactly one band, so the
    differing bits can "touch" at most d of the bands. There are d + 1 bands.
    By the pigeonhole principle at least one band contains **no** differing bit
    -- i.e. the two fingerprints agree *exactly* on that band, and therefore
    collide in that band's hash table.

    So every true near-duplicate is guaranteed to show up as a candidate in at
    least one band: the banded scan has **no false negatives** relative to a
    brute-force comparison. Bands can also surface pairs that agree on a band
    but differ in more than d bits overall, so each candidate still gets a real
    `hamming` check -- the bands prune, they do not decide.

    Cost: `distance + 1` dict lookups and a handful of distance computations,
    instead of O(number of documents) comparisons. For 64-bit fingerprints at
    d = 3 that is 4 bands of 16 bits each.
    """

    __slots__ = ("_bits", "_distance", "_nbands", "_widths", "_offsets", "_masks", "_tables", "_fps")

    def __init__(self, *, bits: int = 64, distance: int = 3) -> None:
        if bits <= 0:
            raise ValueError("bits must be positive")
        if distance < 0:
            raise ValueError("distance must be >= 0")
        if distance + 1 > bits:
            raise ValueError("distance + 1 bands cannot exceed the number of bits")

        self._bits = bits
        self._distance = distance
        self._nbands = distance + 1

        # Spread `bits` across `nbands` bands as evenly as possible; the first
        # (bits % nbands) bands get one extra bit.
        base, extra = divmod(bits, self._nbands)
        self._widths = [base + (1 if i < extra else 0) for i in range(self._nbands)]
        offsets: list[int] = []
        off = 0
        for w in self._widths:
            offsets.append(off)
            off += w
        self._offsets = offsets
        self._masks = [(1 << w) - 1 for w in self._widths]

        self._tables: list[dict[int, list[str]]] = [{} for _ in range(self._nbands)]
        self._fps: dict[str, int] = {}

    # -- internals --------------------------------------------------------

    def _band_values(self, fp: int) -> list[int]:
        return [(fp >> off) & mask for off, mask in zip(self._offsets, self._masks)]

    # -- API --------------------------------------------------------------

    def find(self, fp: int) -> str | None:
        """Key of a stored fingerprint within `distance` of `fp`, else None.

        If several near-duplicates exist, which one comes back is unspecified
        (it is whichever the band scan reaches first). Callers only care
        *whether* this is a near-duplicate and of what, not that it is the
        globally closest match.
        """
        seen: set[str] = set()
        fps = self._fps
        for table, value in zip(self._tables, self._band_values(fp)):
            bucket = table.get(value)
            if not bucket:
                continue
            for key in bucket:
                if key in seen:
                    continue
                seen.add(key)
                if hamming(fps[key], fp) <= self._distance:
                    return key
        return None

    def find_all(self, fp: int) -> list[str]:
        """Every stored key within `distance` of `fp` (band-pruned, exact)."""
        seen: set[str] = set()
        out: list[str] = []
        fps = self._fps
        for table, value in zip(self._tables, self._band_values(fp)):
            for key in table.get(value, ()):
                if key in seen:
                    continue
                seen.add(key)
                if hamming(fps[key], fp) <= self._distance:
                    out.append(key)
        return out

    def add(self, key: str, fp: int) -> str | None:
        """Store `fp` under `key` unless a near-duplicate is already present.

        Returns the existing near-duplicate's key (and stores nothing) if one
        is found, else None after storing. Not storing near-duplicates keeps
        the index one entry per *distinct* document rather than one per copy,
        which is the point -- a site with 10k boilerplate pages should cost 1
        entry, not 10k.
        """
        dup = self.find(fp)
        if dup is not None:
            return dup
        if key in self._fps:  # re-adding the same key with a far-away fp
            self._remove(key)
        self._fps[key] = fp
        for table, value in zip(self._tables, self._band_values(fp)):
            table.setdefault(value, []).append(key)
        return None

    def _remove(self, key: str) -> None:
        fp = self._fps.pop(key, None)
        if fp is None:
            return
        for table, value in zip(self._tables, self._band_values(fp)):
            bucket = table.get(value)
            if bucket and key in bucket:
                bucket.remove(key)
                if not bucket:
                    del table[value]

    def brute_force_find(self, fp: int) -> str | None:
        """Linear scan equivalent of `find`, for testing the banding.

        Kept here (not in the test) so the reference implementation lives next
        to the thing it is a reference for.
        """
        for key, stored in self._fps.items():
            if hamming(stored, fp) <= self._distance:
                return key
        return None

    def __len__(self) -> int:
        return len(self._fps)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._fps

    def __iter__(self) -> Iterator[tuple[str, int]]:
        return iter(self._fps.items())

    @property
    def distance(self) -> int:
        return self._distance

    @property
    def num_bands(self) -> int:
        return self._nbands

    @property
    def band_widths(self) -> list[int]:
        return list(self._widths)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SimHashIndex(bits={self._bits}, distance={self._distance}, n={len(self._fps)})"
