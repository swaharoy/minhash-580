"""MinHash signatures and LSH search over word 3-shingles.

A MinHash signature summarises a set of shingles with NUM_HASHES minimum hash values.
For one random hash function, Pr[min h(A) == min h(B)] = J(A, B), so the share of equal
positions in two signatures is an unbiased estimate of their Jaccard similarity
(standard error sqrt(J(1-J)/NUM_HASHES)).

LSH search uses L hash tables. Table l is keyed by K consecutive signature values
(positions l*K .. l*K+K-1), so two items collide in one table with probability J^K and
become candidates with probability 1 - (1 - J^K)^L. Larger K means fewer candidates;
larger L means fewer missed neighbours. Candidates are re-ranked by the full estimate.

Standard library only; hashlib supplies the base hash, the MinHash logic is ours.
"""

import hashlib
import random
import re
from collections import defaultdict

NUM_HASHES = 128
SHINGLE_SIZE = 3
SEED = 580
PRIME = (1 << 61) - 1          # Mersenne prime for the universal hash family

_TOKEN = re.compile(r"[a-z0-9]+")
_DIGITS = re.compile(r"\d+")
_HEX_ID = re.compile(r"^[0-9a-f]*\d[0-9a-f]*$")


def tokens(text, mask_numbers=False):
    """Lowercase alphanumeric tokens. With mask_numbers, digit runs and hex ids become "0".

    Masking is for content reuse only ("same text up to the numbers"); task identity keeps
    digits, because E-1042 and E-1043 are different error codes.
    """
    words = _TOKEN.findall(str(text).lower())
    if mask_numbers:
        words = ["0" if _HEX_ID.match(w) else _DIGITS.sub("0", w) for w in words]
    return words


def shingles(text, k=SHINGLE_SIZE, mask_numbers=False):
    """The set of word k-shingles of text; a text shorter than k words is one shingle."""
    words = tokens(text, mask_numbers)
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    """Exact Jaccard similarity of two sets (used only to check the estimate)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class MinHasher:
    """NUM_HASHES universal hash functions h_i(x) = (a_i * x + b_i) mod PRIME, fixed by a seed."""

    def __init__(self, num_hashes=NUM_HASHES, seed=SEED):
        rng = random.Random(seed)
        self.params = [(rng.randrange(1, PRIME), rng.randrange(0, PRIME)) for _ in range(num_hashes)]

    def signature(self, shingle_set):
        """Tuple of the minimum of each hash function over the set (all PRIME when empty)."""
        if not shingle_set:
            return (PRIME,) * len(self.params)
        xs = [_base_hash(s) for s in shingle_set]
        return tuple(min((a * x + b) % PRIME for x in xs) for a, b in self.params)

    def text_signature(self, text, mask_numbers=False):
        return self.signature(shingles(text, mask_numbers=mask_numbers))


def estimate(sig_a, sig_b):
    """Estimated Jaccard similarity: the share of positions where the two signatures agree."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def _base_hash(shingle):
    """Deterministic 64-bit hash of a shingle, reduced below PRIME (never Python's hash())."""
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % PRIME


class LSHIndex:
    """LSH search: L hash tables, each keyed by K signature values (K * L <= signature length)."""

    def __init__(self, k, l, num_hashes=NUM_HASHES):
        if k < 1 or l < 1 or k * l > num_hashes:
            raise ValueError("need K, L >= 1 and K * L <= %d, got K=%d L=%d" % (num_hashes, k, l))
        self.k, self.l = k, l
        self.tables = [defaultdict(list) for _ in range(l)]
        self.signatures = {}            # key -> signature
        self.order = {}                 # key -> insertion index (deterministic tie-breaking)

    def __len__(self):
        return len(self.signatures)

    def _table_keys(self, sig):
        return [sig[i * self.k:(i + 1) * self.k] for i in range(self.l)]

    def insert(self, key, sig):
        """Preprocessing: put the item into one bucket in each of the L tables."""
        if key in self.signatures:
            raise KeyError("duplicate key %r" % (key,))
        self.signatures[key] = sig
        self.order[key] = len(self.order)
        for table, table_key in zip(self.tables, self._table_keys(sig)):
            table[table_key].append(key)

    def candidates(self, sig):
        """Query: the union of the buckets the signature falls into, in insertion order."""
        found = set()
        for table, table_key in zip(self.tables, self._table_keys(sig)):
            found.update(table.get(table_key, ()))
        return sorted(found, key=self.order.__getitem__)

    def query(self, sig, min_similarity=0.0):
        """Candidates re-ranked by estimated Jaccard: [(similarity, key)], best first, ties by insertion."""
        scored = [(estimate(sig, self.signatures[key]), key) for key in self.candidates(sig)]
        scored = [pair for pair in scored if pair[0] >= min_similarity]
        scored.sort(key=lambda pair: -pair[0])   # stable sort keeps insertion order on ties
        return scored

    def scan(self, sig, min_similarity=0.0):
        """Linear scan over every stored signature (the baseline LSH is compared against)."""
        scored = [(estimate(sig, other), key) for key, other in self.signatures.items()]
        scored = [pair for pair in scored if pair[0] >= min_similarity]
        scored.sort(key=lambda pair: -pair[0])
        return scored
