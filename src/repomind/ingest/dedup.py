"""Near-duplicate detection: MinHash + LSH, verified with exact Jaccard.

Goal: flag chunks that are almost the same code (APIRouter.post/put/patch, or
docs_src tutorial001_py39.py vs tutorial001_py310.py) without deleting them.
Duplicates matter for retrieval: the top-k would otherwise be filled with five
copies of one thing, crowding out other relevant results.

How it works
------------
1. Shingling. Tokenise the chunk (identifiers, numbers, single punctuation
   chars; whitespace ignored, so re-indentation doesn't matter) and take every
   run of k=5 consecutive tokens. A chunk becomes a *set* of shingles. Two
   chunks' similarity = Jaccard(A, B) = |A ∩ B| / |A ∪ B|.
   Shingles (rather than single tokens) capture order: `a = b` vs `b = a`.

2. Comparing every pair is O(n^2) (~10k chunks -> ~50M set comparisons): too slow.
   MinHash compresses each set into 128 numbers such that the probability two
   signatures agree at a position equals their Jaccard similarity.

3. LSH (locality-sensitive hashing) finds *candidate* pairs without comparing all
   of them: cut the signature into 16 bands of 8 rows; two chunks become
   candidates if any whole band matches. With b=16, r=8 the probability of
   becoming a candidate is 1-(1-J^8)^16: ~99% at J=0.85, ~6% at J=0.5.

4. Verification. MinHash is an estimate, so each candidate pair is confirmed with
   the exact Jaccard on the real shingle sets; only pairs >= threshold count.

5. Grouping ("star" clustering). Walk chunks in canonical-priority order
   (role=source first, then path, then line). An unassigned chunk becomes a
   representative and claims its *direct* confirmed neighbours that are still
   unassigned; they get `near_duplicate_of = <representative id>` plus their
   exact similarity. We deliberately avoid transitive grouping (union-find):
   with A~B and B~C, C would point at A even if A and C are only 0.7 similar.
   Here every flagged chunk is >= threshold similar to what it points at, and
   the representatives alone cover every chunk within the threshold.

Tiny chunks (< min_shingles) are skipped: two 3-line `return {"item_id": item_id}`
functions are "similar" in a way that is noise, not signal.
"""

from __future__ import annotations

import re
import zlib
from collections import defaultdict

import numpy as np

from repomind.ingest.models import Chunk

_TOKEN = re.compile(r"[A-Za-z_]\w*|\d+|[^\s\w]")
_PRIME = np.uint64(4294967311)  # smallest prime > 2^32
_ROLE_RANK = {"source": 0, "docs": 1, "example": 2, "test": 3, "script": 4, "other": 5}


def shingles(text: str, k: int) -> np.ndarray:
    """Sorted unique 32-bit hashes of k-token shingles."""
    toks = _TOKEN.findall(text)
    if len(toks) < k:
        return np.empty(0, dtype=np.uint64)
    hashes = {zlib.crc32("\x1f".join(toks[i : i + k]).encode()) for i in range(len(toks) - k + 1)}
    return np.array(sorted(hashes), dtype=np.uint64)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / (a.size + b.size - inter)


def flag_near_duplicates(
    chunks: list[Chunk],
    *,
    threshold: float = 0.85,
    k: int = 5,
    num_perm: int = 128,
    bands: int = 16,
    min_shingles: int = 50,
    seed: int = 42,
) -> dict:
    rows = num_perm // bands
    rng = np.random.default_rng(seed)
    # Hash family h(x) = (a*x + b) mod p. With x, a, b < 2^32 the product fits in uint64.
    a = rng.integers(1, 2**32 - 1, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, 2**32 - 1, size=num_perm, dtype=np.uint64)

    sets: dict[int, np.ndarray] = {}
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for i, chunk in enumerate(chunks):
        sh = shingles(chunk.text, k)
        if sh.size < min_shingles:
            continue
        sets[i] = sh
        sig = ((sh[:, None] * a + b) % _PRIME).min(axis=0)
        for band in range(bands):
            buckets[(band, sig[band * rows : (band + 1) * rows].tobytes())].append(i)

    candidates: set[tuple[int, int]] = set()
    for members in buckets.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                candidates.add((members[x], members[y]))

    neighbours: dict[int, dict[int, float]] = defaultdict(dict)
    confirmed = 0
    for i, j in candidates:
        score = jaccard(sets[i], sets[j])
        if score >= threshold:
            confirmed += 1
            neighbours[i][j] = neighbours[j][i] = score

    def priority(i: int) -> tuple:
        return (_ROLE_RANK.get(chunks[i].role, 9), chunks[i].path, chunks[i].start_line, chunks[i].part)

    assigned: set[int] = set()
    groups = flagged = 0
    for i in sorted(neighbours, key=priority):
        if i in assigned:
            continue
        assigned.add(i)  # i is a representative
        members = [j for j in sorted(neighbours[i], key=priority) if j not in assigned]
        if members:
            groups += 1
        for j in members:
            assigned.add(j)
            chunks[j].near_duplicate_of = chunks[i].id
            chunks[j].near_duplicate_score = round(neighbours[i][j], 3)
            flagged += 1

    return {
        "eligible_chunks": len(sets),
        "candidate_pairs": len(candidates),
        "confirmed_pairs": confirmed,
        "groups": groups,
        "flagged_chunks": flagged,
    }
