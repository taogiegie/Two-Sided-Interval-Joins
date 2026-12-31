"""Independent finite checks for the fixed-offset lemma. No performance data."""

from itertools import combinations
from math import ceil
import json

if not __debug__:
    raise RuntimeError("Enable assertions")


def layout(K, m):
    return {(-((j * K) // m)) % K for j in range(m)}


def gap(A, K):
    a = sorted(A)
    return max(j - i for i, j in zip(a, a[1:] + [a[0] + K]))


def worst(A, K):
    # Use a full slab ending at K. Take every rotation of a linear length-K run.
    worst = 0
    for i in range(1, K + 1):
        seen = sorted(x for x in range(i, i + K) if x % K in A)
        seq = [i - 1] + seen + [i + K]
        worst = max(worst, max(v - u - 1 for u, v in zip(seq, seq[1:])))
    return worst


def dyadic(k):
    return [
        (2 * (j - (1 << d)) + 1) * k // (2 << d) for j in range(1, 8) for d in [j.bit_length() - 1]
    ]


def test(k, p, q, w, bad):
    # Check the live-bound skipping condition with clipped slabs.
    L, U = p, q
    reads = set()
    for a in (w, q, p + k - 1):
        reads.add(a)
        if a in bad:
            return
    for h in dyadic(k):
        r = q - h
        if r >= L:
            reads.add(r)
            if r in bad:
                L = r + 1
        if r < U:
            reads.add(r + k)
            if r + k in bad:
                U = r
        if L > U:
            return
    for i in range(L, U + 1):
        expected = {i + ((q - h - i) % k) for h in [0] + dyadic(k)}
        assert expected <= reads and not expected & bad
        assert gap({j % k for j in expected}, k) == ceil(k / 8)


tried = 0
clips = 0
for k in range(1, 16):
    for m in range(1, k + 1):
        target = ceil(k / m) - 1
        assert worst(layout(k, m), k) == target
        best = k
        for offsets in combinations(range(1, k), m - 1):
            a = {0, *offsets}
            v = worst(a, k)
            tried += 1
            assert v == gap(a, k) - 1
            best = min(best, v)
        assert best == target
for k in range(8, 3002):
    assert set(dyadic(k)) == {(i * k) // 8 for i in range(1, 8)}
    assert gap(layout(k, 8), k) == ceil(k / 8)
for k in range(8, 25):
    q = k
    for p in range(1, q + 1):
        for w in {q, p + k - 1, (p + k - 1 + q) // 2}:
            positions = sorted(
                {j for h in dyadic(k) for j in [q - h, q - h + k] if p <= j <= q + k - 1}
                | {w, q, p + k - 1}
            )
            for m in (0, 1, 2):
                for fail in combinations(positions, m):
                    test(k, p, q, w, set(fail))
                    clips += 1
assert (tried, clips) == (32767, 63811)
result = dict(
    full_slab_offset_sets=tried,
    clipped_instances=clips,
    dyadic_K=[8, 3001],
    max_unprobed_by_k={k: ceil(k / 8) - 1 for k in (501, 1001, 2001, 3001)},
)
print(json.dumps(result))
