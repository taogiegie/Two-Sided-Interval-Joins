"""Small finite oracles. Standard library only. No project imports, I/O or GPU."""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, inf, nextafter, isqrt

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def ceildiv(x, y):
    return -(-x // y)


def direct_cover(n, k, a, g, grid=False):
    """Each obligation is a particular (window, residue). Try every useful choice."""
    starts = range(0, n - g + 1, g if grid else 1)
    point = [
        sum(1 << (a * i + x % a) for i in range(n - k + 1) if i <= x < i + k) for x in range(n)
    ]
    packets = []
    for t in starts:
        mask = 0
        for m in point[t : t + g]:
            mask |= m
        packets.append(mask)

    @lru_cache(None)
    def solve(owed):
        if not owed:
            return 0
        first = owed & -owed
        return 1 + min((solve(owed & ~m) for m in packets if m & first), default=inf)

    optimum = solve((1 << (a * (n - k + 1))) - 1)
    solve.cache_clear()
    return optimum


def coverage():
    cases = original = gap = infeasible = wide = extra = 0
    for n in range(1, 19):
        for k in range(1, n + 1):
            for a in range(1, min(k, 9) + 1):
                z, r = divmod(k, a)
                D = z * a
                L, R = k - a, n - k
                H = R + a - r

                def points(distance):
                    q, p = divmod(max(0, distance), D)
                    return (1 + q) * a + min(a, p)

                many = direct_cover(n, k, a, 1)
                assert points(R - L) == many
                for g in range(1, n + 1):
                    opt = direct_cover(n, k, a, g)
                    low = ceildiv(many, g)
                    assert opt >= low
                    cases += 1
                    if a % g == 0:
                        assert opt == low
                        gr = direct_cover(n, k, a, g, True)
                        right = g * ceildiv(R, g)
                        left = g * (L // g)
                        if right + a <= n:
                            assert gr == points(right - left) // g
                            assert 0 <= gr - opt <= 1
                        else:
                            assert gr == inf and k < a + g - 1
                            infeasible += 1
                        if k >= a + g - 1 and n <= 14:
                            original += 1
                            gap += int(gr > opt)
                    if g >= a:
                        assert opt == ceildiv(H, (z - 1) * a + g)
                        wide += 1
                    elif z == 1:
                        assert opt == low
                    elif a % g:
                        delta = -a % g
                        assert opt * z * g >= H + delta * (H // (2 * (a + g) - 1))
                        extra += int(opt > low)
    assert (cases, original, gap, infeasible, wide, extra) == (13035, 888, 62, 252, 10005, 9)
    assert [direct_cover(15, 6, 3, g) for g in (1, 2)] == [6, 4]
    print(
        "coverage: cases/original/+1/infeasible/wide/nondivisor_gap",
        cases,
        original,
        gap,
        infeasible,
        wide,
        extra,
    )


def projection():
    # Oracle enumerates actual K-run starts, keeping the phase and lag coupled.
    total = partial = 0
    for A, G in [(1, 1), (2, 1), (2, 2), (3, 3), (4, 2)]:
        for K in range(A, min(4 * A, 9) + 1):
            h = (K - 1) // A
            shifts = [i * A for i in range(-h, h + 1) if i]
            failures = [
                tuple(s for j, s in enumerate(shifts) if m >> j & 1)
                for m in range(1 << len(shifts))
            ]
            for n, N in product(range(K, K + 5), repeat=2):
                for t, u in product(range(0, n - G + 1, G), range(0, N, A)):
                    gaps = list(range(A, min(K, t) + 1, A))
                    if t + G <= K:
                        gaps.append(t + G)
                    for g in gaps:
                        pairs = []
                        for i, j in product(range(n - K + 1), range(N - K + 1)):
                            d, r = u - j, i + u - j - t
                            if 0 <= d < min(K, g) and 0 <= r < G:
                                pairs.append((d, r))
                                for s in shifts:
                                    if 0 <= d + s < K:
                                        assert 0 <= u + s < N
                                        assert 0 <= t + s <= t + r + s < n
                                        partial += int(t + s + G > n)
                        for bad in failures:
                            live = [
                                (d, r) for d, r in pairs if all(not 0 <= d + s < K for s in bad)
                            ]
                            a = max(0, u + K - N, t + K - n)
                            b = min(K - 1, g - 1, u, t + G - 1)
                            # Out-of-order partial tests, irrelevant tests skipped.
                            for s in reversed(bad):
                                if a > b or b + s < 0 or a + s >= K:
                                    continue
                                if s < 0:
                                    b = min(b, -s - 1)
                                else:
                                    a = max(a, K - s)
                            rs = set(range(max(0, a - t), min(G - 1, n - K + b - t) + 1))
                            assert {d for d, r in live} == set(range(a, b + 1))
                            assert {r for d, r in live} == (rs if a <= b else set())
                            total += 1
    # Fixed parameter witnesses. One K-segment on each side.
    assert [d for d in range(2000) if 1920 - d == 0 and 0 <= d - 12 * 160 < 2001] == [1920]
    assert [r for r in range(80) if 80 + r + 12 * 160 < 2001] == [0]
    assert (total, partial) == (907664, 885)
    print("projection: record/gap/failure cases, partial-tail uses", total, partial)


def tree(A, K, a, b):
    """Unrestricted decision trees vs. a closed form. All bits independently settable."""
    H = (K - 1) // A
    s = 2 * H
    count = 1 << s
    both = (1 << count) - 1
    bits = [sum(1 << v for v in range(count) if v >> j & 1) for j in range(s)]
    weight = [sum(1 << v for v in range(count) if v.bit_count() == w) for w in range(s + 1)]
    reject = both
    for d in range(a, b + 1):
        hit = 0
        for j, hop in enumerate([*range(1, H + 1), *range(-1, -H - 1, -1)]):
            if 0 <= d + hop * A < K:
                hit |= bits[j]
        reject &= hit

    def splits(state):
        for mask in bits:
            yes = state & mask
            if yes and yes != state:
                yield yes, state ^ yes

    @lru_cache(None)
    def depth(state):
        if state & reject in (0, state):
            return 0
        return 1 + min(max(depth(u), depth(v)) for u, v in splits(state))

    @lru_cache(None)
    def optimal(state, budget):
        # For each total failure count maximize rejected inputs. Correctness on ALL
        # inputs is required even if the objective places zero mass on some.
        if state & reject == state:
            return tuple((state & z).bit_count() for z in weight)
        if not budget or state & reject == 0:
            return (0,) * (s + 1)
        best = [0] * (s + 1)
        for u, v in splits(state):
            x, y = optimal(u, budget - 1), optimal(v, budget - 1)
            for w in range(s + 1):
                best[w] = max(best[w], x[w] + y[w])
        return tuple(best)

    c, d = (K - 1 - b) // A, a // A
    size = K // A - c - d
    target = c + d + (size if size >= 2 else 0)
    assert depth(both) == target
    for budget in range(target + 1):
        actual = optimal(both, budget)
        for w, score in enumerate(actual):
            one = comb(s - budget, w - 1) if w else 0
            analytic = comb(s, w) - comb(s - budget, w) - max(0, budget - c - d) * one
            assert score == analytic, (A, K, a, b, budget, w, score, analytic)
    assert sum(optimal(both, target)) == reject.bit_count()
    depth.cache_clear()
    optimal.cache_clear()
    return target + 1


def decisions():
    cases = budgets = 0
    # Domains with the same relevance matrix define the same truth table.
    seen = set()
    for A in range(1, 5):
        for K in range(1, 4 * A + 1):
            for a in range(K):
                for b in range(a, K):
                    key = (
                        (K - 1) // A,
                        tuple(sorted({(d // A, (K - 1 - d) // A) for d in range(a, b + 1)})),
                    )
                    cases += 1
                    if key not in seen:
                        seen.add(key)
                        budgets += tree(A, K, a, b)
    assert (cases, len(seen), budgets) == (1320, 60, 191)
    print("decision: domains/distinct matrices/budget checks", cases, len(seen), budgets)


def bitshift():
    # All basis vectors suffice for a pure selection/permutation of bits.
    checks = 0
    for n in range(1, 98):
        for pos in range(n):
            v = 1 << pos
            words = [(v >> i) & 65535 for i in range(0, n, 16)]
            for row in range(0, n, 32):
                p = row // 16
                center = words[p] | (words[p + 1] << 16 if row + 16 < n else 0)
                mask = (1 << min(32, n - row)) - 1
                for h in range(1, 13):
                    r = center >> h
                    l = center << h
                    if row + 32 < n:
                        r |= words[p + 2] << (32 - h)
                    if row:
                        l |= words[p - 1] >> (16 - h)
                    assert r & mask == (v >> (row + h)) & mask
                    assert l & mask == ((v << h) >> row) & mask
                    checks += 2
    assert checks == 281952
    print("shift: directed basis-vector comparisons", checks)


def cuts():
    # Brute-force maximality, allowing overlapping sample supports.
    def maxima(s, W, K):
        for i in range(len(s)):
            if i and s[i - 1]:
                continue
            for j in range(i + K, len(s) + 1):
                if j < len(s) and s[j]:
                    continue
                if min(s[i:j]):
                    yield i, j + W - 1, min(s[i:j])

    count = improved = 0
    for n in range(1, 7):
        for s in product((0, 361, 400), repeat=n):
            for W, K in product((1, 2, 4), (1, 2, 3)):
                full = list(maxima(s, W, K))
                for L in range(n + W - 1):
                    for R in range(L + 1, n + W):
                        fresh = list(maxima(s[L : max(L, R - W + 1)], W, K))
                        patch = []
                        for i, j, old in full:
                            lo, hi = max(i, L), min(j, R)
                            if hi - lo >= K + W - 1:
                                score = min(s[lo : hi - W + 1])
                                assert score >= old
                                improved += int(score > old)
                                patch.append((lo - L, hi - L, score))
                        assert patch == fresh
                        count += 1
    assert (count, improved) == (274716, 9981)
    print("cuts: cases/strictly improved retained runs", count, improved)


def numeric():
    # Alternating source. Flip ten balanced signs on the query side, then cut one.
    W = 400
    x = ([1, -1] * 1201)[:2401]
    y = [-v if i < 10 else v for i, v in enumerate(x)]
    scores = []
    for i in range(2002):
        p, q = x[i : i + W], y[i : i + W]
        C = W * sum(a * b for a, b in zip(p, q)) - sum(p) * sum(q)
        E, F = W**2 - sum(p) ** 2, W**2 - sum(q) ** 2
        assert C > 0 and 400 * C * C >= 361 * E * F
        scores.append(Fraction(C * C, E * F))
    assert min(scores[1:]) > scores[0] == Fraction(361, 400)
    # An inverted window passes the squared inequality alone, never the sign.
    inv = -W * sum(v * v for v in x[:W]) + sum(x[:W]) ** 2
    assert inv < 0 and 400 * inv**2 >= 361 * W**4
    assert W * sum(1 for _ in x[:W]) - sum([1] * W) ** 2 == 0
    target = Fraction(1, 10**12)
    a = 5.0e-8
    if W * Fraction(a) ** 2 > target:
        a = nextafter(a, 0.0)
    b = nextafter(a, inf)
    assert W * Fraction(a) ** 2 < target < W * Fraction(b) ** 2
    assert (W * target).denominator % 5 == 0
    # Integer ranges under the code's explicit normalization and norm checks.
    B, U, Q = 2**19, 2048, 2**20
    assert W * 2 * B * 2**23 < 2**53
    assert 2 * (2 * B * W) ** 2 < 2**63
    assert 4 * (2 * B * W + ceildiv(4 * B * W, 2**23)) ** 2 < 2**63
    assert 2 * U**2 < 2**24
    assert 2 * (W * 2**22) ** 2 < 2**63
    assert (2 * W * 4096) ** 2 == 10737418240000
    assert 19 * Q // 20 - 2 * Q // 4096 == 995635
    # Final scalar check on the equality example after coding.
    E = F = W**2 * (1 << 17) ** 2
    C = E * 19 // 20
    assert C == isqrt(E) * isqrt(F) * 19 // 20
    assert (C // isqrt(E) + 1) * Q >= isqrt(F) * 995635
    print(
        "numeric: SSE bracket", a.hex(), b.hex(), "score before/after", min(scores), min(scores[1:])
    )


if __name__ == "__main__":
    coverage()
    projection()
    decisions()
    bitshift()
    cuts()
    numeric()
    print("PASS finite CPU checks")
