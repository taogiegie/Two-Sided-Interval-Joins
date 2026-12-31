"""Independent integer all-lag oracle for the 188 small cases in Section 7.3."""

from fractions import Fraction
import numpy as np
from itertools import accumulate

EDGES = ((0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3))


def contrast(a):
    return np.array([a[i] - a[j] for i, j in EDGES])


def integer(row):
    a = [float(v).as_integer_ratio() for v in row]
    den = max(d for n, d in a)
    return [n * (den // d) for n, d in a], den


def scan(x):
    a = [0] + list(accumulate(x))
    return [v - u for u, v in zip(a, a[400:])]


def prepare(z):
    out = []
    for row in z:
        a, den = integer(row)
        mass = scan(a)
        square = scan([x * x for x in a])
        norm = [(400 * c - b * b) for b, c in zip(mass, square)]
        out.append((a, mass, norm, 400 * den * den))
    return out


def oracle(x, y):
    src = prepare(x)
    qry = prepare(y)
    n = x.shape[1]
    m = y.shape[1]
    out = {}
    visits = 0
    if min(n, m) < 2400:
        return out, 0
    for d in range(2400 - m, n - 2399):
        u = max(d, 0)
        t = u - d
        sz = min(n - u, m - t)
        arr = []
        for (a, s, e, f), (b, r, v, w) in zip(src, qry):
            c = scan([i * j for i, j in zip(a[u : u + sz], b[t : t + sz])])
            z = []
            for p, k, l, g, h in zip(c, s[u:], r[t:], e[u:], v[t:]):
                det = 400 * p - k * l
                top = det * det
                bot = g * h
                if g * 10**12 > f and h * 10**12 > w and det > 0 and top * 400 >= 361 * bot:
                    z.append((top, bot))
                else:
                    z.append(None)
            arr.append(z)
            visits += len(z)
        for gid, group in enumerate(((0, 2, 4), (0, 3, 5), (1, 2, 3), (1, 4, 5))):
            cur = 0
            num = den = 1
            for j, scores in enumerate(zip(*(arr[k] + [None] for k in group))):
                if None in scores:
                    if j - cur >= 2001:
                        out[d, gid, t + cur, t + j + 399] = (num, den)
                    cur = j + 1
                    num = den = 1
                else:
                    for p, q in scores:
                        if p * den < q * num:
                            num, den = p, q
    return out, visits


def generate():
    scale = np.arange(4, dtype="d")[:, None]
    for t in [0.0, -(2.0**-38), 2.0**-38]:
        a = np.tile([20.0, -20.0] + [0.0] * 8, 240)
        b = np.tile([19.0 + t, -19.0 - t, 6.0, -6.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], 240)
        yield "boundary" + ("0" if not t else ("-" if t < 0 else "+")), scale * a, scale * b
    for d in [-5, 0, 5]:
        x = scale * np.tile([1.0, -1.0], 1200) * (5.0e-8 + d * np.spacing(5.0e-8))
        yield "energy" + str(d), x, x
    for seed in range(1008, 1016):
        rng = np.random.default_rng(seed)
        n = 2400 + seed % 3
        a = rng.normal(size=(4, n))
        for z in (1.0e4, 1.0e6, 1.0e8, 1.0e10, 1.0e12):
            x = a + z * scale
            yield f"dc{z:g}.{seed}", x, x
        for z in (1.0e6, 1.0e10, 1.0e12):
            x = a.copy()
            x[:, n // 2 :] += scale * z
            yield f"step{z:g}.{seed}", x, x
        yield f"flat.{seed}", np.zeros_like(a), np.zeros_like(a)
        yield f"bad1.{seed}", a, np.vstack([rng.normal(size=(1, n)), a[1:]])
        yield f"bad2.{seed}", a, np.vstack([rng.normal(size=(2, n)), a[2:]])
        yield f"noise.{seed}", a, a + 0.3 * rng.normal(size=a.shape)
        yield f"noise2.{seed}", a, a + 0.03 * rng.normal(size=a.shape)
        yield f"shift.{seed}", np.pad(a, ((0, 0), (seed % 6, 0))), np.pad(a, ((0, 0), (0, 1)))
        yield f"inv.{seed}", a, -a
        yield f"short.{seed}", a[:, :2399], a
        yield f"huge.{seed}", a * 1e220, a * 1e220
        yield f"tiny.{seed}", a * 1e-308, a * 1e-308
        h = np.tile([1.0, -1.0], 1201)
        yield f"extreme.{seed}", scale * h * 4e307, scale * h * 4e307
    # Additional nonzero residues and a partial final packet. Narrow feasible offset count.
    for shift in (24, 25, 124, 125, 326):
        a = np.random.default_rng(570 + shift).integers(-500, 500, (4, 2400)).astype("d")
        yield f"lag{shift}", np.pad(a, ((0, 0), (shift, 0))), a


def groups():
    for name, a, b in generate():
        yield name, [contrast(a)], [contrast(b)]
    for i in (1, 2, 4, 8, 16, 32):
        x = np.random.default_rng(888).normal(size=(4, 2401))
        yield "copy" + str(i), [contrast(x)] * i, [contrast(x)] * i
    rng = np.random.default_rng(19070)
    for i in range(10):
        a = rng.normal(size=(4, 2400 + i % 4))
        v = [
            a,
            a + 1e-11 * rng.standard_normal(a.shape),
            -a,
            np.zeros_like(a),
            rng.standard_normal(a.shape),
        ]
        b = a.copy()
        b[i % 4] = 0
        z = [a, b, np.roll(a, i % 3, 1), -a]
        yield "mixed" + str(i), list(map(contrast, v)), list(map(contrast, z))
    for i in [79, 80, 81, 159, 160, 161, 319, 320, 321]:
        a = rng.normal(size=(4, 2400))
        yield "reverse" + str(i), [contrast(a)], [contrast(np.pad(a, ((0, 0), (i, 0))))]


def ref(arg):
    name, xs, ys = arg
    a = {}
    wc = 0
    lags = 0
    for f, x in enumerate(xs):
        for j, y in enumerate(ys):
            z, w = oracle(x, y)
            for k, v in z.items():
                a[(j, f) + k] = Fraction(*v)
            wc += w
            if min(x.shape[1], y.shape[1]) >= 2400:
                lags += x.shape[1] + y.shape[1] - 4799
    return name, a, wc, lags


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    from verify import check_small, dimensions

    ref_cases, targets = check_small()
    seen = set()
    for name, xs, ys in groups():
        assert name in ref_cases and name not in seen, name
        seen.add(name)
        n, m, x, y = dimensions(name)
        assert len(xs) == n and all(z.shape == (6, x) for z in xs), name
        assert len(ys) == m and all(z.shape == (6, y) for z in ys), name
        _, answers, windows, lags = ref((name, xs, ys))
        assert (int(min(x, y) >= 2400), lags, windows, len(answers)) == ref_cases[name], name
        assert answers == targets[name], (name, "interval keys or exact scores differ")
        if len(seen) % 20 == 0:
            print("Matched", len(seen), "cases", flush=True)
    assert seen == ref_cases.keys()
    print("Matched all 188 reference cases including 6,180 interval keys and exact scores.")


if __name__ == "__main__":
    main()
