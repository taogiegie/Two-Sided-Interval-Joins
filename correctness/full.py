"""Optional replay of the rounded-integer screen on the full auditory recordings."""

import argparse
import csv
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESIDENT = ROOT.parent / "resident"
sys.path.insert(0, str(RESIDENT))
from cert import Exact, diagonal, point
import prepare
import numpy as np
from numba import njit

W, K = 400, 2001


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def codes(m):
    """Integer-valued binary64 operands allow exact dot products in this range."""
    assert m.ndim == 2 and m.shape[1] == W and np.isfinite(m).all()
    exponent = np.frexp(np.abs(m).max(axis=1))[1]
    assert np.all((exponent >= 0) & (exponent < 100))
    a = np.rint(np.ldexp(m, 17 - exponent[:, None]))
    assert np.max(abs(a)) <= 2**17
    sums = a.sum(axis=1)
    energy = (W * np.einsum("ij,ij->i", a, a) - sums * sums).astype("i8")
    assert energy.min() >= W * 10000**2
    roots = np.sqrt(energy).astype("i8")
    assert np.all((roots * roots <= energy) & (energy < (roots + 1) ** 2))
    return np.ascontiguousarray(a), sums, roots


@njit
def compact(dots, g, s, r, v):
    out = []
    for j in range(len(g)):
        for k in range(len(s)):
            c = 400 * int(dots[j, k]) - int(g[j]) * int(s[k])
            if 100 * c >= 94 * r[j] * v[k]:
                out.append((j, k))
    return out


def audit_source(i, src, queries, probes, probe_codes):
    counts, seeds, hits = [], [], {}
    x = Exact(src)
    for h, (b, g, r) in enumerate(probe_codes):
        raw = np.lib.stride_tricks.sliding_window_view(src[h], W)
        count = remaining = qualified = 0
        low = 2**60
        for start in range(0, len(raw), 1152):
            d, s, v = codes(raw[start : start + 1152])
            survivors = compact(b @ d.T, g, s, r, v)
            count += len(b) * len(d)
            remaining += len(survivors)
            low = min(low, int(v.min()))
            for j, k in survivors:
                q, t = probes[j]
                if point(x, queries[q], start + k, t, h):
                    seeds.append((h, q, t, i, start + k))
                    qualified += 1
                queries[q].data.clear()
        counts.append((h, i, count, low, int(r.min()), remaining, qualified))
    for q, lag in sorted({(q, u - t) for h, q, t, f, u in seeds}):
        if 2400 - queries[q].a.shape[1] <= lag <= src.shape[1] - 2400:
            for d, h, l, u, num, den in diagonal(x, queries[q], lag):
                key = q, i, d, h, l, u
                assert key not in hits
                hits[key] = Fraction(num, den)
            queries[q].data.clear()
    return counts, seeds, hits


def flat(root, key, track):
    """Support a local mirror using underscores for directory separators."""
    if key != "s01_ex01_s01":
        return (root / f"WFDB_Files_{track}_Data_{key}.dat").read_bytes()
    path = root / (f"{track}_Data_{key}" + (".txt" if track == "Raw" else ".csv"))
    v = np.loadtxt(path, skiprows=1, usecols=(1, 2, 3, 4), delimiter=",")
    assert np.isfinite(v).all()
    return v.astype("<i4").tobytes()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("auditory", type=Path, help="Local Auditory EEG 1.0.0 root")
    cli.add_argument("--flat", action="store_true", help=flat.__doc__)
    cli.add_argument("--start", type=int, default=0, help="First source ID, inclusive")
    cli.add_argument("--stop", type=int, default=240, help="Last source ID, exclusive")
    args = cli.parse_args()
    assert 0 <= args.start < args.stop <= 240
    if args.flat:
        prepare.auditory = flat
    prepare.pair.root = args.auditory
    keys = [r["key"] for r in read(ROOT / "full_records.csv")]
    ids = {name: i for i, name in enumerate(keys)}
    assert len(keys) == len(ids) == 240
    sources, queries = [
        {r["id"][2:]: r for r in read(RESIDENT / filename) if r["id"].startswith("A_")}
        for filename in ("sources.csv", "queries.csv")
    ]
    assert ids.keys() == sources.keys() == queries.keys()
    xs, ys = {}, []
    for i, key in enumerate(keys):
        x, y = prepare.check_pair(sources[key], queries[key])
        if args.start <= i < args.stop:
            xs[i] = x
        ys.append(Exact(y))
    probes = [(j, t) for j, y in enumerate(ys) for t in range(K - 1, y.a.shape[1] - W + 1, K)]
    assert len(probes) == 2656
    probe_codes = [codes(np.array([ys[q].a[h, t : t + W] for q, t in probes])) for h in (0, 1)]
    counts = [tuple(map(int, r.values())) for r in read(ROOT / "full_counts.csv")]
    seeds = [tuple(map(int, r.values())) for r in read(ROOT / "full_seeds.csv")]
    hits = {}
    for r in read(ROOT / "full_hits.csv"):
        key = (
            ids[r["query"]],
            ids[r["source"]],
            *(int(r[k]) for k in ("lag", "triangle", "start", "end")),
        )
        assert key not in hits
        hits[key] = Fraction(int(r["num"]), int(r["den"]))
    print(f"Checking sources [{args.start}, {args.stop}) against all 240 queries", flush=True)
    for i, src in xs.items():
        c, s, z = audit_source(i, src, ys, probes, probe_codes)
        assert c == counts[2 * i : 2 * i + 2], (i, "screen counts")
        assert sorted(s) == sorted(r for r in seeds if r[3] == i), (i, "seed set")
        assert z == {k: v for k, v in hits.items() if k[1] == i}, (i, "intervals or scores")
        print(i, "seeds", len(s), "intervals", len(z), flush=True)
    print(f"Matched all counts, seeds and exact outputs for {len(xs)} source records.")


if __name__ == "__main__":
    main()
