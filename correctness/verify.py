"""Reconcile the Section 7.3 records and rerun the finite enumerations offline."""

import csv
import hashlib
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = {
    ("f6/branch.so", "branch"),
    ("g7/team16.so", "branch"),
    ("g7/team16.so", "prob_512_500"),
    ("g7/team16.so", "few"),
}
REF_CASES = "64d5088c2ef997071549ce8c487f40363d20147f0407e342d50451eb96c198ab"
REF_SEEDS = "f4e8c086613474ac9b7701fe18d79def60c20bb6a414bd2a6abd5d5abe0177d5"
REF_HITS = "9da53eeb57500d425369804e34cc7607d75e77f7e771c204402a490072d6c470"


def digest(value):
    return hashlib.sha256(repr(value).encode("utf8")).hexdigest()


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ints(row, fields):
    return tuple(int(row[k]) for k in fields.split())


def interval(row, src_length, qry_length):
    lag, tri, start, end, num, den = ints(row, "lag triangle start end num den")
    assert 0 <= tri < 4 and 0 <= start <= end - 2400 and end <= qry_length, row
    assert 0 <= start + lag and end + lag <= src_length, row
    assert 0 < 361 * den <= 400 * num <= 400 * den, row
    return (lag, tri, start, end), Fraction(num, den)


def dimensions(name):
    """Number of sources, queries, samples per source and samples per query."""
    if name.startswith("copy"):
        n = int(name[4:])
        return n, n, 2401, 2401
    if name.startswith("mixed"):
        n = 2400 + int(name[5:]) % 4
        return 5, 4, n, n
    if name.startswith("reverse"):
        return 1, 1, 2400, 2400 + int(name[7:])
    if name.startswith("lag"):
        return 1, 1, 2400 + int(name[3:]), 2400
    if "." not in name:
        return 1, 1, 2400, 2400
    seed = int(name.rsplit(".", 1)[1])
    n = 2400 + seed % 3
    if name.startswith("short."):
        return 1, 1, 2399, n
    if name.startswith("shift."):
        return 1, 1, n + seed % 6, n + 1
    if name.startswith("extreme."):
        return 1, 1, 2402, 2402
    return 1, 1, n, n


def check_small():
    history = read("oracle7.csv")
    assert len(history) == 752
    assert (
        digest([tuple(r.values()) for r in history])
        == "a3be53a36d8ff1c49c82efdef598008fb9f1bb51601a9f0b9ce6cd55453a041b"
    )
    by_case = defaultdict(dict)
    for r in history:
        name, mode = r["name"], (r["lib"], r["plan"])
        assert mode in MODES and mode not in by_case[name], (name, mode)
        assert r["equal"] == "1" and r["answers"] == r["expected"], (name, mode)
        by_case[name][mode] = ints(
            r, "sources queries kernel lags edge_windows pre post probes expected"
        )
    assert len(by_case) == 188
    ref = {}
    for name, modes in by_case.items():
        assert modes.keys() == MODES and len(set(modes.values())) == 1, name
        nf, nq, launch, lags, windows, pre, post, probes, expected = next(iter(modes.values()))
        n, m, x, y = dimensions(name)
        assert (nf, nq, launch) == (n, m, int(min(x, y) >= 2400)), name
        feasible = range(2400 - y, x - 2399) if launch else range(0)
        assert lags == len(feasible) * n * m, name
        # A lag with D overlapping samples has D-399 window starts on each edge.
        starts = sum(min(x - max(d, 0), y + min(d, 0)) - 399 for d in feasible)
        assert windows == 6 * n * m * starts, name
        assert pre >= post >= 0 and 0 <= probes <= 80 * post, name
        if not launch:
            assert pre == post == probes == expected == 0, name
        ref[name] = launch, lags, windows, expected
    assert digest(sorted(ref.items())) == REF_CASES
    assert tuple(map(sum, zip(*ref.values()))) == (180, 7577, 90982704, 6180)
    rows = read("small_hits.csv")
    assert len(rows) == 6180
    assert (
        digest([tuple(r.values()) for r in rows])
        == "c560ccc2f5478977ffde716e57e7900b04d5a1e0d2070807f9e596ce7b259cbb"
    )
    answers = {name: {} for name in ref}
    for r in rows:
        name = r["name"]
        n, m, x, y = dimensions(name)
        q, f = ints(r, "q f")
        assert 0 <= q < m and 0 <= f < n, r
        key, score = interval(r, x, y)
        key = (q, f) + key
        assert key not in answers[name], r
        answers[name][key] = score
    assert all(len(answers[k]) == v[3] for k, v in ref.items())
    assert set(answers["boundary0"].values()) == {Fraction(361, 400)}
    assert not answers["boundary-"] and len(answers["boundary+"]) == 4
    print(
        "188 cases x 4 plans, 7,577 diagonals, 90,982,704 edge windows, 6,180 answers per plan.",
        flush=True,
    )
    return ref, answers


def check_full():
    records = read("full_records.csv")
    assert [int(r["id"]) for r in records] == list(range(240))
    assert (
        digest([tuple(r.values()) for r in records])
        == "8a658b51b2f1ba8af1c769c0598d1d98c32a80d789d8f71de116a426eb8ccd7a"
    )
    keys = [r["key"] for r in records]
    assert keys == sorted(set(keys), key=lambda s: (s[4:], s[:3]))
    ids = {name: i for i, name in enumerate(keys)}
    xs = [int(r["source_samples"]) for r in records]
    ys = [int(r["query_samples"]) for r in records]
    probes = sum((n - 399) // 2001 for n in ys)
    assert probes == 2656 and sum(n - 399 for n in xs) == 8283739
    seeds = [ints(r, "edge q t f u") for r in read("full_seeds.csv")]
    seed_set = set(seeds)
    assert len(seeds) == len(seed_set) == 5834 and digest(sorted(seeds)) == REF_SEEDS
    for h, q, t, f, u in seeds:
        assert h in (0, 1) and 0 <= q < 240 and 0 <= f < 240
        assert 0 <= u <= xs[f] - 400 and 0 <= t <= ys[q] - 400 and (t + 1) % 2001 == 0
    lags = {(q, f, u - t) for h, q, t, f, u in seeds}
    assert len(lags) == 482 and all(2400 - ys[q] <= d <= xs[f] - 2400 for q, f, d in lags)
    tally = Counter((f, h) for h, q, t, f, u in seeds)
    counts = [
        ints(r, "edge file positions min_source_floor min_query_floor remaining qualified")
        for r in read("full_counts.csv")
    ]
    assert [(f, h) for h, f, *_ in counts] == [(f, h) for f in range(240) for h in (0, 1)]
    for h, f, positions, s, q, remaining, qualified in counts:
        assert positions == (xs[f] - 399) * probes
        assert positions >= remaining >= qualified == tally[f, h]
        assert s >= 200000 and q == (4112732, 3710089)[h]
    assert digest(counts) == "6859db1cd167c9a65ce5433b3293d31b37a432cb93854016363baef28fd87154"
    assert tuple(sum(row[i] for row in counts) for i in (2, 5, 6)) == (44003221568, 6654, 5834)
    # Bounds on the dot products, integer comparisons and two normalized-vector errors.
    assert 400 * 2**34 < 2**53 and 200 * (400 * 2**17) ** 2 < 2**63
    err = Fraction(2 * 20, 2 * 10000)
    assert err == Fraction(2, 1000) and Fraction(19, 20) - 2 * err > Fraction(94, 100)
    hits = {}
    for row in read("full_hits.csv"):
        q, f = ids[row["query"]], ids[row["source"]]
        (lag, tri, start, end), score = interval(row, xs[f], ys[q])
        assert (q, f, lag) in lags
        # Every passing window on the probe grid has a witness on its triangle's sampled edge.
        grid = range((start // 2001 + 1) * 2001 - 1, end - 399, 2001)
        assert grid and all((tri // 2, q, t, f, t + lag) in seed_set for t in grid), row
        key = keys[q], keys[f], lag, tri, start, end
        assert key not in hits, key
        hits[key] = score
    assert len(hits) == 986 and len({k[0] for k in hits}) == 240
    assert sum(k[0] != k[1] for k in hits) == 16
    value = digest(sorted((k, v.numerator, v.denominator) for k, v in hits.items()))
    assert value == REF_HITS
    print("44,003,221,568 positions, 6,654 retained, 5,834 seeds, 482 diagonals, 986 answers.")
    print("Full-record answer SHA-256", value, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check_small()
    check_full()
    for script in ("spacing.py", "finite.py"):
        subprocess.run([sys.executable, "-B", str(ROOT / script)], check=True)
    print("Section 7.3 oracle and enumeration checks passed.")
