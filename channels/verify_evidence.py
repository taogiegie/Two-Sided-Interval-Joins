"""Verify the channel archive offline. Optionally repeat the CPU scan from EDFs."""
import argparse
import csv
import json
import math
import struct
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent
REC = HERE / "recorded"
TRIALS = HERE.parent / "trials"
CASES = ("paired", "unpaired", "one_edge", "three_channels", "all_channels")
SIZES = (4, 8, 16, 32, 64)
METHODS = ("allclose", "close")
N, W, K = 8591, 400, 2001
STARTS = N - W + 1
DELTA = {1: 3, 2: -4, 3: 5, 4: -6}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def key(row):
    return int(row["subject"]), row["case"], int(row["C"])


def index(records):
    result = {key(r): r for r in records}
    assert len(records) == len(result) and set(result) == set(product(DELTA, CASES, SIZES))
    return result


def answer_reader():
    # The shifted identity answers form a complete set of triples. The remaining
    # tuples are stored once at 64 channels and restricted to each prefix.
    extra = defaultdict(list)
    for row in rows(REC / "extra-answers.csv"):
        subject, tag = int(row["subject"]), row["case"]
        record = tuple(int(row[f]) for f in
                       ("lag", "i", "j", "b", "left", "right", "numerator", "denominator"))
        lag, i, j, b, left, right, p, q = record
        assert subject in DELTA and tag in CASES and 0 <= i < j < b < 64
        assert max(0, -lag) <= left and right <= N - max(0, lag) and right - left >= K + W - 1
        assert 0 < p <= q and 400 * p >= 361 * q and math.gcd(p, q) == 1
        extra[subject, tag].append(record)
    assert sum(map(len, extra.values())) == 24

    def answers(condition):
        subject, tag, c = condition
        result = [r for r in extra[subject, tag] if r[3] < c]
        if tag == "all_channels":
            d = DELTA[subject]
            result.extend((d, i, j, b, max(0, -d), N - max(0, d), 1, 1)
                          for i, j, b in combinations(range(c), 3))
        return sorted(result)

    return answers


def check_aggregates(cells):
    groups = rows(TRIALS / "channels-aggregate.csv")
    expected = set(product(SIZES, ("all", *CASES)))
    for row in groups:
        c, tag = int(row["C"]), row["case"]
        expected.remove((c, tag))
        group = [v for (_, case, size), v in cells.items() if c == size and tag in (case, "all")]
        assert int(row["cells"]) == len(group)
        assert int(row["aligned_cells"]) == sum(int(v["aligned"]) > 0 for v in group)
        for field in ("checks_all", "checks_seed", "extra", "candidates", "answers"):
            assert int(row[field]) == sum(int(v[field]) for v in group), (c, tag, field)
        saved = 1 - (int(row["checks_seed"]) + int(row["extra"])) / int(row["checks_all"])
        assert math.isclose(saved, float(row["saved_fraction"]))
        for field in ("filter_speedup", "total_speedup"):
            assert math.isclose(geometric_mean(float(v[field]) for v in group), float(row[field]))
        for method, name in zip(METHODS, ("all", "seed")):
            ms = median(float(v[method + "_filter_ns"]) / 1e6 for v in group)
            assert math.isclose(ms, float(row[name + "_filter_ms"]))
    assert not expected


def check_archive(cpu, cells, independent, answers):
    trials = defaultdict(list)
    for row in rows(TRIALS / "channels.csv"):
        trials[key(row)].append(row)
    assert trials.keys() == cells.keys()
    counts = dict.fromkeys(SIZES, 0)
    total = 0
    for condition, cell in cells.items():
        subject, tag, c = condition
        assert (int(cell["N"]), int(cell["W"]), int(cell["K"]), cell["tau"]) == (N, W, K, "19/20")
        delta = DELTA[subject] if tag in ("all_channels", "three_channels", "one_edge") else None
        assert cell["injected"] == (str(delta) if delta is not None else "")
        for field in ("hits_all", "hits_seed", "triangle_slots", "checkpoint_slots", "checks_all"):
            assert int(cell[field]) == cpu[condition][field], (condition, field)
        edges = math.comb(c, 2)
        for mode, size in (("all", edges), ("seed", edges - c * c // 4)):
            assert int(cell["edges_" + mode]) == size
            assert int(cell["checks_" + mode]) == size * 30956
        assert int(cell["checkpoint_slots"]) == 30956
        assert int(cell["valid_lags"]) == 2 * (STARTS - K) + 1
        lags = cpu[condition]["lags"]
        assert lags == independent[condition]["lags"] == json.loads(cell["lags"]), condition
        assert lags == sorted(set(lags)) and all(abs(d) <= STARTS - K for d in lags)
        assert len(lags) == int(cell["candidates"]) <= int(cell["triangle_slots"])
        assert sha256(struct.pack(f"<{len(lags)}q", *lags)).hexdigest() == cell["lag_sha"], condition
        assert int(cell["verify_windows"]) == edges * sum(STARTS - abs(d) for d in lags)
        counts[c] += len(lags)

        result = answers(condition)
        found = {r[0] for r in result}
        assert found <= set(lags) and len(found) == int(cell["answer_lags"])
        assert sum(r[:4] == (delta, 0, 1, 2) for r in result) == int(cell["aligned"])
        digest = sha256(repr(result).encode("ascii")).hexdigest()
        assert len(result) == int(cell["answers"]) and digest == cell["answer_sha"], condition
        total += len(result)
        expected = set(product(METHODS, range(1, 5)))
        for trial in trials[condition]:
            method, rep, place = trial["method"], int(trial["rep"]), int(trial["place"])
            expected.remove((method, rep))
            assert place in (1, 2) and method == METHODS[(subject + rep + place - 3) % 2]
            assert int(trial["answers"]) == len(result) and trial["answer_sha"] == digest, condition
            assert int(trial["total_ns"]) == int(trial["filter_ns"]) + int(trial["verify_ns"])
        assert not expected, condition
        for method in METHODS:
            group = [r for r in trials[condition] if r["method"] == method]
            for phase in ("filter_ns", "verify_ns", "total_ns"):
                assert median(int(r[phase]) for r in group) == float(cell[method + "_" + phase])
        for phase in ("filter", "total"):
            ratio = float(cell[f"allclose_{phase}_ns"]) / float(cell[f"close_{phase}_ns"])
            assert math.isclose(ratio, float(cell[phase + "_speedup"]))

    check_aggregates(cells)
    assert list(counts.values()) == [10, 14, 14, 26, 51] and total == 189032
    print(f"{len(cells)} conditions, {sum(counts.values())} candidate lags by channel count {counts}")
    print(f"{total} exact answer tuples checked against {sum(map(len, trials.values()))} trial digests.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf", type=Path, help="Directory of eight local EDFs for CPU replay (NumPy)")
    parser.add_argument("--answers", action="store_true", help="Also rerun the exact verifier (Numba)")
    args = parser.parse_args()
    if args.answers and args.edf is None:
        parser.error("--answers needs --edf DIRECTORY")
    cpu = index(json.loads((REC / "cpu-audit.json").read_bytes()))
    cells = index(rows(REC / "cells.csv"))
    independent = json.loads((REC / "cpu_lags.json").read_bytes())
    assert set(independent["files"]) == {f"S{s:03d}R{r:02d}.edf" for s in DELTA for r in (4, 8)}
    answers = answer_reader()
    check_archive(cpu, cells, index(independent["cells"]), answers)
    if args.edf:
        from rebuild_cpu import rebuild
        rebuild(args.edf, independent["files"], cpu, cells, answers, args.answers)
    print("Channel evidence verified.")


if __name__ == "__main__":
    main()
