"""Check archived trials and synthetic boundary evidence. Add --cpu for a live CPU replay."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from statistics import geometric_mean, median

import cpucheck10 as cpu

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / "tables"
CPU_RESULT = HERE / "cpu-result.txt"
SET = ("group", "dataset", "W", "K", "tau")
BATCH = ("group", "dataset", "method", "rep")
Q4 = ("matched", "autumn", "400", "2001", "95")
ARCHIVE = {
    "trials": "78c6a16727fc91376103b4fffc0fc6f0f66569cc0708ec48685cbc8b7d89407e",
    "batches": "3b52f6adeb305b343116678bfbbdc21fc9641acae3d66cba7d31025f0ab86a9c",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def compare(actual, expected, detail):
    require(math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12),
            f"{detail} computed {actual}, recorded {expected}")


def table(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row, fields):
    return tuple(row[f] for f in fields)


def grouped(name, fields):
    path = HERE / (name + ".csv.gz")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE[name], path.name)
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[key(row, fields)].append(row)
    return dict(groups)


def batch_metrics(trial, ref, ledger):
    label = key(trial, BATCH)
    size = int(ref["batch"])
    n = int(ref["ny"])
    require((trial["order"], trial["batch"]) == (ref["order"], ref["batch"]), label)
    require(len(ledger) == int(ref["nbatches"]) == math.ceil(n / size), label)
    require(sum(int(b["hits"]) for b in ledger) == int(trial["hits"]), label)
    for i, batch in enumerate(ledger):
        require(int(batch["batch"]) == i and int(batch["queries"]) == min(size, n-i*size), label)
        compare(float(batch["kernel"]) + float(batch["verify"]), batch["elapsed"], (label, i))
    times = sorted(float(b["elapsed"]) for b in ledger)
    pos = 0.95 * (len(times) - 1)
    i = int(pos)
    p95 = times[i] + (pos-i) * (times[math.ceil(pos)] - times[i])
    service = float(trial["total"]) - float(trial["prep"])
    compare(p95, trial["p95"], (label, "p95"))
    compare(service, trial["service"], (label, "service"))
    trial.update(p95=p95, service=service)
    for field in ("kernel", "verify", "probes"):
        trial[field] = sum(float(b[field]) for b in ledger)


def check_trial(trial, ref, pins, ledgers):
    label = key(trial, SET + ("method", "rep"))
    shape = [int(trial[f]) for f in ("nx", "ny", "N", "M")]
    require(shape + [trial["x"], trial["y"]] == pins[trial["dataset"]], label)
    require(trial["digest"] == ref["digest"] and trial["hits"] == ref["hits"], label)
    require(float(trial["total"]) > 0, label)
    if trial["group"] == "matched":
        require(trial["threads"] == ref["threads"], label)
    else:
        require(shape == [int(ref[f]) for f in ("nx", "ny", "N", "M")], label)
    if ref.get("batch"):
        batch_metrics(trial, ref, ledgers.pop(key(trial, BATCH)))
    else:
        if trial["setup"]:
            compare(float(trial["setup"]) + float(trial["kernel"]), trial["candidate"], label)
        compare(float(trial["candidate"]) + float(trial["verify"]), trial["total"], label)
        require(int(trial["probes"]) >= int(trial["passing"]), label)
        if "lags" in ref:
            require(trial["lags"] == ref["lags"], label)


def aggregate(rows, ref, method, pins, ledgers):
    label = key(rows[0], SET) + (method,)
    require([int(r["rep"]) for r in rows] == list(range(int(ref.get("reps", 3)) + 1)), label)
    for trial in rows:
        check_trial(trial, ref, pins, ledgers)
    fields = ["total", "verify", "probes"]
    if "threads" in ref:
        fields += ["candidate", "passing"]
        prefix = ""
    else:
        fields += ["kernel"]
        fields += ["prep", "service", "p95"] if ref["batch"] else ["setup", "passing", "fallback"]
        prefix = method + "_"
    values = {f: median(float(r[f]) for r in rows[1:]) for f in fields}
    totals = [float(r["total"]) for r in rows[1:]]
    values.update(min=min(totals), max=max(totals))
    for field, value in values.items():
        compare(value, ref[prefix + field], (label, field))
    return values


def rotation(rows, reps):
    methods = [r["method"] for r in rows if r["rep"] == "0"]
    require(len(set(methods)) == len(methods) > 0, "warm-up methods")
    expected = []
    for rep in range(reps + 1):
        start = rep % len(methods)
        expected.extend((m, str(rep)) for m in methods[start:] + methods[:start])
    require([(r["method"], r["rep"]) for r in rows] == expected, key(rows[0], SET))
    return methods


def trials():
    logs = grouped("trials", SET)
    ledgers = grouped("batches", BATCH)
    pins = json.loads((HERE.parent / "input.json").read_text(encoding="utf8"))
    q4 = logs.pop(Q4)
    total = sum(map(len, logs.values()))
    warm = sum(r["rep"] == "0" for rows in logs.values() for r in rows)
    batches = sum(len(rows) for k, rows in ledgers.items() if k[-1] != "0")
    require((len(logs), warm, total-warm, batches) == (311, 1501, 4633, 7432), "coverage")
    signatures = {}
    results = defaultdict(list)
    cells = 0
    for ref in table("transfer"):
        label = key(ref, SET)
        rows = logs.pop(label)
        output = ref["digest"], ref["hits"]
        require(signatures.setdefault(label[1:], output) == output, label)
        pairs = int(ref["nx"]) * int(ref["ny"])
        span = int(ref["W"]) + int(ref["K"]) - 1
        lags = pairs * (int(ref["N"]) + int(ref["M"]) - 2*span + 1)
        require((pairs, lags) == (int(ref["pairs"]), int(ref["lags"])), label)
        methods = rotation(rows, int(ref["reps"]))
        stats = {}
        for method in methods:
            runs = [r for r in rows if r["method"] == method]
            stats[method] = aggregate(runs, ref, method, pins, ledgers)
            cells += len(stats[method])
        require({m + "_" + f for m in stats for f in stats[m]} ==
                {f for f, v in ref.items() if "_" in f and v}, label)
        results[ref["group"]].append((ref, stats))
    require(not logs and not ledgers and cells == 13509, "transfer coverage")
    print(f"PASS 311 settings, {warm} warm-ups, {total-warm} timed runs, {batches} timed batches, {cells} fields")

    matched = {r["method"]: r for r in table("matched")}
    require(len(q4) == 36 and len(matched) == 9 and set(matched) == {r["method"] for r in q4}, "Q4")
    rotation([r for r in q4 if r["threads"] == "GPU"], 3)
    for method, ref in matched.items():
        require((ref["digest"], ref["hits"]) == signatures[Q4[1:]], method)
        aggregate([r for r in q4 if r["method"] == method], ref, method, pins, ledgers)
    print("PASS matched Q4, 9 warm-ups, 27 timed runs, 63 fields")
    return results


def subset(name, ref, base, ours):
    if name == "all":
        return True
    if name == "positive":
        return int(ref["hits"]) > 0
    if name == "unchanged":
        return base["probes"] == ours["probes"]
    if name == "reduced":
        return base["probes"] > ours["probes"]
    field, value = name.split("=")
    return ref["dataset"] != value if field == "exclude" else ref[field] == value


def comparisons(results, name, count):
    checks = table(name)
    seen = set()
    for row in checks:
        base = row.get("against", row.get("base"))
        ours = row["ours"]
        metric = row.get("metric", "total")
        label = row["group"], row["subset"], base, ours, metric
        seen.add(label)
        selected = [(ref, s[base], s[ours]) for ref, s in results[row["group"]]
                    if subset(row["subset"], ref, s[base], s[ours])]
        ratios = [a[metric]/b[metric] for _, a, b in selected]
        values = dict(n=len(ratios), wins=sum(r > 1 for r in ratios),
                      gm=geometric_mean(ratios), worst=min(ratios), best=max(ratios))
        if "metric" in row:
            values.update(gt110=sum(r > 1.1 for r in ratios), median=median(ratios),
                          hits=sum(int(ref["hits"]) for ref, _, _ in selected),
                          lags=sum(int(ref["lags"]) for ref, _, _ in selected))
        else:
            for field in ("gm", "worst", "best"):
                values[field] = round(values[field], 6)
            values.update(strict_wins=sum(a["min"] > b["max"] for _, a, b in selected),
                          strict_losses=sum(b["min"] > a["max"] for _, a, b in selected),
                          base_probes=sum(int(a["probes"]) for _, a, _ in selected),
                          our_probes=sum(int(b["probes"]) for _, _, b in selected))
        for field, value in values.items():
            compare(value, row[field], (label, field))
    require(len(seen) == len(checks) == count, name)
    print(f"PASS {count} comparisons in {name}.csv")


def cpu_evidence(replay):
    text = CPU_RESULT.read_text(encoding="ascii")
    require(hashlib.sha256(text.encode()).hexdigest() ==
            "c10917f4481768a653946c718be05c0fe5ad563e0d92887c195d072aa6a4fa2a", CPU_RESULT.name)
    archived = text.splitlines()
    stream = io.StringIO()
    with redirect_stdout(stream):
        cpu.scalar()
    require(stream.getvalue().splitlines() == archived[:5], "scalar checks")
    require(len(archived) == 11 and archived[5].startswith("NumPy "), "CPU report")
    pattern = (r"PASS W=(\d+) rows=(\d+) windows=(\d+) low_energy=(\d+) valid_energy=(\d+) "
               r"threshold_ties=(\d+) nontrivial_gap=(\d+) solver_trials=11")
    counts = Counter()
    for w, line in zip(cpu.WINS, archived[6:10]):
        source = (HERE.parent / f"verify{w}.py").read_text(encoding="utf8").strip()
        require(hashlib.sha256(source.encode()).hexdigest() == cpu.CODE[w], f"verify{w}.py")
        match = re.fullmatch(pattern, line)
        require(match, line)
        width, cases, windows, low, valid, ties, gap = map(int, match.groups())
        require(width == w and cases == 40 and windows == cases * 515 == low + valid, line)
        # Regenerate every exact equality in the three periodic constructions using integers.
        for t, tail in [(90, [43, 7, 1, 1]), (95, [31, 3, 2, 1]), (99, [14, 1, 1, 1])]:
            x = [1, -1] + [0]*(w-2)
            y = [s for v in [t] + tail for s in (v, -v)] + [0]*(w-10)
            a, b = ([v[i % w] for i in range(w+514)] for v in (x, y))
            equal = sum(ok and c > 0 and 10000*c*c == t*t*d for ok, c, d in cpu.exact(a, b, w))
            require(equal == 515, (w, t))
        require(ties == 3 * 515, line)
        counts.update(low=low, valid=valid, ties=ties, gap=gap)
    total = [counts[k] for k in ("low", "valid", "ties", "gap")]
    require(archived[-1] == "TOTAL low, valid, ties, tightened " + " ".join(map(str, total)), total)
    print(f"PASS CPU archive, {total[0]+total[1]} windows, {total[2]} exact ties regenerated")
    if replay:
        output = subprocess.check_output([sys.executable, "-B", str(HERE / "cpucheck10.py")], text=True)
        lines = output.splitlines()
        require(lines[:5] + lines[6:] == archived[:5] + archived[6:], "CPU replay mismatch")
        print("PASS full CPU replay,", lines[5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="also run the four verifiers with NumPy and Numba")
    args = parser.parse_args()
    data = trials()
    comparisons(data, "transfer-summary", 126)
    comparisons(data, "transfer-pairs", 142)
    cpu_evidence(args.cpu)
