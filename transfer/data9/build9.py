"""Rebuild A9 fixed workloads. Python 3.10+, standard library + NumPy only."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
T, D, W = 4096, 300, 400
SPAN = T + D
EDGES = ((0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3))
ETT_FIELDS = "HUFL HULL MUFL MULL".split()
BJ_FIELDS = "TEMP PRES DEWP WSPM".split()
ASSETS = "BTC ETH LTC XRP BNB ADA SOL DOGE".split()
SOURCES = json.loads((ROOT / "sources9.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((ROOT / "expected9.json").read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save_json(filename, values):
    (ROOT / filename).write_bytes((json.dumps(values, indent=2, sort_keys=True) + "\n").encode())


def fetch(filename):
    info = SOURCES[filename]
    path = ROOT / filename
    def valid(b):
        return len(b) == info["bytes"] and sha(b) == info["sha256"]
    if path.exists():
        check(valid(path.read_bytes()), f"Remove or replace corrupt local file {filename}")
        return
    for _ in range(3):
        for url in info["urls"]:
            try:
                with urllib.request.urlopen(url, timeout=120) as stream:
                    b = stream.read(info["bytes"] + 1)
                check(valid(b), f"Wrong size or digest: {url}")
                path.write_bytes(b)
                return
            except Exception as e:
                print(f"{filename}: {e}", flush=True)
    raise OSError(f"All downloads failed for {filename}")


def load_sources(domain, offline):
    files = [k for k, v in SOURCES.items() if v["domain"] == domain]
    if offline:
        check(all((ROOT / f).is_file() for f in files), f"Cache missing files for {domain}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))


def diff(a):
    return np.stack([a[:, i] - a[:, j] for i, j in EDGES])


def flat_windows(a):
    changes = (a[..., 1:] != a[..., :-1]).astype(np.int32)
    c = np.cumsum(np.pad(changes, ((0, 0), (0, 0), (1, 0))), axis=-1)
    return int(np.sum(c[..., W-1:] == c[..., :1-W]))


def emit(name, series):
    # A tuple identifies one paired set of four channels on a single time grid.
    rows, X, Y = [], [], []
    for group, (left, right, cols, t, a, b) in enumerate(series):
        check(a.shape == b.shape == (len(t), 4), name)
        valid = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        limits = np.flatnonzero(np.r_[True, ~valid, True])
        block = 0
        for first, stop in zip(limits[:-1], limits[1:]):
            # Missing sample i gives sentinel i+1. The next run starts at i+1.
            for s in range(first, stop-SPAN, SPAN):
                u, v = (0, D) if (block + group) % 2 == 0 else (D, 0)
                x, y = a[s+u:s+u+T], b[s+v:s+v+T]
                check(np.all(np.ptp(x, axis=0) > 0) and np.all(np.ptp(y, axis=0) > 0),
                      f"Constant input channel in {name}")
                x0, y0 = x[v:T-u], y[u:T-v]
                check(x0.shape == y0.shape == (T-D, 4) and
                      np.array_equal(t[s+u:s+u+T][v:T-u], t[s+v:s+v+T][u:T-v]), "Misaligned pair")
                rows.append(dict(query=len(Y), source=len(X), left=left, right=right,
                                 fields=" ".join(cols), group=group, block=block, start=int(s),
                                 x_start=str(t[s+u]), y_start=str(t[s+v]), lag=v-u,
                                 changed=int(np.count_nonzero(x0 != y0)), cells=int(x0.size),
                                 min_channel_sd=float(min(x.std(0).min(), y.std(0).min()))))
                X.append(diff(x))
                Y.append(diff(y))
                block += 1
    check(bool(rows), f"No complete blocks for {name}")
    x, y = (np.ascontiguousarray(items, dtype="<f8") for items in (X, Y))
    n = len(rows)
    ids = np.arange(n, dtype="<i8")
    lag = np.array([r["lag"] for r in rows], dtype="<i8")
    check(x.shape == y.shape == (n, 6, T), "Bad shape")
    check(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite edge")
    check(np.all(np.ptp(x, axis=2) > 0) and np.all(np.ptp(y, axis=2) > 0), "Constant edge")
    check(set(lag) == {-D, D}, "Both offset signs required")
    path = ROOT / (name + ".npz")
    arrays = dict(X=x, Y=y, id=ids, lag=lag)
    hashes = {k: sha(v.tobytes()) for k, v in arrays.items()}
    check(hashes == EXPECTED[name], f"Unexpected array digest for {name}: {hashes}")
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as z:
        for key, arr in arrays.items():
            check(z[key].dtype == arr.dtype and np.array_equal(z[key], arr), key)
    with (ROOT / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stats = dict(shape=list(x.shape), pairs=n*n, windows=T-W+1, common_windows=T-D-W+1,
                 lag_positive=int(np.sum(lag > 0)), lag_negative=int(np.sum(lag < 0)),
                 min_channel_sd=min(r["min_channel_sd"] for r in rows),
                 flat_edge_windows=[flat_windows(x), flat_windows(y)],
                 changed_cells=sum(r["changed"] for r in rows), aligned_cells=sum(r["cells"] for r in rows),
                 records_changed=sum(r["changed"] > 0 for r in rows),
                 arrays_sha256=hashes,
                 archive_sha256=sha(path.read_bytes()))
    print(name, stats, flush=True)
    return stats


def ett():
    t = np.arange(np.datetime64("2016-07-01T00:00"), np.datetime64("2018-06-26T20:00"),
                  np.timedelta64(15, "m"))
    meta = dict(samples=len(t), first=str(t[0]), last=str(t[-1]), cadence_minutes=15)
    sites = {}
    for label in ("ETTm1", "ETTm2"):
        path = ROOT / (label + ".csv")
        check(path.read_bytes().splitlines()[0] == b"date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT", label)
        raw = np.loadtxt(path, delimiter=",", dtype=str, skiprows=1)
        check(raw.shape == (69680, 8) and np.array_equal(raw[:, 0].astype("datetime64[s]"), t), label)
        values = raw[:, 1:].astype(float)
        check(np.isfinite(values).all(), label)
        sites[label] = values[:, :4]
    meta["ettpair"] = emit("ettpair", [("ETTm1", "ETTm2", ETT_FIELDS, t, *sites.values())])
    meta["ettcrop"] = emit("ettcrop", [(k, k, ETT_FIELDS, t, v, v) for k, v in sites.items()])
    return meta


def bj():
    t = np.arange(np.datetime64("2013-03-01T00"), np.datetime64("2017-03-01T00"))
    check(len(t) == 35064, "Bad weather grid")
    grid = np.array([str(k).replace("T", "-").split("-") for k in t], dtype=int)
    meta = dict(samples=len(t), first=str(t[0]), last=str(t[-1]), cadence_minutes=60,
                missing_rows={}, excluded_sites={})
    with zipfile.ZipFile(ROOT / "bj.zip") as archive:
        check(archive.testzip() is None, "Beijing outer ZIP")
        data = archive.read("PRSA2017_Data_20130301-20170228.zip")
    check(sha(data) == "d1b9261c54132f04c374f762f1e5e512af19f95c95fd6bfa1e8ac7e927e3b0b8", "Beijing inner ZIP")
    sites = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = sorted(k for k in archive.namelist() if k.endswith(".csv"))
        check(len(files) == 12, "Expected twelve sites")
        for f in files:
            label = Path(f).name.split("_")[2]
            raw = archive.read(f).replace(b'"', b'')
            fields = raw.splitlines()[0].decode().split(",")
            indices = [fields.index(k) for k in ["year", "month", "day", "hour"] + BJ_FIELDS]
            d = np.loadtxt(io.BytesIO(raw.replace(b"NA", b"nan")), delimiter=",", usecols=indices, skiprows=1)
            check(np.array_equal(d[:, :4], grid), f"Bad date in {label}")
            v = d[:, 4:]
            meta["missing_rows"][label] = int(np.isnan(v).any(1).sum())
            # UCI maps sites to weather stations. Multiple sites share entire or partial streams.
            for kept, ref in sites.items():
                shared = int(np.all(np.isclose(v, ref, rtol=0, atol=.001), axis=1).sum())
                if shared > .01 * len(t):
                    meta["excluded_sites"][label] = dict(earlier=kept, shared_rows=shared)
                    break
            else:
                sites[label] = v
    meta["retained"] = labels = list(sites)
    meta["bjpair"] = emit("bjpair", [(a, b, BJ_FIELDS, t, sites[a], sites[b])
                                     for a, b in zip(labels[::2], labels[1::2])])
    meta["bjcrop"] = emit("bjcrop", [(k, k, BJ_FIELDS, t, v, v) for k, v in sites.items()])
    return meta


def market():
    # Monthly public price bars. No trading, account, or web API involved.
    t = np.arange(np.datetime64("2024-01-01T00:00"), np.datetime64("2024-02-01T00:00"))
    milliseconds = t.astype("datetime64[ms]").astype(np.int64)
    check(len(t) == 44640, "Bad UTC month")
    data, meta = [], dict(samples=len(t), first=str(t[0]), last=str(t[-1]), cadence_minutes=1)
    for market_name in ("spot", "um"):
        values = []
        for asset in ASSETS:
            path = ROOT / f"{market_name}-{asset}.zip"
            with zipfile.ZipFile(path) as archive:
                file = f"{asset}USDT-1m-2024-01.csv"
                check(archive.namelist() == [file], str(path))
                raw = archive.read(file)
            bars = np.loadtxt(io.BytesIO(raw), delimiter=",", usecols=(0, 2, 3, 4, 6),
                              skiprows=int(market_name == "um"), dtype=str)
            check(bars.shape == (len(t), 5), str(path))
            check(np.array_equal(bars[:, 0].astype(np.int64), milliseconds) and
                  np.array_equal(bars[:, 4].astype(np.int64), milliseconds + 59999), str(path))
            high, low, close = bars[:, 1:4].astype(float).T
            check(np.isfinite(close).all() and (close > 0).all() and
                  (close >= low).all() and (close <= high).all(), str(path))
            # Reproducible natural log of the published decimal string, then binary64.
            unique, inverse = np.unique(bars[:, 3], return_inverse=True)
            with localcontext() as ctx:
                ctx.prec = 38
                logs = np.array([float(Decimal(str(v)).ln()) for v in unique])
            values.append(logs[inverse.reshape(-1)])
        data.append(np.stack(values, axis=1))
    a, b = data
    meta["unequal_log_closes"] = dict(zip(ASSETS, (a != b).sum(axis=0).tolist()))
    groups = [g for g in itertools.combinations(range(8), 4) if g[0] ^ g[1] ^ g[2] ^ g[3] == 0]
    check(len(groups) == 14 and all(len(set(i) & set(j)) <= 2 for i, j in itertools.combinations(groups, 2)),
          "Unexpected asset view overlap")
    for name, selection in (("marketpair", [groups[0], groups[-1]]), ("marketviews", groups)):
        meta[name] = emit(name, [("spot", "um", [ASSETS[k] for k in g], t, a[:, g], b[:, g])
                                 for g in selection])
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = dict(ett=ett, bj=bj, market=market)
    parser.add_argument("--domains", nargs="+", choices=tasks, default=list(tasks))
    parser.add_argument("--offline", action="store_true", help="Require all source files locally.")
    args = parser.parse_args()
    for name in args.domains:
        load_sources(name, args.offline)
        save_json(name + "9.json", tasks[name]())
