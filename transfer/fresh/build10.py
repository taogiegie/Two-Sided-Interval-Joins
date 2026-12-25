"""Time-ordered market batches, Q4 2024. Requires Python >=3.10 and NumPy."""
import argparse
import csv
from decimal import Decimal, localcontext
import io
import itertools
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from fetch10 import HERE, ASSETS, MONTHS, MARKETS, demand, fetch, sha, save

T = 4096
D = 300
SPAN = T + D
BATCHES = 30
EDGES = ((0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3))
GROUPS = [g for g in itertools.combinations(range(8), 4) if g[0]^g[1]^g[2]^g[3] == 0]
UTC_OPEN = np.arange(np.datetime64('2024-10-01T00:00'), np.datetime64('2025-01-01T00:00'))
MS = UTC_OPEN.astype('datetime64[ms]').astype(np.int64)


def load(job):
    side, asset = job
    closes, ends = [], []
    for month in MONTHS:
        blob = HERE / f'{side}-{asset}-{month}.zip'
        with zipfile.ZipFile(blob) as z:
            member = f'{asset}USDT-1m-{month}.csv'
            demand(z.namelist() == [member], blob)
            raw = z.read(member)
        table = np.loadtxt(io.BytesIO(raw), delimiter=',', usecols=(0, 2, 3, 4, 6),
                           skiprows=int(side == 'um'), dtype=str)
        expected = MS[UTC_OPEN.astype('datetime64[M]') == np.datetime64(month)]
        close_ms = table[:, 4].astype(np.int64)
        demand(np.array_equal(table[:, 0].astype(np.int64), expected), (member, 'open time'))
        demand(np.array_equal(close_ms, expected+59999), (member, 'close time'))
        high, low, close = table[:, 1:4].astype(float).T
        demand(np.all(np.isfinite(close) & (close > 0) & (low <= close) & (high >= close)),
               (member, 'price'))
        closes.append(table[:, 3])
        ends.append(close_ms)
    unique, inverse = np.unique(np.concatenate(closes), return_inverse=True)
    with localcontext() as ctx:
        ctx.prec = 38
        lut = np.array([float(Decimal(str(v)).ln()) for v in unique], dtype='<f8')
    return lut[inverse.reshape(-1)], np.concatenate(ends)


def stamp(v):
    return str(np.datetime64(int(v), 'ms')) + 'Z'


def write(name, rows):
    with (HERE/name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def build(workers):
    jobs = list(itertools.product(MARKETS, ASSETS))
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(load, jobs))
    closes = records[0][1]
    demand(len(closes) == 132480 and all(np.array_equal(z, closes) for _, z in records), 'times')
    a, b = np.stack([v for v, _ in records]).reshape(2, len(ASSETS), -1)
    demand(len(GROUPS) == 14 and all(len(set(i)&set(j)) <= 2 for i,j in itertools.combinations(GROUPS, 2)), 'views')
    demand(len(closes)//SPAN == BATCHES, 'blocks')
    n = BATCHES*len(GROUPS)
    X = np.empty((n, 6, T), dtype='<f8')
    Y = np.empty_like(X)
    ids = np.arange(n, dtype='<i8')
    lag = np.zeros(n, dtype='<i8')
    rows, arrivals = [], []
    for bi in range(BATCHES):
        base = bi*SPAN
        ready = closes[base+SPAN-1]
        first = len(rows)
        for g, cols in enumerate(GROUPS):
            q = len(rows)
            u, v = (0,D) if (bi+g)%2 == 0 else (D,0)
            lag[q] = v-u
            x = a[list(cols), base+u:base+u+T]
            y = b[list(cols), base+v:base+v+T]
            demand(np.all(np.ptp(x,axis=1)>0) and np.all(np.ptp(y,axis=1)>0), 'flat series')
            X[q] = np.stack([x[i]-x[j] for i,j in EDGES])
            Y[q] = np.stack([y[i]-y[j] for i,j in EDGES])
            aligned = x[:, v:T-u] != y[:, u:T-v]
            demand(aligned.shape == (4,T-D), 'alignment')
            rows.append(dict(query=q, source=q, batch=bi, group=g, start=base,
                left='spot', right='um', fields=' '.join(ASSETS[i] for i in cols),
                lag=v-u, x_first_close_utc=stamp(closes[base+u]),
                x_last_close_utc=stamp(closes[base+u+T-1]),
                y_first_close_utc=stamp(closes[base+v]),
                y_last_close_utc=stamp(closes[base+v+T-1]),
                batch_ready_utc=stamp(ready), batch_ready_ms=int(ready),
                changed=int(aligned.sum()), cells=int(aligned.size),
                X_sha256=sha(X[q].tobytes()), Y_sha256=sha(Y[q].tobytes())))
        demand(max(r['y_last_close_utc'] for r in rows[first:]) == stamp(ready), 'batch arrival')
        demand(sum(z['lag'] == D for z in rows[first:]) == 7, 'lag signs')
        arrivals.append(dict(batch=bi, query_begin=first, query_end=len(rows),
             block_first_close_utc=stamp(closes[base]), batch_ready_utc=stamp(ready),
             batch_ready_ms=int(ready)))
    demand(np.all(np.diff([r['batch_ready_ms'] for r in arrivals]) == SPAN*60000), 'order')
    demand(len({r['Y_sha256'] for r in rows}) == len({r['X_sha256'] for r in rows}) == n, 'duplicate row')
    for v in (X,Y):
        demand(np.isfinite(v).all() and np.all(np.ptp(v,axis=-1)>0), 'bad edge')
    archive = HERE / 'autumn.npz'
    arrays = dict(X=X,Y=Y,id=ids,lag=lag)
    hashes = {k:sha(v.tobytes()) for k,v in arrays.items()}
    pin = HERE/'expected10.json'
    if pin.is_file():
        demand(json.loads(pin.read_bytes())['autumn'] == hashes, 'bad array digest')
    else:
        save(pin.name, dict(autumn=hashes))
    write('autumn.csv',rows)
    write('arrivals.csv',arrivals)
    np.savez_compressed(archive, **arrays)
    with np.load(archive, allow_pickle=False) as stored:
        for k,v in arrays.items():
            w = stored[k]
            demand(w.flags.c_contiguous and w.dtype==v.dtype and np.array_equal(w,v), k)
    summary = dict(assets=ASSETS, source_bars_per_market_asset=len(closes),
        first_close_utc=stamp(closes[0]), last_close_utc=stamp(closes[-1]),
        final_batch_close_utc=stamp(ready), discarded_tail=int(len(closes)-BATCHES*SPAN),
        used_minutes=BATCHES*SPAN, block_minutes=SPAN, batches=BATCHES, batch_size=len(GROUPS),
        array_shape=list(X.shape), pairs=n*n, lag_positive=int((lag>0).sum()), lag_negative=int((lag<0).sum()),
        changed=sum(r['changed'] for r in rows), cells=sum(r['cells'] for r in rows),
        changed_rows=sum(bool(r['changed']) for r in rows),
        unequal_log_closes_full_months=dict(zip(ASSETS,(a!=b).sum(axis=1).tolist())),
        arrays_sha256=hashes, archive_bytes=archive.stat().st_size, archive_sha256=sha(archive.read_bytes()))
    save('autumn.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    fetch(args.offline)
    build(args.workers)
