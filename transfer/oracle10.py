"""Independent multi-anchor reference for the W, K, positive Pearson sweep.

Run with Python 3.10+ and NumPy. By default the script reads {data9,hold9}
and writes oracle10.jsonl next to itself. Supply --input ROOT to change the
parent of data9 and hold9. --params W,K,tau_percent can be repeated.

This program imports no code from the candidate engines or their verifier.
Every complete run of K starts intersects the fixed query grid K-1,2K-1,...
For every permitted signed lag at each such position, test all six Pearson
coefficients with a conservative floating margin. Rebuild survivors in exact
integer arithmetic in both directions from the witness. Emit each maximal run
once even if it contains many witnesses. Sample end coordinates are exclusive.

Screen arithmetic for the supplied numerical range. Nonzero binary64 samples
are in [2^-40,2^40] in absolute value and any nonzero sample difference has
magnitude at least 2^-92. For a nonconstant window let A be the largest
absolute deviation from its first sample. Its centered norm is at least
A/sqrt(2). In round-to-nearest binary64 with no reduced precision BLAS,
shifting, a length-W mean and centering cost < (W+10)uA per component for
u=2^-53, W<=4096. The relative vector perturbation is then at most
sqrt(2W)(W+10)u. Rescaling to unit norm doubles that bound, and the positive
norm sum, square root, division and final dot product together add < 10Wu.
Two such vectors incur < 1.6e6*u absolute error, below the 1e-8 guard.
Shifted nonconstants stay far from underflow. Constant rows have zero norm
and are invalid by definition. Exact verification applies both strict
SSE > 10^-12 tests, the sign, and the inclusive rational threshold.
Outside the screening assumptions or for W>4096 use --integer-grid to omit
floating pruning. This option can be very expensive for large jobs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate
import json
from operator import mul
import os
from pathlib import Path
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = os.environ.get("ORACLE_THREADS", "2")
import numpy as np

HERE = Path(__file__).resolve().parent
DATASETS = ("marketpair", "ettcrop", "bjpair", "holdpair")
PARAMS = ((400, 2001, 95), (128, 501, 90), (256, 1001, 95), (400, 501, 95),
          (400, 2001, 90), (400, 2001, 99), (800, 1001, 95), (800, 3001, 95))
TRI = ((0, 2, 4), (0, 3, 5), (1, 2, 3), (1, 4, 5))


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def digest(rows):
    return sha256(repr(rows).encode()).hexdigest()


def normal(a):
    z = a - a[..., :1]
    z -= z.mean(axis=-1, keepdims=True)
    n = np.sqrt(np.einsum('...w,...w->...', z, z))
    n[n == 0] = 1
    return z / n[..., None]


def dyadic(v, w):
    d = [a.as_integer_ratio() for a in v.tolist()]
    denom = max(j for _, j in d)
    base = d[0][0] * (denom // d[0][1])
    values = [i * (denom // j) - base for i, j in d]
    s = list(accumulate(values, initial=0))
    sq = list(accumulate((a*a for a in values), initial=0))
    total = [b-a for a, b in zip(s, s[w:])]
    energy = [w*(b-a) - m*m for a, b, m in zip(sq, sq[w:], total)]
    # SSE = energy / (w * denom**2)
    return values, total, energy, w*denom*denom // 10**12


def exact_run(pairs, t, lag, w, tau):
    """Return a run in window coordinates including its exact weakest score."""
    u = t + lag
    dots = [sum(map(mul, a[0][u:u+w], b[0][t:t+w])) for a, b in pairs]
    lower, upper = 0, 0
    weakest_n = weakest_d = 1
    for direction in (-1, 1):
        j, i = t, u
        dot = dots.copy()
        length = 0
        while 0 <= j < len(pairs[0][1][1]) and 0 <= i < len(pairs[0][0][1]):
            # Stage this window's weakest edge. A failed window contributes
            # nothing, including an edge which passed before another failed.
            mn, md = weakest_n, weakest_d
            for e, (a, b) in enumerate(pairs):
                sa, sb = a[2][i], b[2][j]
                c = w*dot[e] - a[1][i]*b[1][j]
                if sa <= a[3] or sb <= b[3] or c <= 0:
                    break
                num, den = c*c, sa*sb
                if 10000*num < tau*tau*den:
                    break
                if num*md < mn*den:
                    mn, md = num, den
            else:
                weakest_n, weakest_d = mn, md
                length += 1
                if direction < 0:
                    if i == 0 or j == 0:
                        break
                    inc, dec = -1, w-1
                else:
                    if i+1 == len(pairs[0][0][1]) or j+1 == len(pairs[0][1][1]):
                        break
                    inc, dec = w, 0
                for e, (a, b) in enumerate(pairs):
                    x, y = a[0], b[0]
                    dot[e] += x[i+inc]*y[j+inc] - x[i+dec]*y[j+dec]
                i += direction
                j += direction
                continue
            break
        if not length:
            return None
        if direction < 0:
            lower = t - length + 1
        else:
            upper = t + length
    return lower, upper, weakest_n, weakest_d


def verify(x, y, w, k, tau, integer_grid=False):
    check(w >= 2 and k >= 1 and 1 <= tau <= 100, (w, k, tau))
    nx = x.shape[-1] - w + 1
    ny = y.shape[-1] - w + 1
    counts = dict(lags=0, grid_points=0, grid_pairs=0, pearson=0,
                  witness_triangles=0, exact_triangles=0, duplicates=0)
    if min(nx, ny) < k:
        return [], counts
    grid = np.arange(k - 1, ny, k)
    steps = len(grid)
    # Legal lag range [k-ny, nx-k] intersected with support of the grid seed.
    begin = np.maximum(0, grid + k - ny)
    stop = np.minimum(nx, grid + nx - k + 1)
    mult = len(x)*len(y)
    counts.update(lags=mult*(nx+ny-2*k+1), grid_points=steps,
                  grid_pairs=int(stop.sum()-begin.sum())*mult)
    if not integer_grid:
        check(w <= 4096, "Use --integer-grid for this window width")
        for arr in (x, y):
            mag = np.abs(arr)
            check(np.all((mag == 0) | ((mag >= 2.**-40) & (mag <= 2.**40))),
                  "Use --integer-grid for this input magnitude")
        query = normal(np.lib.stride_tricks.sliding_window_view(y, w, axis=-1)[:, :, k-1::k])
        query = query.transpose(1, 0, 2, 3).copy().reshape(6, -1, w)
        counts['pearson'] = 6*mult*nx*steps
    results = []
    yc = {}
    for f, src in enumerate(x):
        xc, ends = {}, {}
        if not integer_grid:
            windows = normal(np.lib.stride_tricks.sliding_window_view(src, w, axis=-1))
        # Limit intermediate memory and retain ascending anchor order per query.
        batch = max(1, 2_000_000 // nx)
        for offset in range(0, steps*len(y), batch):
            arg = np.arange(offset, min(steps*len(y), offset+batch))
            anchors = arg % steps
            axis = np.arange(nx)[None, :]
            legal = (axis >= begin[anchors, None]) & (axis < stop[anchors, None])
            if not integer_grid:
                keep = query[:, offset:offset+len(arg)] @ windows.transpose(0, 2, 1) >= tau/100 - 1.e-8
            for h, tri in enumerate(TRI):
                a, b, c = tri
                alive = legal if integer_grid else legal & keep[a] & keep[b] & keep[c]
                js, us = np.nonzero(alive)
                counts['witness_triangles'] += len(js)
                for j0, u0 in zip(js, us):
                    q, r = divmod(offset + int(j0), steps)
                    t = (r+1)*k - 1
                    lag = int(u0) - t
                    key = q, lag, h
                    if t < ends.get(key, 0):
                        counts['duplicates'] += 1
                        continue
                    pairs = []
                    for e in tri:
                        if e not in xc:
                            xc[e] = dyadic(src[e], w)
                        if (q, e) not in yc:
                            yc[q, e] = dyadic(y[q, e], w)
                        pairs.append((xc[e], yc[q, e]))
                    counts['exact_triangles'] += 1
                    run = exact_run(pairs, t, lag, w, tau)
                    if run is None:
                        continue
                    lo, hi, num, den = run
                    ends[key] = hi
                    if hi-lo >= k:
                        results.append((q, f, lag, h, lo, hi+w-1, str(Fraction(num, den))))
    results.sort()
    check(len(results) == len(set(results)), "duplicate intervals")
    return results, counts


def task(job):
    root, name, params, integer_grid = job
    w, k, tau = params
    folder = root / ('hold9' if name.startswith('hold') else 'data9')
    expected = json.loads((folder / 'expected9.json').read_text())[name]
    with np.load(folder / (name+'.npz'), allow_pickle=False) as data:
        x, y = data['X'], data['Y']
    for label, v in [('X', x), ('Y', y)]:
        check(v.dtype == np.float64 and v.ndim == 3 and v.shape[1] == 6 and np.isfinite(v).all(), label)
        check(sha256(v.tobytes()).hexdigest() == expected[label], (name, label))
    start = perf_counter()
    rows, info = verify(x, y, w, k, tau, integer_grid)
    summary = dict(dataset=name, W=w, K=k, tau=tau, nx=len(x), ny=len(y), N=x.shape[-1],
                   M=y.shape[-1], x=expected['X'], y=expected['Y'], **info,
                   integer_grid=integer_grid, hits=len(rows), digest=digest(rows), rows=rows)
    print(name, params, len(rows), summary['digest'][:12], round(perf_counter()-start, 3), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=HERE)
    parser.add_argument('--output', type=Path, default=HERE / 'oracle10.jsonl')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--params', action='append', type=lambda s:tuple(map(int, s.split(','))))
    parser.add_argument('--integer-grid', action='store_true')
    parser.add_argument('datasets', nargs='*')
    args = parser.parse_args()
    jobs = [(args.input, d, p, args.integer_grid)
            for p in (args.params or PARAMS) for d in (args.datasets or DATASETS)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool, args.output.open('w', encoding='utf-8') as dst:
        for result in pool.map(task, jobs):
            print(json.dumps(result, separators=(',', ':')), file=dst, flush=True)


if __name__ == '__main__':
    main()
