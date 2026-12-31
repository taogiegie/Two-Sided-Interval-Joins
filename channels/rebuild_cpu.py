"""CPU checkpoint scan from local EEGMMIDB 1.0.0 EDFs. See verify_evidence.py."""
import os
from hashlib import sha256
from math import comb

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import numpy as np

from inputs import K, N, PAD, SIZES, W, cases
from prepare import edf, records


def load_edfs(folder, hashes):
    pieces = []
    for run in (4, 8):
        for a in range(4):
            name = f"S{a + 1:03d}R{run:02d}.edf"
            signal = edf(folder / name)
            if records[name]["sha256"] != hashes[name]:
                raise ValueError(f"Unexpected EEGMMIDB source digest for {name}")
            start = 1600 + 400 * a - PAD
            pieces.append(signal[:, start:start + N + 2 * PAD])
    return np.stack(pieces).reshape(2, 4, 64, N + 2 * PAD)


def scan(source, query):
    """Find triangles at each (u,t) using all edges, independently of filter.cu."""
    if max(np.abs(source).max(), np.abs(query).max()) > 32767 or W != 400:
        raise ValueError("Sample or width outside the exact binary64 integer bounds")
    x, q = source.astype(np.float64), query.astype(np.float64)
    n = N - W + 1
    times = range(K - 1, n, K)
    i, j = np.triu_indices(64, 1)

    def moments(windows):
        # For each edge (i,j), form the sum and centered energy of channel i-j.
        sums = windows.sum(axis=2)
        gram = windows @ windows.transpose(0, 2, 1)
        s = sums[:, i] - sums[:, j]
        ss = gram[:, i, i] + gram[:, j, j] - 2 * gram[:, i, j]
        return s, W * ss - s * s

    targets = np.stack([q[:, t:t + W] for t in times])
    sy, ey = moments(targets)
    right = targets.reshape(-1, W).T
    totals = {c: dict(hits_all=0, hits_seed=0, triangle_slots=0) for c in SIZES}
    lags = {c: set() for c in SIZES}
    slots = 0
    windows = np.lib.stride_tricks.sliding_window_view(x, W, axis=1)
    for start in range(0, n, 128):
        batch = np.ascontiguousarray(windows[:, start:start + 128].transpose(1, 0, 2))
        sx, ex = moments(batch)
        dots = (batch.reshape(-1, W) @ right).reshape(-1, 64, len(times), 64)
        for h, t in enumerate(times):
            a = dots[:, :, h, :]
            # All integer intermediates through cov are below 2**53 in magnitude.
            cov = W * (a[:, i, i] + a[:, j, j] - a[:, i, j] - a[:, j, i]) - sx * sy[h]
            valid = np.abs(np.arange(start, start + len(batch)) - t) <= n - K
            slots += int(valid.sum())
            # Relax the threshold only to shortlist. The guard exceeds binary64
            # product rounding. Recheck every survivor with Python integers.
            possible = valid[:, None] & (cov > 0) & (ex > 0) & (ey[h] > 0)
            possible &= 400 * cov**2 >= (361 - 1e-9) * ex * ey[h]
            graphs = {}
            for row, edge in zip(*np.nonzero(possible)):
                if 400 * int(cov[row, edge])**2 < 361 * int(ex[row, edge]) * int(ey[h, edge]):
                    continue
                u = start + int(row)
                left, right_id = int(i[edge]), int(j[edge])
                neighbors, found = graphs.setdefault(u, ([0] * 64, set()))
                common = neighbors[left] & neighbors[right_id]
                for c in SIZES:
                    if right_id >= c:
                        continue
                    totals[c]["hits_all"] += 1
                    totals[c]["hits_seed"] += int((left ^ right_id) & 2 == 0)
                    if c not in found and common & ((1 << c) - 1):
                        totals[c]["triangle_slots"] += 1
                        lags[c].add(u - t)
                        found.add(c)
                neighbors[left] |= 1 << right_id
                neighbors[right_id] |= 1 << left
    for c in SIZES:
        yield c, dict(**totals[c], checkpoint_slots=slots, checks_all=comb(c, 2) * slots,
                      lags=sorted(lags[c]))


def rebuild(folder, hashes, cpu, cells, answers, check_answers=False):
    if check_answers:
        from exact import canonical, verify
    data = load_edfs(folder, hashes)
    for tag, a, _, x, q in cases(data):
        for c, stats in scan(x, q):
            key = (a + 1, tag, c)
            for array, field in ((x, "x_sha"), (q, "q_sha")):
                digest = sha256(array[:c].astype("<i8", copy=False).tobytes()).hexdigest()
                assert digest == cells[key][field], (key, field)
            for field, value in stats.items():
                assert value == cpu[key][field], (key, field, value, cpu[key][field])
            if check_answers:
                ids = np.asarray(stats["lags"], dtype=np.int64)
                result, scored = verify(x[:c], q[:c], ids, W, K)
                assert list(canonical(result)) == answers(key), (key, "exact tuples")
                assert scored == int(cells[key]["score_windows"]), (key, "score windows")
        print(f"CPU checked S{a + 1:03d} {tag} at all five channel counts", flush=True)
