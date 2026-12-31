"""Regenerate dyadic reference labels. Add --gpu for CuPy/cuVS replay."""
import argparse
import csv
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stride"))
from stimuli import exact, stimuli


def read(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def reference():
    rows = read("stride/recorded/gpu-boundary.csv")
    ref = {(int(x["W"]), int(x["tau"]), x["case"]): x for x in rows}
    seen, tested = set(), set()
    pairs = []
    for w in (128, 148, 256, 296, 400, 592, 800):
        for t in (90, 95, 99):
            for key, a, b in stimuli(w, t):
                ok, tie, _ = exact(a, b, t)
                index = w, t, key
                assert index not in tested
                tested.add(index)
                row = ref[index]
                assert (int(ok), int(tie)) == (int(row['oracle']), int(row['tie'])), index
                if ok:
                    assert all(row[k] == "2" for k in ("Grid", "Strip7", "Strip31"))
                seen.add((w, t, a.tobytes(), b.tobytes()))
                if w == 400 and t == 95:
                    pairs.append((key, a, b, ok, tie))
    assert len(tested) == len(rows) == 3297 and len(seen) == 3255
    assert len({(w, a, b) for w, t, a, b in seen}) == 2927
    assert len(pairs) == 157
    print("Dyadic reference: 3,297 cases, 3,255 distinct thresholded inputs, 2,927 distinct pairs")
    return pairs


def replay(pairs):
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    sys.path.insert(0, str(ROOT / "engine/bench"))
    import external
    cp, lib = external.init()
    print("Adapter checks:", external.gpu_check())
    expected = {(x['method'], x['case']): x for x in read('evidence/external-boundary.csv')}
    assert len(expected) == 471
    db = external.windows(cp, np.stack([x[1] for x in pairs]), False)
    q = external.windows(cp, np.stack([x[2] for x in pairs]), False)
    assert db.shape == q.shape == (157, 400)
    for method in ('GEMM', 'cuVSrange', 'cuVSflat'):
        cp.cuda.runtime.deviceSynchronize()
        idx = lib[0].build(db, metric="inner_product") if method == 'cuVSflat' else None
        stats = dict(knn_calls=0, saturated=0, dense_fallback_rows=0)
        kept = set()
        for i, j in external.hits(cp, lib, db, q, method, stats, idx):
            kept.update(map(int, cp.asnumpy(i[i == j])))
        differences = []
        for k, (key, _, _, ok, tie) in enumerate(pairs):
            archived = expected[method, key]
            assert (int(ok), int(tie)) == (int(archived["positive"]), int(archived["equal"]))
            if ok and k not in kept:
                raise AssertionError((method, key, "true match dropped"))
            if int(k in kept) != int(archived["passed"]):
                differences.append(key)
        print(method, len(kept), "retained, 0 missed positives, changed negative decisions:", differences)
        print(method, stats)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', help="run the external GPU adapters")
    args = parser.parse_args()
    pairs = reference()
    if args.gpu:
        replay(pairs)
