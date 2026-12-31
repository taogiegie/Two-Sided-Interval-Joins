"""Offline checks of the additional records. Only the Python standard library."""
from collections import Counter
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Assertions are required. Run without -O.")


def read(name):
    opener = gzip.open if name.endswith('.gz') else open
    with opener(HERE / name, 'rt', encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def load(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def setup():
    log = load("resident-setup.json")
    assert log['build_pool'] == 23 and log['cache']['count'] == 24656
    data = read('signature-build.csv.gz')
    assert len(data) == 49312
    for side, (label, elapsed, gb) in enumerate([('source', 28.56, 12.47), ('query', 13.60, 12.94)]):
        rows = [x for x in data if int(x['side']) == side]
        summary = load('build-' + label + '.json')
        assert summary['n'] == summary['identical'] == len(rows) == 24656
        assert [int(x['ordinal']) for x in rows] == list(range(24656))
        assert all(x['identical'] == '1' and float(x['worker_seconds']) >= 0 for x in rows)
        assert summary['baseline_sha'] == summary['rebuilt_sha']
        assert sum(int(x['nbytes']) for x in rows) == summary['nbytes']
        assert round(summary['nbytes'] / 1e9, 2) == gb and round(summary['seconds'], 2) == elapsed
    s = log['setup']
    assert isclose(sum(s[k] for k in ('load', 'boot', 'transfer')), s['to_ready'])
    assert round(s['to_ready'], 2) == 9.77 and round(log['cache']['prepare'], 2) == 8.49
    assert log['device_peak_MiB'] == 27901
    print('Resident setup: 49,312 build records, 23 workers, cache 8.49 s, startup 9.77 s')


def resident():
    trials = [x for x in read('../tables/resident-trials.csv') if x['batch'] == 'main7']
    data = read('resident-batches.csv')
    assert len(data) == 320 and len(trials) == 20
    assert ''.join(x['code'] for x in trials) == 'ABCD' + 'ABDCBCADCDBADACB'
    counts = ['packets', 'cells', 'pre', 'post', 'probes']
    by_trial = {}
    for i, x in enumerate(trials, 1):
        assert x['phase'] == ('warm' if i <= 4 else 'timed') and int(x['trial']) == i
        part = [row for row in data if int(row['trial']) == i]
        assert [int(row['batch']) for row in part] == list(range(16))
        start = 0
        for j, row in enumerate(part):
            assert int(row['start']) == start
            start += (1766 if j == 0 else 1526)
            assert int(row['end']) == start
        assert start == int(x['nq']) == 24656
        for col in counts:
            assert sum(int(row[col]) for row in part) == int(x[col]), (i, col)
        for col in ('plan', 'scan'):
            assert isclose(sum(float(row[col]) for row in part), float(x[col]), rel_tol=1e-13)
        by_trial[i] = part
    older = read('earlier-digests.csv')
    assert len(older) == 3 and len({r['digest'] for r in older + trials}) == 1
    assert all(int(x['hits']) == 24383 for x in trials + older)
    assert round(max(int(x['peak']) for x in trials) / 1e9, 2) == 27.87

    def batch(plan, index, col):
        return [float(by_trial[int(x['trial'])][index][col]) for x in trials
                if x['code'] == plan and x['phase'] == 'timed']

    pre, post, scan, high = [], [], [], []
    for j in range(16):
        for series, col in [(pre, 'pre'), (post, 'post'), (scan, 'scan')]:
            b, d = batch('B', j, col), batch('D', j, col)
            assert len(b) == len(d) == 4
            series.append(median(b) / median(d))
            if col == 'scan':
                high.append(max(b) / min(d))
    assert max(pre) < .25 and sum(v > 1 for v in post) == 14 and max(high) < .5
    assert [round(f(scan), 3) for f in (min, max)] == [.441, .484]
    print(f'Figure 7: 320 batches, maximum pre ratio {max(pre):.8f}, maximum scan ratio {max(high):.8f}')


def cpu():
    digest = read('cpu-output-digests.csv')
    assert len(digest) == 36 and len({(x['task'], x['method'], x['run']) for x in digest}) == 36
    for task, n, size in [('full16', 66, 12), ('clips240', 920, 12), ('full240', 986, 9)]:
        historical = read('../cpu/' + task + '.csv')
        assert len(historical) == size and len({x['hits_sha256'] for x in historical}) == 1
        matching = [v for v in digest if v['task'] == task]
        assert len(matching) == 12
        for v in matching:
            assert int(v['answers']) == n and v['hits_sha256'] == historical[0]['hits_sha256']
        assert {(x['method'], x['run']) for x in matching if x['method'] != 'faiss400'} == {
            ('faiss26' if x['method'] == 'faiss' else x['method'], x['run']) for x in historical}
    stats = read('faiss-screen.csv')
    assert len(stats) == 186
    for dim, step, coarse in [('26', 240, 17241596), ('400', 8, 5836)]:
        for run in ('1', '2', '3'):
            sample = [x for x in stats if x['run'] == run and x['dim'] == dim]
            assert sorted((int(x['edge']), int(x['start']), int(x['end'])) for x in sample) == [
                (e, i, i + step) for e in range(2) for i in range(0, 240, step)]
            total = lambda k: sum(int(x[k]) for x in sample)
            assert total('positions') == 44003221568 and total('passing') == 5834
            assert total('coarse') == coarse
            assert all(int(x['positions']) == int(x['probes'])*int(x['ntotal']) for x in sample)
            if dim == '400':
                record = next(v for v in read('../tables/cpu-full.csv') if v['rep'] == run)
                assert all(total(k) == int(record[k]) for k in ('positions', 'passing', 'coarse'))
                assert int(record['answers']) == 986
            else:
                record = next(v for v in read('../cpu/full240.csv') if v['run'] == run and v['method'] == 'faiss')
                assert total('passing') == int(record['seed_hits'])
            assert isclose(sum(float(x['lookup_s']) for x in sample), float(record['lookup' if dim == '400' else 'lookup_s']), rel_tol=1e-10)
    print('CPU: 36 output digests, Faiss 400/26 coarse 5,836/17,241,596, passing 5,834 each')


def external():
    ref = {x['case']: x for x in read('../stride/recorded/gpu-boundary.csv')
           if (x['W'], x['tau']) == ('400', '95')}
    rows = read('external-boundary.csv')
    assert len(ref) == 157 and len(rows) == 471
    for method in ('GEMM', 'cuVSflat', 'cuVSrange'):
        part = [x for x in rows if x['method'] == method]
        assert Counter(x['case'] for x in part) == Counter(ref.keys())
        for x in part:
            key = ref[x['case']]
            assert (x['positive'], x['equal']) == (key['oracle'], key['tie'])
            assert x['passed'] in ('0', '1')
            assert x['missed'] == '0' and int(x['positive']) <= int(x['passed'])
        assert [sum(int(x[k]) for x in part) for k in ('positive', 'equal', 'passed')] == [94, 42, 139]
    env = load('cross-device.json')
    quota, period = map(int, env['cpu.max'].split())
    assert quota == 25 * period and env['workers'] == 19 and env['gpu'].endswith('6000D')
    print('External screens: 3 x 157 diagonal pairs, 94 positives including 42 ties, 0 misses')


def clock():
    a, b = read('../tables/clock.csv')[:2]
    obj = load('clock-transitions.json')
    assert obj['axes'] == ['missing', 'correct', 'only_wrong', 'mixed'] and obj['nanswers'] == 60564
    mat = obj['direct_rows_split_columns']
    for s, r in [(mat, a), (list(zip(*mat)), b)]:
        missing, correct, wrong, mixed = map(sum, s)
        assert [missing, correct, wrong + mixed, mixed] == [
            int(r[k]) for k in ('missing', 'correct', 'wrong', 'mixed')]
        assert missing + correct + wrong + mixed == int(r['points']) == 9605820
    assert mat[2][0] == 1258 and mat[3][1] == 4967
    ex = read('clock-example.csv')
    assert [5*int(x['lag_samples'])-int(x['phase_ms']) for x in ex] == [996, 1001, 1006]
    assert [int(x['span_samples'])/200 for x in ex] == [158.835, 158.845, 22.55]
    assert [round(float(x['min_rho']), 5) for x in ex] == [.95097, .95341, .95004]
    assert all(2*int(x['logged_shift_samples']) == 1000 for x in ex)
    print('Clock transitions: 4,967 mixed to correct only, 1,258 wrong only to uncovered')


if __name__ == '__main__':
    setup()
    resident()
    cpu()
    external()
    clock()
