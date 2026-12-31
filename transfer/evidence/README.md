# Transfer trials and CPU boundary checks

Run these commands from the repository root. Elsewhere, use the full path to
`verify.py`. Both commands work offline and leave the repository unchanged.

```sh
python -B transfer/evidence/verify.py
python -B transfer/evidence/verify.py --cpu
```

The first command uses the Python 3.10+ standard library. It checks input
and output digests against [input.json](../input.json) and the [tables](../../tables/),
recomputes timing statistics and regenerates the exact equality cases.
It reads the archived counts for the full CPU suite. The second command
also runs the suite against all four repository verifiers. This requires
NumPy and Numba. The replay was tested with NumPy 2.1.3 and Numba 0.61.0.
It compares every output line except the dependency versions.

## Historical measurements

The two gzip files contain CSV projections of the original trial logs.
Values retain their recorded floating-point precision. Durations are in
seconds. Blank fields indicate that a metric did not apply or was recorded
in the batch log. The offline checks read the recorded measurements.
For new timings and full input reconstruction, see the [execution guide](../README.md).

| File | Contents | Warm-up rows | Timed rows |
| --- | --- | ---: | ---: |
| `trials.csv.gz` | 311 transfer settings | 1,501 | 4,633 |
| `trials.csv.gz` | Separate matched Q4 runs for nine methods | 9 | 27 |
| `batches.csv.gz` | Batch records for the 29 batched settings | 2,224 | 7,432 |

Join trials to `transfer.csv` by `group,dataset,W,K,tau`. For `group=matched`,
join to `matched.csv` by `method`. Fixed-parameter runs use W=400, K=2001 and
tau=95. The `large` group denotes the Q4 run with 42 queries per batch.
The `threads` field records CPU workers or the GPU label for matched runs.
`x` and `y` are SHA-256 hashes of the input arrays. Each trial records the
answer count and digest. The files omit raw inputs, per-query identifiers,
answer tuples and implementation-specific diagnostic dumps. Matching hashes
check consistency with the tables. Assessing answer correctness on real
inputs requires the separate [oracle](../oracle10.py).

The checker verifies the rotating method order within each setting. It
excludes repetition zero and takes each metric's median independently,
including the total. Minima and maxima use the timed totals. For batched
runs, join the two files by `group,dataset,method,rep`. The trial's `batch`
is the maximum query count. The batch log's `batch` is a zero-based index.
Service time is total minus preparation. Kernel time, verification time
and probes sum across batches. Each run's p95 linearly interpolates sorted
batch elapsed times at index `0.95 * (n - 1)`.

The checks cover 13,509 method fields in `transfer.csv`, 63 in `matched.csv`,
126 rows in `transfer-summary.csv` and 142 in `transfer-pairs.csv`. Ratios
divide baseline time by the proposed method's time. Settings receive equal
weight in the geometric mean. A strict win requires the proposed method's
slowest timed run to beat the baseline's fastest. Summary ratios are rounded
to six decimal places. Numeric comparisons allow relative and absolute
tolerances of 1e-12.

## Synthetic CPU regression

`cpu-result.txt` preserves the original console output with LF line endings.
`cpucheck10.py` uses the original test generator and exact integer moment
checks. Its loader reads the four parent-directory verifier files directly,
checks their source hashes and disables compilation caching. To see each
width's results, run `python -B transfer/evidence/cpucheck10.py`.

Widths 128, 256, 400 and 800 each use 40 synthetic series pairs and 515
sliding windows per pair. This yields 82,400 windows, counted once across
the three thresholds. For each width, three periodic integer constructions
have exact positive correlations of 0.90, 0.95 and 0.99. They account for
4 × 3 × 515 = 6,180 equalities. Windows overlap heavily. These counts measure
boundary coverage and cannot be treated as independent natural observations.
