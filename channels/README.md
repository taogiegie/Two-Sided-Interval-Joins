# CPU and GPU checkpoint comparison

Run these commands from the repository root. The scripts locate the archive
relative to their own files. The offline check uses Python 3.10+ with the
standard library and reads no EDFs.

```sh
python -B channels/verify_evidence.py
```

Each condition combines one of four source records, one of five query
constructions and the first *C* channels in EDF order. A candidate is a lag
with a passing triangle at one or more checkpoint positions. Repeated lags
within one condition count once. An answer is a maximal interval for a
specific lag and triple, including its exact score. Several answers can
share a lag.

| Channels | Conditions | Candidate lags | Answer tuples |
|---:|---:|---:|---:|
| 4 | 20 | 10 | 24 |
| 8 | 20 | 14 | 232 |
| 16 | 20 | 14 | 2,248 |
| 32 | 20 | 26 | 19,848 |
| 64 | 20 | 51 | 166,680 |
| Total | 100 | 115 | 189,032 |

## What the archive establishes

- [cells.csv](recorded/cells.csv) records the original GPU benchmark on an
  RTX 6000D. [run.py](run.py) compared the full and completed seed filters
  (`allclose` and `close`) in memory and saved one candidate list per condition.
  Both paths used the same CPU final verifier. The eight [trial rows](../trials/channels.csv)
  per condition contain answer counts and digests, with four repetitions per method.
- [cpu-audit.json](recorded/cpu-audit.json) records the original CPU all-edge
  checkpoint scan. It constructed checkpoint positions and graphs separately
  and shared the edge layout and threshold comparison with [exact.py](exact.py).
  [cpu_lags.json](recorded/cpu_lags.json) records a separate NumPy scan and
  the eight input file SHA-256 values. Both lists must match the GPU list
  element by element, including empty lists. The lag digest hashes the
  sorted signed 64-bit integers in little-endian order.
- [extra-answers.csv](recorded/extra-answers.csv) contains 24 tuples recovered
  in a CPU replay of the 64-channel inputs. Restricting triples to indices
  below *C* gives the corresponding prefix results. In `all_channels`, every
  triple also matches at its injected lag *d*, over the full overlap
  `[max(0,-d), 8591-max(0,d))` with score 1. The offline check expands these
  triples and merges the stored tuples in sorted order. It hashes Python's
  ASCII `repr` of the list of integer tuples
  `(lag, i, j, b, left, right, numerator, denominator)` and compares the
  digest and count to the condition and every trial. Indices are zero-based,
  query sample intervals are half-open, and the fraction gives the minimum
  squared correlation in lowest terms.
- The check also recomputes per-condition medians and the [30 aggregate rows](../trials/channels-aggregate.csv).
  At 64 channels the seed method made 614,167,040 initial checks and
  92,451 additional checks, saving 50.79% of 1,248,145,920 full-edge checks.

## Rebuild from public inputs on CPU

Obtain [PhysioNet EEGMMIDB 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/)
under its data terms. Place the eight original files for S001 through S004,
runs R04 and R08, directly in `channels/edf/` (for example `S001R04.edf`).
The scripts check each file hash and both input matrix hashes per condition.
They do not download data or write to the archive.

```sh
# NumPy only, all 100 conditions
python -B channels/verify_evidence.py --edf channels/edf

# Include final interval verification with Numba (see requirements-cpu.txt)
python -B channels/verify_evidence.py --edf channels/edf --answers
```

[rebuild_cpu.py](rebuild_cpu.py) reuses [prepare.py](prepare.py) for EDF
decoding and [inputs.py](inputs.py) for the five deterministic cases.
It computes every channel pair at query starts 2000, 4001, 6002 and 8003.
Of the 8192 source starts, those with absolute lag at most 6191 are eligible,
giving 30,956 pairs of starts per condition. The scan builds a graph per
position and counts triangles by presence for each channel prefix. It checks
all-edge and seed-edge hits, triangle positions and candidate lists.

For 400 samples of magnitude at most 32,767, even twice
`400**2 * (2*32767)**2` is below `2**53`. The integer sums, dot products and
centered moments are exact in binary64. A slightly relaxed floating comparison
shortlists edges, then Python integers test the inclusive squared threshold
`400 * cov**2 >= 361 * energy_x * energy_y` with positive covariance and energies.

With `--answers`, [exact.py](exact.py) runs on the CPU candidates and compares
all canonical tuples individually. The independent scan covers the checkpoint
filter. Final verification shares the benchmark implementation and scans only
retained lags. No CPU step reruns the GPU or measures its speed. The five
prefixes reuse records, and the shifted controls deliberately generate many
answers. Counts across conditions are descriptive totals.
