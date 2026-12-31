# Section 7.3 · Interval and score checks

Run from the repository root with Python 3.10 or newer and assertions enabled.

```sh
python -B correctness/verify.py
```

The offline check uses only the standard library. It checks the archived rows, recomputes the score digest and reruns both finite enumerations. It reads no waveforms and schedules no GPU work. The last line should read **Section 7.3 oracle and enumeration checks passed.**

## Small cases

[oracle7.csv](oracle7.csv) retains the original 752 case and plan rows. The four combinations of kernel and policy correspond to Base + Cost, New + Cost, New + Cost-512 and New + Minimum in the [resident experiment](../resident/README.md). The library names in the CSV are historical labels. Each plan covers 188 cases. Eight cases have a source shorter than 2,400 samples and return an empty result before kernel launch.

The original harness checked that the interval keys matched and compared each pair of rational scores by cross multiplication. The archived `equal` flag records that comparison. The verifier requires all four flags for each case, reconstructs feasible lags and edge-window counts from the case dimensions, and checks the digest of the earlier integer reference's per-case counts. Each plan has **7,577 diagonals, 90,982,704 edge windows and 6,180 answers**.

[small_hits.csv](small_hits.csv) contains the 6,180 reference keys and reduced squared scores **regenerated on CPU during packaging**. The original per-plan GPU tuples were not retained in the case table. To recompute every reference value with NumPy 2.1.3, run the following command. Allow several minutes.

```sh
python -B correctness/small.py
```

The generator includes exact-threshold and energy-boundary inputs, shifted and duplicated records, mixed collections, constants, noise, inversion and extreme magnitudes. It uses seeds 1008–1015, 570 plus the selected shift, 888 and 19070. It converts every binary64 contrast to a rational with a power-of-two denominator, scans all feasible lags on six edges, then compares each maximal interval and its weakest squared correlation with the regenerated reference.

## Full recordings

The four historical source ranges were [0, 120), [120, 193), [193, 216) and [216, 240). Their rows are concatenated in that order. IDs and starts are zero based. A query interval covers samples `[start, end)` and the source coordinates add `lag`. The exact score is `num/den`, the square of the weakest positive correlation. Each qualifying run has at least 2,001 consecutive window starts of width 400.

| File | Contents | Offline check |
|---|---|---|
| [full_records.csv](full_records.csv) | Public record keys and lengths in search order | 8,283,739 source starts and 2,656 query probes |
| [full_counts.csv](full_counts.csv) | 240 sources × 2 edges, including both minimum square-root floors | 44,003,221,568 positions and 6,654 retained by screening |
| [full_seeds.csv](full_seeds.csv) | Edge, query ID, query start, source ID and source start | 5,834 exact hits and 482 distinct triples `(q, f, u-t)` |
| [full_hits.csv](full_hits.csv) | Full interval keys and exact integer numerators and denominators | 986 answers including 16 across distinct IDs |

Query starts are 2,000, 4,001, … on contrasts 01 and 23. For each answer the verifier checks every grid point inside the window-start run against its corresponding exact seed. It reduces each score, sorts `(key, numerator, denominator)` with key `(query, source, lag, triangle, start, end)`, and hashes the UTF-8 Python representation of the list. The SHA-256 matches the [CPU results](../cpu/full240.csv).

```text
9da53eeb57500d425369804e34cc7607d75e77f7e771c204402a490072d6c470
```

### Recompute the integer screen from local data

Use the [CPU dependencies](../requirements-cpu.txt) and the Auditory EEG 1.0.0 layout in the [input guide](../resident/README.md#inputs-and-preparation). Supply your local release directory for `AUDITORY_ROOT`. The optional `--flat` switch accepts mirrors with underscores in place of directory separators. Both commands validate all 240 input pairs. The first checks two sources against every query. The second checks every source and can take tens of minutes on one CPU core.

```sh
python -B correctness/full.py AUDITORY_ROOT --stop 2
python -B correctness/full.py AUDITORY_ROOT
```

The replay scales each 400-sample window by a power of two and rounds to integers of magnitude at most 2¹⁷. Centering cannot increase the rounding error, whose norm is at most √400 × 0.5 = 10. The checked centered norm is at least 10,000, giving a unit-vector error bound of 2 × 10 / 10,000 = 0.002 per side. A correlation of 0.95 therefore remains at least 0.946 before the conservative 0.94 test with floored roots. The [integer predicates](../resident/cert.py) then check the original binary64 values. The replay compares every count, exact seed and scored interval with the archived rows. Only counts were retained for the 820 screened positions that failed exact refinement.

## Finite domains

[spacing.py](spacing.py) enumerates the 32,767 offset sets containing zero for K from 1 through 15. Its 63,811 clipped cases use K from 8 through 24, each left boundary, up to three witness placements and up to two failed positions. The dyadic spacing check also covers K from 8 through 3,001.

[finite.py](finite.py) solves 13,035 small coverage instances with record lengths up to 18, compares projections for 907,664 length, gap and failure combinations, and checks 1,320 decision-depth domains via 60 distinct relevance matrices. It also exercises bit shifts, cuts and numerical boundaries. These counts describe the specified finite domains.
