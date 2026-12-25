# Clock recovery on public EEG revisions (Section 7.10)

This CPU workflow matches the original and cleaned versions of public recordings from [OpenNeuro ds004504 v1.0.9](https://openneuro.org/datasets/ds004504/versions/1.0.9). See the [data description](https://doi.org/10.3390/data8060095), [original study](https://doi.org/10.1109/ACCESS.2023.3294618) and [subsequent benchmark](https://doi.org/10.1007/s11571-026-10464-w). Only public object locators, byte counts, SHA-256 fingerprints and processing code are distributed here. The task measures temporal correspondence between revisions.

## Reproduction

Run in a fresh writable copy of this directory, keeping the sibling `tables/` directory. The original CPU environment used Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3 and Numba 0.61.0. Keep Python assertions enabled. Allow 2.13 GB for downloads and additional working space for full-length filtered arrays, compiled functions and checkpoint files. The search uses four processes and limits each numerical library to one thread.

```sh
python -m pip install numpy==2.1.3 scipy==1.15.3 numba==0.61.0
python -B fetch6.py
python -B run7.py 1 2 3
python -B score7.py 1 2 3
python -B exact7.py 1 2 3
python -B check.py
```

The first program retrieves all 68 public EEGLAB files from the OpenNeuro S3 mirror. For offline execution, place the matching files in `data/` first. Each key in `sources.json` gives the local basename without `.set` and its URL. For example, an original file is named `rNNN.set` and its derivative `dNNN.set`. The downloader checks all cached files against the recorded length and SHA-256. If the live mirror changes, retrieve the corresponding paths from the versioned snapshot. A mismatch stops the run. Keep the generated participant-level files local. To restart search, use a fresh working copy without any wave directories.

## Protocol

* `cohort.py` defines ten historical sources and excludes one preliminary record. Sort the other 77 three-digit public identifiers by SHA-256 of the ASCII string `AHEPA7-` followed by the identifier. Use the first 24 in three consecutive groups of eight. Each cleaned record searches all ten historical originals and all eight originals in its group. This yields 432 record pairs including 408 with different identifiers.
* `run6.py` validates the 19 channels at 500 Hz. Use polyphase resampling by 2/5 followed by a third-order 3–32 Hz Butterworth bandpass applied forward and backward. The source origin is 0 ms. The cleaned query has five origins from 0 to 4 ms. For origin p, prepend z = (−3p) mod 5 zeros and discard the first (2z+p)/5 output samples before truncation and filtering. The six electrode groups are in `groups.csv`.
* Direct search uses the full filtered query. Split search uses the positions of EEGLAB boundary events, subtracting half a sample from the logged latency. For native segment [a,b), use resampled indices [ceil((2a−p)/5), floor((2b−p)/5)). Filtering precedes splitting. Segments shorter than 2,400 samples contribute to the denominator and cannot produce intervals. Deleted durations and the retained-sample mask enter scoring only.
* The CPU kernel enumerates maximal fixed-lag intervals for every qualifying triple. W = 400, K = 2,001, each centered energy exceeds 10⁻¹², and each positive correlation reaches 19/20. The lag in milliseconds is five times the stored signed lag minus p. A native position is correct if covered and **every** covering answer has the matching source and absolute time error at most 5 ms. Mixed positions count as wrong. Missing positions remain in the denominator.
* `score7.py` computes both interval-based and native-array scores. `exact7.py` independently checks selected rational minima and boundaries. `check.py` compares both scoring paths, reconstructs mask digests, writes `summary.csv`, `people.csv` and `paired.csv`, and checks summary counts against [the archived table](../tables/clock.csv). Floating-point library differences may change exact score values. The single-origin and consensus rows are additional controls.

For the main comparison expect 9,605,820 native positions, 6,225 wrong under direct matching and zero under splitting. Correct coverage increases by 4,967 positions. The paired bootstrap uses 5,000 participant resamples with seed 7117. It computes the change in pooled coverage per resample and reports sorted values 125 and 4,875, using one-based ranks.
