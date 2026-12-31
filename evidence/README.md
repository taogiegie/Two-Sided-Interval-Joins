# Evidence for the experimental results

Run `python -B verify.py` at the repository root for the complete offline
check. Run `python -B evidence/verify.py` for just the tables below.
Both commands read the archived CSVs and require Python 3.10+ with
assertions enabled. All timing columns are in seconds unless labeled otherwise.

## Which numbers can be recomputed?

| Result | Inputs | Operation |
|---|---|---|
| Figure 7 and Table 2 | [Per-batch records](resident-batches.csv) and [whole trials](../tables/resident-trials.csv) | Check 16 disjoint batches in each of 20 trials. Sum counts, plan and scan fields within each trial and compare to the main7 rows. Exclude trials 1–4 for timing summaries. |
| Build and memory in §7.1 | [Signature records](signature-build.csv.gz), [source](build-source.json), [query](build-query.json), [setup](resident-setup.json) | Sum per-file byte sizes and equality flags. Read the separate build wall clocks. Check the startup decomposition. |
| Table 3 | [Outputs](cpu-output-digests.csv), [Faiss](faiss-screen.csv), [CPU tables](../cpu/README.md) | Compare 36 historical output hashes. Sum raw hits separately from refined hits by edge, source chunk, dimension and run. |
| §7.3 | [Earlier runs](earlier-digests.csv), [integer oracle](../correctness/), [external screens](external-boundary.csv) | Compare the resident output digest across implementations. Check the independent full-record oracle, finite cases and diagonal stress tests. |
| §§7.4–7.6 | [Transfer evidence](../transfer/evidence/) | Rebuild per-setting medians and extrema, compare all 311 settings and the nine Q4 plans, and check the synthetic window regression. |
| §§7.7–7.9 | [Cross-device setup](cross-device.json), [cross-device trials](../trials/cross/), [channel checks](../channels/README.md) | Inspect the 6000D replay settings and verify the full 4–64 channel comparison. |
| §7.10 and Figure 2 | [Transitions](clock-transitions.json), [paired counts](../tables/clock-changes.csv), [separate illustration](clock-example.csv) | Match the direct and split marginals, recompute coverage and the paired bootstrap, and check offsets for the illustrative runs. |

## Resident search

Each batch covers the half-open query range [start, end). Batch 0 includes
240 auditory and 1,526 motor queries. The remaining 15 batches each have
1,526 queries. A is the base Cost kernel, B is the new Cost kernel, C is
Cost-512 and D is Minimum. For each batch and metric in Figure 7a, divide
the B median by the D median. The four B and four D scan times yield 16
cross-ratios for the range in panel d. The upper endpoint is the slowest B
scan divided by the fastest D scan in that batch. The maximum is 0.49891949.
The largest first-pass ratio, 0.24981652, rounds to 0.250. Search overlaps
verification. Total time is the separately measured planning-to-collection
interval in the trial table.

The signature build was a separate 23-worker Linux fork run after warm-up.
Source and query passes used a persistent pool with chunks of eight.
Each pass included writing the signatures and checking them against the
earlier files. The compressed table retains the original row order within
each side (source 0, query 1), lengths, counts, worker times, output sizes
and the result of comparing the two per-file SHA-256 values. Opaque ordinals
replace the record names. The two summary files also contain the SHA-256
of the ordered concatenation of each set of 32-byte hash values and a hash
of the original log. Individual checksums and waveforms are not required by
the offline totals. Summing worker durations would count parallel work
multiple times. The public [preparation pipeline](../resident/README.md)
uses its own expansion and cache workers.

The peak field in the resident trial table is the PyTorch peak allocation in
bytes. Its maximum is 27.872459 decimal GB. During that experiment the
device monitor reported a maximum of 27,901 MiB over 1,424 samples.
Device-wide sampling includes other allocations and has its own time resolution.
The three earlier digests refer to the same 24,656 × 24,656 view pairs.

## Single-core range adapters

The digest file was computed from each historical hit file. The key is
(query ID, source ID, signed lag, triple index, start, end). Reduce the score
fraction, sort the list of (key, numerator, denominator), encode its Python
string representation as UTF-8 and compute SHA-256. The file_sha256 column
identifies the original serialized output before canonicalization.
The submitted full-dimensional [Faiss table](../tables/cpu-full.csv) has no
digest column. All three recovered output digests match the
[full-length reference](../cpu/full240.csv). The [integer oracle](../correctness/)
provides the 986 canonical answers for an independent digest calculation.

For Faiss 26, the adapter screens both edges over the entire archive.
Their coarse counts of 1,102,075 and 16,139,521 sum to 17,241,596.
For Faiss 400, sum 30 eight-source chunks on each of two edges to obtain
5,836. Both adapters retain 5,834 hits after refinement and verify 269
offsets. Lookup and verification are separate. The build totals include
source preparation in addition to the per-chunk build fields.
The Windows measurements used one Core Ultra 9 275HX logical CPU (3).
Faiss converted answers to dictionaries inside the verification timer.
Packet did so after the timer. Both excluded writing output files.
The [CPU guide](../cpu/README.md) explains the replacement verifier for fresh runs.

## Stress inputs and external retrieval

With NumPy installed, regenerate all 3,297 reference cases and check the
binary64 inputs with the exact dyadic oracle.

```sh
python -B evidence/boundary.py
```

Each width and threshold combination has 157 named cases. After rounding,
some perturbations share identical vector bytes. There are 3,255 distinct
(width, threshold, input pair) values and 2,927 distinct pairs across thresholds.
Each positive requires both search edges to survive Grid, Strip-7 and Strip-31.

For a new external run, use the [Linux GPU environment](../engine/README.md#gpu-environment).

```sh
python -B evidence/boundary.py --gpu
```

The additional CSV contains the original 157 diagonal pairs at W = 400 and
τ = 0.95 for each of cuVS Flat, thresholded cuVS pairwise products and the
GEMM adapter in [external.py](../engine/bench/external.py). Every screen
retained 139 pairs including all 94 positives, 42 of which were exact ties.
The remaining 45 would require verification. The replay rejects any missed
positive and reports changes in the retained negatives. The independent
adapter self-test also checks 1,167 tied neighbors among 1,297 entries.
The separate [transfer GEMM implementation](../transfer/bench10.py)
uses a strict score comparison above τ − 0.0001. The final correlation
predicate includes equality at τ. See [the numerical companion, §7](../bounds/numerical_bounds.pdf)
for the sufficient arithmetic conditions on external engines.

## Matched timings

The [cross-device summary](../tables/cross.csv) compares per-device medians
for three workloads and three named baselines. Strip wins all 18 median
comparisons. In the 6000D run it wins 25 of 27 paired repetitions.
The 30 of 30 result compares Strip-7 against cuVS Flat across six sizes
in the [separate bulk exercise](../trials/cold/) with 16 verification workers.
Bulk Flat uses a 200,000-window block parameter. The [service comparison](../trials/fresh/)
uses a prepared source with one matrix per edge for Flat and Flat+Sieve.
Sum six batch times within a repetition before taking the median over five
repetitions. Reuse prefixes share inputs. The final 42 Q4 views per side
in the short reuse study are nested in the final block of 70.

## Clock recovery

Rows in the transition matrix represent direct matching. Columns represent
matching after splitting at recorded boundaries. Each native position maps
to one of four states in the listed order. For an independent reconstruction
following the [alignment guide](../alignment/README.md), form the two
label arrays as in the native scoring step. A valid match sets bit 0 and
a wrong match sets bit 1. For each query count indices
`4 * direct + split` with 16 bins, reshape to 4 by 4, then add the matrices.
The table was reconstructed from 60,564 interval rows and the retention
masks. It contains no individual trace. Of 6,225 positions with any error,
4,967 become correct only and 1,258 become uncovered. The root check
resamples participants with replacement and weights their contributions
by native position count. The time offset in the separate 480-second
illustration is 5 × lag_samples − phase_ms in milliseconds. The reference
grid is 500 Hz and the query grid is 200 Hz.
