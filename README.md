# Two-Sided Probing for Exact Interval Joins on Multichannel Time Series

Reproducibility materials for **Two-Sided Probing for Exact Interval Joins on Multichannel Time Series**.

The join finds maximal intervals where a fixed set of channels stays correlated at the same lag across consecutive windows. **Strip** probes both sides of a candidate to rule out ranges of possible starts. **Packet** groups work for a resident, reusable layout. Both paths verify surviving candidates and return interval boundaries and exact rational scores.

[Check the reported results](#1-check-the-reported-results) · [Run a small example](#2-run-a-small-example) · [Rebuild experiments](#3-rebuild-experiments) · [Numerical companion](bounds/numerical_bounds.pdf) · [Evidence index](evidence/README.md)

## 1. Check the reported results

Download the repository or clone it over HTTPS. No dataset download, credentials, GPU or third-party Python packages are needed for this step. Use Python 3.10 or newer, with assertions enabled.

```sh
git clone https://github.com/taogiegie/Two-Sided-Interval-Joins.git
cd Two-Sided-Interval-Joins
python -B verify.py
```

The script checks the file manifest, evaluates numerical inequalities, validates the recorded traversal tests and recomputes selected paper results from the archived tables and trials. It also checks agreement of the interval counts and digests across the matched implementations. Allow about a minute on a laptop. The last line should read **All selected offline checks passed.**

| Experiment | Expected result | Evidence |
|---|---|---|
| Resident EEG | 24,656 views per side, 24,383 exact result tuples, 12.867 s median for New + Cost | [Trial records](tables/resident-trials.csv) |
| Transfer sweep | Strip faster than GEMM in 191 of 192 settings, geometric mean 2.114× | [Transfer table](tables/transfer.csv) |
| Same-device comparison | 2.23× geometric mean over cuVS Flat including construction across six sizes | [Build-inclusive trials](trials/cold/) |
| Applying the sieve to an external engine | Q4 service time improves by 2.92× for cuVS Flat + Sieve | [Service trials](trials/fresh/) |
| Numerical regression | All three screens retain 1,893 positives in 3,297 cases, including 840 exact ties | [Recorded tests](stride/recorded/) |
| Clock recovery | 9,605,820 source positions, 6,225 positions with at least one incorrect match before splitting and zero after | [Coverage and errors](tables/clock.csv) |

The measured times are archived observations. Fresh timings depend on hardware and software. The scripts compare outputs with the reference answers independently of elapsed time.

### Evidence and independent checks

The offline command also replays the finite enumerations, recomputes the
candidate and interval digests, and checks the detailed timing records.
The links below distinguish the original GPU measurements from CPU
reconstructions. No performance measurement runs during verification.

| Evidence | Scope | Optional replay from the repository root |
|---|---|---|
| [Numerical derivation](bounds/README.md) | Seven sections including the sliding verifier (§5) and external retrieval (§7) | `python -B bounds/check_bounds.py` |
| [All-channel CPU comparison](channels/README.md) | 100 conditions, 115 candidate lags, 189,032 answers and 800 GPU trial rows | `python -B channels/verify_evidence.py --edf channels/edf --answers` |
| [Integer oracle and enumerations](correctness/README.md) | 188 cases × four configurations, 240 complete recordings and 986 scored intervals | See the separate small-case and full-record commands in the guide |
| [Screen decisions](evidence/README.md) | 3,297 cases plus 157 paired inputs per external adapter | `python -B evidence/boundary.py` for the CPU labels or add `--gpu` |
| [Transfer trials](transfer/evidence/README.md) | 311 settings, nine Q4 plans, 82,400 additional windows and 6,180 threshold equalities | `python -B transfer/evidence/verify.py --cpu` |
| [Timing components and output digests](evidence/README.md) | 320 resident batch records, 49,312 signature builds, 36 CPU outputs and clock transitions | `python -B evidence/verify.py` |

The optional raw-input checks require the packages and datasets in their
respective guides. [Checksums](SHA256SUMS) cover the files as distributed.
Use a separate working copy for commands that generate new data.

## 2. Run a small example

For executable CPU checks use a clean Python 3.13 environment. The pinned CPU packages are separate from the GPU environments described below. On Windows use the virtual environment's Scripts directory for activation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -B check_cpu.py
```

This exercises the packet planner, exact verifiers, standalone integer reference, simulated external candidate adapters and a deterministic synthetic example. It requires no private inputs. The final example generates four source records and four cropped, permuted queries. The independent CPU oracle returns 16 maximal intervals with lag +256 and score one. The final line should read **All CPU checks passed.** First-run JIT compilation may take a minute.

The [GPU quick start](engine/README.md#synthetic-gpu-run) uses the same example to compare Grid, checkpoint expansion, Strip, Packet and Packet with the sieve on a Linux CUDA host. A CPU check alone does not measure these device kernels.

## 3. Rebuild experiments

Run the commands in each linked guide from that guide's directory. Use clean working copies for separate campaigns. The pinned input checksums prevent mixing data revisions. Keep the archived trial files intact.

The lightweight CPU checks use NumPy 2.1.3. For the full ETT input build, use NumPy 2.2.6 as in the transfer experiments. The input builder checks that each ETT file contains 69,680 data rows.

| Paper | Entry point | What to reproduce |
|---|---|---|
| Sections 3–6 | [Check numerical bounds](bounds/check_bounds.py) | Numerical assumptions, quantization and conservative screening margins |
| §7.1 | [Resident Packet](resident/README.md) | Build EEG inputs, signatures and layout, run the four GPU plans and check exact outputs |
| §7.2 | [CPU comparisons](cpu/README.md) | Recompute 12 medians and replay six external baseline configurations. The original Packet CPU timings are archived, with the Windows MKL library excluded. |
| §7.3 | [Traversal regression](stride/README.md) | Seven window widths, three thresholds and separate adversarial controls |
| §§7.4–7.6 | [Transfer and baseline suite](transfer/README.md) | Factorial sweeps, matched comparisons, MS-Index, MVMASS, FAISS and batched queries |
| §§7.7–7.8 | [Same-device GPU comparison](engine/README.md) | Matched checkpoint expansion, cuVS, probe counts, service and repeated execution |
| §7.9 | [Channel experiment](#channel-experiment) | Hitting-set filters across 4, 8, 16, 32 and 64 channels |
| §7.10 | [Clock recovery](alignment/README.md) | Reproduce the comparison across public EEG revisions |
| Figures and tables | [Plotting data and checks](figures/README.md) | Recompute aggregates and generate the experimental plots for Figures 1 and 9 locally |

### Dataset access and preprocessing

- The [resident guide](resident/README.md) covers PhysioNet Auditory EEG and EEG Motor Movement/Imagery, signal filtering, cropping, contrast construction, record selection and checksum checks.
- The [workload guide](tables/workloads.md) lists channel order, time periods, datasets, data transformations, record sizes and batch construction for the transfer suite. The [transfer builders](transfer/README.md) specify source URLs, which files to obtain manually and how to validate them. Two portfolio jobs require specific historical snapshots.
- The [matched input builder](engine/README.md#rebuild-the-measured-inputs) creates the two 96-record EEG inputs and the 420-view Q4 market input. It explains how to generate reference answers separately from the timed GPU paths.
- The [clock recovery workflow](alignment/README.md) lists the OpenNeuro release, file checksums and processing stages.

### Channel experiment

Obtain the [PhysioNet motor data](https://physionet.org/content/eegmmidb/1.0.0/) under the provider's terms. Place R04 and R08 for S001 through S004 in a flat directory named channels/edf/ with names such as S001R04.edf. Use the [GPU environment](engine/README.md#gpu-environment). Run from channels/ with a fresh output directory.

```sh
python -B prepare.py edf inputs.npz --subjects 4
python -B run.py inputs.npz output --backend cupy --reps 4
```

For the independent CPU comparison over every channel count, follow the [channel replay guide](channels/README.md). It uses the same eight inputs and can run without CUDA.

The original 100-condition benchmark took about 74 seconds on an RTX 6000D, excluding acquisition. See [the trial table](trials/channels.csv) and [aggregates](trials/channels-aggregate.csv).

### Interpreting the timings

Resident search starts after upload and signature construction. Build-inclusive comparisons start from the prepared host arrays. For the matched GPU trials, exclude repetition zero and use within-setting medians. For service, sum the six disjoint query batches within each repetition first. For reuse, take medians of cumulative times. Compare methods on the same device. The [cross-device summary](tables/cross.csv) and [paired records](trials/cross/) distinguish the RTX 4090 D and RTX 6000D campaigns. Each experiment guide documents its own worker and warm-up settings.

### Data and software terms

The repository contains source code, scripts, public record identifiers, input checksums, derived measurements and plotting scripts. Obtain the original signals and other third-party datasets from their providers, subject to their respective terms. The [MS-Index adapter instructions](transfer/README.md#q4-and-table-5) specify the upstream revision and dependencies. Its [upstream license](transfer/ms9/UPSTREAM_LICENSE.txt) applies to that project. Third-party software retains its own license. No additional license is granted here for external datasets.

