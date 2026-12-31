# Section 7.2 • Single-thread CPU range search

Run `python -B verify.py` here with assertions enabled. The standard-library check reconstructs all twelve medians from 36 timed rows, checks the three timing components, repetition IDs, affinity and interval counts, and checks agreement among the archived score digests where present. This check runs in seconds and reads no signals.

| Workload | Archived input to this check | Original campaign | Rows |
| --- | --- | --- | ---: |
| 16 full recordings | full16.csv | E/ms/full_runs.csv, n=16 | 12 |
| 240 clips | clips240.csv | E/ms/runs.csv, n=240 | 12 |
| 240 full recordings | full240.csv | F/ext/runs.csv, n=240, timed cut1, cut16 and faiss | 9 |
| 240 full recordings | ../tables/cpu-full.csv | G/general/audio.csv, full dimension | 3 |

The three local CSVs retain the original columns for repetitions 1–3. The fourth file has no answer digest column. The [recovered output digests](../evidence/cpu-output-digests.csv) include the three 400-dimensional trials. The [screen counts](../evidence/faiss-screen.csv) preserve both coarse and refined hit counts by edge and chunk. A fresh run checks its outputs against the full240 reference digest. There are 66, 920 and 986 intervals respectively. Use the E campaign for the two smaller workloads. Later full-length trials include overlapping sizes with different timings.

## External method replay

Use Windows 11 with Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, Numba 0.61.0, psutil, threadpoolctl and faiss-cpu 1.12.0. Set each output argument to a new, private directory outside the artifact. Intermediate files there may include derived signal arrays. The two external stacks can run separately. The Java methods require a JDK 17 and the user-built runtime in [transfer/ms9](../transfer/ms9), using that directory's dependency and build instructions. The launcher compiles the original RangeBench entry class separately against that runtime to preserve its EEG configuration key. The adapter uses the [MS-Index revision](https://github.com/JdHondt/MS-Index/tree/7608ff4e0894838ffbb795a5d1e9d065e2e024e4) identified by the transfer package.

Use only the local [Auditory EEG 1.0.0](https://physionet.org/content/auditory-eeg/1.0.0/) release layout described in [resident](../resident/README.md). Each command loads the auditory pairs and checks the hashes before the benchmark. No motor recordings are needed here. Supply the path in place of AUDITORY_ROOT. Default CPU affinity is logical processor 3, configurable with `--core`.

    python -B replay.py full16 direct AUDITORY_ROOT NEW_DIR_1
    python -B replay.py full16 sweep AUDITORY_ROOT NEW_DIR_2
    python -B replay.py clips240 direct AUDITORY_ROOT NEW_DIR_3
    python -B replay.py clips240 sweep AUDITORY_ROOT NEW_DIR_4
    python -B replay.py full240 faiss AUDITORY_ROOT NEW_DIR_5
    python -B replay.py full240 flat400 AUDITORY_ROOT NEW_DIR_6

Keys are ordered by experiment suffix and then participant. The 16-record prefix is ex01_s01 for participants 01–16. Each 15-second query starts at sample 7,500. The matching source crop starts at 7,500 plus the aligned origin minus the nominal lag, which cycles from −450 to 450 in steps of 60. The original zero-based offsets and hashes are in crops.csv. Both sides have 3,000 samples per clip. The full workloads preserve all samples.

## Settings and boundaries

- All external engines probe contrasts 01 and 23 at starts 2,000, 4,001, … with width 400, step 2,001 and correlation threshold 0.95. The verifier compares all maximal intervals and rational weakest scores using the resident CPU implementation. The launcher checks the resulting digest after every full trial.
- **direct** uses MS-Index radius termination with ADHOC, variance splits, one pivot, 40% frequency contribution, 0.05% leaf capacity and seed 1. **sweep** uses MVMASS with FFT caching. The squared distance threshold is 800 × (1 − 0.95 + 10⁻⁷). Both use one active Java processor, one JTransforms thread and a 2,350 MiB heap.
- **faiss** uses 25 orthonormal block indicators of length 16 plus the residual norm. **flat400** uses all 400 dimensions, eight source recordings per chunk, database block 16,384 and query block 256. Both use single-threaded IndexFlatIP at 0.9499 and recheck original-space correlation at 0.9499999. The 400-dimensional campaign warmed up with two recordings per side. The other methods used a full untimed run.
- **cut1** and **cut16** denote the Packet CPU kernel at batch sizes 1 and 16, source step 160 and phase packet width 80. These rows support the archived timing audit. Their original Windows MKL-bound fused DLL and build chain are outside this package.
- Report the median of three build + lookup + verification totals. Exclude data loading, language crossings, startup and output. The shared verifier replaces the old scale-hoisted implementation in the replay, which can affect timings. On the original machine each full-dimensional Faiss run took about eight minutes. Fresh results go to new.csv.

Packaging checks covered the 36 archived rows, all 480 clip hashes and a two-pair Faiss contraction smoke test. The six complete external runs and the Java build have not been repeated during packaging.
