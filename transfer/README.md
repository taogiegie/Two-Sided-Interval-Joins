# Cross-domain transfer and matched baselines (Sections 7.4–7.6)

Run from a fresh, writable copy of `transfer/`, with the sibling `tables/` directory available. The source distribution contains preprocessing code, array digests, GPU kernels, CPU adapters and a separate integer-expansion oracle. Data, compiled binaries, JVM libraries and third-party implementations are retrieved or built by the user. Respect each provider's terms. The runners append logs under `res/`. Preserve prior outputs separately before a new run.

## Quick check

Use Python 3.12, NumPy and Numba. Keep assertions enabled. The CPU test synthesizes a four-channel record, invokes the independent integer oracle, and compares it to the width-400 verifier. It needs no downloads. Expect four maximal intervals with score one.

```sh
python -B smoke.py
```

## Inputs and execution

The original timings use Linux x86-64, 19 forked verifier processes, CUDA 12.8, an sm_89 GPU with 48 GiB, PyTorch 2.8.0+cu128, NumPy 2.2.6 and Numba 0.68.1. The historical package versions describe the recorded environment. Use compatible NumPy and Numba builds for your platform. The matched CPU baselines additionally require faiss-cpu (recorded version 1.16.1), threadpoolctl and, for MS-Index, curl and a JDK. Use JDK 17 to compile the pinned Lombok dependency and Java 21 to run. Compilation requires nvcc, Bash and sed. For another GPU architecture edit the sm_89 target in build.sh, build10.py and buildsplit, then revalidate outputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash build.sh
# Small real-data run, limited to two archive and two query records
python -B data9/build9.py --domains ett
python -B prepare.py ettcrop
python -B bench10.py pilot ettcrop 2 base 1 Grid,Strip,GEMM
# Full 4 × 4 × 3 factorial on four collections
python -B prepare.py sweep
python -B run.py sweep
# Independent reference on eight settings per factorial collection
python -B oracle10.py --input . --jobs 4
```

The small pilot still builds the full ETT input and uses the original worker count. Its outputs go to res/pilot.jsonl and res/pilot_400_2001_95.hits. Full jobs validate the record counts, lengths and exact X/Y hashes in input.json. The runners verify each result digest, including the warm-up, against ../tables/transfer.csv. `run.py GROUP DATASET` runs one workload in a group. Omitting DATASET runs the entire group.

January and July 2024 market sources, ETT and Beijing weather use pinned URLs in data9/sources9.json and hold9/sources9.json. Each pair has two 4,096-sample views offset by 300 points within a 4,396-point block. The sweep crosses W in {128, 256, 400, 800}, K in {501, 1001, 2001, 3001}, and positive Pearson thresholds {90, 95, 99} percent. The workload descriptions in [the table guide](../tables/workloads.md) detail groups, crops, fields and sample exclusions.

## Q4 and Table 5

```sh
python -B prepare.py q4
python -B run.py stream autumn
python -B bench10.py match_gpu autumn 0 base 3 Quick,Grid,Cert,Strip,GEMM
python -B fresh/checkanswers.py
NUMBA_NUM_THREADS=20 python -B matched10.py FA400
NUMBA_NUM_THREADS=20 python -B matched10.py FA26
```

The first step downloads the 48 pinned [Binance Vision](https://data.binance.vision/) archives (about 80 MB), checks their checksums, reconstructs all 420 views per side and independently checks prices and timestamps. Use `python fresh/build10.py --offline` with cached archives followed by `python fresh/check10.py` and `python prepare.py autumn` to avoid refetching. The log-close channel differences use decimal precision 38 before binary64 conversion. Fourteen views per chronological block share observations. The complete source remains searchable throughout all 30 batches.

The matched CPU programs read res/stream_autumn.hits from the stream run. They generate candidate windows and call the same finalizer as the GPU plans. The independent oracle in fresh/checkanswers.py can be expensive. Compare the answer count 1,969 and digest `ddcd9f8dc5163db80cccbdda3f5997cbef2c1b514858eeda5eca1d093d823804` with ../tables/matched.csv. FA400 uses full normalized windows. FA26 uses a reduced representation and direct refinement.

For MS-Index obtain [the specified upstream source](https://github.com/JdHondt/MS-Index/tree/7608ff4e0894838ffbb795a5d1e9d065e2e024e4) with its license. Place its project root in `ms9/srcproj/` so `ms9/srcproj/src/main/java/` exists. Java adapters and build-time changes are in ms9/. The builder checks Git blob IDs and Maven hashes, reduces a per-query cache to the current query, and guards stalled tree splits. The sharded variant divides only the archive. Each worker sees every query.

```sh
(cd ms9 && python -B dependencies.py && python -B build.py)
MS9_HEAP=12g python -B matched10.py MS1
MS9_HEAP=12g python -B matched10.py MS16
```

## Sensors, portfolios, EEG and complete scheduling

```sh
python -B prepare.py sensors
python -B run.py wide
python -B run.py axes gas4096 motion4096 pam4096 power4096
```

The four UCI jobs read SHA-256-pinned byte prefixes of ZIP archives. The prefix lengths and hashes in prepare.py identify the exact historical input. Only complete lines from the first usable DEFLATE member are read. Archive-wide CRC is unavailable for partial files. If a provider changes a ZIP, use the original ZIP in u0.zip to u3.zip in the order given in the table guide. The generator distinguishes signal levels and temporal differences, adds Gaussian perturbations scaled to 2% of channel standard deviation, and omits every fifth source while retaining the query. Seeds are 822–825. The 24-view gas stress test omits entire blocks and uses seed 23331.

For the two portfolio jobs, supply the [December 2024](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html) and [October 2026](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) 49-industry daily CSV ZIP snapshots as old.zip and french.zip. The data provider's current file can change. prepare.py requires the pinned snapshots and stops if either digest differs. All unrelated jobs run independently. For EEG first build eegcheck.npz and eegnext.npz under ../engine/inputs/ as described in [the engine guide](../engine/README.md).

```sh
python -B prepare.py portfolios
python -B prepare.py eegcheck eegnext
python -B run.py axes finance
python -B run.py base
python -B run.py stream marketviews holdviews gasraw pamraw motionraw gas4096 power4096 eegcheck eegnext smoothmove vintage many
python -B run.py bal
python -B run.py order
python -B run.py narrow
python -B run.py large
```

Together with the earlier commands these cover all 311 settings. The three final groups replay Q4 in random order or with 7 or 42 queries per batch. Among the 13 standard batches, the markets use 14, vintage uses 64, many uses 138 and the remaining jobs use 16. The bal group partitions verification by query, archive ID and signed lag. All reported durations are seconds. Discard repetition zero, take within-setting medians, and use equally weighted geometric means of baseline/Strip ratios. Build-inclusive runs start from arrays in host RAM. For batches, service excludes the one-time source build. The timing excludes file ingestion, JIT compilation, process startup and answer serialization.

