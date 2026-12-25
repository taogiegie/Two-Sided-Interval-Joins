# Same-device GPU comparison

This directory covers the build-inclusive comparison, the checkpoint control, the width-400 probe ablation, the layout-ready comparison and repeated executions. Run commands from this directory with assertions enabled. The measurements in the paper use W = 400, K = 2,001, threshold 0.95 and an energy floor of 1e-12. The archive's variable-width kernels now use sequential traversal for multiples of 37. This preserves the measured width-400 order.

## CPU smoke test

With Python 3.10 or newer, NumPy and Numba, run

    python -B smoke.py

The first run can take tens of seconds for JIT compilation. A deterministic four-channel identity pair has one eligible lag and exactly four maximal intervals with rational score 1. The test verifies the preprocessed input and answer formats, exercises both simulated external adapters including saturation and cutoff behavior, and compares the diagonal and checkpoint verifiers. Temporary arrays and caches are discarded. This is a CPU-only check.

## GPU environment

The benchmark targets Linux x86-64, Python 3.12, CUDA 12.8 development tools including nvcc, CUDA headers and an NVIDIA GPU. The original full comparison used a single RTX 6000D with 16 CPU verifier processes. The source tree must be writable to compile device modules and cache JIT code. Use a separate copy for concurrent runs. Windows precompiled GPU modules are excluded. The Python packages in requirements.txt reflect the tested environment. In the historical cuVS jobs, the toolkit used for compilation was CUDA 12.8 and the library runtime reported 12090 with driver API 13010. Set up the preprocessing and GPU environments separately if needed.

    python3.12 -m venv .venv
    . .venv/bin/activate
    python -m pip install --extra-index-url https://pypi.nvidia.com -r requirements.txt
    python -m pip check
    python -B smoke.py
    python -B bench/boundary.py run/boundary

The last command compiles the standalone CUDA screen for the original four widths. The companion traversal regression expands it to seven widths and separate alias controls.

## Synthetic GPU run

Run these commands in engine/ on the Linux host after the environment checks. A new demo directory holds four records and four cropped queries. The constructed input has 16 exact intervals, all with lag +256 and score one. The CPU oracle verifies those answers before writing the demo files. The suite compares every listed method to the same answers. A synthetic input tests integration, not throughput.

    python -B example.py demo
    python -B bench/suite.py demo/demo.npz demo/stream_demo.hits run/demo --workers 1 --reps 1 --methods Grid,CP,Strip7,Packet,PacketSieve

## Rebuild the measured inputs

Use a fresh inputs directory. The two EEG jobs only need [Auditory EEG 1.0.0](https://physionet.org/content/auditory-eeg/1.0.0/). Follow the [source layout](../resident/README.md) for the auditory files. Use the CPU dependencies in ../requirements-cpu.txt for filtering. Each file is checked against the recorded input and processed digests. The builder sorts the 237 eligible record keys, selects consecutive groups of 96 and takes the common prefix of each side separately. The market job uses 48 public, checksum-pinned monthly archives. See [the transfer instructions](../transfer/README.md). All commands below start in engine/.

    python -B prepare_eeg.py /path/to/auditory-eeg/1.0.0
    (cd ../transfer && python -B prepare.py q4)
    mkdir -p inputs
    cp ../transfer/fresh/autumn.npz inputs/autumn.npz

The independent CPU oracle in [transfer/oracle10.py](../transfer/oracle10.py) scans a fixed query grid and recomputes survivor runs with integer arithmetic. Read its numerical assumptions before adapting it to other inputs. The --integer-grid option skips floating-point pruning. Generating full answers can be expensive. Run the small prefix first.

    python -B reference.py inputs/autumn.npz inputs/pilot.hits --prefix 6
    python -B bench/suite.py inputs/autumn.npz inputs/pilot.hits run/pilot --n 6 --q 6 --workers 1 --reps 1 --methods Grid,CP,Strip7,Packet,PacketSieve

This six-by-six prefix returns 24 intervals. Supply the same prefix size to both stages. Generate full reference files for the campaigns below, or run one command for just the selected workload.

    python -B reference.py inputs/autumn.npz inputs/stream_autumn.hits
    python -B reference.py inputs/eegcheck.npz inputs/stream_eegcheck.hits
    python -B reference.py inputs/eegnext.npz inputs/stream_eegnext.hits

Each full result is checked against the archived number of tuples and SHA-256 of the sorted tuples. The expected counts are 1,969, 402 and 392, respectively.

## Input format

Place authorized arrays and independently checked answers in inputs/. The names used in the commands are:

| Name | Sources and queries | Source samples | Query samples | Smaller prefix per side |
| --- | ---: | ---: | ---: | ---: |
| autumn | 420 | 4096 | 4096 | 84 |
| eegcheck | 96 | 28098 | 24000 | 48 |
| eegnext | 96 | 27805 | 24000 | 48 |

- NAME.npz must contain X and Y, finite float64 arrays of shape (views, 6, samples) with at least 2,400 samples and maximum absolute entry 1e12. X contains sources, Y queries. Each view stores differences channel i minus channel j in order 01, 23, 02, 03, 12, 13.
- stream_NAME.hits is a JSON array. Each row contains zero-based query ID, source ID, signed lag (source minus query), triple index, inclusive query sample start, exclusive query sample end and a string representing the reduced rational minimum squared correlation. Triple indices 0 through 3 correspond to 012, 013, 023, 123. For an integer score use e.g. "1". The loader filters the full answers by the requested leading record counts.
- The repository distributes the builders and checks. Keep downloaded signals, generated arrays and answer files local. For distinct query batches see serve_gpu.py. For the 64-channel experiment see [the channel instructions](../README.md#channel-experiment).

## Execution

Use fresh result directories. For example, run the following on the full market input. Substitute eegcheck and eegnext for the two EEG workloads. The 13-path bulk command accepts --n 84 --q 84 or --n 48 --q 48 for the smaller prefixes. The checkpoint command takes only --n and uses that count on both sides.

    name=autumn
    data=inputs/$name.npz
    truth=inputs/stream_$name.hits
    python -B bench/suite.py "$data" "$truth" run/bulk --workers 16 --reps 5 --block 200000 --methods Grid,CP,Strip0,Strip1,Strip3,Strip7,Strip15,Strip31,Packet,PacketSieve,cuVSflat,cuVSrange,GEMM
    python -B bench/twin.py "$data" "$truth" run/twin --workers 16 --reps 5
    python -B bench/experiment.py "$data" run/probes --truth "$truth" --reps 9 --tau 95
    python -B bench/fixed.py "$data" "$truth" run/fixed --workers 16 --reps 5
    python -B bench/reuse.py eegcheck run/reuse --workers 16 --reps 5 --depth 12
    python -B bench/reuse.py eegnext run/reuse --workers 16 --reps 5 --depth 12

A pilot with --n 16 --q 16 for autumn or --n 6 --q 6 for EEG is useful before the full bulk run. Aggregate JSONL by input, method and, where applicable, execution count. Exclude rep 0 from timing. Take the median total in seconds for each method before computing ratios. Probe times are in milliseconds. Compare cumulative medians for repeated executions. The policy field in reuse.py is an earlier shape heuristic. The manuscript's build-plus-ready predictor uses separate bulk and fixed timings. The cuVSrange label refers to thresholded pairwise products. CP in suite.py uses direct bidirectional expansion, and twin.py holds that expansion fixed for every compared screen.

The scripts check exact answer equality against the supplied reference. A mismatch or candidate overflow invalidates that run. Rebuilding the source may produce new kernel hashes. The reported timing measurements are archived runs. The CPU checks test the input, reference and verifier paths. GPU timings in this release come from the archived measurements.

## Distinct-batch service

For the six-batch service experiment each pass builds a source index once and processes disjoint query batches. Run from engine/ on a Linux GPU host with the full input and answer files. Each command writes a different JSONL file and refuses to overwrite it.

    python -B serve_gpu.py autumn run/fresh --reps 5
    python -B serve_gpu.py eegcheck run/fresh --reps 5
    python -B serve_gpu.py eegnext run/fresh --reps 5

Sum the six batch times per method and repetition before taking medians. Report the source preparation time separately.
