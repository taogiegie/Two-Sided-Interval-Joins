# Section 7.1 • Resident Packet experiment

This directory contains the two measured CUDA kernels, packet planning policies, signature construction, CPU verification and the 20-trial schedule used for the four resident rows. Use a fresh copy of the directory for the full replay. All input waveforms stay with their providers. The scripts work with local files and perform no downloads. Keep Python assertions enabled.

## Offline check

With NumPy, SciPy and Numba installed, run `python -B smoke.py` from this directory inside the artifact tree. It takes a few seconds. It exercises the exact CPU verifier on synthetic data, checks packet planning and recomputes the four medians from `../tables/resident-trials.csv` against `../tables/resident.csv`. It uses interpreted CPU code and does not require PyTorch, CUDA or patient data.

## Inputs and preparation

Obtain [Auditory EEG 1.0.0](https://physionet.org/content/auditory-eeg/1.0.0/) and [EEG Motor Movement/Imagery 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) under the providers' terms. Use the original release directory layout. The first command below takes the auditory root containing `WFDB_Files/Raw_Data` and `WFDB_Files/Filtered_Data`, followed by the motor root containing the S001 through S109 directories. A flat motor directory is also supported. Only the EDF files listed in `motor.sha` are needed. For the missing pair s01_ex01_s01 retain `Raw_Data/s01_ex01_s01.txt` and `Filtered_Data/s01_ex01_s01.csv`. The converter reads columns 1–4 after the header, truncates to little-endian signed int32, and checks both hashes.

The original base preparation used Windows, Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3 and Numba 0.61.0. From the fresh working copy, run the following command with your local dataset directories.

    python -B prepare.py base AUDITORY_ROOT MOTOR_ROOT

This copies the 1,526 checksum-verified motor files into a new `data/edf` and creates the two base arrays in `data/src` and `data/qry`. It checks the input and binary64 hashes of the 240 auditory and 271 motor pairs in `sources.csv` and `queries.csv`. These manifests preserve the original permutation and offsets. If preparing on Windows, transfer the resulting data directory and the code to the Linux host. Preprocessing can differ at the last bit across platforms. A checksum failure stops the replay. Use the recorded environment to reproduce the original bytes.

Base auditory records use a 1–40 Hz bandpass followed by a 50 Hz notch on the raw side. The filtered release is reversed in channel order. For motor data the first group contains T7, F8, Cz and P4. The other 60 electrodes form 15 disjoint four-electrode groups in file order. The pipeline resamples to 200 Hz, applies a 3–32 Hz bandpass, and builds six pairwise differences. The seeded query generator crops and perturbs the motor measurements. The source contains 240 auditory records and 1,526 × 16 motor groups. The query side has the same cardinality. Seed metadata in `motor_truth.csv` is used only when preparing the audit table. Retrieval reads no injected labels.

## Full run on Linux

The archived configuration used Python 3.12.3, CUDA Toolkit 12.8, PyTorch 2.8.0+cu128, RTX 6000D, 25 CPU cores, 92 GiB host RAM, Linux fork workers and 21 CPU verifiers. Allow at least 50 GB working space in addition to the downloaded releases. Use a dedicated environment with nvcc available. The wheel index is needed only for dependency installation. In a fresh copy with the verified base data run the following commands.

    python -m pip install -r requirements.txt
    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    ulimit -Sn 32768
    python -B prepare.py expand
    nvcc -arch=sm_120 -O3 --shared -Xcompiler -fPIC branch.cu -o branch.so
    nvcc -arch=sm_120 -O3 --shared -Xcompiler -fPIC team16.cu -o team16.so
    python -B -u run.py

Expansion builds the original first batch of 1,766 queries and 15 further batches of 1,526 queries. It checks ordered manifest digests over record IDs, side, length, payload hashes and packet counts for all 49,312 rows, then writes `output/ready`. The two-stage build avoids persisting redundant intermediate source signals. The program uses local file paths relative to its working directory. Run only in a trusted fresh directory. The measurement creates a new `results/` directory and refuses to reuse one.

## Reading the results

Each trial times planning, GPU scanning, candidate processing and overlapped CPU verification after the waveforms and GPU signatures are resident. Setup, sorting, digest verification and report writing are outside the timed section. All trials require 24,383 output tuples with the same archived SHA-256 over sorted answers including the rational score. A capacity overrun or mismatch fails the run. The archived schedule took roughly six minutes for the 20 timed and warm trials together, plus separate preparation, JIT compilation and transfer.

| Kernel | Policy | Main-table label | Historical median (s) | Packets |
| --- | --- | --- | ---: | ---: |
| branch | branch | Base, Cost | 14.553 | 315,901 |
| team16 | branch | New, Cost | 12.867 | 315,901 |
| team16 | few | New, Minimum | 26.058 | 227,820 |
| team16 | prob_512_500 | New, Cost-512 | 12.840 | 304,152 |

Read `results/summary.csv` for the new medians. Select the main7 batch and timed phase of `../tables/resident.csv` for comparison. The first four trials warm each method once, leaving four measurements per row. The archived timing values above are reference measurements. Processor, build and runtime differences can change the timings.

The packaging check reproduced the base payload hashes on the 511 local pairs and exercised the CPU smoke test. Full archive expansion and GPU measurement require the Linux environment above and have not been repeated during packaging.

