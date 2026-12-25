# Coordinate traversal for Grid and Strip

This directory is self-contained. It tests the CUDA candidate screens at seven widths. The results cover correctness of candidate retention on the stated inputs. All performance results in the manuscript come from the earlier runs at widths 128, 256, 400, and 800, for which the traversal is unchanged.

## Correction and example

The original quick() in the width-parameterized kernels used (37 i) mod W. Because 37 is prime, the patch chooses stride 1 for multiples of 37 and stride 37 otherwise, as a compile-time constant. This gives a permutation. Under the paper's width bound, every prefix visits distinct coordinates and its exact squared distance is bounded by the full distance.

For W equal to 148, 296, or 592, take x[i] = (−1)^i and flip entries 0 and 37 to make y. Both means are zero. Both squared norms are W. Correlation is 1 − 4/W, above 0.95 for all three widths. The correct squared distance is 8/W. The original traversal repeats both mismatches 37 times and produces 296/W, exceeding the 0.106 screen threshold in all three cases. The example is tested on the actual GPU by repeating each vector and rotating it so both mismatches occur at these offsets in the checkpoint window. With K = 2,001 and W + K − 1 samples there is one eligible lag and one run start. All aligned windows have the same score.

## Reproduction

Run from this directory using Python 3.10 or newer without optimization flags. The first two checks use the standard library and require only seconds.

    python -B verify.py
    python -B check_bounds.py --cuda bench/filter10.cu

The first checks the recorded tables, the exact alternating-vector calculation, agreement of the five copies of the CUDA statistics and distance routines, and permutation coverage for every width from 1 through 800. The second verifies scalar inequalities by rational arithmetic, checks the reviewed source fingerprint and runs finite checks of the slab geometry.

To rebuild and execute the GPU regression, use NumPy, an NVIDIA GPU and a matching CUDA toolkit. Linux requires nvcc on PATH. On Windows set NVRTC_DLL to the full path of the installed NVRTC DLL with the corresponding builtins DLL beside it. Run the following commands from this directory.

    python -B regression.py rerun
    python -B verify.py rerun

The script recompiles bench/probe.cu for each width with C++17, gradual underflow, precise square root and division, and the compute capability of GPU 0. It reconstructs the old line in memory only for the three negative controls. No prebuilt kernel or input download is required. Allow about a minute for compilation and testing on equipment similar to the recorded run. A GPU with a different arithmetic implementation can retain a different number of negatives near the cutoff.

For integration the five included CUDA files already contain the patch. The equivalent unified diff is stride.patch relative to the archived directory containing bench/ and cross_run/driver/. Use one approach only. Recompile from source for the intended width rather than reusing old compiled modules. The experiment's fixed-width W = 400 routines do not require changes.

## Results

The recorded run used an RTX 5070 Laptop GPU, NVRTC 12.8, NumPy 2.2.6 and Python 3.10. All stress pairs are repeated periodically along two matching edges. The oracle converts each stored binary64 sample to an exact integer with a common dyadic scale. The same score applies at every rotation. The three result columns count retained edges, so 2 is required for every positive. A retained negative is a candidate for later verification.

| Widths | Pairs | True positives | Exact ties | Missed positives in any screen |
| --- | ---: | ---: | ---: | ---: |
| 128, 256, 400, 800 | 1,884 | 1,083 | 480 | 0 |
| 148, 296, 592 | 1,413 | 810 | 360 | 0 |
| All seven | 3,297 | 1,893 | 840 | 0 |

The first four widths matched all fields of the archived 1,884-row RTX 6000D boundary table. The full set uses 157 cases for each width and each threshold in {0.90, 0.95, 0.99}. Grid, Strip-7 and Strip-31 forwarded 1,029, 1,026 and 1,026 negatives, respectively. The separate three alternating controls reproduced the original rejection and passed after correction on all screens.

- recorded/gpu-boundary.csv contains the 3,297 primary rows. The tau column is an integer percentage.
- recorded/alias-controls.csv contains the paired original and patched runs for the three additional controls.
- recorded/summary.json records versions, kernel fingerprints and counts.
- stimuli.py retains the prior stress generator and exact oracle. bench/driver.py retains the prior host transformations and GPU invocation logic.

