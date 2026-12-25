# Experimental measurements and plotting scripts

The figure1/ and figure9/ directories contain plotting code and input data for two experiments. The tables/ directory contains aggregated measurements for matched comparisons, parameter sweeps and stress tests.

## Check and regenerate

From this directory, run the following commands in Python. The consistency check uses only the standard library. For the plots install NumPy, Matplotlib 3.8 or newer, and a Times-compatible font.

    python check_results.py
    python figure1/lead.py
    python figure9/supplement.py

No data downloads, GPU or environment variables are needed. The default plot scripts read the local data files and write PDF, SVG and PNG beside each script. The optional paths for re-extracting inputs from the full run archive are unnecessary.

## Reading the data

Q4, EEG A and EEG B have the file labels autumn, eegcheck and eegnext. Strip7 is Strip with seven probe pairs. Strip0 uses the shared endpoints. cuVSflat denotes exhaustive inner-product search with expansion of saturated rows. cuVSrange uses thresholded pairwise products (Dense). Sieve denotes +S. PacketSieve is Packet+S.

Figure 1a uses a separate 30-batch replay with 19 verifiers. Figure 1b uses the median-total trial of five on the RTX 6000D with 16 verifiers. Its two stacked components are from the same trial. Minima and maxima give the whiskers. The main.csv columns include separate medians and need not sum to the total.

Figure 9a includes both builds. Figure 9b sums six new query batches per trial after one source build. Figure 9c subtracts cumulative time medians for two plans on each of the same two EEG inputs. Figure 9d uses geometric mean speedups over 20 conditions per channel count. Multi-channel timings start with resident input. The comparison is between two triangle filters with the same final verifier.

## Evidence map

- main.csv covers build-inclusive and layout-ready executions. fresh.csv reports service medians.
- twin.csv keeps bidirectional expansion fixed. Its Grid row is the single-checkpoint control in this experiment. probes.csv reports nine-trial resident scan medians in milliseconds. Table 6 combines the latter with bulk join times from main.csv.
- cross-card.csv compares within-machine ratios. Old refers to the 4090 D, new to the 6000D.
- depth.csv compares four plans with one build and up to twelve executions. blocks.csv and decision.csv report the shorter reuse experiments and policy analysis.
- multichannel.csv contains the channel sweep. Rows with case equal to all aggregate the five conditions. boundary.csv contains the separate stress checks for three filters at the four original benchmark widths. The extended tests are in the stride directory.

The check recomputes selected results from the archived tables. For fresh runs, see the [matched GPU experiments](../engine/README.md), [transfer suite](../transfer/README.md) and [resident Packet](../resident/README.md). Each guide identifies its input datasets and environment.
