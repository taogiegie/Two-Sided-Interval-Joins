# Cross-domain workload provenance and reconstruction

## What a record represents

An input job has an archive X and queries Y. Shapes are (number of records, 6, samples), with finite binary64 values. For ordered channels 0 to 3, the six rows are the pointwise channel differences 0−1, 2−3, 0−2, 0−3, 1−2 and 1−3. This step is distinct from temporal first differencing, which applies only to explicitly identified sensor workloads. A signed lag d maps query window start t to archive window start t+d. Construction labels describe known alignments, while the search enumerates qualifying intervals at all legal lags. ID and lag labels never determine eligibility.

The names below refer to workloads. Many share the same underlying observations. X × Y gives record counts and N/M gives samples per archive/query record. Check input arrays against [the recorded shapes and SHA-256 digests](../transfer/input.json) before timing. See [the reproduction commands](../transfer/README.md). Avoid writing benchmark replays into the archived result files.

## Four parameter-sweep workloads

Each has N=M=4,096. A complete 4,396-point block yields two views starting 300 samples apart. Offsets alternate between (0,300) and (300,0) according to parity of block index plus group index. There are 3,796 aligned samples. In particular, W=800 and K=3,001 require 3,800 samples, four more than this known alignment supplies. Another lag could still qualify.

| Job | X × Y | Source and interpretation |
|---|---:|---|
| marketpair | 20 × 20 | January 2024, Binance spot X and USD-M perpetual Y. Two disjoint four-asset groups per time block. Real paired values with controlled offsets. |
| holdpair | 20 × 20 | July 2024, same protocol on eight different assets. This later period had already been examined before the factorial sweep. |
| ettcrop | 30 × 30 | [ETDataset](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small) ETTm1 and ETTm2, 15-minute measurements. Each side uses the same site within each pair. The first four load fields HUFL, HULL, MUFL, MULL enter as levels. Each site contributes 15 blocks, with no extra perturbation. This controls for same-source overlap. |
| bjpair | 11 × 11 | [UCI Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G), hourly TEMP, PRES, DEWP, WSPM levels. Contemporaneous station pairs Aotizhongxin / Changping and Gucheng / Huairou contribute 6 and 5 blocks. The mixed-unit contrasts are numerical tests. They carry no physical interpretation as unit-consistent differences. |

The Beijing builder validates all 12 source time grids. It excludes a site if more than 1% of all rows match a retained site's four fields within 0.001, then pairs adjacent retained sites, leaving the fifth site unpaired. Blocks never span a missing sample. The ET and Beijing workloads use neither temporal first differences nor added noise.

## Thirteen batched joins

Each replay uses a fixed, fully populated archive. Each query index occurs exactly once in a pass, although the timing protocol repeats passes. For ordering and batch sizes, see [the batch scheduler](../transfer/stream10.py) and the batch and order columns in transfer.csv. In stream10.py, file order follows stored indices, random order uses seed 36829, and time order sorts market views by query start or vintage by historical block and record ID. Autumn already has contiguous chronological batches. File order for the EEG jobs follows record identifiers. These are historical batch experiments, with no user request trace, ingestion cost or inter-arrival waiting time.

| Job | X × Y | N/M | Source and treatment |
|---|---:|---:|---|
| marketviews | 140 × 140 | 4096/4096 | January market data, all 14 constrained four-asset views per block, including both marketpair groups. |
| holdviews | 140 × 140 | 4096/4096 | July market data, including both holdpair groups. |
| autumn | 420 × 420 | 4096/4096 | October–December 2024 on eight additional assets. Thirty chronological blocks of 14 queries. |
| gasraw | 220 × 276 | 4096/3696 | Gas levels, cropped and perturbed queries. |
| pamraw | 84 × 105 | 4096/3696 | PAMAP2 levels, cropped and perturbed queries. |
| motionraw | 156 × 195 | 4096/3696 | MHEALTH levels, cropped and perturbed queries. |
| gas4096 | 220 × 276 | 4096/3696 | Gas temporal first differences, cropped and perturbed queries. |
| power4096 | 72 × 90 | 4096/3696 | Electricity temporal first differences, cropped and perturbed queries. |
| eegcheck | 96 × 96 | 28098/24000 | First 96 eligible auditory EEG record IDs. Filtered versions of real records. |
| eegnext | 96 × 96 | 27805/24000 | Next 96 eligible IDs from the same auditory EEG source. |
| smoothmove | 30 × 30 | 23700/23700 | MHEALTH levels from 24,000-point blocks, alternating ±300 offsets. Same-source crops with no smoothing, temporal differencing, noise or archive omissions. |
| vintage | 896 × 896 | 3700/3700 | Two published snapshots of daily industry returns with common dates and overlapping four-industry views. |
| many | 1320 × 1656 | 4096/3696 | Controlled stress test over gas first differences, with 24 views per block, query perturbation and whole-block archive omissions. |

### Market workload family

[Binance Vision](https://data.binance.vision/) one-minute closes are denominated in USDT. The builders check calendar grids and every time stamp, compute natural logarithms from decimal strings at precision 38, convert to binary64 and then take the six channel differences. Each edge thus represents the log price ratio of two assets. The paired markets have related prices and share the same venue. No noise, smoothing, interpolation or time differencing is applied. Month and asset changes are confounded.

| Period | Asset order, zero based | Complete 4,396-minute blocks | Excluded tail |
|---|---|---:|---:|
| January | BTC ETH LTC XRP BNB ADA SOL DOGE | 10 | 680 minutes |
| July | LINK AVAX DOT BCH ATOM NEAR APT UNI | 10 | 680 minutes |
| October–December | XLM ETC FIL AAVE SUI INJ OP ARB | 30 | 600 minutes |

The two disjoint groups are indices 0–3 and 4–7. Expanded views use all 14 sorted four-element subsets whose index XOR is zero. Any two groups share at most two assets. January and July store group-major records. Autumn stores block-major records, with index 14b+g for group g and batch b. Each batch has seven lags of each sign. In the default 14-query grouping its logical timestamp is the last actual query close in the batch. The archive may contain observations later than this close, as intended for retrospective retrieval. Other batch sizes or random order serve as controlled scheduling tests.

### Sensor prefixes and controls

The four UCI inputs are pinned **partial downloads**. The A8 generator decompresses the first usable DEFLATE member and stops at the last complete line. Archive-level CRC checks are unavailable. The first member, row selection and byte prefix matter for exact reconstruction. The header and time or label columns are omitted. Columns below are zero-based indices in each raw table.

| Input | Level control | Short difference series | Long difference series |
|---|---|---|---|
| u0.zip | motionraw | motion4096 | motion8192 |
| u1.zip | gasraw | gas4096 | gas8192 |
| u2.zip | powerraw | power4096 | power8192 |
| u3.zip | pamraw | pam4096 | pam8192 |

| Family | Pinned source, extracted shape | Original columns | X × Y for 4096 | X × Y for 8192 |
|---|---|---|---:|---:|
| motion | [MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset), mHealth_subject1.log, 161280 × 20 | 0,1,2,5,6,7,14,15,8,9,10,17,18,19,11,12,13,20,21,22 | 156 × 195 | 76 × 95 |
| gas | [Gas Sensor Array under Dynamic Gas Mixtures](https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures), ethylene_CO.txt, 283157 × 16 | 3–18 | 220 × 276 | 108 × 136 |
| power | [ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014), LD2011_2014.txt, 14783 × 370 | 1–370 | 72 × 90 | 24 × 30 |
| pam | [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring), Protocol/subject101.dat, 92948 × 36 | 12 consecutive fields starting at 4, 21 and 38 | 84 × 105 | 21 × 27 |

For these four families, a numeric suffix N means successive temporal differences of N+1 original values per channel. A raw suffix means the first 4,096 level samples in each 4,097-sample stride. For either variant, the code groups four consecutive selected fields, ignores leftover columns and discards blocks with nonfinite samples or a channel standard deviation below 1e−9. Query q takes N−400 samples at offset 101+(79q mod 211). Independent Gaussian noise scaled by 0.02 times each cropped channel's population standard deviation is added before constructing the six edges. Pseudorandom seeds for motion, gas, power and pam are 822–825, reset per variant. The source is omitted when q mod 5 equals zero, retaining that query. Numeric variants have N/M equal to 4096/3696 or 8192/7792. The raw control for each family has the same record counts as its 4096 variant. In particular, raw does not imply an untouched query.

The many generator greedily selects the first 24 lexicographically enumerated four-column subsets with pairwise intersection at most two. It uses 69 nonoverlapping gas blocks of 4,097 samples. It takes temporal differences before the same crop and perturbation rule with seed 23331, and omits the entire source block whenever its zero-based block number is divisible by five. The 1,656 queries share source observations. The additional mixed workload concatenates the four 4096 jobs in motion, gas, power, pam order, resulting in 532 × 666 records with 4096/3696 samples.

### EEG and published revisions

The [PhysioNet auditory EEG archive, version 1.0.0](https://doi.org/10.13026/ps31-fc50) contributes 240 record pairs. The [auditory input builder](../engine/prepare_eeg.py) processes Raw at 200 Hz with a first-order 1–40 Hz Butterworth bandpass and a 50 Hz notch (Q=30), both applied forward and backward. Published Filtered channels are reversed to align with the input ordering. Both sides then use channel differences. The original archive documents one pair reconstructed from public CSV, included in eegcheck. Of the 237 pairs with at least 24,000 points on both sides, sorted eligible IDs 0–95 form eegcheck and 96–191 form eegnext. Each side takes its own shortest common prefix within the selected records. The two groups have disjoint record IDs and share one participant ID among the nine represented in each. There is no injected noise in either batch.

The [Kenneth French daily 49-industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) use the [202412 snapshot](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html) and pinned 202610 version, both value and equal weights. The complete common trailing 24,000 trading dates are partitioned into six 4,000-date blocks. Vintage forms 98 groups from cyclic shifts modulo 49 of (0,1,4,10) and (0,2,9,21). Groups with missing codes −99.99 or −999 are excluded. The two snapshots are trimmed by alternating ±300 dates. The additional finance workload uses 12 disjoint four-column groups per weighting and block before missing-value exclusion. Its query is the updated snapshot slice [233,3851) of each block. Finance has 108 × 108 records with 4000/3618 samples. Both workloads use return levels without another temporal difference or noise.

