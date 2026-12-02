# Data and usage guide

## Key fields and arrays

| Field | Meaning |
| --- | --- |
| `site / sites` | Site identifier; analysis includes only 4-3, 5-1, 6-5, 6-8, 7-3 |
| `K` | 1-min clips per site, date and half-hour slot; integers 1–21 |
| `n` | Number of draws (1000) in machine summaries; distinct from aggregation count n in presentation Table 1 |
| `ensemble_id` | main_saved_1000 and independent_1/2/3, evaluated separately |
| `operator / operator_label` | Target identifier and descriptive English label |
| `coordinatewise_median` | Original-scale median |
| `coordinatewise_arithmetic_mean` | Original-scale mean |
| `unit_sum_coordinatewise_median` | Normalized median; CLI alias unit_median |
| `unit_sum_arithmetic_mean` | Normalized mean; CLI alias unit_mean |
| `distance / D_absolute_deviation` | Absolute deviation of reconstructed inter-window distance from baseline |
| `both_surfaces / E_both_surfaces` | Maximum of the two window-specific RMS errors; CLI alias surface |
| `E_July / E_December` | Window-specific diel structure RMS errors |
| `D_reference / D_sparse / D_signed_deviation` | Baseline distance, subset distance, and signed subset-minus-baseline difference |
| `arrangement_id / replicate_id` | Draw identifier for a saved permutation; consult NPZ ID arrays for indexing |
| `tolerance / required_count` | Task error tolerance and required passing count (950) |
| `pass_count / pass_fraction / qualifies` | Passing count, count/1000, and whether K qualifies |
| `qualified_K` | Complete semicolon-separated qualifying set; an empty field is an empty set |
| `tolerance_threshold_950` | 950th smallest of 1000 errors; no interpolation |
| `error_p025 / error_q25 / error_median / error_q75 / error_p975` | Descriptive linearly interpolated quantiles; not a substitute for the critical tolerance |
| `psd` | 5 sites × 10 dates × 48 slots × 30 minute positions × 64 bands; unavailable positions are NaN |
| `common_mask` | Boolean site × slot × minute mask of availability common to all ten dates |
| `slot_index / sample_offset_minutes` | Slot index 0–47; integer minute offset 0–29 within a slot |
| `civil_datetime / actual_start_datetime` | Timezone-aware timestamps; +00:00 denotes UTC; local time is UTC+8 |
| `season_window` | Legacy summer/winter labels denote July/December observation windows, not entire seasons |
| `errors` | Complete-K NPZ axes: draw × target × K × site × task |
| `window_errors` | Complete-K NPZ axes: draw × target × K × site × window |
| `signed_distance` | Complete-K NPZ axes: draw × target × K × site |
| `batch` | Four batches summarized separately; main corresponds to main_saved_1000 in legacy summaries |
| `both_pass_count / joint_pass_fraction` | Paired joint pass count and its fraction of the 1000 draws |
| `joint_qualifies / qualified_K` | K with at least 950 joint passes; complete sets use semicolon-separated integers |

See `data_inventory.json` for array keys, shapes and CSV columns.

## Presentation tables and notes

## Table 1. Four within-slot spectral targets and their relative spectra.

`results/tables/main_1.csv`

C(v) divides the vector by its component sum; p_i=C(x_i) is a clip-level relative composition. The spectral sum is the sum of 64 band-average PSD values. n is the number of clips aggregated: K for a subset and 21–30 common candidates for a full baseline. med denotes a coordinatewise median, averaging the two central values for an even count.

## Table 2. Complete qualifying K sets by site, target and task.

`results/tables/main_2.csv`

K is the number of one-minute clips per site, date and half-hour slot, evaluated at every integer from 1 to 21. Distance and structure tolerances are 0.01 and 0.10. A K qualifies at 950 or more passing draws out of 1000. Ranges include all integers; a dash is an empty set. An asterisk marks a set differing from at least one independent batch (Table S4A). Each target has its own full-candidate baseline.

## Table 3. Single-task minima and complete joint qualifying sets for the normalized mean.

`results/tables/main_3.csv`

Main batch only. Single-task qualification requires at least 950/1000 draws meeting that task tolerance. Joint qualification counts draws meeting distance error <=0.01 and both window errors <=0.10 simultaneously, requiring at least 950 such draws. The reported joint pass rate is at the minimum joint qualifying K. All qualifying K values from 1 to 21 are included. See Table 2, Table S2B and Table S4 for single-task sets, paired counts and batch stability.

## Table S1. Full-sample baseline distances by site and spectral target.

`results/tables/S1.csv`

Distances are dimensionless RMS values in natural-log CLR coordinates, displayed to six decimal places.

## Table S2A. Paired task pass counts at K=10, 15 and 21.

`results/tables/S2A.csv`

Distance and structure tolerances are 0.01 and 0.10. Each row partitions 1000 main-batch draws for one site and K; both task errors use the same selected recordings. The four counts are mutually exclusive and sum to 1000.

## Table S2B. Joint pass counts within the intersection of the two single-task qualifying sets.

`results/tables/S2B.csv`

Each cell gives the joint pass count among 1000 paired main-batch draws, with the same tolerances as Table S2A. A count of at least 950 qualifies. A dagger marks counts below 950. A dash means K lies outside the intersection of the two single-task qualifying sets and can therefore be excluded. K=1–11 lies outside that intersection at every site and is omitted.

## Table S3. Paired task pass counts for nine tolerance combinations at K=10.

`results/tables/S3.csv`

All tolerance combinations reuse the same 1000 paired main-batch errors. The 0.01 distance and 0.10 structure row matches Figure 3 and the K=10 rows of Table S2A. Each row sums to 1000.

## Table S4A. Single-task qualifying sets in the main and three independent batches.

`results/tables/S4A.csv`

Each of four batches has 1000 draws. Within a draw, K=1–21 uses nested subsets of the same selected-position ordering. Qualification requires at least 950 passes. Ranges include all integers, commas separate disjoint values, and a dash means empty. Candidate recordings and fixed baselines are shared; orderings are generated independently between batches. Batches are evaluated separately.

## Table S4B. Joint qualifying sets for the normalized mean in four batches.

`results/tables/S4B.csv`

A joint pass requires distance error <=0.01 and both window reconstruction errors <=0.10 in the same draw. Each batch/site/K has 1000 paired evaluations; at least 950 joint passes qualifies that K. Each batch is evaluated separately; ranges include all integers.

## Table S5. Median window-specific reconstruction errors at K=10.

`results/tables/S5.csv`

At K=10, each draw is compared with its target-specific full baseline separately for July and December. Each column reports the median of 1000 window-specific RMS errors to six decimals. Figure 2 instead takes the maximum of the two window errors within each draw, then the median across draws; the maximum of the two column medians is not that task statistic. The 40 window-specific medians range from 0.0163 to 0.284, with median 0.0812.
