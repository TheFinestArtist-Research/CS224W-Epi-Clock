# E12: STRING edge products around the frozen MLP

Completed and audited 2026-11-09 UTC. **The real STRING-product primary fails the fixed development screen.** Its mean-unit cohort MAE is 3.597588 years versus 3.603146 for the original pooled-selected MLP, but seed 0 worsens and both rewire0 (3.577552) and random within-S products (3.593541) have lower overall cohort MAE. No control is promoted to a new primary. This result does not establish equivalence or impossibility for other graph models.

The [fixed plan](PLAN.md) defines the estimator and comparisons. Fifteen previously inspected, overlapping development units comprise three seeds and five folds; outer-test rows do not enter these fits, selections or scores. A correction is fitted around the unchanged pooled-selected MLP using a shared additive block `A=[X_S,X_U,B]`, plus separately weighted products for the fixed STRING pairs. Both degree-preserving rewires share the same endpoints and feature counts. Endpoint squares and equally many random within-S products are additional controls. All six historical references reproduce their E8 predictions and available selection metadata exactly.

## All outputs and the fixed decision

These are equal-unit averages: cohort MAE first weights scoring cohorts equally inside each unit; sample MAE first weights samples equally inside each unit. Neither is a pooled MAE over unique people. The displayed SD is the sample SD of the **three seed means**, each averaging five folds; it is descriptive, not an uncertainty interval. All three seed means and the distinct 15-unit SD are in [arm_summary.csv](reporting/arm_summary.csv).

| Output | Cohort MAE, mean ± seed SD | Sample MAE, mean ± seed SD |
|---|---:|---:|
| Native EN, pooled transformed-MSE selector | 3.759176 ± 0.813358 | 3.250118 ± 0.260191 |
| Native EN, pooled year-MAE selector | 3.693893 ± 0.819744 | 3.191163 ± 0.346597 |
| Native EN, cohort year-MAE selector | 3.763312 ± 0.811332 | 3.255526 ± 0.242105 |
| Original MLP-S, pooled selector | 3.603146 ± 0.566149 | 3.216079 ± 0.198589 |
| Original MLP-S, cohort selector | 3.728394 ± 0.577998 | 3.256016 ± 0.430039 |
| Historical E8 S-square correction | 3.612553 ± 0.564777 | 3.217308 ± 0.215412 |
| Shared additive A | 3.599229 ± 0.570229 | 3.196494 ± 0.214277 |
| **Real STRING products, primary** | **3.597588 ± 0.571722** | **3.186224 ± 0.229231** |
| Rewire0 products | 3.577552 ± 0.553626 | 3.187993 ± 0.226780 |
| Rewire1 products | 3.613181 ± 0.559925 | 3.194843 ± 0.214420 |
| Endpoint squares | 3.608024 ± 0.563751 | 3.198467 ± 0.210904 |
| Random within-S products | 3.593541 ± 0.574884 | 3.187558 ± 0.227928 |

Below, negative is lower cohort MAE for the real STRING primary. Eligibility required a strictly negative overall difference **and each of the three seed differences against every comparator**, plus no worse mean sample MAE than the original MLP. Every comparison fails the all-seed requirement. Differences use unrounded values.

| Primary minus comparator | Overall | Seed 0 | Seed 1 | Seed 2 | SD of seed differences |
|---|---:|---:|---:|---:|---:|
| Original pooled-selected MLP | -0.005558 | +0.001499 | -0.017883 | -0.000291 | 0.010711 |
| Shared additive A | -0.001641 | 0.000000 | -0.000999 | -0.003924 | 0.002039 |
| Rewire0 | +0.020035 | +0.040415 | +0.020559 | -0.000868 | 0.020647 |
| Rewire1 | -0.015593 | 0.000000 | -0.046293 | -0.000485 | 0.026588 |
| Endpoint squares | -0.010436 | 0.000000 | -0.031428 | +0.000121 | 0.018180 |
| Random within-S products | +0.004047 | 0.000000 | +0.013556 | -0.001414 | 0.008265 |

Against MLP, the primary improves cohort MAE in 6 units, ties exactly in 6, and worsens in 3; the median paired difference is zero. Its mean sample MAE improves by 0.029855 years, satisfying that part of the screen, but seed 0 sample MAE worsens by 0.019814. Sample-MAE differences favor the real graph against all six comparators overall, including rewire0 by 0.001769, while the prespecified cohort metric favors rewire0. The two metrics cannot be substituted after seeing the outcome. Full comparisons, medians and sign counts are in [primary_comparisons.csv](reporting/primary_comparisons.csv); the six fixed decisions are in [fixed_screen.csv](reporting/fixed_screen.csv).

The real graph lies between the two fixed rewires on cohort MAE. Their difference, rewire0 minus rewire1, is -0.035628 years, larger in magnitude than either real-versus-rewire difference. These two draws do not estimate a random-graph distribution or support a permutation test.

## Correction engagement

| Output | Off | Additive A only | Joint extension |
|---|---:|---:|---:|
| A | 7 | 8 | 0 |
| Real STRING products | 6 | 2 | 7 |
| Rewire0 | 6 | 3 | 6 |
| Rewire1 | 6 | 3 | 6 |
| Endpoint squares | 5 | 5 | 5 |
| Random within-S products | 6 | 4 | 5 |

The real primary selects no STRING-product correction in seed 0: three units choose off and two choose cached A. Its seven joint fits occur in seeds 1–2. Thus several ties reflect the fixed procedure selecting a simpler predictor; they do not evaluate a forced product model. Selected positive joint lambdas are 0.1, 1, 100 and 1,000. [Selected corrections](reporting/selected_corrections.csv) records each unit's exact mode, lambda, fitted width and prediction movement. The audit verifies exact cached fallback predictions.

## Graph and feature diagnostics

The fixed graphs have 51–1,050 edges, 46–438 outside-S sources and 16–317 active anchors. S ranges from 54 to 877 CpGs, with 54.55–70.37% of anchors isolated in the extracted STRING graph. Shared A has 101–1,249 columns; graph and within-S joint designs have 152–2,257; joint endpoint-square designs have 201–2,497. Matching product counts and endpoints does not match numerical rank or effective complexity.

Both rewired graphs preserve every real-graph source usage and target degree. The real graph and both rewires contain no duplicate pairs and are mutually distinct. Across units, the largest active source degree ranges from 2 to 16 and the largest active target degree from 7 to 27. Degrees may exceed ten because top-ten choices occur before undirected union. Real-edge overlap is 1.93–19.61% for rewire0 and 2.14–5.88% for rewire1; the rewires overlap by 1.45–11.76%. The maximum 19.61% real overlap is the fixed 51-edge unit, retained without redrawing. STRING overlaps the old raw E8 correlation graph by 0–3.40% of its edges, equal-unit mean 1.56%; this does not establish complementary information.

| Pair block | Equal-unit mean of fitting mean absolute r | Range across unit means | Undefined pair records |
|---|---:|---:|---:|
| Real STRING | 0.367833 | 0.186503–0.582122 | 0 |
| Rewire0 | 0.341231 | 0.189613–0.573509 | 0 |
| Rewire1 | 0.345266 | 0.200873–0.571169 | 0 |
| Within-S | 0.326607 | 0.267858–0.502115 | 0 |

These recorded fitting-only correlations were descriptive and did not select edges or gate execution. Their full per-unit linear quantiles are in [pair_correlations_by_unit.csv](reporting/pair_correlations_by_unit.csv). They do not measure conditional age information or prove independent probe noise.

Between 87.65% and 91.15% of the full 2,000-CpG panels have the cached gene annotation, representing 1,626–2,054 distinct genes per panel. For retained real pairs, 76.60–92.27% cross chromosomes; 0–15.80% share a gene; and 39.22–73.36% have at least one multiply annotated endpoint. No chromosome assignments are undefined. The full cached annotations and pair-level gene sets remain in the bound run archives; [pair_annotations_by_unit.csv](reporting/pair_annotations_by_unit.csv) and [graph_summary_by_unit.csv](reporting/graph_summary_by_unit.csv) summarize them. STRING associations and CpG-gene assignments are not cell-specific causal regulatory links.

## Descriptive cohort residual accounting

For each cohort-unit, with age residual `e`, the identity is `MAE = mean|e-mean(e)| + remainder`, aggregated with the same cohort/unit weights. The remainder can be negative; absolute cohort-mean residual is a separate statistic, not an additive component. These use true scoring ages after selection and are neither deployable adjustments nor causal estimates of study shift.

| Primary minus comparator | MAE | Mean-centered MAE | Remainder | Absolute cohort-mean residual |
|---|---:|---:|---:|---:|
| Original MLP | -0.005558 | -0.025265 | +0.019707 | +0.002605 |
| Shared A | -0.001641 | -0.006479 | +0.004838 | +0.020202 |
| Rewire0 | +0.020035 | -0.000640 | +0.020676 | +0.045376 |
| Rewire1 | -0.015593 | -0.014198 | -0.001395 | +0.031440 |
| Endpoint squares | -0.010436 | -0.007069 | -0.003366 | +0.009475 |
| Random within-S products | +0.004047 | -0.009039 | +0.013086 | +0.041176 |

Relative to MLP, the small total gain accompanies a larger decrease in mean-centered error and an increase in the remainder. Relative to rewire0, essentially all of the real graph's worse cohort MAE appears in the remainder. These statements describe the selected procedures, without establishing why transfer fails. [Residual differences](reporting/residual_differences.csv), [all arm totals](reporting/residual_summary.csv) and [cohort contributions](reporting/cohort_residual_accounting.csv) retain every cohort. Independent reporting calculations agree with the audit's cohort residual table within 6e-15 years.

## Verification and reproduction

The completed-artifact [audit](full_audit/audit.json), SHA256 `8700ac7f9ec677cd1f296419e1da952f1c8a2fbf83e40226d6584221e053b4c3`, passes all 180 outputs, 177,588 prediction rows and 1,725 path rows. It verifies six-reference prediction parity, memberships and target/backbone continuity, pinned inventory graph identities, deterministic within-S pairs, annotations reconstructed from pinned caches, selection paths, cached fallbacks and recomputed metrics. Prepared fitting matrices were not saved: product transforms, correlations and solver-gradient quantities remain recorded numerical certificates, not independent refits.

The full job ran from 00:11:16.742518 to 00:18:21.780350 UTC on 2026-11-09 in 425.04 seconds; the smoke took 38.48 seconds, totaling 463.52 of the 3,600-second cap. Full-process RSS high-water memory was 8,994,238,464 bytes (8.38 GiB); PyTorch CUDA peaks were 84,595,200 bytes allocated and 1,690,304,512 bytes reserved. These GPU figures are allocator measurements, not whole-device usage. Full outputs came from the frozen runner `33315663b866d226ea89f6377d46ee62a9410730dad5fb6665d8d6f53f39bb4f` under plan `1a7053695a9dd781c6346dc083edaf9ea029ac805943b2472b55976657846a15`.

From the repository root, run `.venv/bin/python reports/analysis/ac_string_products_20261108/reporting/build_tables.py`. It verifies the audit and bound input hashes, independently recomputes descriptive metrics/accounting, and reproduces the 14 reporting tables. Existing identical outputs are accepted; changed outputs are refused. [manifest.json](reporting/manifest.json) binds the reporting script and table hashes.

Repeated inspection of these overlapping development units limits inference. There is no independent-unit confidence interval, p-value, equivalence conclusion or untouched-test claim. The result closes this fixed STRING-product hypothesis without claiming that all biological graphs or all input representations have been exhausted.
