# E11: composition-dependent CpG slopes

The prespecified composition-product candidate failed the development screen. Its mean-unit cohort MAE was **3.606024 years**, compared with **3.603146** for the unchanged MLP-S. It also scored worse on average than the additive-context reference, both scrambled-composition controls and the within-S PC-product control. All completion and artifact checks passed.

This is an estimated-composition experiment, not a graph-topology result. It tests whether fixed cell-mixture estimates and their interactions with selected CpGs improve the frozen strong MLP. It does not test every possible cell-specific model or establish that cell composition has no predictive information.

## Scope and fixed comparison

The [agreed plan](PLAN.md) reused the same three split seeds and five folds: 15 overlapping development units, with whole cohorts separated into fitting, validation and scoring roles inside each outer-training set. No outer-test outcome was used. Every cohort was retained. These units have already informed many experiments; there is no independent confirmation, equivalence test or universal impossibility claim.

All seven new outputs use fitting-only standardization and cached original-off/calibration/context fallbacks around the identical pooled-selected MLP. Composition products use five fixed, fitting-centered Helmert contrasts of six estimated fractions. The two controls scramble whole fraction vectors within each cohort and role only in the product block. A five-PC product control represents generic nonlinear features of S. Positive penalties and pooled validation-year selection were fixed before scoring.

## All results

Both columns below average unit MAEs equally. Cohort MAE additionally weights each scoring cohort equally within a unit; sample MAE weights samples equally within a unit. Neither is pooled error over unique people. “±” is the sample SD across the three seed means, not an uncertainty interval.

| Output | Cohort MAE ± seed SD | Sample MAE ± seed SD |
|---|---:|---:|
| Original MLP-S, pooled selector | 3.603146 ± 0.566149 | 3.216079 ± 0.198589 |
| A0: S + frozen prediction | 3.598733 ± 0.573139 | 3.200831 ± 0.207850 |
| Ac: A0 + composition | 3.596504 ± 0.574695 | 3.198642 ± 0.211768 |
| Afull: Ac + five quality/distribution fields | 3.596468 ± 0.574727 | 3.198588 ± 0.211714 |
| Primary: Afull + composition products | 3.606024 ± 0.563164 | 3.198105 ± 0.198839 |
| Control: scrambled composition 0 | 3.593391 ± 0.574144 | 3.185843 ± 0.219295 |
| Control: scrambled composition 1 | 3.596644 ± 0.571766 | 3.201442 ± 0.192097 |
| Control: within-S PC products | 3.586792 ± 0.578883 | 3.179425 ± 0.228076 |
| Native EN, pooled-MSE selector | 3.759176 ± 0.813358 | 3.250118 ± 0.260191 |
| Native EN, pooled-MAE selector | 3.693893 ± 0.819744 | 3.191163 ± 0.346597 |
| Native EN, cohort-MAE selector | 3.763312 ± 0.811332 | 3.255526 ± 0.242105 |
| Original MLP-S, cohort selector | 3.728394 ± 0.577998 | 3.256016 ± 0.430039 |
| Historical S-square correction | 3.612553 ± 0.564777 | 3.217308 ± 0.215412 |

## Prespecified primary screen

Each required cohort comparison had to be lower overall and in all three seed means; mean-unit sample MAE also had to be no worse than MLP. Negative differences favor the primary.

| Primary minus comparator, cohort MAE | Overall | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| Original MLP-S, pooled selector | +0.002878 | -0.000727 | +0.006531 | +0.002831 |
| Afull: Ac + five quality/distribution fields | +0.009556 | -0.004568 | +0.027041 | +0.006196 |
| Control: scrambled composition 0 | +0.012633 | -0.001016 | +0.033401 | +0.005515 |
| Control: scrambled composition 1 | +0.009380 | -0.001195 | +0.023095 | +0.006240 |
| Control: within-S PC products | +0.019232 | -0.000194 | +0.049329 | +0.008561 |

All five overall cohort comparisons failed. Against MLP, the primary improved five units, tied seven and worsened three; the median paired difference was zero. Its mean-unit sample MAE improved by 0.017974 years overall, but seed 0 worsened by 0.004805. The sample result does not override the primary cohort criterion. [Full paired differences](full_audit/paired_unit_differences.csv) and [fixed screen](full_audit/decision_screen.csv).

## What the secondary comparisons say

Adding composition contrasts to A0 changed mean cohort MAE by −0.002230 years; seed differences were −0.000205, −0.006777 and +0.000292. Its sample-MAE difference was −0.002189 overall, with two seed means slightly worse. Adding the five quality/distribution fields changed cohort MAE by only −0.000035 and sample MAE by −0.000054. These descriptive contrasts do not establish a consistent composition benefit or technical batch correction. The fields may contain age biology and measurement effects.

Adding composition retained exactly the A0 prediction vector and selected primitive in 12 of 15 units; adding quality fields retained exactly the Ac prediction in 13. These are verified cached fallbacks, not an inference from equal mean errors alone. They describe selection under this fixed recipe, without establishing a biological null effect.

The within-S PC-product control scored 3.586792 cohort MAE, with cohort differences versus MLP of −0.000533, −0.042798 and −0.005731 across seeds. Its mean sample MAE was 3.179425, although sample error worsened by 0.003157 in seed 0. This is a control outcome, not a promoted primary or an independently confirmed new winner. It shows why a favorable nonlinear correction alone cannot be attributed to composition.

The primary selected joint composition products in six units, simpler additive candidates in two, and original-off in seven. Thus the negative result is not simply that validation never enabled the proposed features. The scrambled controls selected joint fits in five/four units, and the PC control in seven. Whole-vector scrambling changed 98.75–99.66% of fitting rows, 97.77–100% of scoring rows and 97.86–100% of validation rows across the 30 control-unit combinations. These are batch diagnostic controls, not single-sample deployment methods or a formal permutation test.

## Descriptive residual accounting

Using completed scoring predictions and true ages only after the audit, cohort MAE equals the mean-centered residual MAE plus its arithmetic remainder. The remainder can be negative; absolute cohort-mean residual is reported separately and is not an additive component. This accounting does not identify biological or technical causes.

| Comparison | Total MAE difference | Centered-MAE difference | Remainder difference | Separate absolute-mean-residual difference |
|---|---:|---:|---:|---:|
| Primary: Afull + composition products minus MLP | +0.002878 | -0.019589 | +0.022467 | +0.009726 |
| Afull: Ac + five quality/distribution fields minus MLP | -0.006678 | -0.019894 | +0.013216 | -0.011885 |
| Control: within-S PC products minus MLP | -0.016354 | -0.008172 | -0.008182 | -0.045143 |

[Per-cohort accounting](full_audit/cohort_residual_accounting.csv) preserves the same equal-cohort/equal-unit weights. Relative to Afull, the PC control changes centered MAE by +0.011722 and the remainder by −0.021398, totaling −0.009676. Relative to MLP, both components improve as shown above; the interpretation depends on the specified comparator.

## Verification and reproducibility

The [full audit](full_audit/audit.json) passed for **195 arm-unit outputs, 192,387 prediction rows and 3,225 candidate-path rows**. All six historical references reproduced exactly: 88,794 reference prediction rows across the three EN selectors, two MLP selectors and unchanged S-square correction. The audit also matched ordered memberships/support/targets/backbone, 255 continuity arrays and all 150 legacy square-path rows. Twelve generated auditor tests and independent model-source reviews preceded interpretation.

Pinned raw context values and sample alignment were independently checked against the existing source files; centered contrasts and permutation maps were reconstructed. Prepared CpG fitting matrices were not saved, so PCA projections, product standardization and solver stationarity remain source-reviewed numerical certificates rather than independent refits. The largest recorded relative normal-equation residual was 3.10e−13. [Audit scope](full_audit/audit.json) states this limitation explicitly.

Smoke completed in 56.32 seconds and the full run in 539.14 seconds: **595.46 seconds total** within the 3,600-second cap. Full-run peak process RSS was 9,748,668,416 bytes (9.08 GiB); PyTorch CUDA allocated/reserved peaks were 84,595,200 / 1,690,304,512 bytes, excluding non-PyTorch allocations. Completion occurred at 2026-11-08 23:55:36 UTC, before the renewed deadline. Training logs were not inspected.

- Full audit SHA256: `f3a6280c3eda74f4ff3689e119da3f62ea95822012ea5a209392eee0937a6096`.
- Runner SHA256: `4ecfce429bbebf6ab31bf62ec23edecfbda8cd4ccdf3a7871bc361341652a3bc`.
- Numerical helper SHA256: `e42b7c6e4f01c961c5d7336162dbeef8afaf30655e1e7452f1313289f345c189`.
- Plan SHA256: `83d7daafd8d7e0c978b9dc55ee8406dbe9082f78d65c9eb610031258729afd01`.

Exact requests, frozen-source and export manifests, generated checks and the final auditor revision are in [provenance](provenance/). The shared execution ledger is `agent_exchange/codex-argon/execution_e11_20261108.json` in the workspace root. No historical source, shared Data or frozen outer-test protocol changed.
