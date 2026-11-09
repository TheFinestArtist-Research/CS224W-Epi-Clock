# E8: graph interaction corrections to the fixed MLP

Completed and audited 2026-11-08T22:01:40.144808+00:00.

Neither predeclared graph candidate passes the development screen. The primary correction gives mean-unit cohort MAE 3.6014 years versus 3.6031 for the original pooled-selected MLP-S; its two matched rewires achieve 3.5849 and 3.5887. The secondary raw-product correction reaches 3.5829, while its rewires reach 3.5773 and 3.5769. Improvements against the original MLP are inconsistent across split seeds.

This is a completed negative development result for the fixed E8 family: fitting-only outside-S co-methylation features, a frozen pooled-selected MLP, and validation-selected ridge residual corrections on 15 overlapping inner units (three split seeds). It does not prove that graph improvement is impossible, establish equivalence, identify denoising, or supply an untouched outer-test result.

## Audited metrics

Each metric averages units equally. Cohort MAE first weights scoring cohorts equally within each unit; sample MAE weights scoring rows equally within each unit. The ± values are sample SDs of the three split-seed means, not confidence intervals.

| Model/correction | Mean-unit cohort MAE ± seed SD | Mean-unit sample MAE ± seed SD |
|---|---:|---:|
| Original pooled-selected MLP-S | 3.603146 ± 0.566149 | 3.216079 ± 0.198589 |
| Primary: real products after own-square projection | 3.601363 ± 0.571375 | 3.194950 ± 0.227832 |
| Primary control: rewire 0 | 3.584897 ± 0.592555 | 3.134733 ± 0.315946 |
| Primary control: rewire 1 | 3.588739 ± 0.596788 | 3.141823 ± 0.312382 |
| Secondary: real raw products | 3.582916 ± 0.588101 | 3.194823 ± 0.245080 |
| Secondary control: rewire 0 | 3.577287 ± 0.574920 | 3.133362 ± 0.320349 |
| Secondary control: rewire 1 | 3.576894 ± 0.587739 | 3.134946 ± 0.322520 |
| Non-graph control: own squares | 3.612553 ± 0.564777 | 3.217308 ± 0.215412 |
| Reference: real neighbor means | 3.600014 ± 0.572177 | 3.206583 ± 0.196649 |
| Native full-panel EN, pooled-MSE selection | 3.759176 ± 0.813358 | 3.250118 ± 0.260191 |
| Native full-panel EN, pooled-MAE selection | 3.693893 ± 0.819744 | 3.191163 ± 0.346597 |
| Native full-panel EN, cohort-MAE selection | 3.763312 ± 0.811332 | 3.255526 ± 0.242105 |
| MLP-S, cohort selection | 3.728394 ± 0.577998 | 3.256016 ± 0.430039 |

## Fixed candidate decisions

Differences are candidate minus reference; negative favors the candidate. The required screen was lower mean cohort MAE against all four specified controls, all three seed-mean differences negative against each, and no increase in mean-unit sample MAE versus the original pooled-selected MLP. Neither candidate meets it.

| Candidate | Reference | Mean cohort difference | Median unit difference | Seed 0 | Seed 1 | Seed 2 |
|---|---|---:|---:|---:|---:|---:|
| Primary | Original pooled-selected MLP-S | -0.001783 | +0.000000 | +0.004198 | -0.003918 | -0.005629 |
| Primary | Primary control: rewire 0 | +0.016466 | +0.000000 | -0.009552 | +0.066011 | -0.007060 |
| Primary | Primary control: rewire 1 | +0.012623 | -0.002406 | -0.018280 | +0.070673 | -0.014523 |
| Primary | Non-graph control: own squares | -0.011190 | -0.004180 | -0.003476 | -0.015978 | -0.014116 |
| Secondary | Original pooled-selected MLP-S | -0.020230 | -0.003751 | +0.006612 | -0.076947 | +0.009644 |
| Secondary | Secondary control: rewire 0 | +0.005629 | +0.000000 | +0.020846 | -0.011167 | +0.007207 |
| Secondary | Secondary control: rewire 1 | +0.006022 | +0.000000 | +0.006487 | -0.007381 | +0.018960 |
| Secondary | Non-graph control: own squares | -0.029637 | -0.001955 | -0.001062 | -0.089006 | +0.001157 |

The primary improves sample MAE by 0.021129 years; the secondary improves it by 0.021255. Passing that part of the screen does not compensate for the failed matched-graph and seed-consistency conditions. The raw-product mean cohort gain comes from seed 1; seeds 0 and 2 worsen against the original MLP. The primary also worsens against the MLP at seed 0.

## Correction engagement

| Correction | Validation selected on / 15 | Mean-unit absolute prediction change, years |
|---|---:|---:|
| Primary: real products after own-square projection | 10 | 0.179998 |
| Primary control: rewire 0 | 13 | 0.470386 |
| Primary control: rewire 1 | 12 | 0.462057 |
| Secondary: real raw products | 11 | 0.344115 |
| Secondary control: rewire 0 | 12 | 0.509527 |
| Secondary control: rewire 1 | 11 | 0.471158 |
| Non-graph control: own squares | 10 | 0.273572 |
| Reference: real neighbor means | 6 | 0.270420 |

The primary correction is enabled in 10/15 units and the raw-product correction in 11/15. Their prediction changes are nonzero: failure cannot be described as every correction remaining switched off. In-sample MLP fitting residuals still differ in distribution from held-cohort validation residuals; the experiment is ordinary residual boosting and does not isolate conditional information.

## Measured feature diagnostics

The reproducible [saved-artifact extraction](diagnostics_summary.json) reports mean absolute fitting-row correlation between a raw product and its own anchor square of 0.826724 for real edges, 0.519490 for rewire 0, and 0.520971 for rewire 1. It averages eligible anchors within each unit, then the 15 units equally. Eligibility covers 6,685 of 6,774 anchor-unit occurrences; these are not unique CpGs. Mean individual measured correlation-squared values are 0.701751, 0.336282 and 0.336747, respectively. These are neither a Gaussian approximation nor a pooled variance fraction.

Across all three projected-product families, maximum recorded absolute residual correlation with the corresponding square is 3.8044e-14. All 89 constant/floored columns per graph family are outside-isolated anchors; no additional nonconstant columns hit the floor. The real primary selected off five times, lambda 1 twice, 10 four times, 100 three times and 1000 once. The raw real candidate selected off four times, lambda 1 twice, 10 three times and 100 six times. Neither selected a grid endpoint.

The [extraction script](extract_diagnostics.py) checks the passing full audit and 24 input hashes, uses safe NumPy loading, and records eligibility and weighting. Independent review passed. These are fitting-row associations on graphs chosen from fitting rows; they do not establish held-out orthogonality, absent conditional information, denoising or a biological mechanism. They do rule out describing E8 as an all-off correction path or failed own-square projection. No PCA or additional-head Adam optimization was used in E8.

## Verification and execution

The generated checks, independent source review, smoke artifact audit and full artifact audit all passed. Full coverage is 195 outputs, 192,387 predictions, 1,200 ridge-path records, and 45 saved graphs. All five historical E4 references match exactly across 73,995 predictions. Graph uniqueness, source/target degrees, distinct rewires, validation selection, off prediction identity, source pins and saved coefficient/penalty checks passed. Maximum recorded relative stationarity is 3.70e-14. Data-loss and stationarity are saved solver certificates, not independent reconstructions from unsaved fitting matrices.

The smoke took 33.51 seconds and the full run 377.41 seconds: 410.92 seconds total, within the predeclared 3,600-second aggregate execution cap. The GPU was released. No training logs or closed test artifacts were read. One audit invocation used a mistyped E4 path; it failed before predictions were read, was preserved in full_audit_attempt1_error.json, and the corrected invocation passed without source edits or refitting.

## Evidence

- [Frozen plan](PLAN.md)
- [Full audit](full_audit/audit.json)
- [Paired effects and seed means](full_audit/paired_effects.csv)
- [Paired unit effects](full_audit/paired_unit_differences.csv)
- [Weighted cohort contributions](full_audit/cohort_contributions.csv)
- [Graph diagnostics](full_audit/graph_diagnostics.csv)
- [Correction engagement](full_audit/correction_engagement.csv)
- [Prelaunch source identities](provenance/prelaunch.json)

Full audit SHA256: `1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd`.

## Interpretation for further work

These results do not support a benefit specific to the tested co-methylation edges over matched random partners. Randomized interactions have lower mean errors in this run, but two rewires and reused development units do not establish that random graphs generally outperform biological structure. Broad outside-S context, cell-composition interactions, and study-related effects remain hypotheses to distinguish in a separate, explicitly specified comparison. No new recipe is selected or launched by this report.
