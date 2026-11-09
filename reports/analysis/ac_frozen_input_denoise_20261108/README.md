# E13: frozen-MLP input reconstruction — completed result

The fixed development screen **failed**. Signed correlation-weighted reconstruction from the real outside-S graph produced **3.605272 years** mean-unit cohort MAE, versus **3.603146** for the original pooled-selected MLP-S: primary minus MLP **+0.002126 years**. Mean-unit sample MAE increased from **3.216079** to **3.262087** (**+0.046008 years**). Real edges performed better than both rewires overall, but seed 0 failed every required comparison. This closes the current input-smoothing follow-up under the [agreed plan](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/PLAN.md).

The correction changed selected scoring predictions in 12 of 15 units, with three exact off choices. Its equal-unit mean absolute prediction change was 0.402100 years. This was therefore an exercised reconstruction method whose selected predictions did not improve the required overall result. The small cohort-MAE difference is not an equivalence result or evidence that graphs cannot help.

The completed [full audit](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/full_audit/audit.json) passed before performance interpretation. The root's [independent prediction-level verification](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/provenance/root_result_verification.json) also recomputed both metrics and confirmed the failed screen. All figures below use the completed full run, never the smoke as an additional unit.

The experiment retained seeds 0–2 and folds 0–4, the original 2,000-CpG screen and native ElasticNet support S, fitting-only preparation, and the original MLP training trajectory. Within each outer-training set, inner groups 2–5 fitted the models, group 0 selected settings, and group 1 supplied scoring rows; outer-test rows remained excluded. The pooled-selected MLP was then frozen. Real and rewired outside-S neighbors supplied signed correlation-weighted backups, normalized to each anchor's actual fitting mean and SD. Positive blends were normalized again using fitting moments. PCA16 used the same normalization; mean-preserving shrinkage deliberately retained its amplitude change. All five new alpha choices preceded their selected scoring predictions, with no scoring alpha curve.

The following table reports all 11 outputs. Each entry is the equal-unit mean in years **± sample SD across the three seed means**, where each seed mean averages five folds. Cohort MAE averages samples within each cohort, then cohorts within each unit, then 15 units. Sample MAE averages samples within each unit, then the same 15 units. These are not pooled unique-participant estimates. The separate SD across 15 unit values, exact arm identifiers, and all seed means are retained in [arm_summary.csv](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/arm_summary.csv) and [seed_means.csv](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/seed_means.csv). Neither SD is an independent-replicate uncertainty interval.

| Output | Cohort MAE ± seed SD | Sample MAE ± seed SD |
| --- | --- | --- |
| ElasticNet, pooled MSE selector | 3.759176 ± 0.813358 | 3.250118 ± 0.260191 |
| ElasticNet, pooled MAE selector | 3.693893 ± 0.819744 | 3.191163 ± 0.346597 |
| ElasticNet, cohort MAE selector | 3.763312 ± 0.811332 | 3.255526 ± 0.242105 |
| MLP-S, pooled selector | 3.603146 ± 0.566149 | 3.216079 ± 0.198589 |
| MLP-S, cohort selector | 3.728394 ± 0.577998 | 3.256016 ± 0.430039 |
| MLP-S + legacy square ridge | 3.612553 ± 0.564777 | 3.217308 ± 0.215412 |
| Real outside graph (primary) | 3.605272 ± 0.600549 | 3.262087 ± 0.158069 |
| Rewired outside graph 0 | 3.623855 ± 0.565913 | 3.263672 ± 0.139567 |
| Rewired outside graph 1 | 3.632253 ± 0.561164 | 3.270831 ± 0.133168 |
| Within-S PCA16 | 3.610626 ± 0.570979 | 3.180620 ± 0.179698 |
| Uniform input shrinkage | 3.634235 ± 0.559345 | 3.257881 ± 0.130130 |

The sole primary had to beat the original pooled-selected MLP, both rewires, PCA16 and shrinkage on cohort MAE overall **and in each seed**, while sample MAE could not be worse than MLP. Below, every difference is real graph minus the named reference; negative favors the primary. Unit counts are lower / exactly equal / higher across the 15 paired units.

| Reference | Mean Δ | Median Δ | Unit counts | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ |
| --- | --- | --- | --- | --- | --- | --- |
| MLP-S, pooled selector | +0.002126 | +0.000000 | 6/3/6 | +0.040230 | +0.001562 | -0.035415 |
| Rewired outside graph 0 | -0.018583 | +0.000000 | 6/3/6 | +0.023471 | -0.053784 | -0.025437 |
| Rewired outside graph 1 | -0.026982 | +0.000000 | 7/3/5 | +0.020791 | -0.066321 | -0.035415 |
| Within-S PCA16 | -0.005354 | -0.015065 | 8/1/6 | +0.030588 | -0.035996 | -0.010654 |
| Uniform input shrinkage | -0.028963 | +0.000000 | 7/1/7 | +0.026277 | -0.101393 | -0.011773 |

All five seed-0 contrasts are positive. Against MLP, seed 1 is also positive; only seed 2 improves. The sample-MAE differences versus MLP are +0.086211, +0.086958 and −0.035145 years for seeds 0, 1 and 2. Thus both the primary cohort criterion and the sample safeguard fail. PCA16's lower sample MAE does not replace the pre-specified primary. Full sample/cohort contrasts, paired dispersions and unit differences remain in [primary_comparisons.csv](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/primary_comparisons.csv), [fixed_screen.csv](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/fixed_screen.csv) and [paired_unit_differences.csv](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/paired_unit_differences.csv).

Alpha was selected separately for each method by first minimum pooled validation MAE in years on `[0, .02, .05, .10, .15, .20, .30, .50]`. The counts column follows that exact grid order. Prediction change is the equal-unit mean of within-unit absolute changes from the original scoring prediction, including off units.

| Method | Counts by increasing alpha | Off units | Changed scoring units | Mean absolute prediction change, years |
| --- | --- | --- | --- | --- |
| Real outside graph (primary) | 3, 2, 2, 5, 2, 1, 0, 0 | 3 | 12 | 0.402100 |
| Rewired outside graph 0 | 7, 6, 2, 0, 0, 0, 0, 0 | 7 | 8 | 0.292846 |
| Rewired outside graph 1 | 9, 3, 3, 0, 0, 0, 0, 0 | 9 | 6 | 0.278289 |
| Within-S PCA16 | 1, 2, 0, 5, 3, 3, 1, 0 | 1 | 14 | 0.472490 |
| Uniform input shrinkage | 8, 5, 1, 1, 0, 0, 0, 0 | 8 | 7 | 0.312788 |

Every selected minimum was unique. There were no nonzero-alpha selections with exactly unchanged scoring predictions. The counts of changed float32 scoring inputs match changed prediction units for every method; these are separately recorded checks, not an implication of alpha alone. All off candidates copied the original cached predictions exactly. The table below gives equal-unit means of selected input perturbation RMS in prepared CpG units, plus fitting and validation prediction changes in years; scoring prediction changes appear above.

| Method | Fit input RMS | Validation input RMS | Scoring input RMS | Fit absolute prediction change | Validation absolute prediction change |
| --- | --- | --- | --- | --- | --- |
| Real outside graph (primary) | 0.042954 | 0.044288 | 0.050799 | 0.411390 | 0.392915 |
| Rewired outside graph 0 | 0.010872 | 0.010163 | 0.014688 | 0.132705 | 0.137237 |
| Rewired outside graph 1 | 0.010489 | 0.009671 | 0.014203 | 0.123327 | 0.130243 |
| Within-S PCA16 | 0.065294 | 0.071440 | 0.078628 | 0.522274 | 0.562447 |
| Uniform input shrinkage | 0.016667 | 0.020268 | 0.017311 | 0.258159 | 0.209187 |

[Selection summary](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/alpha_selection_summary.csv) and [per-unit selected transforms](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/selected_transforms.csv) retain exact hashes, maximum changes and role-specific identity flags. Only the chosen scoring input was computed. Unselected scoring alpha curves are unavailable.

Fitting anchor/normalized-backup correlations are descriptive. The following mean and range summarize each unit's mean correlation over eligible anchors, excluding copied-backup columns. Anchor-unit totals count repeated units, not unique CpGs. Mean absolute correlations equal signed mean correlations in these saved eligible-column summaries.

| Backup | Mean unit correlation | Range of unit means | Eligible anchor-unit entries | Copied anchor-unit entries |
| --- | --- | --- | --- | --- |
| Real | 0.818629 | 0.722708–0.850643 | 6685 | 89 |
| Rewire 0 | 0.660349 | 0.557420–0.738551 | 6685 | 89 |
| Rewire 1 | 0.659615 | 0.574306–0.737207 | 6685 | 89 |
| PCA16 | 0.860916 | 0.828440–0.885621 | 6774 | 0 |

The real graph's mean fitting correlation (0.818629) exceeds both rewires (0.660349 and 0.659615). These correlations partly reflect graph construction on the same fitting rows; they do not identify independent probe noise, establish transferable denoising, or explain the outcome causally. PCA16 includes each anchor's own input and is not leave-one-out reconstruction. Its higher correlation is not evidence of an equally difficult reconstruction task.

S ranged from 54 to 877 inputs (mean 451.6). Each graph had 379–8,125 outside-to-anchor edges, mean 4,844.4. Every saved graph was simple, and both rewires preserved each source's usage and each anchor's nominal degree exactly; graph arrays and degrees matched E8. All 72,666 edge-unit entries per graph had defined nonzero weights, so effective nonzero edge counts equaled nominal counts here. No undefined-correlation or zero-total-correlation fallback occurred.

Each of the three graphs had the same 89 isolated-anchor copies across units (0–50 per unit), among 6,774 anchor-unit entries. Their equal-unit mean isolated fraction was 1.8319%, range 0–14.8148%; this weighting differs from dividing the two pooled counts. There were zero small-anchor-SD and zero small-backup-SD fallbacks. PCA16 had no copied backups. There were no small-blend-SD fallbacks in any of the 420 positive-alpha normalized graph/PCA candidate-unit combinations. Backup correlation and backup-fallback statistics do not apply to amplitude-only shrinkage.

Rewire 0 retained a mean 3.1317% of real edges (unit range 1.9040–8.1794%); rewire 1 retained 3.1825% (1.6435–10.2902%). The rewires shared a mean 3.4125% with each other (1.7688–8.7071%). Across all units, each rewire attempted 726,660 swaps; rewire 0 accepted 684,851 and rewire 1 accepted 684,607. No rewire was redrawn or selected using performance. Full degree, source-count, overlap, seed and swap records are in [graph diagnostics](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/graph_diagnostics_by_unit.csv).

All 15 PCA fits retained the fixed rank 16. The sixteenth/first singular-value ratio ranged 0.069439–0.203533, above the declared rank threshold; the sixteenth-to-seventeenth singular gap ranged 0.535160–10.431401 and was diagnostic only. Maximum recorded loading orthogonality error was 2.887e−15. Across positive normalized graph/PCA candidates, maximum recorded fitting mean and SD errors were 2.394e−16 and 2.221e−16. Shrinkage intentionally changed SD and was not restandardized. These fitting quantities are recorded consistency certificates subject to the replay limit below. See [all fallback records](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/transform_fallbacks_by_unit.csv) and [every fitting candidate](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/fitting_transform_candidates.csv).

Descriptive cohort residual accounting uses residual `prediction − age`. Within each scoring cohort, subtract its mean residual, calculate the mean absolute centered residual, and define remainder as original MAE minus centered MAE. Average cohorts and units with the same weights as cohort MAE. Thus `MAE = mean-centered MAE + remainder`; the remainder can be negative. Absolute cohort-mean residual is reported separately and is not an additive component.

| Output | Mean-centered MAE | Remainder | Absolute cohort-mean residual |
| --- | --- | --- | --- |
| ElasticNet, pooled MSE selector | 3.034666 | 0.724510 | 2.157408 |
| ElasticNet, pooled MAE selector | 3.013060 | 0.680834 | 2.118070 |
| ElasticNet, cohort MAE selector | 3.034009 | 0.729303 | 2.137211 |
| MLP-S, pooled selector | 3.167673 | 0.435473 | 1.727879 |
| MLP-S, cohort selector | 3.163370 | 0.565024 | 1.885967 |
| MLP-S + legacy square ridge | 3.164144 | 0.448409 | 1.743949 |
| Real outside graph (primary) | 3.137452 | 0.467820 | 1.754897 |
| Rewired outside graph 0 | 3.154263 | 0.469591 | 1.746016 |
| Rewired outside graph 1 | 3.163590 | 0.468663 | 1.753259 |
| Within-S PCA16 | 3.140618 | 0.470007 | 1.757852 |
| Uniform input shrinkage | 3.159581 | 0.474654 | 1.858000 |

For the primary versus MLP, mean-centered MAE decreases by 0.030221 years while the remainder increases by 0.032347, leaving total cohort MAE 0.002126 worse. Absolute cohort-mean residual increases by 0.027018. This is arithmetic describing the observed errors, not an available inference-time correction, a technical-batch estimate, or proof of a cell-mixture mechanism. All cohorts are retained. [Residual summary](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/residual_summary.csv), [paired residual differences](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/residual_differences.csv), [cohort residual records](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/cohort_residual_accounting.csv) and [cohort contributions](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/cohort_contributions.csv) provide the full accounting.

The audit verified 165 arm-unit outputs, 162,789 scoring prediction rows, 600 new validation-alpha rows and 150 separate legacy ridge-path rows. All six historical E8 outputs matched exactly across 88,794 prediction rows; 255 saved continuity arrays and all 150 legacy square-path rows matched. Successful bound launcher/config completion and frozen source identities were checked before performance was parsed. Saved backbone tensors reproduce the frozen parameter hashes. Validation paths, selected first minima, exact off predictions and scoring metrics were recomputed. The root's independent recomputation differed from the reporting cohort and sample metrics by at most 1.78e−15 and 8.89e−16 respectively and reached the same screen decision.

Prepared CpG matrices were **not saved for E13**. Consequently the completed-artifact audit cannot independently rerun fitting correlations, marginal moments, PCA fitting, transformed input perturbations or neural inference. It can recompute weights from saved correlations, verify saved graph identities and fallback algebra, check numeric model states and validation choices, and recompute outcomes from saved predictions. Fitting-only preparation and selection-before-scoring additionally rest on pinned source, generated independence checks and review; the recorded order flag is not an execution trace. See [audit and reporting limits](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/limits.json) and [source review](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/provenance/source_review.json).

Full execution ran on 2026-11-09 from 00:45:08.487334 to 00:59:52.429160 UTC: 883.94 seconds by the launcher. The sole smoke used 95.71 seconds, making 979.65 seconds total, below the shared 1,800-second cap and the 08:58:46 UTC absolute deadline. Full-run process peak RSS was 8,232,202,240 bytes; PyTorch CUDA peak allocated/reserved memory was 96,551,424 / 1,690,304,512 bytes. RSS covers the process lifetime including imports/loading; CUDA figures cover the PyTorch allocator, not all device allocations. The [full export manifest](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/provenance/e13_full_export_manifest.json) and [smoke export manifest](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/provenance/e13_smoke_export_manifest.json) bind the completed launcher/config artifacts. The audit's per-launch duration check alone does not establish the cumulative budget; the smoke-plus-full launcher records supply that separate accounting.

The first smoke audit reached its numerical checks but failed while writing heterogeneous transform CSV fields. Its early `valid=true` JSON was not accepted as completed success. The output writer was repaired, actual report serialization/completion-marker tests were added, and the same completed smoke artifacts passed the repaired audit. The model recipe, runner and helper did not change; no model rerun or performance-informed change was made. The failed attempt is preserved in [smoke_audit_attempt1.json](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/provenance/smoke_audit_attempt1.json), with the successful replacement in [smoke_audit_r2](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/smoke_audit_r2/audit.json) and [nine passing auditor test groups](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/provenance/independent_auditor_r2_tests.json).

The following hashes identify the frozen scientific recipe and checked result. The complete dependency/output binding is in the [reporting manifest](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_frozen_input_denoise_20261108/reporting/manifest.json) and full audit.

- Final agreed plan: `5518ba8ba9e374aec624d72ae815e88ee857388a35a9b87e8533d59102093d1b`.
- Runner: `6937ddb099d5fd729198b09e4f4258af340d855d69a065c468218f9916f0a5a8`.
- Numerical helper: `6de8bd69814f8a2ce4d37788d5ef68a5a1a234a69514c24fcefb1b039fc648c3`.
- Completed full audit: `e503f7c9bfff0d2c08e4264a91ce349228060d998a7d83113f4749cad32420a8`.
- Completed auditor source: `7e49898c9bbae9e8996f9988c5188b823ebae3d1032fb0c43255e9a48ff367fc`.
- Root result verification: `316b22b1678fb2ab6a5c5062d89c3dda5b629f265602e3be2d37dd3e8aabcae4`.

These repeatedly inspected, overlapping development units support a decision about this fixed selected estimator. They support no independent-unit confidence interval, p-value, equivalence conclusion, untouched-test claim, causal noise diagnosis, or universal impossibility claim. Fitting normalization matches marginal moments; it does not match joint covariance or held-out distribution shift across controls. Separately selected alphas compare complete procedures. The current smoothing follow-up is closed. The distinct [E14 participant-retrieval plan](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_sample_retrieval_20261108/PLAN.md) was accepted before E13 outcomes were opened; this result does not change that frozen recipe.
