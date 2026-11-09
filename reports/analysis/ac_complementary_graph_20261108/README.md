# E10: supervised complementary products — completed result

Updated 2026-11-08T23:23:14.734843+00:00. The fixed development screen fails. The experiment and independent artifact audit completed successfully.

## Result and interpretation

The selected outside-product model slightly improves on the original MLP, from **3.603146 to 3.590350 years** in mean-unit cohort MAE. Its three seed-mean differences versus MLP are all negative. However, the within-S product comparator reaches **3.590322**, and all new extensions fall back to the same additive/off solutions throughout seed 0. The primary therefore fails the required superiority over every comparator in all three seeds. The success rule is unchanged.

The within-S comparator has the same additive outside inputs as the primary: it tests where the product terms are formed, not a model restricted entirely to S. The near-identical aggregate errors do not establish equivalence. This run provides a small descriptive improvement from a supervised correction procedure, without establishing an advantage specific to outside pairings.

All numbers below are years. Means give each development unit equal weight; SDs are across the three seed means, each containing five units. Sample MAE is averaged across units, not pooled over all repeated prediction rows. Units overlap, so these SDs are descriptive, not independent-replicate uncertainty.

| Model | Mean-unit cohort MAE ± seed SD | Mean-unit sample MAE ± seed SD |
|---|---:|---:|
| Original pooled-selected MLP | 3.603146 ± 0.566149 | 3.216079 ± 0.198589 |
| Shared additive correction A | 3.600366 ± 0.565802 | 3.205453 ± 0.206179 |
| Selected outside products (primary) | 3.590350 ± 0.574239 | 3.191300 ± 0.222390 |
| Matched rewire 0 products | 3.611391 ± 0.557645 | 3.193480 ± 0.225238 |
| Matched rewire 1 products | 3.605496 ± 0.562047 | 3.197703 ± 0.217082 |
| Endpoint-square control | 3.608459 ± 0.559936 | 3.202509 ± 0.211572 |
| Selected within-S product control | 3.590322 ± 0.574922 | 3.195470 ± 0.207245 |
| Unchanged historical S-square correction | 3.612553 ± 0.564777 | 3.217308 ± 0.215412 |
| Native EN, pooled-MSE selector | 3.759176 ± 0.813358 | 3.250118 ± 0.260191 |
| Native EN, pooled-MAE selector | 3.693893 ± 0.819744 | 3.191163 ± 0.346597 |
| Native EN, cohort-MAE selector | 3.763312 ± 0.811332 | 3.255526 ± 0.242105 |
| Cohort-selected MLP | 3.728394 ± 0.577998 | 3.256016 ± 0.430039 |

## Fixed comparisons

Differences are primary minus comparator; negative favors the primary. Strictly lower cohort MAE was required overall and in every seed for all six comparisons. Sample MAE also had to be no worse than the original MLP.

| Comparator | Overall | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| Original pooled-selected MLP | -0.012796 | -0.002632 | -0.030160 | -0.005597 |
| Shared additive correction A | -0.010015 | +0.000000 | -0.019526 | -0.010521 |
| Matched rewire 0 products | -0.021041 | +0.000000 | -0.055108 | -0.008016 |
| Matched rewire 1 products | -0.015146 | +0.000000 | -0.037840 | -0.007599 |
| Endpoint-square control | -0.018109 | +0.000000 | -0.047960 | -0.006368 |
| Selected within-S product control | +0.000028 | +0.000000 | -0.011722 | +0.011807 |

Primary sample-MAE difference versus MLP is −0.024779 years. Its sample-MAE seed differences are +0.027406, −0.058430 and −0.043313: seed 0 worsens on this separate scale, while the prespecified overall sample guard passes. Primary cohort MAE improves in 7/15 units, ties in 6 and worsens in 2; these are descriptive counts. Neither a p-value nor an equivalence conclusion is asserted.

## What was fitted

The [frozen plan](PLAN.md) keeps E8 preparation, 2,000 screened CpGs, native-EN support S, and the original pooled-selected MLP. For each anchor, discovery evaluates 32 fixed outside candidates and a separate equally bounded within-S pool using fitting rows. Products are scored after conditioning on all S, the frozen transformed-age backbone prediction B, and the outside partner main effect. The score is incremental fitting half-MSE reduction.

Every new arm receives the same additive block A=[X_S,X_U,B], with each selected outside source included once. The primary and controls add raw products, endpoint squares, or within-S products using the fixed ridge path. Two rewires preserve all source-use and target-degree counts. Every expanded model may select exact original-off, a cached additive-only fit, or a joint fit. All selections precede correction scoring.

Primary selection modes are **6 joint fits, 3 additive-only fits and 6 original-off choices**. Seed 0 selects no joint product model, so its improvement over MLP comes entirely from the common additive correction. In seeds 1 and 2, outside products improve mean cohort MAE over the additive and rewired controls, but their comparison with within-S products reverses direction. Mean absolute prediction change from MLP is 0.359346 years; the failed screen is not universal inactivity. Choosing another primary or dropping seed 0 would change the agreed experiment.

## Discovery and topology

There are 433,536 saved candidate records across both search families. Support/selected-edge counts range from 54 to 877, with mean 451.6. Unique selected outside inputs range from 51 to 480, mean 291.9. Maximum source use ranges from 2 to 11; both fixed rewires pass every unit. The within-S deduplicated feature count averages 448.6.

All 216,768 candidates in each search family were valid. Within-S deduplication removed 45 repeated monomials overall. Mean real-edge overlap was 0.719% and 0.615% for the two rewires. Candidate pools, validity, gain arithmetic from saved projection certificates, exact winning IDs, feature identities, graph invariants and shared fallback paths all passed independent checks. Maximum recorded relative stationarity was 1.23e−13. Fitting projections and solver stationarity were not independently reconstructed from raw matrices; their saved certificates were checked for consistency, alongside source review and generated algebra tests.

## Audit and execution

Full coverage is **180 outputs, 177,588 predictions and 1,725 path records**. All six unchanged historical outputs match across **88,794 reference predictions**; support, memberships, target arithmetic, backbone and original raw graph identities also match. Generated helper/integration checks and nine independent auditor tests passed. A separate Codex reviewer checked the auditor. The full audit passed on its first invocation. The smoke audit first stopped before reading predictions because of an incorrect local source path; the corrected invocation used byte-identical verified sources and passed without refitting or source changes.

Smoke runtime was 54.62 seconds and full runtime 523.68 seconds: **578.30 seconds total**, within the fixed 3,600-second cap. The GPU was released with no remaining compute process. No training logs, closed test artifacts, external authors’ code or shared Data writes were used.

| Frozen item | SHA256 |
|---|---|
| Plan | a5075a8e5c442ac97e58f1daaf86b4a5eb23e2b285412585ca6e913d9a799040 |
| Runner | a13247e8ca5eccb9c5d77fd6aacc4423a0b92b50050ad0c1ad44af4fbbb22ea5 |
| Numerical helper | d4d6797c6e9885ccda8f9b1d406a43b82fea88f54303e7db444829d6a4ae9f67 |
| Dependencies | 549caf885f2c3cc2be5c6e0114ba7239cc3ef608751eced2610f31567c136123 |
| Full audit | 9914085f1c15459d8f56672167721c01202f01746f48638ca95f81fff8238f74 |

[Decision screen](full_audit/decision_screen.csv), [paired effects](full_audit/paired_effects.csv), [cohort contributions](full_audit/cohort_contributions.csv), [discovery diagnostics](full_audit/discovery_diagnostics.csv), [audit certificate](full_audit/audit.json).

## Limits and next question

The graph is supervised and selected sources are shared with all controls. Rewires condition on those selected endpoints, not the entire search procedure. Support and backbone inherit validation selection; this is not fully fitting-independent discovery. Reused development units and a marginal-age-screened 2,000-CpG panel limit the conclusion. The result does not prove that complementary information or useful graphs are impossible.

Explicit composition-dependent CpG slopes and a narrower STRING-only relation around the fixed MLP remain separate proposals. Cell fractions have already been tried as ordinary neural and EN inputs, and biological-prior graph families have already been tested in earlier estimators. Neither proposal should be described as an untouched broad research area. No subsequent recipe or fit is established by this report.
