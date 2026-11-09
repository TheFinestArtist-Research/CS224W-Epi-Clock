# E9: centered graph construction with the E8 predictor unchanged

Completed and independently audited 2026-11-08T22:38:38.136533+00:00.

**Both candidates fail the fixed development screen.** The primary centered projected-product correction has mean-unit cohort MAE 3.608486 years, versus 3.603146 for the original pooled-selected MLP. The secondary centered raw-product correction improves that mean to 3.575004, but both matching rewires are lower (3.569738 and 3.573869), and its MLP improvement does not hold in all three seed means.

The secondary does improve over its historical E8 counterpart (3.582916) in all three seed means. This is a descriptive improvement for the centered construction recipe. It does not establish an advantage of its real edges over randomized pairings, identify removal of technical batch effects, or satisfy the predeclared advancement rule. The primary also loses to its historical E8 counterpart.

## Scope and fixed procedure

All 15 overlapping inner development units use the same screened CpGs, support S, original pooled-selected frozen MLP, age arithmetic, own-square projection, ridge grid and pooled validation selector as E8. Only edge construction changes: every fitting row is centered within its existing cohort label, including merged donor-sharing cohorts, before the inherited threshold 0.45/max_degree 10 graph rule. All prediction roles use original standardized values; no validation/scoring cohort means are used. No cohort is dropped.

The two simple rewires preserve the centered graph's exact source usages and target degrees. The original-versus-centered comparison includes changed density and isolated anchors; it does not separately identify those effects. E9 tests this specific graph recipe and convex correction family, not every centered graph, GNN, or complementary-edge model. The repeatedly inspected development units do not provide a new outer-test result or equivalence proof.

## Audited metrics

Units receive equal weight. Cohort MAE weights scoring cohorts equally within a unit; sample MAE weights scoring rows equally within a unit. The ± values are sample SDs of three split-seed means, not confidence intervals.

| Model/correction | Mean-unit cohort MAE ± seed SD | Mean-unit sample MAE ± seed SD |
|---|---:|---:|
| Native full-panel EN, cohort-MAE selection | 3.763312 ± 0.811332 | 3.255526 ± 0.242105 |
| Native full-panel EN, pooled-MAE selection | 3.693893 ± 0.819744 | 3.191163 ± 0.346597 |
| Native full-panel EN, pooled-MSE selection | 3.759176 ± 0.813358 | 3.250118 ± 0.260191 |
| MLP-S, cohort selection | 3.728394 ± 0.577998 | 3.256016 ± 0.430039 |
| Original pooled-selected MLP-S | 3.603146 ± 0.566149 | 3.216079 ± 0.198589 |
| Unchanged square correction | 3.612553 ± 0.564777 | 3.217308 ± 0.215412 |
| Centered neighbor means: reference | 3.592932 ± 0.570075 | 3.196751 ± 0.213093 |
| Secondary: centered raw products | 3.575004 ± 0.591893 | 3.182964 ± 0.248574 |
| Secondary rewire 0 | 3.569738 ± 0.583439 | 3.127227 ± 0.307134 |
| Secondary rewire 1 | 3.573869 ± 0.581492 | 3.143456 ± 0.291582 |
| Primary: centered projected products | 3.608486 ± 0.560386 | 3.180222 ± 0.244992 |
| Primary rewire 0 | 3.564509 ± 0.586123 | 3.137191 ± 0.305032 |
| Primary rewire 1 | 3.581354 ± 0.586807 | 3.152548 ± 0.277551 |

## Fixed candidate decisions

Differences below are candidate minus reference; negative favors the candidate. Eligibility required a lower overall mean and all three seed means against each of the five listed comparisons, plus no sample-MAE worsening versus the original pooled-selected MLP. Neither candidate qualifies.

| Candidate | Reference | Mean cohort difference | Median unit difference | Seed 0 | Seed 1 | Seed 2 |
|---|---|---:|---:|---:|---:|---:|
| Primary | Original pooled-selected MLP-S | +0.005340 | -0.002197 | -0.002826 | +0.025024 | -0.006178 |
| Primary | Primary rewire 0 | +0.043977 | +0.001693 | +0.011238 | +0.111939 | +0.008753 |
| Primary | Primary rewire 1 | +0.027132 | -0.000103 | -0.006301 | +0.087811 | -0.000113 |
| Primary | Unchanged square correction | -0.004067 | -0.005782 | -0.010500 | +0.012964 | -0.014666 |
| Primary | Historical E8 real projected products | +0.007123 | +0.000000 | -0.007024 | +0.028942 | -0.000550 |
| Secondary | Original pooled-selected MLP-S | -0.028142 | -0.003516 | +0.003087 | -0.078585 | -0.008929 |
| Secondary | Secondary rewire 0 | +0.005266 | +0.000000 | +0.015056 | -0.002412 | +0.003153 |
| Secondary | Secondary rewire 1 | +0.001135 | +0.000000 | +0.013435 | -0.018772 | +0.008742 |
| Secondary | Unchanged square correction | -0.037549 | -0.005888 | -0.004587 | -0.090644 | -0.017417 |
| Secondary | Historical E8 real raw products | -0.007912 | +0.000000 | -0.003525 | -0.001638 | -0.018573 |

Both candidates improve mean-unit sample MAE: primary by 0.035857 years and secondary by 0.033115. That does not compensate for failed cohort-MAE and matched-rewire conditions. The secondary's cohort improvement over MLP is concentrated in seed 1; seed 0 worsens slightly. Its comparisons with historical E8 favor centering in all three seed means, but remain descriptive development comparisons.

## What changed in the graphs

Across 15 units, mean outside-to-anchor edge count changed from 4,844.4 to 3,710.2. On average within units, 52.48% of centered edges were also present in the raw graph; conversely, 38.71% of raw edges survived. The direction-specific overlap denominators differ.

Isolated anchor occurrences increased from 89 to 1,178 among 6,774 anchor-unit occurrences. Equal-unit mean isolate fractions increased from 1.832% to 18.151%; these are not unique-CpG fractions. No actual fitting unit had a singleton cohort, although singleton handling passed generated checks. Maximum recorded post-centering cohort mean was 1.0051e-14. The graph construction therefore changed substantially; this was not an effectively unchanged-topology test. Density and isolates are consequences of the fixed construction rule and were not adjusted after scoring.

## Correction engagement

| Correction | Non-off selections / 15 | Mean-unit absolute prediction shift, years |
|---|---:|---:|
| Centered neighbor means: reference | 8 | 0.258064 |
| Secondary: centered raw products | 11 | 0.265650 |
| Primary: centered projected products | 10 | 0.237084 |
| Secondary rewire 0 | 11 | 0.540848 |
| Secondary rewire 1 | 12 | 0.528133 |
| Primary rewire 0 | 13 | 0.453186 |
| Primary rewire 1 | 12 | 0.459693 |
| Unchanged square correction | 10 | 0.273572 |

The primary was active in 10 units and the secondary in 11. Prediction shifts are not improvements in error. These ordinary in-sample residual fits do not estimate population conditional information; validation-selected shrinkage can reflect a mismatch between fitting residuals and held-cohort residuals.

## Verification and execution

The independent full audit passed on the first attempt: 195 outputs, 192,387 predictions, 1,200 ridge-path records. Six unchanged reference outputs match E8 exactly across 88,794 predictions, including the square path. Ordered inputs/support/roles, target statistics, backbone and historical raw bipartite graph identities match. Historical full raw-graph identity is limited by what E8 saved; the newly saved full graph is recorded separately. New graph extraction, rewiring, centering records, ridge paths, source/launcher identities and recomputed metrics passed. Centering and solver numerical quantities remain saved certificates where the raw fitting matrices are not independently reconstructed.

Smoke took 34.16 seconds; the full run took 393.36 seconds; total 427.52 seconds, within the 1,800-second shared cap. The GPU was released. No closed training/test logs were opened. All final artifacts were copied with hash verification.

## Evidence

- [Frozen plan](PLAN.md)
- [Rationale and prior-work checks](RATIONALE.md)
- [Full audit](full_audit/audit.json)
- [Fixed decision screen](full_audit/decision_screen.csv)
- [Paired effects and seed means](full_audit/paired_effects.csv)
- [Unit differences](full_audit/paired_unit_differences.csv)
- [Weighted cohort contributions](full_audit/cohort_contributions.csv)
- [Graph diagnostics](full_audit/graph_diagnostics.csv)
- [Correction engagement](full_audit/correction_engagement.csv)
- [Prelaunch provenance](provenance/prelaunch.json)

Audit SHA256: `7afc351018018acae44c913cc1e915f82c1be7eb5c723a32320fb0c6320f4f6a`.
