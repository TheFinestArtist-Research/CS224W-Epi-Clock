# RI01C: convergence of previously selected ElasticNet configurations

Observed 2026-12-09 20:25 PST. All four methods completed15 internal scoring units (three split seeds, five exclusions each). All60 selected configurations converged. Independent checkpoint replay passed for all15 units. These are exploratory internal scoring results, not outer-test or benchmark confirmation.

## Fixed continuation design

RI01C carried52 already-converged RI01B coefficient/intercept states unchanged and continued only eight capped states. Alpha, l1 ratio, feature support, training weights and tolerance1e-6 stayed fixed; warm starts used up to80 additional5000-iteration blocks. This resolves numerical convergence of selected configurations. It does not rerun or rerank the full original hyperparameter grid.

## Complete paired results

Unit-cohort MAE is averaged over five exclusions within each split seed; mean and sample SD are then calculated over seeds0,1,2. Positive delta means higher error than the selected RI01B parent. Units are years.

| Method | RI01B MAE mean ± SD | RI01C MAE mean ± SD | Paired mean delta |
|---|---:|---:|---:|
| RI01C_RI01_EN_pooled2000 | 3.717000 ± 0.799654 | 3.717149 ± 0.799624 | +0.000148582 |
| RI01C_RI01_EN_support | 3.758360 ± 0.778717 | 3.758360 ± 0.778718 | +0.000000552 |
| RI01C_RI06_EN_weighted_pooled2000 | 3.927296 ± 0.709822 | 3.927118 ± 0.709916 | -0.000178298 |
| RI01C_RI06_EN_weighted_support | 3.944276 ± 0.732740 | 3.944276 ± 0.732740 | +0.000000000 |

All four mean changes are below0.001years in magnitude. Convergence provides a sounder numerical reference, with no material prediction-accuracy improvement in this comparison. Tiny changes in either direction are descriptive; they do not establish statistical significance or equivalence. The three split seeds reuse the source population and are not independent external replications.

## Publication recovery and reproducibility

Concurrent process-global torch safe-globals contexts caused a cache-loader race during publication after the numerical continuations completed. Commit c19ac0b serialized only cache loads; numerical solvers remained parallel. The old source and manifest were archived, and an explicit source-only migration recorded the change. All60 existing checkpoint byte hashes were unchanged during recovery. The shared immutable loader and active scientific sources for other experiment families were retained. See reports/ci/ri01c_loader_lock_validation_zr_20261209.json for the deterministic race and regression checks.

The adjacent JSON retains all paired split-seed values, observation-pooled metrics and SHA256 hashes of the private manifest, independent replay receipt and migration record. Private inputs/checkpoints remain outside Git. No closed third-party per-epoch logs or outer-test predictions were consulted.
