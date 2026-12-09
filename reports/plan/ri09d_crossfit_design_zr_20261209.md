# Frozen MLP and cross-fitted correction: internal development follow-up

This is a later exploratory development study, separate from the original weekly proposal's final outer-LSO design. It uses the existing 15 internal units (three split seeds by five outer-fold exclusions), with fixed fitting, validation and scoring rows. No outer-test predictions are planned in this queue. Existing initial/rotation outcomes were available before this design; this is not independent confirmation.

| Research idea ID | Question |
|---|---|
| RI-09-D | Can a separately trained GNN correction improve a complete frozen MLP when correction targets are cohort-cross-fitted? |
| RI-10-D | Does a small MLP correction provide the same benefit without graph topology? |

The IDs above are research identifiers, separate from document headings. The preparation stage is registered independently in `ri09d_preparation_manifest.json`. Model execution will require a source-pinned driver and its verification before launch; this document does not mean any new parent/correction neural fit has already run.

## A fresh parent recipe with fitting-only dependencies

The integrated RI02 parent inherits EN support selected on validation MSE. Reusing its preparation function with a crossfit-held cohort as validation would allow that cohort's labels to choose support. This study therefore defines a new parent, rather than silently describing the saved RI02 parent as wholly fitting-only.

For every parent fitting subset, independently:

- Screen up to 2000 CpGs by fitting-row mean-imputed transformed-age correlation; allow at most 10% missingness.
- Fit imputation and population-standard-deviation scaling on those fitting rows.
- Use a fixed EN penalty: `l1_ratio=0.5`, `alpha=0.01*alpha_max`, with alpha_max computed from that fitting subset. Use deterministic float64 sklearn coordinate descent, max_iter 20000, tol 1e-5; retain and disclose capped fits.
- Keep nonzero EN support. Empty support is an explicit failure, not a reason to try an unregistered penalty.
- Train MLPClock with hidden widths 256/64, dropout .2 and its complete linear skip, using normalized Horvath-transformed targets, AdamW lr .001 / weight decay .0001, batch128, gradient clipping10, and exactly 100 epochs. Parent epochs are fixed before neural outcomes and do not depend on validation or crossfit-held labels.

The full-fitting parent is a three-initialization ensemble. Average member transformed-age predictions, then apply the fixed Horvath inverse. Save the complete parent before correction training. This fresh baseline is distinct from RI02 and receives its own result label; no prior baseline is removed or overwritten.

## Strict crossfit correction targets

Inside each unit's fitting rows T, create three whole-merged-cohort parts using the frozen cohort/donor identities, make_folds LSO and seed `91000+unit_index`. For each held part H, fit the same parent recipe on T minus H, repeating screening, EN support, imputation and scaling. Train all three model initializations for the same fixed 100 epochs, with no early stopping or feature selection using H. H's methylation is transformed only using the corresponding training map; H's ages enter only after parent predictions have been finalized.

Every T row must have one held-part prediction from an ensemble whose fitting and preparation exclude its complete cohort. Average the three members in transformed-age space and invert to years. The correction target is `actual_age - crossfit_parent_age`, in years. Check exact coverage and row/cohort/donor exclusion before correction training.

A full-T parent predicts validation/scoring rows. Its errors can differ from the smaller crossfit parents' errors; retain that distribution-shift qualification. Validation and scoring never participate in crossfit parent fitting. Preparation caches contain no held-target ages. The existing scoring group remains fixed and excluded from all fitting/selection.

## Frozen-parent correction and controls

Use `age_prediction = frozen_parent_age + alpha * correction_years`.

The parent is in evaluation mode, its outputs detached, all parameters/buffers fixed, and no parent parameter enters the correction optimizer. Parent checkpoints and baseline-only predictions are checksum-protected before and after correction training. The new branch has zero final output at initialization with trainable nonzero upstream layers. Train with coefficient one; select the gate after training from `{0,.25,.5,.75,1}`, evaluating zero first so exact ties choose the untouched baseline. When alpha is zero, copy parent predictions directly.

GNN correction: one-layer GCN, hidden16, dropout .2, with zero_output including its linear skip. Use the full-T parent's fitting-only support/input map. Real graph: fitting-input absolute correlation >=.45, degree cap10. Include independently trained degree-preserving rewired, ER and empty-edge controls (GCN self-loops remain in the empty arm), with fixed graph seed811.

MLP correction: widths32/16, dropout .2, zero-output last layer and skip. This approximately matches the one-layer GCN's parameter count; record actual counts and do not claim exact equality. Use the same input features, residual units, MSE, optimizer, clipping, batches and fitting rows.

Use AdamW lr .001 / weight decay .0001, batch128 and gradient clipping10 for correction training. Real GNN and MLP correction use validation cohort-mean age MAE for best epoch, max500 epochs/patience40, then select their own gate. There is no correction learning-rate grid. The three randomized/no-edge GNN controls use the real GNN's per-initialization selected epoch counts and its gate, with matched model seeds; do not tune additional control gates or delete inference edges instead of fitting controls.

Parent seeds: `142000 + unit_index*1000 + part_index*100 + rep`, with part_index0/1/2 for crossfit and3 for full-T. Correction seeds: `242000 + unit_index*100 + rep`, shared across graph arms. Graph construction uses private RNG and must not disturb model initialization.

## Compute and recovery budget

| Work | Calculation | Fits/caches |
|---|---|---:|
| Input maps | 15 units x (full parent + 3 crossfit parts) | 60 caches |
| Full-fitting parents | 15 x 3 initializations | 45 neural fits |
| Crossfit parents | 15 x 3 parts x 3 initializations | 135 neural fits |
| Corrections | 15 x (real/rewired/ER/empty/MLP) x 3 initializations | 225 neural fits |
| Total neural fitting | Parent and correction stages combined | 405 fits |

CPU preparation can run at BelowNormal priority alongside existing experiments. Stage model work after GPU capacity is released by the current registered queues. Measure synthetic/first-unit timing and retain resource failures; no scoring-guided candidate expansion or selective deletion is permitted. These are fit counts, not GPU-hours or a wall-time guarantee.

Inputs are atomically immutable. Interrupted preparation restarts only its unfinished cache. Neural stages must save current model, optimizer, epoch, all RNG state, selected inference state where applicable, logs and a completion marker. Fixed-epoch parent/control stages cannot substitute a held-row early-stopping rule. Use the shared STOP request and verified checkpoint replacement helper.

## Required checks and reporting

Verify held-row label and methylation perturbations cannot alter the corresponding fitting map; exact cohort/donor exclusion and held-row coverage; zero-initial correction identity; alpha-zero exact parent identity; unchanged parent weights/buffers/predictions and absence of parent gradients; nonzero correction gradients after initialization; exact parent and correction checkpoint recovery; and independent replay of gates, fixed control epoch counts and scoring predictions.

Report the parent and all five correction arms across all 15 units, including zero gates and capped preparation fits. Complete-family unit-cohort and observation-pooled MAEs use the existing descriptive three-seed convention, retaining repeated internal scoring observations. Do not claim independent outer-LSO performance, significance or general graph benefit. A validation-off endpoint guarantees the parent remains selectable on that validation criterion; it does not guarantee nonworsening on scoring cohorts. Keep all existing experimental results and approved protocol files intact.
