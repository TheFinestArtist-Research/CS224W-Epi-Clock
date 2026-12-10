# RI-05-E and RI-06-E raw-age loss extensions

## Registered question

**RI-05-E** tests Huber loss with a threshold of three actual years. **RI-06-E** adds inverse-square-root fitting-cohort weights to that same loss. These research identifiers are independent of document headings. The current RI-04-D model outputs normalized Horvath-transformed age and minimizes MSE in those normalized units. A cutoff of one normalized unit, as in earlier Huber recipes, is not a three-year cutoff.

These extensions implement the raw-year robust and cohort-weighted ideas in the weekly research plan. Registration is late exploratory: earlier complete development outcomes and ongoing RI-04-D fits existed. RI-04-D scoring outputs could already exist at registration. No RI-05-E/RI-06-E training or outcomes existed at their registration. This does not establish prospective external confirmation.

## Fixed comparison

Reuse exact RI-04-D union2000 panels, fitting/validation/scoring rows, fitting normalization, six model arms and signed/control graph bundles. Arms are signed real, unsigned real, sign-shuffled, degree-preserving rewired, empty/self-update and a one-hidden-layer MLP. Node-level graph models retain rank-four readout, node identity width4, hidden16, one normalized residual update and raw linear skip. The MLP has width64 and raw linear skip; it has more parameters, so no capacity-matched MLP claim is made. Graph controls retain equal total parameter counts but may have unused relation transforms.

The paired seed formula is342000+unit_index*100+rep. Both losses use learning rates .001 and .0003, AdamW weight decay .001, batch64, clipping norm1, dropout.2, max100 epochs and validation patience15. Each family has six arms times two learning rates times three initializations times15 units, or540 fits; the successor queue totals1080 fits. All arms select their own checkpoint and learning rate using validation cohort-mean MAE in years. This is the same control-tuning policy as RI-04-D, distinct from inherited epochs/gates in the frozen-parent studies.

## Objective and numerical boundary

Map each normalized model prediction back through its fitting target mean/SD, then differentiate through the Horvath inverse to years. Apply Huber delta3 against raw fitting ages stored as float32. The objective is Huber evaluated on year residuals; its numeric value is not MAE in years. Selection and reported metrics remain cohort-mean and observation-pooled year MAE.

Use an explicit safe branch before exponentiation: exponentiate only nonpositive transformed values, while the adult branch stays linear. This avoids evaluating exp on very large positive values and preserves the continuous derivative21 at transformed age zero. A prototype using clamp_max(0) had zero gradient at the boundary in the installed Torch build; the targeted boundary-gradient check detected it. That unactivated prototype was corrected before registration or scientific fits. Nonfinite transformed outputs or loss fail explicitly.

RI-05-E uses unit weights. RI-06-E assigns each fitting sample weight1/sqrt(n_cohort), using only merged-cohort counts among fitting rows, then normalizes the fitting mean weight to1. Validation/scoring evaluation weights do not change. The model/optimizer see fitting methylation, raw fitting ages, fitting-derived weights and validation inputs only. They receive no scoring ages or scoring methylation.

## Recovery and evaluation

Save the complete model, optimizer, best weights/epoch, stale counter and Python/NumPy/Torch/CUDA RNG states after every epoch using the existing atomic checkpoint helper. Snapshots and completion markers can be reconstructed from the terminal checkpoint. Configuration and input mismatches fail. The two successor shards wait until their assigned RI-04-D units complete, then replace released training capacity. The current RI-04-D source remains unchanged.

Each unit fits all72 candidates across both loss families before constructing candidate prediction ensembles. Average three seed predictions in transformed space, select learning rate with validation only, then read scoring ages and publish all12 arm/family results together. No partial-family scoring mean drives selection. Use all15 fixed internal units and retain every registered arm. No new outer-test or benchmark prediction is part of this extension.

## Evidence before activation

Hand-calculated Huber arithmetic, raw-age inverse values, the20-year boundary derivative, large positive inputs, numerical gradient checking and fitting-only cohort-weight normalization passed. Actual CUDA tests passed intermediate and final-epoch interruption, full model/optimizer/RNG recovery, missing-snapshot reconstruction and changed-input rejection for signed GNN and MLP under both losses. Exact trajectory tests use deterministic algorithms; production CUDA can have ordinary nondeterministic floating-point variation.

Unit orchestration tests verified72 fits and144 prediction calls before the first scoring-age operation, all12 outputs retained, no publication after the final fit is interrupted and no fit after an input fingerprint mismatch. The source, model/helper files, raw sample file and all panel/control bundles are fingerprinted in ri05e_manifest.json. Complete-case output and independent replay evidence must be tracked separately before interpreting outcomes.
