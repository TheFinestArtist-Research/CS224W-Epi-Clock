# 2026-11-14 lk: development checks C1-C4 for the "GNN beats ElasticNet" ideas

- Author: Leonardo (Taehwan) Kim (lk)
- Agent: Claude Code, Claude Fable 5.2
- Branch: `ideas-gnn-win` (local only, not pushed)
- Commits: listed at the end of this file
- Time: started 08:16 PST on 2026-11-14 (from `date`)

Leonardo asked the agent to try the new ideas that are worth trying. This lifts the "no
experiments" rule of the 2026-11-10 session for these checks. All other rules stay.

Scope
- The checks C1-C4 of `reports/plan/gnn_win_ideas.md` section 8. Their stop rules were committed
  on 2026-11-10 (d78f013), before any of these numbers existed.
- Development only: the 15 inner units of Anna's scripts (fold seeds 0-2 x outer folds 0-4). A
  unit uses only the outer-training rows of its fold. No outer-test row is loaded or scored.
- Nothing here changes the protocol or the approved push plan. A passed check is exploratory.

## Rules fixed before any number was read (08:16 PST)

The details below complete the stop rules of section 8. They were written before the first
computation of this session.

Inputs for the checks without training
- Anna's saved scoring-row predictions on `origin/ac/enet-support` at 70dc496, exported with
  `git archive` to a scratch folder (her branch is not merged into this one):
  - E2: `results/selection_metric_ac_argon_codex_e2_20261108/predictions.csv.gz`
  - E3: `results/gcn_subset_controls_ac_argon_codex_e3_20261108/predictions.csv.gz`
  - E5: `results/linear_opt_check_codex_ac_argon_codex_e5_20261108/predictions.csv.gz`
- Rows: the scoring rows of each unit (cohort group 1 of the outer-training rows).
- Scale: mean-unit cohort MAE. For each unit, the cohort-mean MAE on its scoring rows; then the
  mean over units. A fold-seed group is the 5 units of one fold seed.
- ElasticNet: the native 2,000-CpG ElasticNet of the same file as the partner, with alpha chosen
  by pooled validation MAE (`enet__sel_pooled_mae`). Sensitivity: the cohort-MAE selector
  (`enet__sel_cohort_mae`) with the partners' `__sel_cohort` versions.

C1, blend check
- Blend = w x partner + (1 - w) x ElasticNet, in years.
- Neural partners: MLP on S (`mlp_S`), GCN on S (`gcn_S_rep0`, `gcn_S_rep1`), no-edge GCN on S
  (`gcn_empty_S`), MLP on the top-correlation panel (`mlp_T`), MLP on the random panel (`mlp_R`).
- Linear partners: the AdamW linear model on S (`lin_adam_S`), the ElasticNet refit on S
  (`enet_S`), the AdamW linear model with the ElasticNet penalty (`lin_adam_pen_2000`).
- Weights: w = 0.25, w = 0.5, and a fitted w. For fold seed s, the fitted w is the grid value
  (0, 0.05, ..., 1) with the lowest mean-unit cohort MAE on the 10 units of the other two fold
  seeds. It is applied to the 5 units of s.
- Gain on ElasticNet for fold seed s: mean over its 5 units of MAE(ElasticNet) - MAE(blend).
- Gain on the better member: the same against the member (ElasticNet or partner) with the lower
  mean-unit cohort MAE over all 15 units.
- Linear share: the largest 15-unit gain on ElasticNet among the linear partners' fitted-w blends,
  divided by the neural partner's 15-unit gain.
- "Go on" for a partner only if, for the fitted w, the gain on ElasticNet is at least 0.15 years
  and the gain on the better member at least 0.05 years in all three fold-seed groups, and the
  linear share is below two thirds. Otherwise the answer for that partner is "stop".
- Also reported per pair, as the mean of per-unit values: the RMS error ratio r, the uncentered
  error correlation on samples and on cohort-mean residuals, and the share of scoring cohorts
  whose two cohort-mean residuals have opposite signs.

C2 step 0, rerun noise (no training)
- From E2: the two GCN fits on S with the same seed (`gcn_S_rep0`, `gcn_S_rep1`). Gap = mean of
  the two single mean-unit cohort MAEs minus the MAE of their averaged prediction.
- Reading: a gap under 0.10 years means rerun noise adds little. This step does not stop step 1.

C4 step 1, split-half ceiling of a cohort offset (no new fit)
- From E2, the ElasticNet above. In each unit, each scoring cohort with at least 4 samples is
  split at random into two halves. The mean residual (prediction - age) of one half is
  subtracted from the predictions of the other half, and the other way round. Cohorts with fewer
  than 4 samples stay uncorrected. 200 random splits per cohort, seed 20261114.
- Ceiling = mean-unit cohort MAE before - after (mean over the 200 splits).
- Stop W4 if the ceiling is under 0.2 years.
- This uses the ages of the scoring cohorts, so it is an upper bound for any correction that
  does not use them. It is not a method.

Rules for the checks with training (C2 step 1, C3, C4 step 2) are added below before each run.

## Results of the checks without training (run 08:18 PST)

Run: `results/win_checks_lk_saved/`, commit 5d62efc plus the new script (committed with these
results), `python src/win_checks_saved_lk.py --pred-root <export of origin/ac/enet-support
results> --out-tag _lk_saved`, run by lk's agent on Leonardo's machine (CPU, under 1 minute).

All numbers: mean-unit cohort MAE in years, 15 inner units, scoring rows, development only (not
test results). "ElasticNet" = Anna's native 2,000-CpG ElasticNet refit on inner rows, with alpha
chosen by pooled validation MAE unless the cohort-MAE selector is named.

Code check against Anna's reports
- Single models match her tables: ElasticNet 3.694 (cohort-MAE selector 3.763), MLP on S 3.603
  (3.728), GCN on S 3.887 and 3.897, no-edge GCN on S 4.175.
- The ElasticNet predictions are identical in the E2, E3 and E5 files (largest difference 0).
- In-sample removal of each scoring cohort's mean residual gives 3.013 for ElasticNet and 3.168
  for the MLP on S, as in her E13 report.

C1, blend check: "stop" for every partner under the fixed rule
- No partner reaches a gain of 0.15 years on ElasticNet in all three fold-seed groups.
- Averages over the 15 units are not zero, though. ElasticNet alone: 3.694.

| Partner | Alone | Blend w=0.5 | Blend, fitted w | Gain on ElasticNet |
|---|---|---|---|---|
| MLP on S | 3.603 | 3.497 | 3.523 | 0.171 |
| GCN on S, repeat 0 | 3.887 | 3.603 | 3.619 | 0.075 |
| GCN on S, repeat 1 | 3.897 | 3.554 | 3.550 | 0.144 |
| No-edge GCN on S | 4.175 | 3.738 | 3.750 | -0.056 |
| MLP, top-correlation panel | 4.347 | 3.745 | 3.693 | 0.001 |
| MLP, random panel | 4.500 | 3.733 | 3.623 | 0.071 |
| Linear, AdamW, on S (control) | 3.834 | 3.697 | 3.703 | -0.009 |
| ElasticNet refit on S (control) | 3.761 | 3.713 | 3.694 | 0.000 |
| Linear, AdamW + penalty (control) | 3.945 | 3.653 | 3.630 | 0.064 |

Gain on ElasticNet with the fitted weight, by fold seed (0, 1, 2):

| Partner | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| MLP on S | 0.304 | 0.037 | 0.172 |
| GCN on S, repeat 0 | 0.154 | 0.014 | 0.055 |
| GCN on S, repeat 1 | 0.169 | 0.141 | 0.122 |
| Linear, AdamW + penalty (control) | 0.042 | 0.124 | 0.026 |

- MLP on S: the gain on the better member (the MLP itself) is -0.078, 0.197 and 0.122 by fold
  seed, so that part of the rule fails too. The linear share is 0.37 (0.064 / 0.171).
- With the cohort-MAE selector (ElasticNet 3.763): MLP on S blend 3.590 (gain 0.173; by fold
  seed 0.276, 0.235, 0.009); GCN on S repeat 0 blend 3.650 (0.113; 0.262, 0.186, -0.109); GCN on S
  repeat 1 blend 3.856 (-0.093).
- Error relation to ElasticNet (mean of per-unit values, pooled-MAE selector): MLP on S has RMS
  ratio 1.03, error correlation 0.81 on samples and 0.77 on cohort means. The GCN on S repeats
  have 1.06 and 1.11, 0.80 and 0.73, and 0.65 and 0.46. The ElasticNet refit on S has 0.98 on
  samples: a second linear model on the same CpGs adds nothing.
- Reading: a blend with a neural partner lowers the development error by about 0.1-0.2 years on
  average, and a linear partner does not (0.00-0.06). But the gain is not stable across fold
  seeds (0.04 to 0.30 for the MLP on S), so the fixed rule says stop. No partner is added "for
  the blend". The planned H* and H_MLP stay as planned.
- The two GCN repeats are reruns of one seed, and their blends differ by 0.07 years. The blend
  of a single GCN fit is noisy.

C2 step 0, rerun noise
- GCN on S, pooled selector: 3.887 and 3.897 alone, 3.809 for the average of the two reruns. Gap
  0.083 years (under 0.10: "adds little" by the fixed reading). Cohort selector: gap 0.112.
- In the E3 file the same model has gaps of 0.123 (pooled) and 0.091 (cohort). The rewired arms
  have 0.09-0.39. So the gap sits at the 0.10 line; two reruns differ by 0.29-0.70 years per unit.
- A gap is never negative (the absolute error of an average is at most the mean absolute error).
- Step 1 runs as planned.

C4 step 1, split-half ceiling of a cohort offset: go on to step 2
- ElasticNet: 3.694 raw, 3.137 after the split-half correction. Ceiling 0.556 years (by fold
  seed 0.740, 0.551, 0.378). Cohort-MAE selector: 3.763 to 3.158, ceiling 0.606.
- MLP on S: 3.603 to 3.289, ceiling 0.314 (cohort selector: 0.442).
- All are above the 0.2-year stop line. This is an upper bound that uses the scoring cohorts'
  ages. It says that a cohort offset is worth up to about 0.6 years for ElasticNet.

## Rules for the run with training, fixed before it starts (between 08:20 and 08:29 PST)

One fitting script (`src/win_checks_fit_lk.py`) serves C2 step 1 and C3. The details below
complete the stop rules of section 8.

Layout (Anna's E7 proposal, never run before)
- The 15 units and the six cohort groups of each unit as above. Scoring rows: group 1, in every
  rotation. Rotation 0 validates on group 0 and fits groups 2-5. Rotation 1 validates on group 2
  and fits groups 0, 3, 4, 5. Rotation 2 validates on group 3 and fits groups 0, 2, 4, 5.
- Every rotation refits the CpG screen, the scaling, the ElasticNet and its support S.
- Models: the native 2,000-CpG ElasticNet (alpha by validation MSE, the P1 rule of
  `train_gnn.fit_enet`), and on S the P1 MLP, the P1 GCN with the P1 graph rule among S, the
  same GCN on a rewired graph and with no edges. All settings are `train_gnn` defaults.
  The models on S are used because they are the best development models and are cheap; the P1
  GCN on 2,000 CpGs is not in this check.
- Model seeds: reps 0-2 in every rotation, and reps 3-8 in rotation 0.

C2 step 1 readout
- Single-rotation clock: the mean prediction of reps 0-2 of one rotation (ElasticNet: its fit).
- Rotation ensemble: the mean of the three single-rotation clocks (9 fits; ElasticNet 3 fits).
- Seed ensemble: the mean of reps 0-8 of rotation 0 (networks only).
- G(model) = mean MAE of the three single-rotation clocks - MAE of the rotation ensemble.
- D(model) = MAE of the seed ensemble - MAE of the rotation ensemble.
- Stop W2 if G(GCN on S) - G(ElasticNet) is under 0.10 years, or has different signs in the
  three fold-seed groups, or if D(GCN on S) is under 0.05 years. The MLP on S and the two graph
  controls are reported the same way.

Blends with ensembles (an extension of C1 on the new predictions; same rule as C1)
- ElasticNet reference: the rotation-0 ElasticNet.
- Partners: for each model on S, the 3-seed clock of rotation 0, the 9-seed ensemble and the
  rotation ensemble. Linear controls: the ElasticNet rotation ensemble, the ElasticNet refit on
  S and the K2 model below.
- Weights and the "go on" rule as in C1. The differences between the GCN arms and the MLP are
  reported as descriptions only: a blend cannot show a graph effect.
- Added after C1 was read and while the fits ran (no fit result had been read): three-way
  blends of ElasticNet, the MLP on S and a GCN on S (real, rewired or no edges) with fixed
  weights: one third each, and 1/2, 1/4, 1/4. Description only; no rule.

C3 readout (rotation 0 only; reference: the rotation-0 ElasticNet)
- K1: ridge regression of the leave-cohort-out ElasticNet residual on pooled statistics of S,
  sum over CpGs v of a_v x f(z_v, m_v), with a_v the ElasticNet coefficient, z_v the
  standardized value and m_v the mean of z over the neighbours of v. Node terms: z^2, relu(z),
  z^3. Graph terms: m, m^2, z m, relu(m), (z - m)^2, relu(z - m), |z - m|. Arms: node terms only
  ("no edges"), all ten with the real graph on S, all ten with each of two rewired graphs. The
  ridge strength is chosen on validation rows (pooled MAE in years; "no correction" is a choice).
- K2: native ElasticNet on S with the columns z, z^2 and relu(z) of every CpG.
- K3: `enet+mlp` on S: the P1 residual MLP on the CpGs of S, trained on leave-cohort-out
  ElasticNet residuals, with the 2,000-CpG ElasticNet as the exact offset. Mean of reps 0-2.
- Stop W1 if no arm lowers the mean-unit cohort MAE below ElasticNet by at least 0.05 years with
  a positive gain in all three fold-seed groups. A gain of K2 belongs to the ElasticNet bar.
- Stop the graph claim if K1 real minus the mean of the two rewired arms is under 0.02 years in
  favour of the real graph, or changes sign between the fold-seed groups.

Fit run: `results/win_checks_lk_fit/`, commit 54a2f38,
`python src/win_checks_fit_lk.py --out-tag _lk_fit` with `CS224W_REQUIRE_CUDA=1`, started 08:29
PST by lk's agent on Leonardo's machine (RTX 5070 Ti). A one-unit smoke run before it (2 and 1
reps, written to a scratch folder) gave the same ElasticNet error, |S| and edge count as Anna's
files for unit (0, 0): 5.568 years, 877 CpGs, 6,886 edges.

## Rules for C4 step 2, fixed before it runs (between 08:30 and 08:40 PST)

These rules were written before the script existed. They were committed after a one-unit smoke
run of the script (unit (0, 0), written to a scratch folder, done by 08:40 PST), unchanged. The
smoke run's numbers for that unit were seen before the full run: its `raw` arm gave 5.568
years, the in-run ElasticNet of that unit.

Script: `src/win_checks_refnorm_lk.py`. Units: the 15 units, rotation 0 only (validation group 0,
fitting groups 2-5, scoring group 1). Stage 2 is the native ElasticNet in every arm (the P1 rule:
2,000 CpGs screened on raw values, alpha by validation MSE). Only the inputs change.

Reference CpGs (chosen on fitting rows only)
- Pool: CpGs of the 180,335 panel with at most 10% missing values that are outside the 20,000
  CpGs with the largest |r| with age, have a within-cohort correlation with age of at most 0.05
  in absolute value and a between-cohort correlation (cohort means against cohort mean ages,
  weighted by cohort size) of at most 0.30 in absolute value.
- References: 5,000 CpGs drawn at random from the pool (seed 5000 + 1000 x fold seed + fold).

Stage 1 (no scoring-row information; ages of fitting rows only)
- Values are on the raw beta scale, as deviations from the fitting mean.
- Target for clock CpG v: its deviation minus slope_v x (transformed age - mean), with the slope
  from the fitting rows. So the target keeps cohort offsets and loses the pooled age trend.
- Correction = ridge prediction of that target from features of the same sample's references.
  The ridge strength is one of 0.001, 0.01, 0.1, 1 and 10 times the mean feature variance; the
  value with the lowest leave-cohort-out error on the fitting rows is used (mean over the clock
  CpGs).
- Fitting rows get leave-cohort-out corrections; validation and scoring rows get the correction
  fitted on all fitting rows. Each sample is corrected from its own reference values only.

Arms
- `raw`: no correction (must reproduce the in-run ElasticNet).
- `pc2`, `pc5`: the first 2 or 5 principal components of the references (global factors).
- `strata10`: mean reference deviation in each of 10 strata of the references' mean level.
- `dense`: all 5,000 reference deviations.
- `near20`: for each clock CpG, the 20 references nearest in mean level (the local, graph arm).
- `rand20`: for each clock CpG, 20 references drawn at random (the rewired control).
- `qnorm`: per-sample quantile normalization as in the pilot (`--sample-norm quantile`), where
  the CpG screen uses the normalized values too. It is a comparison arm, not a reference arm.

Reading
- Stop W4 if the best reference arm (`pc2`, `pc5`, `strata10`, `dense`, `near20`, `rand20`) is
  not at least 0.15 years below `raw` with a positive gain in all three fold-seed groups.
- Drop the graph if `near20` is not at least 0.10 years below the best global arm (`pc2`, `pc5`,
  `strata10`, `dense`).

C4 step 2 run: `results/win_checks_lk_refnorm/`, commit c0c4f44,
`python src/win_checks_refnorm_lk.py --out-tag _lk_refnorm` with `CS224W_REQUIRE_CUDA=1`, started
08:41 PST by lk's agent on Leonardo's machine (the GPU is shared with the fit run).

## Code review while the runs were going (two AI reviewers, read-only)

One reviewer looked for leakage and row mistakes, one checked the formulas (derivations and
tests on synthetic data). Neither opened a results file. Outcome: no leak and no bug that
changes a number. Points that matter for reading the results:

- The fitted blend weight leaves out a fold seed, but the fold seeds split the same cohorts
  again, so that weight is not out of sample. It is one number on a 21-value grid. A "stop" is
  safe; a "go on" would be weaker than it looks. The fixed weights (0.25, 0.5) have no such
  issue.
- Every scoring row of a unit is an outer-test row of another fold of the same fold seed. A
  design decision taken from all 15 units has therefore seen those ages. This is the known limit
  of the inner-unit layout and one reason why a passed check is only exploratory.
- C3: the reading first said "go on" when any K arm passed, K2 and the rewired K1 controls
  included. The rule of 2026-11-10 gives a K2 gain to the ElasticNet bar. The reader was changed
  (a018a81) before the fit results were read: it now names the arms of the anchored head (K1
  node terms, K1 real graph, K3), K2 and the controls apart.
- K1: the ten statistics have rank nine ((z - m)^2 is a combination of z^2, z m and m^2). The
  graph term sum a_v m_v is linear in z, so the graph arms can re-weight the linear model in a
  way the node-only arm cannot. Real against rewired is still like for like.
- C3: the leave-cohort-out ElasticNet residuals are out of cohort for the weights only. The CpG
  screen, the scaling and the alpha path use all fitting rows, as in the `enet+` path of
  `train_gnn.py`.
- C4 step 2: the references, the principal components, the strata, the nearest lists and the
  age slopes come from all fitting rows; only the ridge weights are cross-fitted by cohort. So
  the fitting rows are corrected a little better than scoring rows can be. No scoring or
  validation row is involved.
- C4 step 2: a missing clock value counts as "at the fitting mean" in stage 1 and is corrected
  like an observed value. Measured for two units: 0.001% to 0.12% of the clock values are
  missing (at most 2.2% in one cohort), so this cannot move an arm by a visible amount.
- C4 step 2: the 20,000 CpGs with the largest |r| are taken before the missing-value filter,
  and CpGs with almost no variance are dropped from the pool. Both were not named in the rules.
- The rewired GCN arm draws a new graph for every model seed (the plan's rule), so its
  ensembles average 3 or 9 graphs while the real arm has one. Single fits are paired.
- The C4 step 2 docstring said that outer-test rows are never loaded. The script holds the
  whole matrix in RAM and never selects those rows; the sentence was corrected (a018a81).
