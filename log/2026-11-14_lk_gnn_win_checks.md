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
  ratio 1.02, error correlation 0.81 on samples and 0.77 on cohort means. The GCN on S repeats
  have 1.06 and 1.11, 0.80 and 0.73, and 0.64 and 0.46. The ElasticNet refit on S has 0.98 on
  samples: a second linear model on the same CpGs adds nothing.
- Two units have one scoring cohort, so their cohort-mean correlation can only be +1 or -1.
  Without them (13 units) the cohort-mean values are 0.73 (MLP on S), 0.74 and 0.68 (GCN
  repeats). The low 0.46 of repeat 1 comes from those two units.
- Reading: a blend with the MLP on S or a GCN on S lowers the development error by 0.07-0.17
  years on average. The other neural partners (no-edge GCN, the two panel MLPs) give -0.06 to
  0.07, like the linear partners (-0.01 to 0.06). The gain is not stable across fold seeds
  (0.04 to 0.30 for the MLP on S), so the fixed rule says stop. No partner is added "for the
  blend". The planned H* and H_MLP stay as planned.
- The two GCN repeats are reruns of one seed, and their blends differ by 0.07 years. The blend
  of a single GCN fit is noisy.

C2 step 0, rerun noise
- GCN on S, pooled selector: 3.887 and 3.897 alone, 3.809 for the average of the two reruns. Gap
  0.083 years (under 0.10: "adds little" by the fixed reading). Cohort selector: gap 0.112.
- In the E3 file the same model has gaps of 0.123 (pooled) and 0.091 (cohort). The rewired GCN
  on S has 0.09-0.39 (four pairs in E2 and E3). So the gap sits at the 0.10 line.
- The unit MAEs of two reruns of a GCN on S differ by 0.29-0.70 years (mean absolute difference
  over the 15 units; the four pairs with the real graph).
- A gap is never negative (the absolute error of an average is at most the mean absolute error).
- Step 1 runs as planned.

C4 step 1, split-half ceiling of a cohort offset: go on to step 2
- ElasticNet: 3.694 raw, 3.137 after the split-half correction. Ceiling 0.556 years (by fold
  seed 0.740, 0.551, 0.378). Cohort-MAE selector: 3.763 to 3.158, ceiling 0.606.
- MLP on S: 3.603 to 3.289, ceiling 0.314 (cohort selector: 0.442).
- All are above the 0.2-year stop line. This is an upper bound that uses the scoring cohorts'
  ages. It says that a cohort offset is worth up to about 0.6 years for ElasticNet.
- The smallest scoring cohort has 6 samples, so the "fewer than 4 samples" rule never applied.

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

## Results of C4 step 2 (run ended 10:03 PST after 82.6 minutes; read at 10:04 PST)

All numbers: mean-unit cohort MAE in years, 15 inner units, scoring rows, rotation 0, development
only (not test results). "ElasticNet" here = the in-run native 2,000-CpG ElasticNet of
`train_gnn.py` with alpha chosen by validation MSE (the P1 rule): 3.759. This is not the
selector of the C1 tables above (pooled validation MAE: 3.694).

Code check
- The `raw` arm equals the in-run ElasticNet in all 15 units (largest difference 0.0 years).
- It equals Anna's saved ElasticNet with the same selector (`enet__sel_pooled_mse` in her E2
  file): 3.759 against 3.759. Largest difference: 0.0001 years per unit, 0.005 years per sample.
- The three selectors in her E2 file give 3.759 (validation MSE), 3.694 (pooled validation MAE)
  and 3.763 (cohort-mean validation MAE). Most of the 0.065 between the first two comes from
  two units: (1, 2) with 2.880 against 2.062, and (0, 1) with 4.365 against 4.064.

C4 step 2: "stop W4" and "drop the graph" under the fixed rules

| Arm | MAE | Gain on `raw` | SD of unit gains | Units better | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|---|
| `raw` | 3.759 | | | | | | |
| `pc2` | 3.821 | -0.062 | 0.365 | 8 of 15 | 0.071 | -0.302 | 0.045 |
| `pc5` | 3.879 | -0.120 | 0.505 | 7 of 15 | -0.043 | -0.391 | 0.074 |
| `strata10` | 3.838 | -0.079 | 0.360 | 8 of 15 | 0.059 | -0.328 | 0.032 |
| `dense` | 3.923 | -0.164 | 0.374 | 6 of 15 | -0.171 | -0.185 | -0.135 |
| `near20` | 3.762 | -0.003 | 0.355 | 7 of 15 | 0.045 | 0.037 | -0.093 |
| `rand20` | 3.958 | -0.198 | 0.469 | 7 of 15 | 0.098 | -0.671 | -0.022 |
| `qnorm` (comparison) | 3.454 | 0.305 | 0.742 | 10 of 15 | 0.747 | 0.284 | -0.117 |

- The best reference arm is `near20`, and it is level with `raw` (gain -0.003). No reference arm
  reaches 0.15 years, and none has a positive gain in all three fold-seed groups. Stop W4.
- `near20` is 0.058 years below the best global arm (`pc2`), under the 0.10 line. Drop the graph.
- The reading does not hang on one unit. Unit (1, 2) has only two scoring cohorts and moves the
  most (`raw` 2.88, `pc2` 4.15, `near20` 2.17). Without it the mean gains are 0.025 (`pc2`),
  0.001 (`pc5`), 0.007 (`strata10`), -0.223 (`dense`), -0.055 (`near20`) and -0.109 (`rand20`).
  The median unit gains are between -0.21 and 0.05.
- `near20` against `rand20`: 0.195 years better on average, but -0.052, 0.708 and -0.071 by
  fold seed. That is unit (1, 2) again; there is no stable local effect.
- Stage 1 does explain the clock CpGs. Its leave-cohort-out R2 on the fitting rows is 0.09-0.54
  (`pc2`), 0.31-0.63 (`pc5`), 0.30-0.57 (`strata10`), 0.54-0.73 (`dense`), 0.32-0.59 (`near20`)
  and 0.24-0.53 (`rand20`). So the references share a large part of the clock CpGs' variation,
  but taking that part out does not make ElasticNet better on unseen cohorts.
- Ridge strengths: `dense` chose 1 in all units; `near20`, `rand20` and `pc5` chose 0.01 or 0.1;
  `pc2` 0.001 to 0.1; `strata10` the lowest value 0.001 in 13 units (ten features, so the
  penalty hardly matters). No arm chose the largest value.
- Against C4 step 1: an offset per cohort is worth up to about 0.56 years (with the scoring
  cohorts' ages). These corrections without those ages get none of it.
- The units have few scoring cohorts (1 to 9 per unit; two units have one, two have two), so
  every unit value is noisy. That is why the SD of the unit gains is 0.35-0.74.

`qnorm` (the pilot's per-sample quantile normalization; not a new idea)
- 3.454 against 3.759: a gain of 0.305 years on these units (10 of 15 units; by fold seed 0.747,
  0.284 and -0.117; 0.246 without unit (1, 2)). It is not stable across fold seeds either.
- Known from `LOG.md`: the pilot found +0.313 years for ElasticNet under leave-study-out (pooled
  test MAE of the pilot, mean of 3 seeds: 3.419 to 3.106), and the benchmark check found no
  change (healthy-control MAE 4.93 to 4.90: -0.03 [-0.37, +0.19]). The inner units here hold the
  same cohorts as the pilot, so this is not a new confirmation.
- It lowers the ElasticNet bar too. It is not a way for a GNN to win.

## Results of the fit run: C2 step 1, blends, C3 (run ended 11:09 PST; read at 11:10 PST)

The fit run took 160.4 minutes (900 network fits on S, 45 ElasticNet fits, the K arms). Reader:
`python src/win_checks_read_lk.py --fit-tag _lk_fit` at commit c78fc2c; tables in
`results/win_checks_lk_fit/analysis/`.

All numbers: mean-unit cohort MAE in years, 15 inner units, scoring rows (cohort group 1),
development only (not test results). "ElasticNet" = the in-run native 2,000-CpG ElasticNet with
alpha chosen by validation MSE. Its rotation-0 fit gives 3.759, as in the C4 step 2 run.

Code check
- The rotation-0 ElasticNet equals Anna's `enet__sel_pooled_mse` (largest sample difference
  0.005 years). The ElasticNet refit on S equals her E5 arm `enet_S__sel_pooled_mse` (0.010).
- The networks are new fits with other seeds, so they do not repeat her predictions. Rep 0
  alone gives 3.579 for the MLP on S (hers 3.603), 3.780 for the GCN on S (hers 3.887 and
  3.897), 4.161 for the no-edge GCN (4.175) and 3.997 for the rewired GCN (4.212).
- None of the 900 fits of the four networks on S chose the untrained state, and none reached
  the limit of 150 epochs.
- The support S changes a lot with the rotation: 54 to 877 CpGs, because the ElasticNet alpha
  depends on the validation group.

C2 step 1: "go on" under the fixed rule

| Model | Clock r0 | Clock r1 | Clock r2 | Rotation ensemble | G | 9-seed ensemble | D |
|---|---|---|---|---|---|---|---|
| ElasticNet | 3.759 | 3.801 | 3.622 | 3.547 | 0.180 | | |
| MLP on S | 3.500 | 3.847 | 3.511 | 3.305 | 0.314 | 3.466 | 0.161 |
| GCN on S | 3.770 | 3.874 | 3.825 | 3.398 | 0.426 | 3.750 | 0.353 |
| GCN on S, rewired | 3.818 | 4.209 | 3.866 | 3.446 | 0.518 | 3.772 | 0.326 |
| GCN on S, no edges | 3.773 | 3.863 | 3.765 | 3.379 | 0.421 | 3.727 | 0.347 |

- G(GCN on S) - G(ElasticNet) = 0.245 years (by fold seed 0.179, 0.339, 0.219). It is above
  0.10 and positive in all three fold-seed groups.
- D(GCN on S) = 0.353 years (by fold seed 0.117, 0.539, 0.403). It is above 0.05.
- So W2 is not stopped. The rotation ensemble lowers the error of every model, ElasticNet
  included (0.180), and of the networks more (0.31-0.52).
- D of the other networks by fold seed: MLP on S -0.041, 0.351, 0.172; rewired -0.002, 0.444,
  0.537; no edges -0.175, 0.725, 0.492. In fold seed 0 the rotation ensemble is no better than
  nine seeds for three of the four networks.
- Mean single fit (reps 0-2, rotation 0): MLP on S 3.709, GCN on S 3.947, rewired 4.001, no
  edges 3.991. Three seeds give 0.18-0.22 years, six more seeds 0.02-0.05, and the rotations
  another 0.16-0.35.
- What D holds: the members of a rotation ensemble fit on all five non-scoring groups between
  them (each member on four) and stop on three different groups. The nine seeds all fit on the
  same four groups and stop on the same one. The check cannot separate "more cohorts in the
  fits" from "different stopping groups". No model fitted on all five groups was in the check.

Rotation ensembles against the ElasticNet rotation ensemble (description, not a fixed rule)
- This comparison was not in the rules. It was read after the run. Both sides use the same
  procedure (three rotations; the networks three seeds per rotation).
- "Below ElasticNet" = MAE of the ElasticNet rotation ensemble (3.547) minus the model's MAE.

| Rotation ensemble | MAE | Below ElasticNet | Unit SD | Units better | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|---|
| MLP on S | 3.305 | 0.242 | 0.282 | 12 of 15 | 0.373 | 0.233 | 0.120 |
| GCN on S | 3.398 | 0.150 | 0.295 | 11 of 15 | 0.255 | 0.127 | 0.068 |
| GCN on S, rewired | 3.446 | 0.102 | 0.254 | 11 of 15 | 0.178 | 0.077 | 0.049 |
| GCN on S, no edges | 3.379 | 0.168 | 0.220 | 13 of 15 | 0.207 | 0.218 | 0.080 |

- So with rotation ensembles on both sides, every network on S is below ElasticNet on these
  units, in all three fold-seed groups.
- A single rotation does not show this. Against the ElasticNet of the same rotation, the
  3-seed clock of the MLP on S is 0.259 below, 0.046 above and 0.111 below (rotations 0, 1, 2).
  The GCN on S is 0.011, 0.073 and 0.203 above. The networks pass ElasticNet only because the
  rotation ensemble helps them more than it helps ElasticNet.
- The graph is not the reason. The GCN on S is 0.018 above the no-edge GCN and 0.092 above the
  MLP on S. It is 0.048 below the rewired GCN (by fold seed 0.076, 0.050, 0.019; SD of the unit
  differences 0.179). The rewired ensemble averages nine random graphs, the real one three
  graphs, so this last pair is not like for like.

Blends with ensembles: "stop" for every partner under the C1 rule
- ElasticNet reference: the rotation-0 fit (3.759). Gain = on that ElasticNet, fitted weight.

| Partner | Alone | Blend w=0.5 | Blend, fitted w | Gain (by fold seed) | Gain on better member |
|---|---|---|---|---|---|
| MLP on S, 3 seeds | 3.500 | 3.513 | 3.493 | 0.266 (0.413, 0.218, 0.166) | 0.007 |
| MLP on S, 9 seeds | 3.466 | 3.512 | 3.481 | 0.278 (0.447, 0.156, 0.232) | -0.015 |
| MLP on S, rotation | 3.305 | 3.406 | 3.309 | 0.450 (0.459, 0.499, 0.392) | -0.004 |
| GCN on S, 3 seeds | 3.770 | 3.649 | 3.664 | 0.096 (0.180, 0.025, 0.081) | 0.096 |
| GCN on S, 9 seeds | 3.750 | 3.648 | 3.667 | 0.093 (0.197, 0.025, 0.056) | 0.084 |
| GCN on S, rotation | 3.398 | 3.441 | 3.399 | 0.360 (0.342, 0.409, 0.330) | -0.001 |
| Rewired, 3 seeds | 3.818 | 3.653 | 3.680 | 0.079 (0.168, 0.046, 0.023) | 0.079 |
| Rewired, 9 seeds | 3.772 | 3.639 | 3.669 | 0.090 (0.195, 0.053, 0.023) | 0.090 |
| Rewired, rotation | 3.446 | 3.480 | 3.427 | 0.332 (0.292, 0.370, 0.334) | 0.019 |
| No edges, 3 seeds | 3.773 | 3.634 | 3.680 | 0.080 (0.213, 0.015, 0.011) | 0.080 |
| No edges, 9 seeds | 3.727 | 3.617 | 3.686 | 0.073 (0.244, -0.061, 0.035) | 0.040 |
| No edges, rotation | 3.379 | 3.453 | 3.374 | 0.385 (0.320, 0.487, 0.349) | 0.006 |
| ElasticNet, rotation (control) | 3.547 | 3.610 | 3.547 | 0.212 (0.113, 0.259, 0.263) | 0.000 |
| ElasticNet refit on S (control) | 3.767 | 3.763 | 3.771 | -0.011 (0.000, -0.034, 0.000) | -0.011 |
| K2 basis ElasticNet (control) | 3.937 | 3.738 | 3.760 | -0.001 (-0.039, -0.010, 0.045) | -0.001 |

- The rule fails for every partner, for two different reasons.
  - MLP on S (all three forms) and every network rotation ensemble: the gain on ElasticNet is
    at least 0.15 years in all three fold-seed groups, but the blend is level with the partner
    alone (-0.015 to 0.019 years). The partner wins there, not the blend.
  - GCN arms of rotation 0 (3 or 9 seeds): the blend gains 0.07-0.10 years on average and
    under 0.15 in two of the three fold-seed groups, as in C1.
- The strongest linear control is the ElasticNet rotation ensemble (0.212). The linear share is
  0.47-0.80 for the MLP partners, 0.55-0.64 for the rotation ensembles of the GCN arms, and
  above 2 for their rotation-0 clocks.
- Error correlation with the rotation-0 ElasticNet: 0.82-0.88 on samples for every network
  clock.

Blends of two rotation ensembles (post hoc: computed after the results above were read)
- Half ElasticNet rotation ensemble (3.547), half network rotation ensemble. Fixed weight;
  nothing fitted.

| Partner | Blend | Below ElasticNet | Units better | By fold seed | Below the partner |
|---|---|---|---|---|---|
| MLP on S | 3.330 | 0.218 | 14 of 15 | 0.247, 0.255, 0.151 | -0.024 |
| GCN on S | 3.373 | 0.174 | 13 of 15 | 0.188, 0.256, 0.079 | 0.025 |
| GCN on S, rewired | 3.426 | 0.121 | 13 of 15 | 0.131, 0.131, 0.101 | 0.020 |
| GCN on S, no edges | 3.386 | 0.161 | 14 of 15 | 0.159, 0.224, 0.100 | -0.007 |

- With rotation ensembles on both sides, the half-half blend is 0.12-0.22 years below
  ElasticNet in 13 or 14 of the 15 units. It is level with the network alone (-0.02 to 0.03).

Three-way blends (fixed weights; description only)
- Adding a GCN on S to an ElasticNet-MLP blend does not help. The change is -0.06 to -0.03
  years for the rotation-0 clocks and the 9-seed ensembles (all three graph arms, both weight
  sets) and -0.02 to 0.00 for the rotation ensembles.

GCN on S against its controls (description only; negative = the real graph is lower)
- Alone: real minus rewired is -0.048 (3 seeds), -0.022 (9 seeds) and -0.048 (rotation). Real
  minus no edges is -0.003, 0.024 and 0.018. Real minus MLP on S is 0.270, 0.284 and 0.092.
- The sign of the first two differences changes between the fold-seed groups, except for real
  minus rewired with rotation ensembles (see above).
- Inside the blends these two differences are between -0.04 and 0.03 years.
- No graph effect is visible in any form.

C3: "stop W1" and "stop the graph claim" under the fixed rules
- ElasticNet reference: the rotation-0 fit (3.759).

| Arm | MAE | Gain on ElasticNet | SD of unit gains | Units better | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|---|
| ElasticNet refit on S | 3.767 | -0.008 | 0.045 | 9 of 15 | 0.005 | -0.034 | 0.006 |
| K2, basis ElasticNet on S | 3.937 | -0.178 | 0.695 | 7 of 15 | -0.315 | -0.391 | 0.172 |
| K3, residual MLP on S | 3.779 | -0.020 | 0.110 | 4 of 15 | -0.021 | 0.000 | -0.038 |
| K1, node terms | 3.974 | -0.215 | 0.786 | 4 of 15 | -0.693 | 0.012 | 0.035 |
| K1, real graph | 3.787 | -0.028 | 0.182 | 5 of 15 | -0.137 | 0.004 | 0.048 |
| K1, rewired 0 | 3.807 | -0.048 | 0.136 | 5 of 15 | -0.110 | 0.005 | -0.040 |
| K1, rewired 1 | 3.896 | -0.137 | 0.281 | 3 of 15 | -0.109 | -0.071 | -0.231 |

- No arm lowers the error by 0.05 years, and none has a positive gain in all three fold-seed
  groups. Stop W1.
- K1 real minus the mean of the two rewired arms: -0.064 years (real lower), by fold seed
  0.028, -0.037, -0.184. The sign changes. Stop the graph claim.
- "Units better" counts units with a real gain. Units where the arm equals ElasticNet are ties:
  6 units for each K1 arm and 8 units for K3.
- K1: validation chose "no correction" in 6 of the 15 units, in all four arms. In the other 9
  units the scoring error rose on average (by 0.05 to 0.36 years, by arm). The node-terms arm
  fails in unit (0, 0): 3.0 years above ElasticNet, with three predictions above 150 years (up
  to 222) in one cohort of 37 samples.
- K3: all three seeds chose the untrained state in 8 of the 15 units, so K3 equals ElasticNet
  there.
- The leave-cohort-out ElasticNet chose the same alpha as the full fit in all 15 units.
- For contrast: the free MLP on S (3-seed clock, rotation 0) is 0.259 below ElasticNet, and the
  MLP that corrects ElasticNet (K3) is not below it. The anchored form does not show the free
  MLP's gain.

## What the checks say together

| Check | Idea | Outcome under the fixed rule |
|---|---|---|
| C1 | W3, blend | stop for every partner, on the saved and on the new predictions |
| C2 step 0 | W2 | rerun-noise gap 0.083 years, at the 0.10 line |
| C2 step 1 | W2, rotation ensemble | go on |
| C3 | W1, anchored head | stop W1; stop the graph claim |
| C4 step 1 | W4, offset ceiling | go on (ceiling 0.556 years) |
| C4 step 2 | W4, reference correction | stop W4; drop the graph |

- One idea is left: W2, the cohort-rotation ensemble. On development units it lowers the error
  of every model, and of the networks more than of ElasticNet.
- With rotation ensembles on both sides, the MLP on S, the no-edge GCN on S and the GCN on S
  are 0.24, 0.17 and 0.15 years below ElasticNet (3.305, 3.379 and 3.398 against 3.547). This
  is the only comparison of this session with the same procedure on both sides in which a GCN
  is below ElasticNet in all three fold-seed groups. (Nine seeds of the GCN on S against the
  single ElasticNet of rotation 0: 0.009 below on average, and above in two of the groups.)
- It is not a graph effect. The GCN with the real graph is level with the GCN without edges
  and behind the MLP on the same CpGs.
- Limits of this evidence:
  - Development units only. Every scoring cohort is a test cohort of another fold of the same
    fold seed.
  - The models on S were picked on these 15 units in Anna's work (E1-E5), so their level here
    is optimistic.
  - The comparison of rotation ensembles was not a fixed rule. The fixed rule (G and D) says
    only that W2 is not stopped.
  - A unit has 1 to 9 scoring cohorts. The SD of the unit differences (0.2-0.3 years) is as
    large as the mean differences.
  - On outer test folds every network so far is behind its ElasticNet (see
    `reports/plan/gnn_win_ideas.md` section 5 for the numbers on file).

## Post-hoc control for C2 step 1: a stronger ElasticNet (rules fixed at 11:28 PST)

These rules were written before the control ran and before its script was tried on one unit.
The control was added after the results above were read. It is not part of section 8.

Why
- The comparison of rotation ensembles is the one place today where a network is below
  ElasticNet. Two things could make the ElasticNet side too weak there.
- Its alpha is chosen by validation MSE on the transformed age scale (the P1 rule). The networks
  stop on validation MAE in years. In Anna's E2 file the pooled-MAE selector is 0.065 years
  better than the MSE selector for a single fit (3.694 against 3.759).
- A rotation ensemble uses all five non-scoring groups between its members. The usual way for
  ElasticNet to use them is cross-validation for alpha and one fit on all rows. No such fit was
  in the check.

Script: `src/win_checks_enet_lk.py`. Same 15 units, rotations and scoring rows as the fit run.
ElasticNet only: the native solver, 2,000 CpGs screened on the fitting rows of each fit, the P1
alpha grid of 40 values. Variants:
- `enet_<sel>|r<k>`: the ElasticNet of rotation k with alpha chosen on its validation group by
  `mse` (the P1 rule; it must equal the fit run's ElasticNet), `pmae` (pooled MAE in years) or
  `cmae` (cohort-mean MAE in years). A rotation ensemble is the mean of the three fits.
- `enet5_<sel>`: one ElasticNet on all five non-scoring groups. Each rotation's fitting rows are
  solved on this fit's alpha grid, and the alpha with the lowest mean validation value over the
  three rotations is used (the same three selectors).

Reading (a description; no stop rule of section 8 depends on it)
- "Strongest ElasticNet" = the lowest mean-unit cohort MAE among the three rotation ensembles
  and the three five-group fits. It is picked on the scoring rows, which favours ElasticNet.
- For each network rotation ensemble of the fit run: its difference to the strongest
  ElasticNet, the SD over units, the number of units where the network is lower, and the values
  by fold seed.
- If a network is not below the strongest ElasticNet in all three fold-seed groups, this log
  says that its rotation-ensemble advantage does not hold against a stronger ElasticNet.

## Checks

Independent recomputation 1 (an AI agent with its own code; it did not read the repo's `src/`;
done by 10:17 PST)
- Scope: every number in the results of C1, C2 step 0, C4 step 1 and C4 step 2 above, from the
  prediction files. For C4 step 1 it drew its own 4,000 random splits per cohort.
- Outcome: all table values match to the third decimal. C4 step 1 matches within Monte Carlo
  error (a 200-split value has a standard error of about 0.002 years). The readings match:
  "stop" for all nine partners with both selectors, "stop W4" and "drop the graph".
- It found slips in the text of this file. All are corrected above:
  - the RMS ratio of the MLP on S is 1.02 (it said 1.03) and one cohort-mean correlation is
    0.64 (it said 0.65): values rounded twice;
  - two units have two scoring cohorts (it said three);
  - two ranges in C2 step 0 did not say which arms and which statistic they cover;
  - "0.1-0.2 years for a neural partner" held for the MLP on S and one GCN repeat only. The
    reading now gives the range for each group of partners.
- It also showed that the cohort-mean correlations depend on the two one-cohort units (added
  above), and that the 0.005-year sample difference between `raw` and Anna's file comes from
  unit (2, 4) alone (the other units: at most 0.0002 years).
- Not covered, because no prediction file holds them: the identity of `raw` and the in-run
  ElasticNet inside the run (read from the run's info files), the stage-1 R2 values and ridge
  strengths (same), and the wording of Anna's reports.
