# E2: validation-selector alignment on reused inner cohorts

Changing the checkpoint selector did not consistently close the GCN-to-MLP gap in this fixed experiment. The real GCN's mean of two execution errors was 3.892126 years under pooled-MAE selection and 4.054268 under cohort-MAE selection. Matched MLP errors were 3.603146 and 3.728394; the GCN gap changed from 0.288980 to 0.325874 years (difference-in-differences +0.036893).

All headline values are means of the 15 units' equal-cohort MAEs. Each unit averages errors within cohorts, then weights its scoring cohorts equally. The separate `score_mae` tables average each unit's sample MAE; neither scale is a single globally pooled test MAE.

| Neural model | Pooled-MAE-selected | Cohort-MAE-selected | Change |
|---|---:|---:|---:|
| MLP-S | 3.603146 | 3.728394 | +0.125248 |
| Outside-real gate | 3.671739 | 3.730577 | +0.058838 |
| Outside-rewired gate | 3.653529 | 3.633669 | -0.019860 |
| Real GCN, mean of executions | 3.892126 | 4.054268 | +0.162142 |
| Rewired GCN, mean of executions | 4.138264 | 4.305920 | +0.167656 |
| Empty GCN | 4.174554 | 4.164857 | -0.009696 |

ElasticNet uses one captured 40-alpha path per unit. Its original selector minimizes pooled MSE in transformed age; the alternatives minimize pooled or equal-cohort MAE in years. Cohort errors are 3.759176, 3.693893, and 3.763312, respectively. Pooled-MAE selection changes the original EN result by -0.065283 years; cohort-MAE selection changes it by +0.004135.

Under matching validation-MAE definitions, the real GCN's mean execution error exceeds EN by 0.198233 years with pooled selection and 0.290956 with cohort selection. Real-minus-rewired GCN differences are -0.246138 and -0.251652 years, respectively; these are descriptive control contrasts.

`selector_effects.csv` gives every trajectory separately, its paired changes, and all three fold-seed means. The real GCN executions have selector effects of -0.039825 and +0.364108 years; their average is a mean of separately scored execution errors, not a prediction ensemble. `numerical_repeat_differences.csv` describes same-seed execution variation. No execution is selected as the headline winner.

The neural learning objective and pooled-validation stopping trajectory were unchanged; the cohort selector chooses a different saved checkpoint on that same trajectory. This does not test cohort-weighted training, a different stopping rule, or a newly tuned architecture. Neural support S remains fixed from the original MSE-selected EN.

The checkpoint changes in 50 of 120 neural trajectories; 0 trajectories reach the 150-epoch cap. EN's alpha index changes in 7/15 units for pooled-MAE selection and 4/15 for cohort-MAE selection, relative to original MSE selection.

Convergence: 0 selector outputs use an alpha flagged unconverged. 1 of 600 full-fit alpha-path solutions were flagged unconverged across 1 of 15 paths. Selector choices and convergence diagnostics are in `enet_selector_choices.csv` and `enet_selector_summary.csv`; `neural_epoch_changes.csv` records chosen-epoch changes and cap counts.

There are **19 output arms**, comprising three EN selectors and two saved selectors for each of **eight neural trajectories** per unit. The 15 units use three fold seeds and five folds; they overlap. Real and rewired GCNs each have two numerical executions with identical training seeds/settings. These executions are not additional independent seeds, and the selectors are not additional training trajectories. Results are exploratory on repeatedly reused inner cohorts; no independent-unit confidence intervals or formal graph-effect claim is made.

Tables: `arm_means.csv` reports the original 19 outputs; `repeat_mean_model_metrics.csv` marks derived execution averages; `matched_model_comparisons.csv` compares models under the same validation-MAE definition (pooled in years or equal-cohort in years); `graph_controls.csv` retains the real/rewired/empty contrasts; `gcn_gap_did.csv` isolates how changing the selector changes each GCN's gap to the correspondingly selected MLP.

Source run: `/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/results/selection_metric_ac_argon_codex_e2_20261108`. Frozen source SHA256: `acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd`. Runtime: 18.58 minutes. Prediction-level recomputation validated 281,181 predictions and 285 arm/unit records. Maximum discrepancy from unit errors was 1.78e-15; from rounded summaries, 4.94e-05. All tables retain full numerical precision. Wins/losses use a 1e-7-year tie tolerance.

Reproduce in a new output directory:

```bash
python reports/analysis/ac_codex_argon_20261108/e2_analysis/analyze.py \
  --run results/selection_metric_ac_argon_codex_e2_20261108 \
  --output-dir /tmp/e2-analysis-new
```
