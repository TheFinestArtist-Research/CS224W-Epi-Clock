# E5 linear fitting diagnostic

Completed run: linear_opt_check_codex_ac_argon_codex_e5_20261108. All 15 inner units / 210 outputs passed e5_audit/audit.json. This analysis reads completed result tables only and fits no model.

The scoring target is the mean over the 15 unit-level cohort-MAEs: each unit first gives equal weight to its scoring cohorts. Pooled MAE is reported separately. The three seeds define folds; units reuse cohorts and samples, and the two selectors reuse one training trajectory. Fold-seed means are descriptive summaries. No confidence intervals, p-values or outer-test claims are made.

## Scoring performance

Both selectors are retained. Primary contrasts match the validation selector and the CpG panel: full-panel linear models use full-panel native EN, while linear-S and MLP-S use the native S refit. The original full EN transformed-MSE selector and the fixed existing pooled-selected MLP-S are additional references; they are not replaced by whichever arm scores best here.

| Arm | Mean cohort MAE | Seed 0 | Seed 1 | Seed 2 | Mean pooled MAE |
|---|---:|---:|---:|---:|---:|
| enet__sel_pooled_mse | 3.7592 | 4.6976 | 3.3231 | 3.2569 | 3.2501 |
| enet__sel_pooled_mae | 3.6939 | 4.6373 | 3.1555 | 3.2889 | 3.1912 |
| enet__sel_cohort_mae | 3.7633 | 4.6976 | 3.3563 | 3.2361 | 3.2555 |
| enet_S__sel_pooled_mse | 3.7671 | 4.6929 | 3.3575 | 3.2508 | 3.2606 |
| enet_S__sel_pooled_mae | 3.7609 | 4.6759 | 3.3212 | 3.2857 | 3.2518 |
| enet_S__sel_cohort_mae | 3.7620 | 4.6952 | 3.3575 | 3.2333 | 3.2570 |
| lin_adam_2000__sel_pooled | 4.6149 | 5.6188 | 4.1216 | 4.1044 | 4.0523 |
| lin_adam_2000__sel_cohort | 4.9608 | 5.5777 | 4.5760 | 4.7287 | 4.3401 |
| lin_adam_pen_2000__sel_pooled | 3.9451 | 4.7533 | 3.5648 | 3.5172 | 3.5527 |
| lin_adam_pen_2000__sel_cohort | 4.0180 | 4.8124 | 3.4845 | 3.7572 | 3.4919 |
| lin_adam_S__sel_pooled | 3.8340 | 4.6067 | 3.4996 | 3.3955 | 3.3204 |
| lin_adam_S__sel_cohort | 3.8248 | 4.5872 | 3.5247 | 3.3626 | 3.3458 |
| mlp_S__sel_pooled | 3.6031 | 4.2554 | 3.3156 | 3.2385 | 3.2161 |
| mlp_S__sel_cohort | 3.7284 | 4.3871 | 3.3061 | 3.4920 | 3.2560 |

Matched-panel comparisons below are candidate minus native EN; negative favors the candidate.

| Candidate | Matched native reference | Mean cohort-MAE difference | Seed 0 | Seed 1 | Seed 2 |
|---|---|---:|---:|---:|---:|
| lin_adam_2000__sel_cohort | enet__sel_cohort_mae | +1.1975 | +0.8801 | +1.2197 | +1.4926 |
| lin_adam_2000__sel_pooled | enet__sel_pooled_mae | +0.9210 | +0.9815 | +0.9661 | +0.8155 |
| lin_adam_pen_2000__sel_cohort | enet__sel_cohort_mae | +0.2547 | +0.1148 | +0.1282 | +0.5211 |
| lin_adam_pen_2000__sel_pooled | enet__sel_pooled_mae | +0.2512 | +0.1160 | +0.4093 | +0.2283 |
| lin_adam_S__sel_cohort | enet_S__sel_cohort_mae | +0.0628 | -0.1080 | +0.1672 | +0.1293 |
| lin_adam_S__sel_pooled | enet_S__sel_pooled_mae | +0.0730 | -0.0692 | +0.1784 | +0.1098 |
| mlp_S__sel_cohort | enet_S__sel_cohort_mae | -0.0336 | -0.3080 | -0.0514 | +0.2587 |
| mlp_S__sel_pooled | enet_S__sel_pooled_mae | -0.1578 | -0.4205 | -0.0056 | -0.0472 |

## Same-objective solver diagnostic

Only lin_adam_pen_2000 and the native full-panel MSE-selected EN were fitted to the same explicit objective at the same alpha. That objective is half the normalized transformed-age MSE plus α/(2·y_sd) times L1 and α/4 times squared L2, with an unpenalized intercept. These objective units are not years. Both selected checkpoints and the final visited iterate are evaluated against the same unit's native solution.

| Penalized Adam iterate | Mean objective minus native | Seed 0 | Seed 1 | Seed 2 | Higher / lower / within 1e-12 |
|---|---:|---:|---:|---:|---:|
| selected_cohort | +0.00679615 | +0.00729035 | +0.00581384 | +0.00728425 | 15 / 0 / 0 |
| selected_pooled | +0.00861612 | +0.00677231 | +0.00632665 | +0.0127494 | 15 / 0 / 0 |
| final_shared | +0.013314 | +0.0123492 | +0.00573702 | +0.021856 | 15 / 0 / 0 |

The final iterate is reported once per unit because both selectors share it. It is the last visited training iterate, not necessarily the iterate with the best fitting objective. An early-stopped checkpoint can have a higher fitting objective and better scoring error. Poorer held-cohort MAE alone is not evidence of optimization failure, and a lower objective alone is not evidence of better generalization.

- sel_cohort: selected objective minus final objective averages -0.0065179; 4/15 selected checkpoints are higher, 11/15 lower; 0/15 select the final epoch.
- sel_pooled: selected objective minus final objective averages -0.00469793; 5/15 selected checkpoints are higher, 10/15 lower; 0/15 select the final epoch.

## Native solver status and interpretation limits

- Panel 2000: 15/15 MSE-reference fits recorded converged; maximum recorded relative gap 9.95322e-05; reference-alpha range 0.00158997–0.0366325.
- Panel S: 15/15 MSE-reference fits recorded converged; maximum recorded relative gap 9.92587e-05; reference-alpha range 0.00158997–0.043731.

Native FISTA remains an approximate reference with its recorded convergence status and gap; these flags are not upgraded to an exact optimum certificate. Adam has no corresponding convergence certificate in this experiment. No favorable ordering of native, selected, or final objectives was required for the audit or analysis.

The default AdamW fitting procedures use a different loss/regularization/stopping procedure. Their objectives evaluated at the panel reference alpha are descriptive diagnostics, not matched-objective optimizer comparisons. MLP-S has no equivalent single coefficient vector; its EN L1/L2/total fields remain N/A. Only its fitting data loss is reported.

Fitting objective values come from the recorded float64 diagnostics. Neither saved weights nor fitting data are loaded here, so the audit checks decomposition and checkpoint consistency rather than independently reconstructing those objectives. Native and neural training used float32; the exact algebraic objective correspondence does not remove float32 rounding differences.

## Outputs

- performance_summary.csv, paired_performance_units.csv, paired_performance_summary.csv: all arms, paired comparisons, and separate fold-seed means.
- objective_iterations.csv, objective_summary.csv: each selected linear checkpoint and one shared final iterate, with same-panel MSE-native references and decomposed differences.
- checkpoint_units.csv, checkpoint_summary.csv: epoch choices and selected-minus-final differences.
- native_solver_status.csv: every native selector's chosen alpha, reference alpha and convergence diagnostics.
- e5_diagnostics.png / .svg: paired scoring and same-objective fitting summaries without intervals.
- provenance.json: frozen source pins, audit checks and exact completed-input hashes.
