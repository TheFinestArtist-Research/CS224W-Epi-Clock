# RI05-E / RI06-E raw-year loss study: complete internal-development results

ComputAgeBench exploratory internal cohort-disjoint development scoring; no new outer-test or benchmark predictions. Design: `reports/plan/ri05e_year_loss_design_zr_20261209.md`.

RI05-E trains the six RI04-D arms with Huber loss at a threshold of three raw years. RI06-E uses the same loss with inverse-square-root fitting-cohort-size sample weights. Each family has 540 fits (6 arms x 2 learning rates x 3 replicas x 15 units). All 1080 fits finished, and all 15 independent unit replays passed (72 members per unit; maximum transformed-prediction replay difference 4.77e-7). The replay checks inference, selection and input reconstruction. Optimizer trajectories were checked only by the synthetic recovery tests.

Means below average the five unit-cohort MAEs of each split seed, then report the mean and sample SD across split seeds 0, 1, 2. Repeated cohorts and split seeds are dependent, so these are descriptive statistics. Observation-pooled MAE pools all scoring rows of a seed's five units; it is a different scale from unit-cohort MAE.

| Arm | Unit-cohort MAE, mean +/- seed SD (years) | Observation-pooled MAE (years) |
|---|---:|---:|
| RI05E_mlp | 3.4550 +/- 0.5324 | 2.9948 |
| RI06E_mlp | 3.5139 +/- 0.5651 | 3.0499 |
| RI05E_rewired | 3.5260 +/- 0.5904 | 3.1419 |
| RI05E_signshuffle | 3.5401 +/- 0.5296 | 3.1320 |
| RI05E_signed | 3.5571 +/- 0.6159 | 3.1664 |
| RI05E_unsigned | 3.5917 +/- 0.4756 | 3.1695 |
| RI06E_unsigned | 3.6279 +/- 0.4948 | 3.1895 |
| RI06E_signshuffle | 3.6567 +/- 0.4729 | 3.2257 |
| RI06E_signed | 3.6731 +/- 0.4571 | 3.2696 |
| RI05E_empty | 3.6784 +/- 0.6140 | 3.2030 |
| RI06E_rewired | 3.6975 +/- 0.4329 | 3.3176 |
| RI06E_empty | 3.7216 +/- 0.4392 | 3.3004 |

In both families the signed GNN has a higher mean unit-cohort MAE than the same-recipe MLP. Signed minus MLP was +0.1021 +/- 0.1535 years for RI05-E (per seed +0.158, -0.072, +0.220) and +0.1592 +/- 0.1632 years for RI06-E (per seed -0.004, +0.158, +0.323). Signed minus rewired was +0.0311 +/- 0.1463 (RI05-E) and -0.0244 +/- 0.0250 (RI06-E); signed minus empty was -0.1213 +/- 0.1784 and -0.0485 +/- 0.0616 years. No graph benefit is shown. This is not an equivalence, significance or general no-graph-effect claim, and small descriptive differences between graph controls do not establish a useful graph contribution.

Cohort weighting (RI06-E minus RI05-E) changed unit-cohort MAE by +0.0589 +/- 0.0496 years for the MLP and +0.1160 +/- 0.1649 years for the signed GNN. In this setting it did not lower the cohort-mean error.

Reference: the RI run's legacy ElasticNet on its 2000-CpG panel (alpha selected on validation rows; not P6's ElasticNet or the refit ElasticNet) has unit-cohort MAE 3.7592 +/- 0.8134 years on the same 15 units. All twelve arms have a lower mean; for example RI05E_mlp is 0.3042 years lower and lower on 11 of 15 units. Compared with RI04-D (normalized transformed-age MSE), the raw-year Huber MLP mean is lower (3.4550 versus 3.6871), but the RI05-E recipe was registered after RI04-D outcomes existed.

Limits: late exploratory registration; repeated internal scoring cohorts and dependent split seeds; no external test or benchmark confirmation. Graph models (18961 parameters) and the MLP (130130) are not capacity matched. The raw linear skip is jointly trained, not a frozen baseline, so there is no guarantee against worsening. Legacy ElasticNet support depends on validation-selected alpha. No protocol thresholds or external test decisions were changed.

Reproduce the numbers with `scripts/ri_complete_summary_zr.py --run <private-run>`; replay evidence comes from `scripts/ri05e_replay_zr.py`. All unit cohort and pooled MAEs, seed means and SDs, ElasticNet deltas and win counts were also recomputed from the saved unit predictions with a separate Horvath inverse (maximum difference 1.8e-15 years). The adjacent JSON keeps exact seed values, paired differences and the replay/manifest/summary hashes.
