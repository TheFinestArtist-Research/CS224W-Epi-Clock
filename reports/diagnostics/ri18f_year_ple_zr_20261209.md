# RI18-F raw-year PLE-TabM study: complete internal-development results

ComputAgeBench exploratory internal cohort-disjoint development scoring; no new outer-test or benchmark predictions. Design: `reports/plan/ri18f_year_loss_design_zr_20261209.md` (RI-18-F main question, RI-07-F secondary fixed blends).

RI18-F trains the official PLE-TabM recipe on the existing five rotation caches and fitting-only bins, with an individual-member loss in raw years: Huber delta 3 (CFG-RYH3, `year_huber3`) or absolute error (CFG-RYL1, `year_mae`). The grid is 15 units x 5 rotations x 2 losses x 2 learning rates x 3 replicas = 900 fits. All 900 fits finished, and all 15 independent unit replays passed (60 members per unit; maximum transformed-prediction replay difference 0). The replay checks inference, selection and inputs. It does not rerun the production optimization trajectories.

Means below average the five unit-cohort MAEs of each split seed, then report the mean and sample SD across split seeds 0, 1, 2. Repeated cohorts and split seeds are dependent, so these are descriptive statistics. Observation-pooled MAE pools all scoring rows of a seed's five units; it is a different scale.

| Output | Unit-cohort MAE, mean +/- seed SD (years) | Observation-pooled MAE (years) |
|---|---:|---:|
| RI18F_year_huber3_fixed_half_HuberMLP | 3.1252 +/- 0.7977 | 2.6607 |
| RI18F_year_mae_fixed_half_HuberMLP | 3.1285 +/- 0.8020 | 2.6612 |
| RI18F_year_huber3 | 3.1816 +/- 0.7437 | 2.7596 |
| RI18F_year_huber3_EN_rotation_mix | 3.1954 +/- 0.8111 | 2.7446 |
| RI18F_year_mae | 3.2016 +/- 0.7385 | 2.7788 |
| RI18F_year_mae_EN_rotation_mix | 3.2053 +/- 0.8073 | 2.7520 |
| RI18F_year_huber3_rotation0 | 3.3492 +/- 0.6921 | 2.9375 |
| RI18F_year_mae_rotation0 | 3.3758 +/- 0.6920 | 2.9452 |
| *Reference:* RI16_HuberMLP (frozen five-rotation) | 3.1939 +/- 0.8175 | 2.6811 |
| *Reference:* RI18D_PLE_Huber (normalized Huber delta 1) | 3.2476 +/- 0.7420 | 2.8417 |
| *Reference:* RI16B_PLE (MSE) | 3.2550 +/- 0.7501 | 2.8542 |
| *Reference:* RI16_EN (five-rotation legacy ElasticNet) | 3.4746 +/- 0.9290 | 2.9121 |

The references use the same rotation caches, bins, architecture, seeds and scoring rows; only the member loss differs for RI18D and RI16B. RI16_EN is the run's legacy ElasticNet averaged over five rotations (alpha selected on validation rows); it is not P6's ElasticNet or the refit ElasticNet.

**Loss recipe.** On the five-rotation PLE outputs, raw-year Huber delta 3 minus normalized Huber (RI18D) was -0.0660 +/- 0.0166 years (per seed -0.061, -0.052, -0.084), and raw-year MAE minus RI18D was -0.0460 +/- 0.0213 years. Against MSE PLE (RI16B) the differences were -0.0734 +/- 0.0355 and -0.0535 +/- 0.0410 years. All per-seed differences were negative. Raw-year MAE was above raw-year Huber in all three seeds (+0.0199 +/- 0.0069 years). These are recipe comparisons: raw-year units also change gradient scale and clipping.

**Frozen HuberMLP and fixed half blends (RI-07-F).** The pure five-rotation PLE recipes were mixed against the frozen HuberMLP: Huber delta 3 minus HuberMLP was -0.0122 +/- 0.0906 years (per seed -0.104, -0.011, +0.078), and MAE minus HuberMLP was +0.0077 +/- 0.0923 years. The predeclared 0.5/0.5 blends were lower than the HuberMLP in all three seeds: -0.0686 +/- 0.0250 (Huber delta 3) and -0.0654 +/- 0.0184 years (MAE). The blend weight and the HuberMLP parent were chosen after earlier internal outcomes, there is no whole-ensemble validation, and a nonzero blend has no guarantee against worsening on another cohort. Earlier fixed blends of the same HuberMLP with normalized-loss PLE (RI07-C) were 3.1625-3.1804 years on this scale.

**Other outputs.** The own-validation EN rotation mixtures did not lower the mean relative to the pure PLE output (+0.0138 +/- 0.0680 for Huber delta 3, +0.0037 +/- 0.0692 years for MAE). The original rotation alone was higher than the five-rotation outputs; five-rotation averaging combines greater fitting-cohort coverage with ensemble diversity.

Limits: late adaptive registration after earlier PLE, HuberMLP and fixed-blend outcomes were known; repeated internal scoring cohorts and dependent split seeds; no significance, equivalence or external-generalization claim. Epochs, learning rates and EN gates reuse own-rotation validation, and separate-rotation validation summaries are not ensemble validation. Legacy ElasticNet support depends on validation-selected alpha. No protocol thresholds or external test decisions were changed.

Reproduce with `scripts/ri_complete_summary_zr.py --run <private-run>`; replay evidence comes from `scripts/ri18f_replay_zr.py`. All RI18F outputs and the references were also recomputed from the saved unit predictions with a separate Horvath inverse (RI18F maximum difference from the unit results 5.8e-15 years; the references match the private complete-family summary). The adjacent JSON keeps exact seed values, paired differences and the replay, manifest and input-audit hashes.
