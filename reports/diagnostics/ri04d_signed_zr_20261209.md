# RI04-D signed graph study: complete internal-development results

ComputAgeBench exploratory internal cohort-disjoint development scoring; no new outer-test or benchmark predictions.

All540 registered fits and15 unit checkpoint/selection replays passed. Maximum transformed-prediction replay difference was4.77e-7. Means below average five unit-cohort MAEs per split seed, then report mean and sample SD across split seeds0,1,2. Repeated cohorts and split seeds are dependent; these are descriptive statistics.

| Arm | Unit-cohort MAE, mean +/- seed SD (years) | Observation-pooled MAE (years) |
|---|---:|---:|
| RI04D_mlp | 3.6871 +/- 0.6263 | 3.1476 |
| RI04D_rewired | 3.7227 +/- 0.5002 | 3.3965 |
| RI04D_empty | 3.7414 +/- 0.5615 | 3.2973 |
| RI04D_unsigned | 3.7751 +/- 0.5405 | 3.3739 |
| RI04D_signed | 3.8008 +/- 0.6143 | 3.2654 |
| RI04D_signshuffle | 3.8484 +/- 0.4130 | 3.4274 |

This exploratory recipe did not improve unit-cohort MAE over its MLP, rewired or empty controls. This is not equivalence, a significance claim or a general no-graph-effect conclusion.

Signed-minus-MLP unit-cohort differences were+0.0782,+0.0499,+0.2131 years for the three split seeds (mean+0.1137, sample SD0.0872). Signed-minus-rewired was+0.0781+/-0.1206 years; signed-minus-empty was+0.0595+/-0.1324 years. The real signed graph was lower than sign-shuffled on the unit-cohort mean (-0.0475+/-0.2426 years), but that isolated descriptive comparison does not establish a useful graph contribution. Pooled rankings differ; for example the real signed arm has lower pooled MAE than rewiring despite higher unit-cohort MAE. Do not mix these metrics.

Graph18961 versus MLP130130 parameters; equal fit-count/LR budgets, not capacity matched. The graph model is a one-layer width16 signed relation-mean residual model, node identity4, rank4 readout and raw linear skip. All six arms select their own validation epochs and learning rates from two fixed choices, three model replicas each, max100 epochs/patience15. Exact RI21 union2000 inputs were reused. Rewiring preserves exact unweighted degree and total undirected sign counts, not per-sign degree.

The raw linear skip is jointly optimized; it is not the unchanged ordinary NN or an ElasticNet baseline. Therefore this architecture does not inherit a guarantee that its scoring MAE cannot worsen. Earlier frozen-parent/gated studies address that separate question, and even their validation-selected zero option cannot guarantee nonworsening on a different scoring cohort.

RI05-E raw-year Huber delta3 and RI06-E the same loss with inverse-square-root fitting-cohort-size weighting are already registered and running with paired model/input/control budgets. Their outcomes must be reported for all15 units after independent replay; these current results do not change their registration.

Adaptive late panel/architecture choice, repeated internal scoring cohorts and dependent split seeds; no external test or benchmark confirmation; pooled and unit-cohort MAE are distinct scales. No protocol thresholds or external test decisions were changed.

Reproduce the numerical summary with scripts/ri_complete_summary_zr.py --run <private-run>; replay evidence comes from scripts/ri04d_replay_zr.py. The adjacent JSON retains exact seed values, paired differences, source/input registration and evidence hashes.
