# ElasticNet initialization diagnostic: feasible, but rejected by validation

The frozen classes can both be initialized exactly at the existing small-data ElasticNet reference. `GNNClock.zero_output()` zeros the graph readout and linear skip; `MLPClock.zero_output()` zeros the final nonlinear output layer and linear skip. Copying the fitted reference's coefficients/intercept into each skip then reproduces its standardized-target predictions on fitting and validation inputs to `1.55e-15`.

This required no change to the frozen source, architecture, feature selection, studies, graph, or optimization settings. The initialization was included as epoch 0 in checkpoint selection. The separate plan `demo_warm_start_plan.md` was written before fitting, after the root agent explicitly requested this second investigation. No held-out data were loaded or scored.

However, every selected warm-start model has **worse validation error** than the original random-initialized version:

| Model | Original validation MAE | Warm-start validation MAE | Warm-start selected epoch |
|---|---:|---:|---:|
| GNNClock, real graph | 9.869060 | 16.424092 | 16 |
| GNNClock, rewired graph | 11.359401 | 16.595355 | 15 |
| MLPClock | 13.744507 | 18.248812 | 0 |

The reference's initial equal-study validation MAE is `18.248812` years, comprising `5.517889` on the younger validation study and `30.979734` on the older validation study. After warm-start fitting, the real GNN's corresponding errors are `7.738240` and `25.109944`; the rewired GNN's are `6.479414` and `26.711297`. The MLP retains the reference at epoch 0.

The reference's coefficients are estimated from fitting data; its alpha is selected using validation data exactly as specified by the notebook's existing 40-alpha grid. Describing the entire choice as fitting-only would omit that validation selection.

**Recommendation: do not adopt the warm start.** Its only known attraction here would be the reference's previously visible held-out score. Preferring this candidate despite uniformly worse validation would choose against the declared development criterion after viewing the test. The implementation is usable in another preplanned setting, but this diagnostic supplies no development-data justification for this notebook change.

The original data split, baseline comparisons, and poor held-out scores can form an honest and useful example of study transfer: low development error does not guarantee generalization. Show the real research results immediately afterward and distinguish their larger datasets/repeated study splits. Do not claim the small run establishes an advantage for any model or swap its held-out study to obtain a better-looking result.

Artifacts: `demo_warm_start_diagnostic.py`, `demo_warm_start_validation_comparison.csv`, `demo_warm_start_histories.json`, `demo_warm_start_reference_selection.json`, and `demo_warm_start_diagnostic_receipt.json`. The receipt records three warm-start neural fits, the fixed ElasticNet configuration, source-plan hashes, and zero test-scoring calls. No repository file was edited.
