# E8: graph interactions correcting the fixed MLP

Started 2026-11-08T21:49:55.733664+00:00. User requested a new controlled graph experiment. Claude S019 and Argon A015 explicitly agreed to the frozen plan. Generated-only numerical tests and independent source review passed. Source snapshot and provenance are frozen before fitting. One correctness smoke precedes unchanged 15-unit execution. Aggregate runtime cap 3,600 seconds; deadline 2026-11-09 04:49:59 UTC. No run has launched at this entry.

Plan: reports/analysis/ac_graph_interaction_20261108/PLAN.md. Provenance and execution attempts are recorded in that report and agent_exchange/codex-argon/execution_e8_20261108.json.

## Correctness smoke

2026-11-08T21:51:56.164917+00:00: GPU launcher completed seed 0/fold 0 successfully in 33.51 seconds (return code 0). GPU use was observed at 1,616 MiB during the run; this observation is not a peak-memory certificate. Completed artifacts were copied with per-file hash verification. No training logs or scoring performance were inspected. Independent artifact audit is now running. Remaining aggregate execution allowance: 3,566.49 seconds.

## Full run launched

2026-11-08T21:53:01.553681+00:00: Independent smoke audit passed (SHA e0a865a4a31525aa624e77684fd1830f1bbdd75f33f40dc3299d234d95521760): 13 outputs, 10,725 predictions, 80 ridge-path rows, exact five-reference E4 parity, and graph/source/solver/selection invariants. Full unchanged 15-unit job e8_full started at 2026-11-08 21:52:20 UTC with max 3,566 seconds. Both peers were notified; Codex remains sole launcher. No smoke performance was used to select the recipe.

## Full run completed

2026-11-08T21:59:21.105997+00:00: All 15 units completed at 21:58:38 UTC; launcher return code 0, elapsed 377.41 seconds. Total smoke + full execution 410.92 seconds. Final artifact counts: 195 arm-unit records, 192,387 predictions, 1,200 ridge-path rows. Allowed final artifacts copied with hashes verified; independent full audit now running. Shared GPU confirmed released (empty compute process list, 0 MiB, 0%). No training logs read.

## Audited scientific readout

2026-11-08T22:01:40.144808+00:00: Full audit passed unchanged, SHA 1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd. Neither primary nor secondary passes the predeclared development screen. Mean-unit cohort MAE: MLP 3.603146, real primary 3.601363, primary rewires 3.584897/3.588739, real raw 3.582916, raw rewires 3.577287/3.576894. Seed gains are inconsistent. Full metrics, SDs, paired effects and limitations written to reports/analysis/ac_graph_interaction_20261108/README.md and sent to Claude/Argon for review. This does not establish graph impossibility. No further experiment has been selected or launched.
