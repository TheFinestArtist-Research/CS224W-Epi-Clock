# Claude Code resumption and RI05-E/RI06-E report

Session started 2026-12-09 21:38 PST (from `date`), Claude Code on Zhiyun's machine, branch `zr`.

## Resumption after the second quota stop

The previous Codex session stopped gracefully at 21:37 PST because its 300-minute quota fell below 2 percent. At 21:41 PST all registered run actors were absent (checked by process command line). The new provider is Claude Code (Enterprise plan); its 5-hour window read 24 percent used. The Codex quota does not apply to it, so the Codex quota watcher was not restarted and `quota_monitor_enabled` was set to false in the private policy. The session itself monitors the Claude quota.

All 15 recorded source/helper/dependency hashes matched. The run STOP file, the shutdown latch and completion markers, and the old quota snapshots were archived (not deleted) under the private handoff archive `resume_20261210T054123Z`. Exactly one existing supervisor was started from the private execution clone (commit 8baa6d5), with the existing handoff exporter and the GitHub fast-forward gate. The supervisor resumed both RI18F shards from their nested checkpoints, the RI18F replay follower and the scorer. RI18F had 204 of 900 fits at the stop. Process IDs are in the private `resume_receipt.json`.

## RI05-E / RI06-E report

Added `reports/diagnostics/ri05e_ri06e_year_loss_zr_20261209.{md,json}` from the complete 15-unit summary (1080 fits, 15/15 independent replays passed). No fits were rerun. Main reading (unit-cohort MAE, 3 split seeds, exploratory internal units): the signed GNN is above the same-recipe MLP in both losses (RI05-E +0.10 +/- 0.15 years, RI06-E +0.16 +/- 0.16 years). No graph benefit is shown; this is not an equivalence claim.

Check: all 12 arms x 15 units of cohort and pooled MAE, seed means and SDs, legacy ElasticNet deltas and win counts were recomputed from the saved unit predictions with a separate Horvath inverse, outside the repo's summary code. Maximum difference was 1.8e-15 years.

## Protocol notes

No outer-test metrics, closed third-party logs or Drive run folders were opened. No protocol, frozen inputs or scientific sources were changed.

## Continued (2026-12-09 23:09 PST): CI, promotion and RI18-F report

Commit 9b3e9de passed full Linux CI in WSL (701 passed, 1 skipped, 42 deselected, 10 subtests; exit 0), was pushed to `origin zr`, and passed remote tests and guards (Actions run 48482399652). The GitHub gate then fast-forwarded main to exactly 9b3e9de. A session loop now checks the Claude quota, the supervisor and progress every 5 minutes.

RI18-F finished all 900 fits at about 23:05 PST, and all 15 independent unit replays passed. At 22:31 the supervisor retired shard 1 after its units were done. Added `reports/diagnostics/ri18f_year_ple_zr_20261209.{md,json}`. Main reading (unit-cohort MAE, 3 split seeds, exploratory internal units): raw-year Huber delta 3 and raw-year MAE PLE-TabM were below the paired normalized-Huber (RI18D) and MSE (RI16B) PLE recipes in every seed (by 0.046-0.073 years on average). Against the frozen five-rotation HuberMLP the pure recipes were mixed across seeds, and the fixed half blends were lower in all three seeds (about -0.07 years). These are descriptive, late-registered exploratory results.

Check: all RI18F outputs and six references were recomputed from the saved unit predictions with a separate Horvath inverse (maximum difference from the unit results 5.8e-15 years). The references match the private complete-family summary, which was regenerated with `scripts/ri_complete_summary_zr.py`. No fits were rerun, and no scientific source changed.

## Continued (2026-12-10 00:19 PST): RI runs stopped and draft comparison plan

### RI runs stopped

At 23:28 PST, at Zhiyun's request, I wrote the run STOP file with the reason "user requested stop after all registered experiments completed". The supervisor, scorer and handoff exporter then exited on their own. I stopped the GitHub gate process, which I had started, and confirmed that no research process was left. Checkpoints were kept, and the handoff `maintenance_state.json` records the stop as user-requested, not a quota stop. Main and zr were both at bb6735a.

### Draft plan

Added `reports/plan/plan_ri_vs_published_gnn_zr_20261210.md`. It follows Leonardo's idea, relayed by Zhiyun: compare our models with the published GNN clocks, not only with ElasticNet. The draft runs fixed RI candidates (C1 HuberMLP five-rotation; C2 raw-year Huber PLE-TabM; a fixed half blend; optionally our signed GNN) on the Kaggle seed-0 LSO folds of P3-P6. The comparators are GraphAge, RelAge-GNN, graphage-seq and named ElasticNet versions, read with the P3-P5 rule. It notes that the protocol's P8 (2026-10-31 F1a entry) already covers a related comparison for the GNN push. It lists open questions for Leonardo. Nothing is approved, coded or run, and the protocol is unchanged.

### Protocol notes

While drafting, I read the P6 aggregate test metrics in `results/graphage_lso_baselines/metrics.csv` and the P3-P5 pass-mark values in protocol section 8. These are final aggregates that the F1a entry already lists as seen, not per-epoch numbers. The plan records them under "exposure". No closed file, no P3-P5 per-epoch log and no Drive run folder was opened.
