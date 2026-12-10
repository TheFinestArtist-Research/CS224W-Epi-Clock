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
