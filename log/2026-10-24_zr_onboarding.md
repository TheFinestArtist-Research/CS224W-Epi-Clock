# 2026-10-24 zr: onboarding

- Author: Zhiyun Ren (zr)
- Agent: Codex, GPT-6
- Branch: zr/onboarding
- Commits: checked ed24de5843dda0d5e4ec253ff23731129d8e3003; log commit follows
- Time: 2026-10-24 12:40:27-12:52:54 -07:00 (from standalone Get-Date commands)
- Machine: Windows 11; Intel Core i9-14900F; 95.8 GiB RAM; NVIDIA GeForce RTX 4070, 12 GiB VRAM
- Python: E:\Program Files\Python312\python.exe, 3.12.9, global user environment

## What changed
- Added this log only. No project source, results, figures or shared data changed.
- User explicitly approved using global Python instead of the required .venv and installing missing dependencies.
- Installed torch-geometric 2.8.0.post1, seaborn 0.13.2, pytest 9.1.1 and their missing dependencies.
- User separately approved upgrading global scikit-learn from 1.6.1 to the repo pin 1.7.2 after compatibility failures.
- Kept existing torch 2.6.0+cu126, numpy 2.2.4, pandas 2.2.3, scipy 1.15.2 and other existing packages. This is not the exact README environment.
- Created zr/onboarding from local main. Fetching fresh main failed: GitHub SSH authentication returned Permission denied (publickey). Freshness is unverified.
- The inspected checkout remains in the user-specified OneDrive location; the team requires a non-synced clone for ongoing work. No clone was moved or created.

## Checks
- Global Python can import torch and sees CUDA and the RTX 4070.
- `& 'E:\Program Files\Python312\python.exe' -B src/check_env.py`: environment OK; CUDA matrix multiplication and GCN forward/backward passed.
- `& 'E:\Program Files\Python312\python.exe' -m pip check`: no broken requirements found after installation and after scikit-learn upgrade.
- CS224W_DATA is unset in the process and in Windows user/machine settings. No Drive data was searched or loaded.
- Initial sandboxed no-data test attempt: 144 passed, 3 failed, 134 setup errors, 42 deselected. Pytest could not create sandbox temporary directories. This was not a needs_data setup error.
- Outside the sandbox before the scikit-learn upgrade: 278 passed, 3 failed, 42 deselected, 1 warning in 157.72 seconds. All three failures rejected integer ElasticNetCV(alphas=...) in scikit-learn 1.6.1.
- Final command: `& 'E:\Program Files\Python312\python.exe' -B -m pytest -m 'not thirdparty and not needs_data and not gpu' -q --tb=short`, outside sandbox.
- Final outcome: 281 passed, 42 deselected, 0 skipped, 1 warning in 159.33 seconds. The local checkout has more no-data tests than the README's expected 259.
- Warning: test_memmap_paths_match_in_memory, src/baseline_elasticnet.py:184, torch.from_numpy on a non-writable NumPy array.
- Full data-dependent test suite was not run.
- Git identity is configured: Z R <zyren00@gmail.com>.

## Runs
- Smoke not run: CS224W_DATA is unset. No results or figure folder was created.
- Planned exact command once data is available:
  `& 'E:\Program Files\Python312\python.exe' -B src/train_gnn.py --seeds 0 --folds 0 --protocols lso --models enet mlp gcn --epochs 3 --out-tag _zr_smoke`
- Intended outputs: results/gnn_pilot_zr_smoke/ and figures/fig_gnn_pilot_zr_smoke.png only.
- Smoke commit and runtime: not applicable; no smoke was executed. Record its actual commit, start/end and runtime when run.
- Do not resume, overwrite or rerun an interrupted smoke without first reporting it to the user.

## Team rules (restated)
- Keep closed test logs, queue/watcher logs, runs_with_test_metrics and the old Agent archive closed; use safe root-anchored searches and explicit exclusions.
- Fit preprocessing and edges on training studies only; tune on validation; reuse frozen folds and never decide from test results.
- Work on zr/topic branches, stage named files, use small reviewed PRs and merge commits; no main push or force push. Ask user before any push.
- Give every run its own --out-tag; do not overwrite existing results. Record command, commit, machine and timing.
- Shared Data is read-only except agreed new work in Data/team/zr; never commit data, secrets or disallowed large files.
- Do not run third_party scripts or external authors' code, redistribute unlicensed code/weights, or edit the hashed runners.
- Use short local checks; request long/full GPU work through a gpu-run Issue and wait for Leonardo's scheduling approval.
- Leonardo approves protocol changes, frozen-input changes, tracked-output overwrites, public releases/PRs, shared-environment installs and excessive data growth; human approval is also required for messages, shared Docs edits, paid resources and deletions.

## Project status (local documentation snapshot; not a fresh remote status)
- Goal: assess GNN epigenetic clocks under LSO and test whether gains survive randomized/no-edge graph controls.
- Proposal deadline: October 20; export recorded, upload not confirmed by the guide.
- Milestone: November 10; exam: November 18; final: December 10, 11:59 pm PT.
- P0 protocol and P1-P6 experiments are done; P3-P5 are analyzed.
- P7 GAT, GIN, GraphSAGE and RGCN controls are done; matched tuning and edge-type ablations remain.
- P7 graph-construction sweep has two cells analyzed and a third marked running in local docs.
- P8 heads, P9 benchmark/explanation/subset work and optional P10 robustness are not run.
- Latest logs cover GitHub onboarding/test guards and RGCN controls/the GCN sweep.
- Section 9 awaits TA contact/scope and confirmation of D12's small live Colab plus saved-result plan; only Leonardo can lift P3-P5 blindness.
- The RelAge author file-order question currently blocks nothing; D12's general public-data/code plan is decided.
- Public dissemination remains subject to Leonardo's OK and the Medium post must await course-staff review.

## Suggested tasks (proposals only; none started or claimed)
1. Subset figures and pipeline diagram (5-6 hours).
   - Goal: communicate age/platform/cell-type errors and the evaluation pipeline.
   - Files: new src/plot_subsets.py and figures/fig_subsets_*.png plus a pipeline diagram.
   - Inputs: tracked results/gnn_pilot_p{1,2,7}/metrics_by_{age_group,platform,celltype}.csv and src/plot_style.py.
   - Done-check: rebuild from tracked CSVs; captions name scope; no data download.
   - Section 9 dependency: none.
2. Milestone results draft (6-8 hours).
   - Files: new reports/milestone/.
   - Inputs: paired_controls_cohort_p{1,2,7}.csv, RGCN paired controls, matching metrics summaries, graphage_lso_baselines, permitted LSO analysis tables and existing figures; protocol sections 4, 6 and 8.
   - Done-check: each number cites scope, seeds, MAE scale and source, follows the fixed reading rules, and receives Leonardo's review.
   - Section 9 dependency: none; closed per-epoch logs are unnecessary.
3. Results index (3-4 hours).
   - Files: new results/INDEX.md.
   - Inputs: allowed run configs outside results/third_party, project status, logs, git history, and only the permitted third-party summaries/stalled files/LSO analysis tables.
   - Done-check: every results folder has one scope/P-step/script entry; reported numbers match cited tables; safe inventory never opens or lists closed files.
   - Section 9 dependency: none.
- This machine can handle all three comfortably; they need no shared data and can proceed after a team-chat claim. Data-dependent enrichment is a later option with this RAM/GPU once Data is configured.

## Open questions
- What is the absolute Windows path to the shared Data folder containing processed/?
- Restore private GitHub access so main can be refreshed.
- Choose a non-cloud-synced clone for subsequent project work.
- No Issues or messages were created or sent.

## Next steps
- Configure the data path, run the non-thirdparty data tests, then the smoke if checks pass.
- Claim a proposed task in the team chat before starting it.
- Local log commit only; ask the user before any push.

## Protocol notes
- No closed files or per-epoch test metric files were opened, searched or loaded.
- No experiment reading rule was changed; no experimental performance claim was produced.

## Continued (2026-10-24 12:56:18-13:00:17 -07:00): shared data checks and smoke

- User supplied Data path: E:\Google Drive\zr92@stanford.edu streaming\.shortcut-targets-by-id\1sMqAFJDHcczOplIS7zpeoiWbC_I_HNiG\Projects\Data.
- Verified that it is absolute and contains processed/. Read only Data/README.md for its data inventory and access rules.
- Set CS224W_DATA only in the commands below; no persistent Windows setting was changed.
- The sandbox initially denied access to Data; the approved checks ran outside the sandbox.
- Data and closed paths remained unchanged; no closed folder was listed, searched or opened.

### Checks
- Exact test command, preceded by setting CS224W_DATA to the supplied path:
  `& 'E:\Program Files\Python312\python.exe' -B -m pytest -m 'not thirdparty' -q --tb=short`
- Result: 292 passed, 31 deselected, 0 skipped, 2 warnings in 158.16 seconds.
- This checkout has 22 more tests than the README's expected 270 passing non-thirdparty tests.
- Warnings: six duplicate benchmark metadata sample IDs are collapsed by the existing loader; the existing memmap test warns about a non-writable NumPy array passed to torch.from_numpy. No setup errors.

### Smoke run
- Run by zr using Codex on Windows 11, i9-14900F, 95.8 GiB RAM, RTX 4070 12 GiB, global Python 3.12.9 and torch 2.6.0+cu126.
- Commit it ran on: 0e75ab8334148402e5d1f6bd9f4c3bb5ceb76898.
- Recorded launch/end-check window: 2026-10-24 12:59:15-13:00:17 -07:00, from standalone Get-Date commands. Script/config runtime: 0.6 minutes.
- Exact PowerShell command:
  `$env:CS224W_DATA = 'E:\Google Drive\zr92@stanford.edu streaming\.shortcut-targets-by-id\1sMqAFJDHcczOplIS7zpeoiWbC_I_HNiG\Projects\Data'; & 'E:\Program Files\Python312\python.exe' -u -B src/train_gnn.py --seeds 0 --folds 0 --protocols lso --models enet mlp gcn --epochs 3 --out-tag _zr_smoke`
- Completed once, exit 0, device cuda. No --resume, --overwrite or retry.
- Outputs: results/gnn_pilot_zr_smoke/ (config, predictions, fold table and metric tables) and figures/fig_gnn_pilot_zr_smoke.png.
- Checked config: seed 0, fold 0, LSO, enet/mlp/gcn, 3 epochs, CUDA, _zr_smoke; expected result files and PNG exist.
- This is only a one-fold, one-seed, three-epoch execution check. No smoke MAE values are transcribed here or used as research results.

### Remaining items
- Private GitHub SSH authentication still needs attention; main freshness remains unverified.
- The user-specified working clone remains in OneDrive. Use a non-synced clone for ongoing work under the team rules.
- Proposed tasks above remain unclaimed and unstarted.
- Commit only this log, results/gnn_pilot_zr_smoke/ and figures/fig_gnn_pilot_zr_smoke.png locally. Ask the user before any push.
