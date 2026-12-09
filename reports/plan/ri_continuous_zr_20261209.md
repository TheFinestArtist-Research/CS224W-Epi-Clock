# Continuous RI experiments, 2026-12-09

Operator: Zhiyun Ren (zr), assisted by Codex. Personal RTX 4070, 12 GB. All execution and caches live under `C:\Users\zyren\cs224w_ri_runs`, outside synchronized storage. Original dirty research checkout is unchanged.

## Source integration

Isolated branch: `codex/zr-ri18-continuous`. Fast-forwarded main `466b19c` to `origin/ac/final-gpu-push` at `410c093`; this also incorporates `ac/enet-support`. Other branches were inspected and not merged wholesale because they alter unrelated experimental pipelines. No push or shared-document changes are required for local experiments.

## Registered first queue

- 15 internal development units: frozen outer split seeds 0–2, folds 0–4. Outer-test rows are excluded entirely. The remaining cohorts are divided into six groups using the existing team helper: group 0 validates, group 1 scores, groups 2–5 fit. Donor and merged-cohort separation follows the team files.
- Fit-only top-2000 screening and ElasticNet support, using the integrated team's existing preparation code, including its historical random inner ElasticNet CV. This reproduces that reference; it is not a claim of wholly cohort-nested ElasticNet hyperparameter selection.
- RI-18: official TabM 0.0.3, 2 blocks, width 128, dropout .2, k=8 with lr=.001 and k=16 with lr=.0003. Individual-member MSE is optimized before averaging predictions.
- RI-02 matched MLP reference; RI-05 MLP Huber loss; RI-19 exploratory MLP with a pairwise transformed-age difference penalty of .25. The RI-19 candidate is an inspired ablation, not a complete MAPLE reproduction.
- Each MLP objective has learning rates .001 and .0003. All neural candidates use weight decay .0001, 3 initialization seeds, batch 128, maximum 500 epochs, patience 40, validation cohort-mean MAE in years for checkpoint selection. This is 360 neural fits overall.
- Concurrent CPU references: grouped-CV Ridge on the support, original EN on its 2000-CpG panel, and an exploratory histogram boosting reference (7/15 leaves, 300 iterations). This boosting reference is not a LightGBM reproduction of RI-15.
- Freeze candidate configurations before scoring. For each family, average the 3 fitted seeds per configuration, then choose the configuration on validation only. Report standalone predictions, a fixed 50/50 EN blend, and a validation-selected EN blend with weights {0,.1,...,1}. Internal scoring outcomes never choose configurations or weights. Results are exploratory and must not be described as new independent outer-test confirmation.

## Files and recovery

Run root: `C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a`.

`manifest.json` freezes candidates, epoch cap, units, and runner source SHA256. `events.jsonl` records orchestration. Each unit has an atomic `prepared.pt` with training-only selected features/scalers represented by its prepared designs and selected CpG indices, row partitions, and EN predictions. Each candidate has an epoch `events.jsonl`, atomic `last.pt` (model, optimizer, CPU/CUDA/Python/NumPy RNG, counters), `best.pt`, and `done.pt`. Completed candidates are skipped. CPU results, neural results and selected predictions are stored per unit. The scorer writes `summary.csv` atomically.

On restart set `CS224W_DATA=C:\Users\zyren\cs224w_ri_runs\data` and `PYTHONPATH=C:\Users\zyren\cs224w_ri_runs\dependencies`; run the personal CUDA Python at `C:\Users\zyren\venvs\cs224w-cuda\Scripts\python.exe` from the isolated code checkout:

```powershell
python scripts/ri_continuous_zr.py --run C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a
python scripts/ri_cpu_zr.py --run C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a
python scripts/ri_score_zr.py --run C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a
```

Use the full personal Python path above rather than an arbitrary `python`. Start the three commands in separate processes. A `runner.lock` prevents duplicate GPU queues. If a machine/process crash leaves it behind, verify that its recorded PID is no longer the experiment runner before removing that stale lock. Do not remove a live runner's lock. A `STOP` file in the run root requests an orderly stop at an epoch boundary; remove that file only when resumption is authorized. Maximum-epoch and early-stop checkpoints retain exact optimizer/RNG state, and completed fits need no replay.

`verify_ri_resume_zr.py` passed exact parameter comparisons for uninterrupted versus interrupted/resumed training for both MLP and TabM under deterministic CUDA settings. The production queue uses ordinary CUDA execution, which can have hardware/kernel nondeterminism.

## Current limitations and follow-up

The first queue does not yet run GNN or RI-21 stable feature selection. Run those as separate, frozen follow-up queues; do not relabel this non-graph study as evidence for graph benefit. Add input and dependency hashes to a supplemental provenance file. Check full repository test failures before changing any team source. Preserve all original benchmark/test outcomes and approved protocol files.
