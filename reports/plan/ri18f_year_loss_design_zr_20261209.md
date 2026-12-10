# PLE-TabM with raw-year losses and a preserved neural reference

Date: 2026-12-09. This is an exploratory internal-development extension. Research identifiers below are independent of document headings and configuration names.

| Research ID | Question | Implementation |
|---|---|---|
| RI-18-F | Can raw-year member losses improve the existing official PLE-TabM recipe? | `ri18f_year_ple_zr.py` |
| RI-07-F | Does a predeclared fixed half blend complement the unchanged five-rotation Huber-MLP? | Secondary outputs from the same fits; no additional training |

| Configuration ID | Training loss | Code identifier |
|---|---|---|
| CFG-RYH3 | Individual-member Huber, delta 3 years | `year_huber3` |
| CFG-RYL1 | Individual-member absolute error in years | `year_mae` |

## Motivation and known exposure

The existing PLE studies optimize MSE or Huber delta1 in normalized Horvath-transformed age. Their objective differs from raw-year error, especially below the Horvath adult boundary. RI-18-F keeps the existing inputs and model recipe while changing the member loss to raw-year Huber or MAE. These are sample-weighted training losses; neither is exactly the cohort-mean scoring objective. Report cohort-mean and pooled MAE separately.

Registration is late and adaptive. Earlier TabM, MLP, rotation, support, frozen-parent, ensemble and complete signed-GNN outcomes are known; RI05-E/RI06-E are still training. The current five-rotation Huber-MLP and fixed combinations were chosen after earlier internal outcomes. No RI18-F scientific fit or outcome exists before this registration. This is neither a prospective independent confirmation nor a formal outer-LSO test. Existing results remain unchanged.

## Paired inputs and model

Use all15 fixed internal units (3 split seeds times5 exclusions). Reuse the exact five rotation caches and fitting-only bins from RI16-B/RI18-D, including the original rotation. The shared scoring cohort group is excluded from every fitting rotation. The other rotation-specific fitting/validation roles and CpG sets remain unchanged.

Legacy EN support depends on validation-selected alpha; it must not be called entirely fitting-only feature selection. Fitting transformations and bins use fitting rows. Epoch, LR and EN-gate choices reuse each rotation's own validation. These selection dependencies are inherited and disclosed.

The official model remains TabM width128, k8, two blocks, dropout0.2, with version-B PLE width8, activationFalse and16 fitting-only quantile bins. Use AdamW, weight decay0.0001, batch128, gradient clip10, max500 epochs, patience40 and improvement threshold1e-7. Learning rates are0.001 and0.0003. Use three model replicas, seeded by82000 + unit_index*100 + rotation_index*100000 + replica, matching the earlier PLE comparisons.

The two loss recipes share architecture, inputs, bins, initial seeds, validation selection, fit budget and prediction aggregation. Raw loss units also change gradient scale and clipping behavior, so this compares complete recipes rather than isolating a robustness mechanism. No model-size or optimality guarantee follows.

## Raw-year labels and gradients

Map each fitting-row index to the immutable local sample table. Check that its raw age reproduces the cached Horvath fitting target, then retain only fitting ages in the optimization interface. The fit function receives no scoring methylation, scoring age or scoring cohort fields.

For each of the8 individual member predictions z, form f = z*sd + mean using the unchanged fitting transformation. Convert f to years with the differentiable Horvath inverse:21*expm1(f)+20 for f<=0, otherwise21*f+20. The positive branch never exponentiates positive values. The derivative at f=0 is21; a clamp-induced zero boundary derivative is explicitly rejected by a test. Nonfinite predictions, losses and gradient norms stop the fit.

Compute Huber delta3 or L1 against fitting ages, then average across samples and members. This is not loss of the member-mean prediction. Retain transformed-member means for validation/inference, followed by transformed replica and rotation means, matching the earlier control aggregation. Thus the raw-year loss is not a claim that prediction averaging itself optimizes final ensemble MAE.

## Validation and complete-unit scoring

Each loss selects its own epoch and LR on own-rotation validation cohort-year MAE. Optional EN rotation mixtures use the fixed weight grid0,0.1,...,1, including the unchanged EN endpoint. Complete all60 unit fits and every validation LR/gate operation before the first scoring-age metric. Publish all loss recipes and controls; do not use a partial scoring table to drop a method or extend its budget.

Each loss exports a five-rotation pure PLE predictor, a five-rotation own-validation EN mixture, and an original-rotation-only comparator. Separate rotation-validation summaries are selection diagnostics, not validation of the final five-rotation ensemble. Whole-ensemble validation is unavailable.

## Frozen neural reference and fixed secondary blend

Reuse each unit's already audited five-rotation Huber-MLP prediction array without refitting or changing its bytes. Report a fixed0.5/0.5 transformed-prediction blend with each new five-rotation PLE predictor. The coefficient is registered before any new RI18-F outcome; no new mixture weight is selected. Its validation fields are null because no valid whole-ensemble validation remains.

The tested zero-weight operation returns an exact copy of the frozen Huber-MLP prediction, and each unit checks bitwise equality. The original baseline remains in the complete comparison table. This preserves the baseline as an available endpoint; it does not guarantee that a nonzero blend or a validation-selected coefficient cannot worsen on another cohort. No scoring-based choice between zero and half is a validated improvement claim.

## Fit budget and scheduling

The grid is15 units x5 rotations x2 losses x2 LRs x3 replicas =900 fits. Secondary mixtures add no fits. Two disjoint shards replace their corresponding RI05-E/RI06-E shards only after all assigned predecessor result units exist and the actual predecessor Python processes have retired. No third scientific GPU trainer is introduced.

Each successor uses at most0.16 of Torch's device-memory allocator budget. The independent auditor waits for the predecessor family's replay completion and uses0.08. These allocator fractions are not bounds on all CUDA context memory. A synthetic128-feature CUDA verification peaked at80655360 allocated bytes; this does not bound full-data memory or duration. Measure real fits from their logs after the slot is released.

Common STOP remains the user stop condition. CPU work, source integration, preflight and audits must preserve existing active GPU/CPU trainer identities and their source/input hashes. No paid cloud, external publication, shared data mutation or third-party author-code execution is part of this extension.

## Registration, preflight and recovery

Register only from the private execution checkout after the validated commit is mirrored. Pin all75 input caches,75 stored bin files,15 frozen neural predictions and15 existing parent audit files, source helpers, Python/Torch/NumPy versions and package-source hashes. Raw source hashes are checkout-specific; an unexpected mismatch is fatal, not silently normalized or overwritten.

Before scientific fitting, run the CPU-only preflight to reconstruct all75 fitting bin sets, fitting-age positional joins and disjoint row roles. Persist `ri18f_input_audit.json` with the registration hash. Preflight must not initialize CUDA. All artifacts are private local run files, with atomic complete publication.

Every training checkpoint contains model, optimizer, best weights, epoch/stale counters, seed, configuration/input digest, Torch CPU/CUDA RNGs, Python RNG and NumPy MT19937 state represented as an int64 tensor. This allows `weights_only=True` loading of the complete state. Resume at the next epoch and reconstruct missing best/done artifacts from the atomic full state. A source/input or config mismatch must stop recovery. Preserve older family files and outputs.

## Verification and interpretation gates

`verify_ri18f_zr.py` checks hand-computed loss units, individual-member semantics, the inverse boundary derivative, actual official-model CUDA recovery at intermediate and final epochs for both losses, safe complete-state loading, missing best/done reconstruction and input drift rejection. It also checks a complete synthetic60-fit unit: all162 validation metric operations precede scoring, five-rotation averaging, LR/EN choices, the frozen-parent off endpoint, fixed-half predictions, last-fit interruption and changed-cache rejection. The predecessor retirement gate is tested separately.

`ri18f_replay_zr.py` independently rebuilds official models from the full checkpoints, checks best weights and fixed buffers, reconstructs fitting bins/age digests, selects every validation LR and EN coefficient, and reproduces all pure/rotation/mixed/fixed-half exports and metrics. An actual synthetic CUDA member replay and an independent synthetic complete-unit replay passed. This is inference/selection replay, not rerunning all production optimization trajectories.

Run the repository's unchanged complete Linux CI selection before committing. Real result interpretation waits for all15 units and independent production replays. Summarize five unit-cohort MAEs per split seed, then mean and sample SD across the3 split seeds; scoring cohorts and seeds are dependent. Retain all methods and any failed/capped cases. Report no significance, equivalence, universal graph effect or external generalization from these exploratory values.

## Commands after mirroring

From the private execution checkout, with its existing environment:

```powershell
python scripts/ri18f_year_ple_zr.py --run <private-run> --preflight-only
python scripts/ri18f_year_ple_zr.py --run <private-run> --shards 2 --shard-index 0
python scripts/ri18f_year_ple_zr.py --run <private-run> --shards 2 --shard-index 1
python scripts/ri18f_replay_zr.py --run <private-run> --follow
```

The supervisor owns real worker startup. Do not also launch duplicate manual producers. Check the actual supervisor process and lock ownership before any recovery.
