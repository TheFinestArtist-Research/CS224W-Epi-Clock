# Pre-launch review of the final-push runners (Claude Code, for Anna)

Time observed before writing: 2026-12-07 22:34:40 PST (from `date`).

Reviewed, read-only, as they stood at 22:25-22:28 PST on branch `ac/final-gpu-push`
(HEAD `c0675aa`, all five files untracked): `src/final_push_common_ac.py`,
`src/support_tune_blend_ac.py` (Track 3), `src/cross_platform_prop_ac.py` (Track 1),
`src/bio_module_deconf_ac.py` (Track 2), `src/final_mlp_s_bench_ac.py` (Track 4), against
`reports/plan/codex_review_carbon_gpu_plan_20261207.md`.

Checks run: `tests/test_final_push_ac.py` with the repo `.venv`: 6 passed. One structure-only
script on the training matrix (split sizes and missing-value patterns; no model fit, no
outcome). No training was launched, no benchmark file was read, no closed file was opened, and
no runner file was edited (Carbon is editing them).

The earlier patch `~/claude-science/results/final_push_fixes_20261207.patch` is obsolete: the
same three problems were fixed in the files at 22:25-22:28. Do not apply it.

## What holds

- Split hygiene. `prepare_inner_unit` indexes the matrix only with fit, validation and scoring
  rows of the outer-training cohorts; outer-test rows appear only in a disjointness assertion.
  CpG screen, fill values, scaling, ElasticNet, support `S`, graphs, Ledoit-Wolf covariance,
  reference probes and module incidence all come from fitting rows.
- Selection uses validation rows only (checkpoints, configs, gamma, ridge alpha, imputer
  learning rate, CORAL weight, blend weights). Scoring-group numbers are written but never
  enter a selection.
- Graph controls share the model seed with the real arm; control graphs are redrawn per rep.
- No runner references a closed path.

## Blocking before any GPU launch

1. **The run commit cannot be pinned yet.** All five runners and the test are untracked, and
   `git_commit()` runs `git status --untracked-files=no`. A run today would record a clean
   `c0675aa`, a commit that does not contain the code that ran. Commit the runners first; the
   run manifest Codex asked for does not exist yet either.
2. **Track 4 has no way to score frozen bundles.** `--fit-and-verify-only` writes bundles, but
   the scoring path refuses a non-empty output folder, so scoring means a new tag and a full
   refit. The fitted-then-audited bundles are then not the ones that get scored. Add a
   `--score-from <folder>` mode that only loads bundles.
3. **Track 4's native-27K imputers are not the Track 1 procedure.** In
   `score_benchmark_from_bundle` they are fit after the benchmark matrix is loaded, with
   hard-coded gamma 0.1, ridge alpha 100 and learning rate 1e-3 (Track 1 selects these on
   validation rows), without the ER and permuted-weight arms, and they are neither saved in
   the bundle nor listed in `config.json`. Nothing here selects on benchmark outcomes, but the
   "frozen before scoring" requirement is not auditable. Fit and select them in the fit phase
   on the seed's validation rows and store them (or their settings) in the bundle.
4. **The bundle reload check is circular for the neural models.** `expected_va_f` for
   `<arm>__rep0` is computed with `reconstruct_model_from_entry`, the same code the check then
   reruns. Compare against `pf["va"]` from the trained model instead (tolerance about 1e-4 for
   GPU to CPU). Only rep 0 is checked; check every rep.
5. **Enrichment ranking is padded with zero-importance genes.** In `run_mlp_s_ig_enrichment`,
   `best_gene_score` is a `defaultdict` and the comparison creates a 0.0 entry for every gene
   in the `P_2000` universe. When fewer genes than `top_n` have non-zero importance (likely at
   500, possibly 200, for `enet`, `mlp_S` and `gcn_S`, which are all zero outside `S`), the top
   list is filled alphabetically. Rank only genes with importance > 0 and report the count.

## Timing and robustness (measure before the job table is fixed)

6. **Track 1 is probably CPU-bound.** `solve_conditional_system` does one float64 Cholesky of
   about 1,840 x 1,840 per distinct missing-value pattern, in NumPy. Seed 0 fold 0 scoring
   group: 825 rows, 242 distinct patterns on 2,000 random columns (the screened panel may give
   fewer). One unit makes about 40 such calls (12 for gamma selection, 28 for 4 masks x 7
   solver arms). The GPU does not help here. Carbon's `/tmp/m2_verify_and_time.py` was still
   running when this was written; use its numbers.
7. **No per-unit checkpointing.** Tracks 1-3 write only `units.csv` / `selected_units.csv`
   after each unit; candidates, predictions and blends are written at the end, and a non-empty
   folder cannot be resumed. A crash in unit 14 of 15 loses the predictions of all units.
8. **Neural imputer inference is not batched.** Validation (about 1,000-1,250 rows) goes
   through `MaskGraphImputer` in one call: rows x directed edges x 64 floats per layer, several
   GB at 20,000 edges. Likely fits in 40 GB, but batch it.
9. Fit counts per full run (15 units): Track 3 primary 915, plus 375 with `--run-rotations`;
   Track 2 1,260 (20 arms, 3 reps, 2 CORAL weights on 8 arms); Track 1 150 imputer trainings
   plus 15 clocks; Track 4 180 clock fits plus 12 imputers.

## Comparison fairness and wording

10. Track 1 docstrings say the training masks "hold out exact platform probe IDs". The code
    draws log-uniform Bernoulli and block masks and does no such exclusion, and the 27K panel
    is used for early stopping and selection. Per Codex's review this is transfer to new
    studies under a known platform pattern; fix the docstrings.
11. Track 1 selection budgets differ by arm: Laplacian arms 3 gammas; panel ridge 4 alphas,
    selected per mask (the others select on the 27K mask only); neural 2 learning rates plus
    early stopping; Ledoit-Wolf and the sparse GMRF none. Declare this in the manifest.
12. `fit_spd_gmrf_on_support` stops after at most 45 projected-gradient steps from a diagonal
    start. Record iterations and final gradient norm, and describe it as a fixed-budget fit
    unless convergence is shown. Real and rewired supports get the same budget.
13. `comethyl_rewired_fp` uses fitting correlations of random pairs as weights, which are
    mostly small, so it sits close to mean imputation. The permuted-weight arm is the more
    informative topology control; say which one each claim uses.
14. Track 2 CORAL arms take the better of two weights (0.1, 1.0; 0 is not in the grid) per
    rep on validation, raw arms have one fit. Graph contrasts inside a mode are matched;
    CORAL-versus-raw contrasts also carry this extra selection. The weight is chosen per rep,
    Track 3 chooses configs per 3-rep ensemble.
15. Track 2 does not save reference probe IDs, their fitting means or module membership (only
    counts), and has no Track 4 arm. State it as development-only. `CGIposition` NA is binned
    with `non_cgi`; batches for the cohort penalty are not cohort-balanced.
16. Five-rotation block: default config and one model rep per rotation, not the tuned config.
    Seed 0 fold 0 has an inner group with only 2 cohorts, so cohort-mean validation selection
    in that rotation rests on 2 cohorts. Label the block secondary.
17. Track 4 scores 19 models (2 linear, 5 neural, 12 blends) on the benchmark. Name the
    headline comparison in the manifest before scoring.
18. Minor: imputer models are built before `torch.manual_seed` in `train_neural_imputer`
    (seed before `builder()`); `n_disconnected_P2000` is computed on the real graph but written
    for every arm; unused `G_mask_adj` and `networkx` import inside the mask loop; the
    "historical 3.6031" reference is a new training loop, so check it against the earlier
    `enet_support_ac` numbers before citing it as a reproduction.

## Not reviewed

Numerical correctness on real data (nothing was fit), the timing script's output, the GPU
instance and its environment, and whether the team protocol needs a section-8 entry for the
new benchmark scoring (Leonardo's call under `AGENTS.md`).
