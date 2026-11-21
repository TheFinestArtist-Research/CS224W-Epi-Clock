# 2026-11-19 zr: sequence graphs, sequence priors, mQTL check, methylation simulation, AlphaGenome

- Author: Zhiyun Ren (zr)
- Agent: Claude Code, Opus 5.5
- Branch: `zr-seqgraph` (a separate git worktree, `.claude/worktrees/zr-seqgraph`, cut from `zr` at
  `e152af7`, so this work cannot clash with the other zr session working in the main checkout)
- Commits: see the end of this file
- Time: about 01:20-20:20 PST (from `date`), with a long wait for the GoDMC lookup

## Why

Literature follow-up (verified in chat): Higham et al. 2022 (Genome Biology) show that local CpG
density shapes age trajectories; Meyer & Schumacher 2024 and Tarkhov et al. 2024 (Nature Aging)
show that much of epigenetic ageing is stochastic drift; GoDMC (Min et al. 2021) maps genetic
control of methylation; AlphaGenome 2 (DeepMind, 2026-11-11) predicts CpG methylation from
sequence. Four ideas came out of that, each tested here cheaply, before any GNN run:

1. Synthetic: when can a CpG graph help a clock at all (independent drift vs collaborative
   maintenance)?
2. Graphs built from the genome instead of the data (genomic proximity, sequence similarity).
3. Is a CpG's age association predictable from its sequence context, and does that prior help?
4. Do CpGs under strong genetic control (cis-mQTL) hurt leave-study-out transfer?

All real-data checks use the training-study rows of the ComputAgeBench LSO folds only, with
inner-train and validation rows as `train_gnn.run_fold`. No outer test fold was read, scored or
printed. They are exploratory: no protocol rule was fixed before the runs, so they decide
nothing; they only say what may be worth a protocol entry.

## Downloads and new data (all public)

- `Data/team/zr/hg38/hg38.2bit` (UCSC GRCh38, 835,393,456 bytes, sha256 `1f67aaa1...acec0`, server
  Last-Modified 2015-04-30), downloaded 2026-11-19 01:42 PST with `curl`, `manifest.json` next to
  it. Approved by Zhiyun in chat (location: `Data/team/zr` on Drive). Adds 0.8 GB to Data.
- `Data/team/zr/seq_context/seq_context_zr.csv.gz` + `manifest.json`: per-CpG sequence context
  for the 180,335 matrix CpGs (no sample data), made by `src/seq_context_zr.py` (01:45-01:50
  PST). Check: the reference has "CG" at the annotated position for 180,335 / 180,335 CpGs (all
  autosomal), which validates the 2bit reader and the coordinates.
- GoDMC: Zhiyun approved streaming the 6.3 GB `assoc_meta_all.csv.gz` without storing it. The
  server closed the first stream after 12 MB and then sent about 35 KB/s (two days for the file),
  so it was stopped; nothing from it was kept. Instead `src/godmc_api_zr.py` queries the public
  GoDMC API (`api.godmc.org.uk/v0.1/assoc_meta/cpg/<cpg>`) for the candidate CpGs only (see idea
  4). Output stays outside the repo and Drive: `C:\Users\zyren\cs224w_zr_cache\godmc\`.
- Python package `alphagenome` 2.0.0, installed only in a private venv in the session scratchpad
  (no shared environment changed). No API call made (no key yet).

## What changed (code)

- `src/methyl_dynamics_sim_zr.py`: cell-level simulation (binary state per cell and CpG, yearly
  flips; `c = 0` independent drift, `c > 0` collaborative maintenance within 5-CpG regions after
  Haerter et al. 2014), per-person ageing-speed multiplier, cohort batch offsets, array noise.
  Leave-cohort-out ElasticNet with true-region, co-methylation and rewired neighbour means.
  Distinct from the other session's `src/graph_limits_sim_zr.py` (linear-Gaussian batch model),
  which this session did not edit.
- `src/seq_context_zr.py`: own UCSC 2bit reader (no third-party package) and per-CpG features
  (CG count in +-100/500/2000 bp, GC and CpG o/e in +-500 bp, probe density, CGI class, distance
  to TSS).
- `src/seqgraph_check_zr.py`: ideas 2 and 3 on validation rows (method in its docstring).
- `src/mqtl_check_zr.py`, `src/godmc_api_zr.py`: idea 4.
- `src/alphagenome_probe_zr.py`: ready-to-run AlphaGenome 2 query (reference hg38 intervals ->
  METHYLATION tracks at our CpGs); not run.
- `src/build_results_index_zr.py`: index rules for the three new results folder types.
- `tests/test_seqgraph_zr.py`: 10 toy-data tests (2bit round trip, window counts and o/e by hand,
  rewiring keeps degrees, drift direction, genomic neighbours, AlphaGenome tiling covers every
  CpG once, GoDMC thresholds, and for both real-data checks: outer-test rows set to inf with
  ages NaN give identical outputs).

## Runs

Zhiyun's PC (Windows, Intel i9-14900F, CPU only, Python 3.11.9, scikit-learn 1.7.2,
`MKL_CBWR=COMPATIBLE`), `CS224W_DATA` = the shared Drive Data folder (streamed), run by zr
through Claude Code. The code was run from the worktree before it was committed; the committed
files are the ones run, except that `methyl_dynamics_sim_zr.py` was later changed to name its
output `sim_heldout_mae.csv` (the two run folders' `test_mae.csv` were renamed to match; the
values are synthetic held-out cohorts, not project test data).

- `results/methyl_dynamics_sim_zr_s012/` and `..._s012_noisy/`:
  `py -3.11 -W ignore src/methyl_dynamics_sim_zr.py --out-tag _s012 --seeds 0 1 2 --collab 0 0.5 0.9 --jobs 8`
  and the same with `--out-tag _s012_noisy --array-sd 0.08`, 2026-11-19 01:44-01:59 PST.
- `results/seqgraph_check_zr_s012/`:
  `py -3.11 -W ignore src/seqgraph_check_zr.py --out-tag _s012 --seeds 0 1 2 --jobs 8`,
  2026-11-19 01:59-03:53 PST. A one-fold smoke run (seed 0, fold 0, same numbers as that cell)
  was moved out of the repo.

## Results

### Idea 1: simulation (synthetic data only; 3 seeds; 30 training and 15 held-out cohorts)

ElasticNet MAE in simulated years, gain of each arm over `x` (positive = better), mean [min,
max] over 3 seeds:

| Regime | true region graph | co-methylation graph | rewired region graph |
|---|---|---|---|
| independent drift (c = 0), array SD 0.03 | +0.09 [+0.06, +0.15] | -0.03 | -0.02 |
| c = 0.5 | +0.06 [-0.03, +0.11] | -0.03 | +0.01 |
| collaborative (c = 0.9) | +0.03 [-0.24, +0.23] | -0.08 | -0.17 |
| independent drift, array SD 0.08 | +0.11 [+0.10, +0.14] | -0.04 | -0.06 |

`x` alone: 5.60 (c = 0), 5.75 (0.5), 9.53 (0.9) years. Reading: even the true genomic-region
graph, built into the simulation, gives at most about 0.1 simulated years, and a graph learnt
from the data (co-methylation) or a wrong one (rewired) does not help. In this model
collaborative maintenance makes regions bistable, so they drift less with age: the clock gets
worse (fewer independent signals) and the within-region correlation of bulk values drops (0.19
to 0.09); it does not create the strongly shared noise a graph could average out. Scope: this
simulator, ElasticNet only, these settings.

### Ideas 2 and 3: real data, validation rows (ComputAgeBench LSO, seeds 0-2, 5 folds = 15 cells, k = 2000)

Sequence prior (idea 3), mean [min, max] over 15 cells, CpGs of the held-out chromosome parity:

- Spearman rho between predicted and actual |r(age)| on inner-train rows: 0.25 [0.14, 0.37].
- AUC for being among the 2,000 screened CpGs: 0.65 [0.56, 0.76].
- AUC for the sign of r (gain vs loss with age) among the top 10% |r| CpGs: 0.77 [0.60, 0.94].

So sequence context predicts the direction of age change fairly well but the strength only
weakly. (The literature says CpG-island CpGs tend to gain and open-sea CpGs to lose methylation
with age; this run did not break the AUC down by CGI class.)

Validation MAE in years (ElasticNet, mean over 15 cells; recomputed from `val_mae.csv` with
plain pandas): `x` 3.272; `x+comethyl` 3.268; `x+seqknn` 3.273; `x+seqknn_rewired` 3.272;
`x+region` 3.288; `x+region_random` 3.327; `x_prior` 3.283. Paired, per cell (positive = first
arm better; t interval over 15 cells, which are not independent, so too narrow):

- `x+region` vs `x`: -0.015 [-0.118, +0.088], better in 11/15 cells (median +0.025), two cells
  much worse (-0.44, -0.40).
- `x+region` vs `x+region_random`: +0.040 [-0.014, +0.094], 9/15.
- `x+seqknn` vs `x+seqknn_rewired`: 0.000 (ElasticNet ignores the kNN means).
- `x_prior` vs `x`: -0.010 [-0.045, +0.024], 6/15.
- `x+comethyl` vs `x`: +0.004 [-0.012, +0.021], 8/15.

Batch share (median between-cohort variance share, inner-train rows, mean over cells): `x` 0.56;
genomic region mean 0.69; random-CpG mean 0.80; sequence-kNN mean 0.69; co-methylation mean 0.71.
Averaging over neighbours of any kind raises the batch share, as in the 2026-11-11 Laplacian
check.

Reading (exploratory, no rule): no clear gain from any genome- or sequence-derived graph or from
the sequence prior, for this diagnostic (one ElasticNet, k = 2000, these graphs, 3 seeds). The
genomic-region mean is a little better than a random-CpG mean, so genomic neighbours carry some
real shared signal, but not more than the screened CpGs already have.

### Idea 4: mQTL check

See the two "Idea 4" sections below (GoDMC API down; done with Villicana et al. 2023 instead).

### Idea 4: status (2026-11-19 19:50 PST)

The GoDMC API stopped answering during the lookup (calls time out after 60 s; also a single
manual call). 248 of the 13,178 candidate CpGs were fetched; the four workers were stopped. The
mQTL check was not run: it refuses to run unless every screened CpG was looked up.

### Idea 4 with Villicana et al. 2023 instead of GoDMC (rules fixed 21:17 PST, before the run)

BIOS (Bonder 2017) was also unreachable (HTTP 503; mirror refused). Zhiyun approved the
Villicana et al. 2023 EPIC blood meQTL results instead (Zenodo 8047777, CC BY 4.0), full file
kept: `Data/team/zr/villicana2023_meqtl/` (`meQTL_full.txt.gz` 1,942,169,026 bytes,
`ACE.txt.gz`, `README.md`; MD5s equal Zenodo's; SHA-256 in `manifest.json`), downloaded
20:59-21:09 PST. Adds 1.97 GB to Data.

`src/villicana_mqtl_zr.py` (21:10-21:13, rerun 21:15) summarized the 39,915,447 significant pairs
per CpG: 723,427 CpGs in ACE, 244,491 (33.8%; paper 34.2%) with a cis pair at FDR < 0.05,
47,831 with cis r2 >= 0.10. "Analysed" = in ACE or with a significant pair. Of the 180,335
matrix CpGs, 176,237 were analysed; 5.3% of those are strong.

Rules, fixed before the check was run:

- Strong cis-meQTL: a cis pair with FDR < 0.05 and r2 = z^2 / (z^2 + n) >= 0.10 (z = beta / se,
  n = meta-analysis samples). Unit-free; about the GoDMC rule |beta| >= 0.5 SD per allele at
  MAF 0.25 (2 * 0.25 * 0.75 * 0.25 = 0.094).
- All three screens (`all`, `no_mqtl`, `random_drop`) use only analysed CpGs
  (`--restrict-to-looked-up`); `overlap.csv` records how many CpGs of the unrestricted usual
  screen were not analysed.
- Reading: as for the other checks, exploratory. `no_mqtl` vs `all` and vs `random_drop`, paired
  per cell over 15 cells (seeds 0-2, 5 folds), validation MAE. Nothing is decided from it.

Run: `py -3.11 -W ignore src/mqtl_check_zr.py --godmc <Data>/team/zr/villicana2023_meqtl/villicana_cpg_summary_zr.csv.gz --effect-col max_r2_cis --min-beta 0.10 --restrict-to-looked-up --out-tag _villicana_s012 --seeds 0 1 2 --jobs 8`,
2026-11-19 21:17-21:32 PST, same PC and settings as above. Output
`results/mqtl_check_zr_villicana_s012/`. Its `config.json` first held the full local Drive path
(which contains a personal account name); that one value was replaced by
`<CS224W_DATA>/team/zr/villicana2023_meqtl/villicana_cpg_summary_zr.csv.gz` after the run, and
the script now stores a Data-relative path. Numbers below recomputed from its CSVs with plain
pandas/scipy (they equal the script's printout).

- Screen overlap (mean [min, max] over 15 cells): strong-meQTL share 0.096 [0.060, 0.126] among
  the 2,000 screened CpGs vs 0.053 among all eligible analysed CpGs, so age-screened CpGs are
  enriched for strong meQTLs (about 1.8x); 193 [121, 252] screened CpGs are strong meQTLs. The
  unrestricted usual screen had 32 [17, 46] CpGs that Villicana did not analyse.
- Batch share (median eta^2 by cohort, inner-train rows): strong-meQTL CpGs 0.540, other screened
  CpGs 0.564; lower for meQTL CpGs in 11/15 cells. So strong meQTL CpGs do not carry more
  between-cohort offset here; the hypothesis behind idea 4 is not supported.
- Validation MAE (years, mean over 15 cells): `all` 3.260, `no_mqtl` 3.278, `random_drop` 3.252.
  Paired, positive = first arm better (t interval over 15 non-independent cells, too narrow):
  `no_mqtl` vs `all` -0.018 [-0.065, +0.028], 7/15; `no_mqtl` vs `random_drop` -0.026
  [-0.063, +0.011], 5/15; `random_drop` vs `all` +0.007 [-0.036, +0.051], 9/15.

Reading (exploratory, no rule): no clear difference. Dropping strong cis-meQTL CpGs from the
screen does not help leave-study-out validation MAE, and those CpGs have a slightly lower, not
higher, batch share. Scope: one ElasticNet, k = 2,000, ComputAgeBench LSO validation rows, 3
seeds, Villicana 2023 blood meQTLs (EPIC, European-ancestry UK cohorts), r2 >= 0.10. Not tested:
other thresholds, trans effects, or GoDMC flags.

### AlphaGenome 2 pilot (2026-11-19 19:58-20:02 PST)

Zhiyun's personal key, read from a local file into the process environment only (never printed
or written elsewhere). Outputs in `Data/team/zr/alphagenome/pilot/` (`conditions.csv`,
`observed_tracks.csv`, `methylation_at_cpgs.csv.gz`, `calls.csv`, `README.json`), subject to the
AlphaGenome Output Terms; team-internal.

- `--list-conditions`: 2,799 conditions; METHYLATION is `observed` for 185 of them (190
  observed tracks: 75 WGBS, 115 snmC-seq3). Blood types with observed methylation include
  granulocyte, CD4/CD8 T cells, B cells, NK cells and CD14 monocyte; whole "blood" is only
  `imputed_exploratory`.
- `--conditions UBERON:0000178_CL:0000094 UBERON:0000178_CL:0000624 UBERON:0000178_CL:0001054
  --max-intervals 2` (blood granulocyte, CD4 T cell, CD14 monocyte): 6 calls, about 1.6 s each,
  1-bp resolution, 2 tracks (WGBS, snmC-seq3) per condition, 1,015 CpGs on chr16.
- Sanity check (scratch script, not in the repo): predicted methylation vs observed mean beta on
  the training-study rows of `lso_s0` fold 0 (no ages): Pearson 0.96, Spearman 0.87, mean
  absolute difference 0.10, for each of the three cell types. The value at the C and at the G
  agree. Mean SD across the three cell types: 0.03. So the coordinates are right and the model
  reproduces blood methylation levels well; most of that correlation is the island / non-island
  split. Nothing about age was looked at.
- Cost of a full run (all 180,335 CpGs): 2,527 windows of 1 Mb per condition, about 1.9 h
  per condition (1.6 s per call plus the 1 s pause), so about 5.5 h for the three; not started (the terms ask for small-scale use; to be agreed first).

### AlphaGenome script made resumable (after the pilot)

- `alphagenome_probe_zr.py` now saves each (window, condition) result to `parts/` at once
  (temporary file, then rename), appends to `calls.csv`, retries a failed call `--tries` times
  (default 5, waits 30, 60, ... s), and stops cleanly if it still fails; rerunning the same
  command skips saved parts. `methylation_at_cpgs.csv.gz` is written when all parts exist.
  `--max-intervals 0` means all windows. A folder from the old version (no `parts/`) is refused.
- Windows are now shifted to stay inside the chromosome (hg38 lengths from the 2bit file): 22
  of the 2,527 full-run windows ran past a chromosome end before (21 at the q end, one at the
  chr2 start). The pilot's two windows are unchanged by this.
- Tests: a fake client that fails from its 4th call; the stopped run keeps 3 parts, the rerun
  makes only the missing calls, and the combined file equals an uninterrupted run; window
  shifting and 2bit lengths on toy data.
- Real check (`--tag resume_check`, granulocyte, the pilot's 1,015 chr16 CpGs plus the 3 last
  chr22 CpGs): run 1 made 3 calls, run 2 made 0 and reused 3 parts; the chr16 values equal the
  pilot's exactly (max difference 0.0); the shifted chr22 window (ending at the chromosome end,
  50,818,468) was accepted.

### AlphaGenome full run (started about 21:15 PST, running)

`<venv>/python src/alphagenome_probe_zr.py --tag blood3 --conditions UBERON:0000178_CL:0000094 UBERON:0000178_CL:0000624 UBERON:0000178_CL:0001054 --max-intervals 0`
(blood granulocyte, CD4 T cell, CD14 monocyte; all 180,335 CpGs; 2,527 windows x 3 = 7,581
calls; about 3 s per part, so about 6 h). Approved by Zhiyun in chat. Output
`Data/team/zr/alphagenome/blood3/`. Key from Zhiyun's user environment variable. Not yet used for
any analysis.

### AlphaGenome 2 (explored)

- The v2 client (`alphagenome` 2.0.0) has `OutputType.METHYLATION` ("CpG methylation
  probabilities"), `predict_interval(interval, requested_outputs=..., condition=...)` on 16 kb to
  1 Mb hg38 windows, `supported_conditions()`, `observed_metadata()`, and a
  `MethylationScorer` for variant effects on CpG methylation. Track resolution is not documented;
  `alphagenome_probe_zr.py` reads it from the returned `TrackData`.
- Terms (deepmind.google.com/science/alphagenome/terms, modified 2026-11-06): non-commercial and
  academic use is allowed; outputs must not be used to train models that predict genetic-variant
  effects similar to AlphaGenome (our age clocks are not that); outputs may be shared with a
  notice that the AlphaGenome Output Terms apply; keys are personal and must not be shared.
  Live predictions are meant for small-scale use, so start with a pilot.
- What it could do for us: (a) a label-free node feature per CpG (predicted blood methylation)
  and a sequence-derived graph (CpGs with similar predicted profiles across cell types); (b) a
  better sequence prior than the hand features of idea 3, which already predict the sign of age
  change (AUC 0.77) but not its size; (c) with the `MethylationScorer`, which array CpGs are
  most sensitive to nearby variants (a model-based version of idea 4). Given the null results
  of ideas 2-3, (b) and (c) look more promising than (a).
- Key: personal, from alphagenome.google/api; passed only through `ALPHA_GENOME_API_KEY`.
  Pilot commands are in the script's docstring.

## Learning curve: how much error is left to remove? (rule fixed 2026-11-19 23:44 PST, before the run)

Question: how far could ElasticNet's validation MAE fall with more training data, and how much of
the error comes from the study shift? Script `src/learning_curve_zr.py`, ComputAgeBench, seeds 0-2
x outer folds 0-4 (15 cells), inner-train and validation rows as `train_gnn.run_fold`. The outer
test fold is never read.

- Three curves, each at training fractions 0.10, 0.20, 0.35, 0.50, 0.70 and 1.00 (nested draws,
  one draw per fraction and cell):
  - `rows`: random inner-train rows, scored on the usual validation cohorts (unseen studies).
  - `cohorts`: random whole inner-train cohorts (a fraction of the cohorts), same validation
    cohorts. A fraction is skipped in a cell when it leaves fewer than 5 cohorts (inner CV needs 5).
  - `within`: 1/6 of the inner-train donors are held out as within-study validation rows; the
    curve trains on fractions of the other rows. This gives the error without the study shift.
- Each fit redoes the screen on its own training rows: missing share <= 0.10, top 2,000 CpGs by
  |r| with the transformed age, inside a pool of 20,000 CpGs. The pool is ranked on the cell's
  full training rows of that curve (inner-train rows for `rows`/`cohorts`, the within-train rows
  for `within`), so the smallest fractions get a slightly better screen than they would alone
  (stated limitation). ElasticNet as in `seqgraph_check_zr.enet_mae` (l1_ratio 0.5, 20 alphas,
  5-fold inner CV grouped by cohort; grouped by donor for `within`).
- Reading: per curve, fit MAE(n) = a + b * n^(-c) (c between 0.05 and 2) to the mean MAE over
  the 15 cells at each fraction; also per seed (mean over folds) for the spread. Report a (the
  asymptote: the error left with unlimited data of the same mix), the predicted MAE at 2x the
  data, and the MAE at fraction 1.00. The gap `rows` minus `within` at fraction 1.00 is the cost
  of the study shift. `cohorts` worse than `rows` at a matched n means study diversity matters
  beyond sample count. Extrapolation beyond 2x the data is only a rough guide.
- Sanity check: `rows` at fraction 1.00 should match the earlier `x` validation MAE (3.272)
  within about 0.01 years; if not, stop and look before reading anything.
- Exploratory; no protocol rule; decides nothing for the LSO test folds.

### Learning curve: run and results (2026-11-20 00:43 PST)

Command (commit to be named at commit time; from this worktree, `CS224W_DATA` set):
`py -3.11 -B src/learning_curve_zr.py --out-tag _s012 --seeds 0 1 2 --jobs 4`, 2026-11-19
23:46 to 2026-11-20 00:43 PST (57 min). Output `results/learning_curve_zr_s012/`. 255 fits;
`cohorts` at fraction 0.10 was skipped in every cell (fewer than 5 cohorts), as the rule says.
Some ElasticNet fits gave `ConvergenceWarning`s (`max_iter` 2000).

Sanity check passed: `rows` at fraction 1.00 equals the earlier `x` validation MAE in every one
of the 15 cells (largest difference 6e-15; mean 3.272).

Validation MAE (years), mean over 15 cells (seeds 0-2 x 5 folds); n = mean training rows:

| Fraction | `rows` (unseen studies) | `cohorts` (fewer studies) | `within` (same studies) |
|---|---|---|---|
| 0.10 | 3.887 (n 490) | skipped | 3.473 (n 409) |
| 0.20 | 3.611 (n 980) | 5.636 (n 728) | 3.179 (n 817) |
| 0.35 | 3.461 (n 1,715) | 4.245 (n 1,593) | 3.028 (n 1,430) |
| 0.50 | 3.430 (n 2,450) | 3.887 (n 2,347) | 2.913 (n 2,042) |
| 0.70 | 3.356 (n 3,431) | 3.584 (n 3,366) | 2.844 (n 2,859) |
| 1.00 | 3.272 (n 4,901) | 3.272 (n 4,901) | 2.788 (n 4,084) |

Power-law fits MAE(n) = a + b n^(-c) to the mean curves:

| Curve | a (asymptote) | c | Predicted MAE at 2x data | a per seed |
|---|---|---|---|---|
| `rows` | 3.053 | 0.54 | 3.218 | 3.31, 3.07, 0.00 |
| `cohorts` | 2.514 | 0.72 | 2.993 | 3.05, 0.00, 0.00 |
| `within` | 2.411 | 0.45 | 2.683 | 2.44, 2.47, 2.27 |

- Paired per cell, `cohorts` minus `rows` at a matched fraction: +0.457 years at 0.50 and +0.227
  at 0.70; `cohorts` worse in 12 of 15 cells at each. With the same number of rows, fewer
  studies give a clearly larger error: study diversity matters beyond sample count.
- `rows` minus `within` at fraction 1.00 (the study-shift cost): mean +0.484 years, SD 0.853,
  range -0.615 to +2.145, positive in 9 of 15 cells. It varies a lot with which cohorts are the
  validation rows, and `within` trains on fewer rows (4,084 vs 4,901), so the mean gap is a rough
  figure. It also mixes the study shift with differences in age mix between the two
  validation sets.
- Reading under the rule: the `within` asymptote is stable across seeds (2.27-2.47), so about
  2.3-2.5 years is the error this ElasticNet setup would still make within studies with
  unlimited data. The `rows` and `cohorts` asymptotes are not stable (two of three per-seed fits
  go to 0), so the data do not pin them down; only the within-2x predictions are read. Doubling
  rows from the same studies is predicted to give 3.22 (-0.05); doubling studies of the same
  kind 2.99 (-0.28, an extrapolation of a curve built by removing studies).
- Independent recompute (plain Python `csv`, grid search on c with least squares for a and b):
  the same 17 curve means, the same fits (a 3.053 / 2.515 / 2.411; 2x 3.218 / 2.994 / 2.683)
  and the same paired gaps.
- Limitation: the 20,000-CpG pool is ranked on the full training rows of each curve, so the
  small fractions are slightly optimistic. This flattens the curves at small n a little.
- Exploratory, 3 seeds, one ElasticNet setup (2,000 screened CpGs), ComputAgeBench inner
  validation rows. No outer test fold was read.

## AlphaGenome full run (finished) and AlphaGenome prior: rule fixed 2026-11-20 01:57 PST, before the analysis

The `blood3` run finished at 2026-11-20 01:55 PST: 7,581 calls, no failures, no reused parts.
`Data/team/zr/alphagenome/blood3/methylation_at_cpgs.csv.gz` has 1,082,010 rows = all 180,335
matrix CpGs x 3 conditions (blood granulocyte CL:0000094, CD4 T cell CL:0000624, CD14 monocyte
CL:0001054) x 2 tracks (WGBS, snmC-seq3), no missing values; values 0.002-0.991.

Question: do AlphaGenome's predicted methylation levels predict a CpG's age association better
than the hand sequence features of idea 3, and do they add anything beyond the CpG's observed
mean level? Script `src/alphagenome_prior_zr.py`, ComputAgeBench, seeds 0-2 x outer folds 0-4
(15 cells), inner-train and validation rows as `train_gnn.run_fold`. The outer test fold is
never read.

- Targets, from inner-train rows only (as `seqgraph_check_zr.fold_check`): |r| with the
  transformed age, being one of the k = 2,000 screened CpGs, and the sign of r among the top 10%
  by |r|.
- AlphaGenome features (9, label-free, no project rows): per condition and track, the mean of the
  values at the C and the G (6); their overall mean; the SD of the three condition means (cell
  type spread); min(mean, 1 - mean) (how intermediate the level is).
- Observed features (2, label-free, inner-train rows, no age): the CpG's inner-train mean beta
  and min(mean, 1 - mean).
- Feature sets: `hand` (the 10 `SEQ_COLS`), `ag`, `hand+ag`, `obs`, `hand+obs`, `hand+obs+ag`.
  Each prior is fitted as `seqgraph_check_zr.fit_prior` (gradient boosting, odd vs even
  chromosomes, so no CpG's own target is used for its own prior).
- Metrics per cell: Spearman rho (predicted vs actual |r|), AUC for top-k, AUC for the sign.
  ElasticNet validation MAE for `x` and for `x_prior_<set>` (columns scaled by the prior, as
  `x_prior` in idea 3) for `hand`, `hand+ag` and `hand+obs+ag`.
- Reading, fixed now. Two comparisons, paired over the 15 cells: `ag` vs `hand` (primary: is
  AlphaGenome better than the hand features?), and `hand+obs+ag` vs `hand+obs` (does
  AlphaGenome add anything beyond what the data already give for free?). A comparison counts as
  "better" only if the rho gain is >= 0.03 and the AUC top-k gain is >= 0.01, both positive in
  >= 12 of 15 cells; "worse" by the mirror rule; otherwise "no clear difference". MAE: mean
  paired difference with a 95% t interval over the 15 cells (cells share rows, so the interval
  is too narrow), read as a difference only if it excludes 0 and |difference| >= 0.05 years.
- Exploratory; no protocol rule; decides nothing for the LSO test folds.

### AlphaGenome prior: run and results (2026-11-20 02:40 PST)

Command (commit to be named at commit time; `CS224W_DATA` set):
`py -3.11 -B src/alphagenome_prior_zr.py --out-tag _blood3_s012 --seeds 0 1 2 --jobs 4`,
02:00-02:39 PST. Output `results/alphagenome_prior_zr_blood3_s012/`. First test run of the
toy test failed (`mean[-1]` used on a 1-D array); fixed before the real run.

Checks: `x` validation MAE and the `hand` rho equal the idea-3 run in every cell (difference 0).

Prior quality, mean over 15 cells:

| Features | rho with \|r\| | AUC top-k | AUC sign (top 10%) |
|---|---|---|---|
| `hand` | 0.251 | 0.649 | 0.774 |
| `obs` | 0.374 | 0.809 | 0.718 |
| `ag` | 0.388 | 0.805 | 0.827 |
| `hand+ag` | 0.431 | 0.834 | 0.899 |
| `hand+obs` | 0.442 | 0.839 | 0.845 |
| `hand+obs+ag` | 0.488 | 0.857 | 0.911 |

Paired differences over the 15 cells (95% t interval, too narrow because cells share rows):

| Comparison | rho | AUC top-k | AUC sign |
|---|---|---|---|
| `ag` - `hand` (primary) | +0.136 [+0.088, +0.185], 14/15 | +0.156 [+0.118, +0.194], 14/15 | +0.053 [+0.005, +0.102], 8/15 |
| `hand+obs+ag` - `hand+obs` | +0.046 [+0.035, +0.058], 15/15 | +0.019 [+0.010, +0.027], 13/15 | +0.066 [+0.049, +0.083], 15/15 |
| `ag` - `obs` (not in the rule) | +0.014 [-0.017, +0.044], 8/15 | -0.004 [-0.026, +0.018], 5/15 | +0.109 [+0.075, +0.142], 14/15 |

Validation MAE (years), mean over 15 cells, and paired difference from `x`:

| Design | MAE | minus `x` | worse in |
|---|---|---|---|
| `x` | 3.272 | | |
| `x_prior_hand` | 3.283 | +0.010 [-0.024, +0.045] | 9/15 |
| `x_prior_hand+ag` | 3.342 | +0.070 [-0.007, +0.147] | 11/15 |
| `x_prior_hand+obs+ag` | 3.346 | +0.074 [+0.005, +0.143] | 11/15 |

Reading under the rule fixed at 01:57:
- `ag` vs `hand`: **better** (rho +0.136 and AUC top-k +0.156, each positive in 14/15 cells).
  AlphaGenome's predicted levels pick out age-linked CpGs much better than the hand sequence
  features.
- `hand+obs+ag` vs `hand+obs`: **better**, but small (rho +0.046, 15/15; AUC top-k +0.019,
  13/15). Most of AlphaGenome's gain in picking age CpGs comes from the methylation level
  itself, which the data already give (`ag` and `obs` have about the same rho and AUC top-k).
  Where AlphaGenome adds most is the direction of the age change (sign AUC 0.827 vs 0.718 for
  `obs`; +0.066 on top of `hand+obs`).
- MAE: `x_prior_hand+obs+ag` is **worse** than `x` (+0.074 years; interval excludes 0 and
  |d| >= 0.05). `x_prior_hand+ag`: no clear difference (interval includes 0). A better prior
  did not give a better clock: scaling the 2,000 columns by the prior made ElasticNet's
  validation MAE slightly worse.
- Independent recompute (plain Python `csv`): the same six means, the same paired differences
  and intervals, and the same MAE table.
- Exploratory, 3 seeds, one ElasticNet setup, ComputAgeBench inner validation rows,
  AlphaGenome 2 with 3 blood cell types. No outer test fold was read.

## Protocol notes

No per-epoch test metric was seen. No outer test fold was read. No protocol rule exists for these
checks; none of these numbers can be used to choose anything for the LSO test folds without an
entry in `protocol_p1.md` section 8 first.

## CI failure on 0e4110d (found 2026-11-20)

GitHub Actions run #42 (`zr`, `0e4110d`) failed in `test_zr_snapshot_validates`: "Source
changed: results/mqtl_check_zr_villicana_s012/config.json". Cause: after the path in that file
was hand-edited (to remove the local Drive path), the working copy had CRLF line endings (522
bytes). Git stores it with LF (494 bytes, `.gitattributes` `eol=lf`), but the index builder
hashed the CRLF working file, so the hash in `catalog_zr.json` did not match the file CI checks
out. The local test passed because it reads the same CRLF file. Fix: the working copy was
rewritten from the committed blob (LF; no content change) and the index rebuilt; the catalog
now holds the LF hash (`4f433fb0...`). No other tracked file under `results/`, `src/`, `tests/`,
`log/`, `reports/` or `figures/` (closed patterns and `results/third_party/` excluded) has CRLF
line endings.

## AlphaGenome 2 downloadable predictions (2026-11-20)

Zhiyun downloaded `alphagenome2_predictions.zip` (3,168,108,594 bytes, sha256 `175c38fd...3b11`)
from the AlphaGenome downloads page in the browser. It was saved at the Data root by mistake; at
14:38 PST it was moved (same Drive, sha256 checked again) to
`Data/team/zr/alphagenome2_predictions/`, with `manifest.json` and
`LEGALLY_BINDING_TERMS_OF_USE.txt`. It stays zipped; only the entry list and the README inside
were read. Contents: a 7M-variant panel, single-cell expression and ATAC variant effect scores
(510 conditions, filtered) and predicted enhancer-gene links (`e2g_links.parquet`, 640
conditions).

Terms: the AlphaGenome Services Additional Terms (pre-computed datasets) and Output Terms. Use is
non-commercial; no training of variant-effect predictors like AlphaGenome; no clinical use; any
shared output or derivative needs the notice and a note of what was changed. An age clock, a
prior or graph edges built from these files are not a variant-effect predictor. Not for git, the
blog or public places without the notice. No analysis yet; possible uses are an enhancer-gene
graph and a model-based meQTL check, each with a rule written here before any run.

Coverage count (15:40 PST; no ages, no samples, descriptive only). Only `e2g_links.parquet` was
extracted, to a scratchpad folder outside Drive and git (48,475,671 links, 640 conditions). The
CpG positions are those in `team/zr/seq_context/seq_context_zr.csv.gz` (180,335 CpGs, 0-based C
of the CG). "Inside" means `enhancer_start <= pos < enhancer_end`. Blood means the 26
`UBERON:0000178_*` conditions; "proximal" is the file's flag (midpoint within 500 bp of the TSS).
CpG pairs are joined when their enhancers link to the same gene.

| Conditions | CpGs inside | Share | Genome share of the enhancers | CpG pairs | CpGs with an edge | Median degree (max) |
|---|---|---|---|---|---|---|
| All 640 | 120,191 | 66.7% | 20.2% | 3,372,020 | 120,094 | 45 (425) |
| Blood 26 | 41,215 | 22.9% | 2.7% | 252,616 | 40,715 | 10 (110) |
| Blood, distal | 33,722 | 18.7% | | 187,545 | 32,875 | 9 (110) |
| Blood, proximal | 20,403 | 11.3% | | 23,323 | 17,129 | 2 (11) |

Check: a brute-force recount on chr21 (blood) gives the same 384 of 1,596 CpGs. Array CpGs are
about 8x enriched in blood enhancers compared with random positions (22.9% vs 2.7%). The scripts
are scratch tools, not committed.

### Enhancer-gene graph check: rule fixed 2026-11-20 15:42 PST, before any code or run

Question: do neighbours on AlphaGenome 2's predicted blood enhancer-gene graph add age signal
beyond the k screened CpGs, and is any gain due to the graph itself rather than to averaging
more CpGs? Same design as the genomic-region arm of idea 2 (`x+region` in
`seqgraph_check_zr.py`), with enhancer-gene neighbours instead of genomic neighbours. Nothing
about age, samples or validation MAE has been computed with this graph yet; the only numbers
seen are the coverage counts above.

- **Graph (label-free, no project rows, fixed before any fold).** From `e2g_links.parquet`, the
  26 blood conditions (`UBERON:0000178_*`), proximal and distal links together. A CpG belongs to
  gene g when its position (0-based C) lies in `[enhancer_start, enhancer_end)` of any blood link
  to g. Two CpGs are neighbours when they share at least one gene. No edge weights, no score
  threshold beyond the file's own. The CpG-gene table is written once to
  `Data/team/zr/alphagenome2_e2g_blood/` (CpG, gene_id, number of blood conditions), with
  `manifest.json` and the AlphaGenome terms notice; it stays out of git.
- **Data and rows.** ComputAgeBench, `results/splits/outer_folds.csv`, seeds 0-2 x outer folds
  0-4 (15 cells), inner-train and validation rows as `train_gnn.run_fold`, k = 2,000 CpGs
  screened on inner-train rows, ElasticNet as `seqgraph_check_zr.enet_mae` (l1_ratio 0.5, alpha
  by grouped inner CV). The outer test fold is never read, scored or printed.
- **Arms** (each screened CpG's neighbours come from all 180,335 matrix CpGs, as `x+region`;
  CpGs without neighbours keep their own value):
  - `x`: the k CpGs (must equal the idea-2 `x` in every cell).
  - `x+e2g`: plus, for each screened CpG, the mean of its enhancer-gene neighbours.
  - `x+e2g_relabelled` (graph control): the same graph with CpG identities permuted at random
    among the CpGs that sit in a blood enhancer (a fixed permutation per cell, seed
    `8000 + 1000*seed + fold`). Gene sizes, the degree sequence and coverage stay the same; only
    which CpG is where changes.
  - `x+e2g_random` (averaging control): the mean of as many CpGs drawn at random from the
    eligible CpGs, as `x+region_random`.
  - `x+region` (reference only): the idea-2 genomic +-1 kb arm, to compare the two genome graphs.
- **Also reported, not read as results:** the number of screened CpGs with at least one
  neighbour per cell; the batch share (between-cohort variance, inner-train rows) of each mean,
  as idea 2; a sensitivity arm `x+e2g_all640` with all 640 conditions.
- **Reading, fixed now.** Two primary comparisons, paired over the 15 cells: `x+e2g` vs `x`
  (does the graph add anything?) and `x+e2g` vs `x+e2g_relabelled` (is it the graph?). For each,
  the mean paired MAE difference with a 95% t interval over the 15 cells (cells share rows, so
  the interval is too narrow), read as a difference only if it excludes 0 and
  |difference| >= 0.05 years; otherwise "no clear difference". "The enhancer-gene graph helps
  ElasticNet" only if `x+e2g` is better than both `x` and `x+e2g_relabelled` by this rule.
  `x+e2g_random`, `x+region` and the sensitivity arm are descriptive.
- **Checks before reading:** `x` and `x+region` equal the idea-2 run in every cell; the CpG-gene
  table reproduces the coverage counts above (41,215 CpGs, 252,616 pairs); toy tests that the
  outer test fold is never read and that relabelling keeps the degree sequence.
- **Scope:** ElasticNet with neighbour-mean features only, no GNN; one graph (AlphaGenome 2 blood
  enhancer-gene links); ComputAgeBench inner validation rows; 3 seeds. Exploratory: no protocol
  rule, decides nothing for the LSO test folds. A GCN run on this graph would need its own rule.

### Enhancer-gene graph check: run and results (2026-11-20 16:55 PST)

Script `src/e2g_graph_zr.py` (written after the rule). Build:
`py -3.11 -B src/e2g_graph_zr.py --build`, about 15:50 PST, wrote
`Data/team/zr/alphagenome2_e2g_blood/` (`cpg_gene_blood_zr.csv.gz`, 79,324 CpG-gene rows;
`cpg_gene_all640_zr.csv.gz`, 479,231 rows; `manifest.json` with sha256s; terms notice). It
reproduces the coverage counts above with a sparse-matrix method (41,215 CpGs, 252,616 pairs;
all 640: 120,191 and 3,372,020). A one-fold smoke run (seed 0, fold 0, 5.8 min) was moved out of
the repo. Full run, `CS224W_DATA` set:
`py -3.11 -B -W ignore src/e2g_graph_zr.py --out-tag _blood_s012 --seeds 0 1 2 --jobs 8`,
16:02-16:54 PST (52.6 min), output `results/e2g_graph_zr_blood_s012/`. Three toy tests added to
`tests/test_seqgraph_zr.py` (19 pass). The first try of the blocked-mean test failed because the
test computed its fill means in float32; the test was fixed, not the script.

Checks: `x` equals the idea-2 run in every cell (difference 0); `x+region` too (max 9e-15
years).

Coverage: on average 474 of the 2,000 screened CpGs (24%) have a blood enhancer-gene neighbour
(median 10 members); 1,577 with all 640 conditions (median 44).

Validation MAE (years), mean over 15 cells, and paired differences (95% t interval over the 15
cells, too narrow because cells share rows; negative = `x+e2g` better):

| Design | MAE |
|---|---|
| `x` | 3.272 |
| `x+e2g` | 3.277 |
| `x+e2g_relabelled` | 3.291 |
| `x+e2g_random` | 3.280 |
| `x+region` | 3.288 |
| `x+e2g_all640` | 3.268 |

| Comparison | Difference | `x+e2g` better in |
|---|---|---|
| `x+e2g` - `x` (primary) | +0.005 [-0.101, +0.111] | 12/15 |
| `x+e2g` - `x+e2g_relabelled` (primary) | -0.014 [-0.042, +0.015] | 8/15 |
| `x+e2g` - `x+e2g_random` | -0.003 [-0.040, +0.034] | 9/15 |
| `x+e2g_all640` - `x` | -0.004 [-0.077, +0.068] | 10/15 (all640 better) |
| `x+e2g` - `x+region` | -0.010 [-0.068, +0.047] | 7/15 |

Reading under the rule fixed at 15:42: both primary comparisons are **no clear difference**
(each interval includes 0 and |d| < 0.05). So, by the rule, the enhancer-gene graph does not help
ElasticNet. Descriptive, not in the rule: the per-cell `x+e2g` - `x` differences have median
-0.045, and one cell (seed 2, fold 1, +0.644) and another (seed 2, fold 3, +0.173) pull the
mean up; the relabelled graph is about as good, so even the small typical gain is not specific
to the graph's wiring. Batch share (median eta squared, inner-train rows): `x` 0.562, mean over
e2g neighbours 0.778, relabelled 0.794, random 0.861, region 0.686, all640 0.850: averages over
enhancer-gene neighbours carry more between-cohort variance than single CpGs.

Independent recompute (plain Python `csv` and `statistics`, no repo code): the same six means,
the same paired differences, intervals and counts, and the two checks above.

Scope: ElasticNet with one neighbour-mean feature per CpG; AlphaGenome 2 blood enhancer-gene
links (all 640 as sensitivity); ComputAgeBench inner validation rows; 3 seeds x 5 folds; k =
2,000. Exploratory, no protocol rule, no outer test fold read. Derived files carry the
AlphaGenome Output Terms notice.

## Side note

`src/laplacian_check_zr.py` line 110: the `max_iter=args.max_iter,` argument sits inside a
comment, so that script's ElasticNet used scikit-learn's default `max_iter` (1000), not 2000.
This may explain the 64 `ConvergenceWarning`s logged on 2026-11-11. Not changed here (that file
is not part of this work); its `x` MAE (3.274) and this run's (3.272, `max_iter` 2000) agree.

## Commits

Made on `zr-seqgraph` at 2026-11-19 about 20:20 PST, then rebased onto `zr` (`9416a3c`, the other
zr session's graph-limits work) before anything was pushed, and `zr` fast-forwarded to it. See
`git log` for the hashes:

1. Sequence graphs, sequence prior, simulation, mQTL and AlphaGenome scripts with tests, run
   folders and this log.
2. Rebuild of the zr results index (`results/INDEX_zr.md`, `results/index_audit_zr/`).

Later the same evening (about 21:50 PST), on `zr-seqgraph` again and fast-forwarded into `zr`:

3. Idea 4 with Villicana 2023 meQTLs: `src/villicana_mqtl_zr.py`, `mqtl_check_zr.py` options
   (`--effect-col`, `--restrict-to-looked-up`, Data-relative path in `config.json`), two tests,
   `results/mqtl_check_zr_villicana_s012/`, index rule text, this log.
4. Rebuild of the zr results index for that folder.

Still running at the time of commit 3: the full AlphaGenome run (`blood3`); its analysis is not
done.

On 2026-11-20, on `zr-seqgraph` (see `git log` for all hashes): the learning curve and its index
rebuild (`eb5b379`, `0e4110d`); the AlphaGenome prior and its index rebuild (`51cce4d`,
`4016352`); the CI fix (`5990925`); the AlphaGenome 2 download note (`0840d8b`); then the
enhancer-gene graph check (`src/e2g_graph_zr.py`, three tests, index rule,
`results/e2g_graph_zr_blood_s012/`, this log) and its index rebuild, committed about 17:00 PST
and not pushed at that time.
