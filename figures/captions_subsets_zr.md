# zr subset figures and pipeline

Run: python -B src/plot_subsets_zr.py

## Scope and interpretation
These figures replot the existing P1 (GCN, 10 seeds), P2 (PNA, 3 seeds)
and P7 (GAT, GIN, GraphSAGE, 3 seeds) default-setting runs on the
ComputAgeBench training set under five-fold leave-study-out evaluation.
Each panel shows its own run's ElasticNet baseline and the architecture's
real, degree-preserving rewired, Erdos-Renyi and no-edge arms.
The P1-only MLP is omitted so every panel uses the same baseline/arm layout.
The real graph is co-methylation: |r| >= 0.45, top 10 partners per CpG,
then symmetrized; all arms use the same fold's 2,000 selected CpGs.

The ordinate/color is the subgroup's sample-pooled MAE computed separately
for each seed and then averaged over seeds, as in train_gnn.summarize.
It is NOT cohort-mean MAE or an MAE obtained by averaging predictions.
These nine CSVs contain no seed-level dispersion or sample counts.
Accordingly, no error bars, sample counts, significance, or equivalence
claims are inferred. Small cell-type groups may be unstable; group sizes
cannot be assessed from these files. The primary graph-effect decisions
remain those of protocol_p1.md, sections 4, 6 and 8.

## fig_subsets_zr_age_group
Subgroup error by age: <20, 20-40, 40-60, 60+ years, matching the source bins.
Each dot is a source-table MAE, with one shared error axis across panels.
Age-bin labels are carried through unchanged; see train_gnn.AGE_BINS
for exact boundary conventions.

## fig_subsets_zr_platform
Subgroup error for all three platforms present in the inputs: 450K, EPIC,
EPICv2. Same marks, model arms and scale definition as the age figure.

## fig_subsets_zr_celltype
All 13 cell types in the inputs, ordered alphabetically rather than by
error. Cells print the source MAE rounded to one decimal; the audit CSV
preserves the original float values. One shared color scale covers all
architectures and model arms. Cells are descriptive; darker cells alone
do not establish a model or graph difference.

## fig_pipeline_zr
Diagram of the existing P1/P2/P7 design, not a new experiment:
whole cohorts define outer LSO test folds; outer-training cohorts define
inner train and validation sets. Select CpGs, fit preprocessing and build
the real graph on inner-train rows only. Construct graph controls, train
on inner train, choose epochs/penalties on validation, and score the
chosen model once on held-out cohorts. Repeat five folds for each seed.
Graph control definitions follow protocol_p1.md sections 3, 4 and 6.
The primary graph comparison uses cohort-level paired differences and
two-way clustered uncertainty; subgroup panels are secondary descriptions.

## Reproducibility
Only nine tracked subgroup CSVs are loaded. The script does not load raw
data, predictions, checkpoints, third-party outputs or closed logs.
results/subsets_zr/plotted_values_zr.csv contains every displayed MAE.
results/subsets_zr/manifest_zr.json records the input SHA-256 hashes,
script/style hashes and plot scope. Existing outputs are never overwritten:
use --out-root pointing to a new directory with zr in its path to rebuild.
PNG and editable SVG versions are generated.
