# Project guide: course, plan and status

Stanford CS224W, Fall 2026. Project: "Do Graphs Help Epigenetic Clocks?" A Type 1 (real-world
application) project plus one small PyG pull request for extra credit.

Team: Anna Chukaeva, Taehwan (Leonardo) Kim, Zhiyun Ren. The team rules are in `AGENTS.md`.

## 1. Key documents

Open these in a browser (Google Docs need a login):

| Document | Link |
|---|---|
| CS224W project description (Fall 2026) | https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit |
| Grading rubric | https://docs.google.com/document/d/1ge_KFb3BxPFRYFKUy5WrUjRLrgOHEGQxzMYxts_mpS0/edit |
| Our one-pager | https://docs.google.com/document/d/1hVGMYDrSh9NeXHjxX0UlS9j3A4bRC3wMHVsKN4ddqlk/edit |
| Our proposal (team Google Doc) | https://docs.google.com/document/d/1JoEhqKJzDvQaFCihtO_0ZBNw9o6pjeH9Hh8HEeI3SK4/edit |
| Course site and schedule | https://web.stanford.edu/class/cs224w/ |
| PyG contrib package | https://pytorch-geometric.readthedocs.io/en/latest/modules/contrib.html |
| PyG contributing guide | https://github.com/pyg-team/pytorch_geometric/blob/master/.github/CONTRIBUTING.md |

Notes:
- `.gdoc` files in a synced Drive folder are shortcuts. You cannot read their text from disk. Use
  the summaries in sections 2-4.
- The one-pager is shared as "anyone with the link can view", so its text can be fetched from
  https://docs.google.com/document/d/1hVGMYDrSh9NeXHjxX0UlS9j3A4bRC3wMHVsKN4ddqlk/export?format=txt
- The proposal Doc is shared with the team. Edit it only after the team agrees on the change, and
  edit it in place (never rebuild it from the `.docx`; see `AGENTS.md`).
- The proposal's source files and older drafts are in `reports/proposal/`.

## 2. Deadlines (11:59pm PT)

- Proposal: Tue Oct 20, 2026. Two pages in NeurIPS'22 style (references excluded, no abstract)
  plus team members. `LOG.md` records the submission PDF export on Oct 20, not the upload itself.
- Milestone: Tue Nov 10. Credit/no credit. Show substantial work (code and a report draft).
- Exam: Wed Nov 18. Keep that week light.
- Final: Thu Dec 10. Private Medium draft link, Medium account name, Colab notebook. The PyG PR is
  separate extra credit.

## 3. Course requirements for Type 1 (paraphrased)

- Real-world use case, a PUBLIC dataset (strict requirement), and a clear graph ML formulation.
- Applying an existing GNN to a new dataset is not enough. The project needs novelty OR
  comprehensive analyses (ablations, multiple architectures). We take the comprehensive-analysis
  route.
- The proposal had to cover: application domain; dataset(s) and whether they are public; task and
  metric with citations; why this dataset; which graph ML models (cited); model description with
  figures and equations; why the models fit the data.
- Final grading (80 points):
  - Blog post, 50:
    - Motivation and data/task, 10. Top score: innovative or a lot of implementation effort, well
      motivated.
    - Appropriateness and explanation of models, 10. Top score: the problem clearly maps to the
      model design.
    - Insights and results, 10. Top score: multiple well-executed analyses such as ablations,
      architecture comparisons, explainability, and performance across data subsets.
    - Figures, 10. High quality, informative captions, and a variety of types (diagrams,
      flowcharts, code outputs).
    - PyG code snippets, 10. Several well-chosen, clean snippets.
  - Colab, 25: code correctness and design, 15 (organized, efficient PyG code); documentation, 10
    (docstrings and comments).
  - Medium account name, 5.
- Blog rules:
  - The first line is "By <names> as part of the Stanford CS224W course project."
  - Readers know ML, deep learning and PyTorch, but not graph ML.
  - Use many visuals (GIF > image > text). About a 10-minute read. Cite as [1], [2].
  - Do not criticize other research or research groups. Present findings neutrally.
  - The Colab must reproduce every result, with comments for each cell.
  - Do NOT publish the Medium post before the course staff review it.
- Extra credit: an approved PR to PyG, OGB, or GraphGym can add up to 1-3% of the course grade.
  Talk to a TA before starting the PR.

## 4. Research plan

Research question: under leave-study-out evaluation, do GNN epigenetic clocks beat strong
non-graph baselines, and does any gain survive when the graph is randomized?

The experiments that answer it (P0-P10) are in `reports/plan/plan_real_question.md`. The fixed
analysis rules are in `reports/plan/protocol_p1.md`.

### Background
- GNN clocks: GraphAge (PNAS Nexus 2025), RelAge-GNN (arXiv 2605.07175), Li et al. (arXiv
  2605.10541; code name graphage-seq). They report errors comparable to or lower than those of
  non-graph baselines (RelAge-GNN reports competitive accuracy and a stronger correlation). They
  evaluate on held-out samples from the same studies they train on.
- In other omics tasks, GNNs often do not beat MLPs, and randomized priors often match real ones:
  Brouard et al. (Brief Bioinform 2024), OgBench (arXiv 2605.15511), "Sparsity is all you need"
  (Brief Bioinform 2026).
- AltumAge (npj Aging 2022) reports leave-one-dataset-out results for a deep clock vs ElasticNet.

### Data
The shared Data folder has a `README.md` that lists every file, its size and the script that made
it.

- ComputAgeBench: https://huggingface.co/datasets/computage/computage_bench (CC BY-SA 4.0).
  - The whole repo is about 38.6 GB (36 GiB). We download it from a pinned dataset commit
    (`config.HF_REVISION`) with `src/download_computage.py`.
  - Meta files: `computage_train_meta.tsv` and `computage_bench_meta.tsv`.
  - `data/train/*.parquet`: healthy training samples (7,419 samples from 46 studies). We use
    7,418: GSM2126406 is excluded (age 891 in the meta file; `src/config.py`). Two pairs of studies
    share donors, so the 46 studies form 44 cohorts.
  - `data/benchmark/*.parquet`: about 10,400 samples from 65 studies, with aging-accelerating
    conditions (AAC) and healthy controls (HC).
  - Parquet layout: rows are CpG sites and columns are GEO sample IDs, so transpose after loading.
    Values are beta values (0-1); NaN means missing.
  - Meta columns: DatasetID, PlatformID (GPL8490 = 27K; GPL13534 and GPL16304 = 450K; GPL21145
    and GPL23976 = EPIC; GPL29753 = EPICv2), Tissue, CellType, Gender, Age, Condition, Class.
  - The `computage` package provides `run_benchmark` and reference clocks (HorvathV1, Hannum,
    PhenoAgeV2, and others). We read only its clock coefficient tables from the wheel
    (`src/reference_clocks.py`).
  - Our models use the 180,335 CpGs measured in every training study
    (`src/build_common_cpgs.py`).
- Kaggle "all-organs4", the GraphAge authors' dataset: 37 studies, 3,707 samples, public, MIT as
  listed on Kaggle. We use it only to run the published models under LSO (P3-P6). A third party
  imputed it, it may include about 670 disease cases (GSE41037, GSE19711), and it shares 618
  samples with ComputAgeBench. So do not call it healthy-only or an external test. Describe it as
  the published models' own data, used again under LSO.
- STRING v12 human protein links (taxon 9606) for gene-gene edges. Start with combined_score >= 700.
- CpG-to-gene mapping: the Zhou lab Infinium annotation (hg38, GENCODE v36) for 450K and EPIC.
- GenAge (human) and CellAge for explanation checks: https://genomics.senescence.info/download.html

### Published models' code
Details, commits and permissions are in `third_party/README.md`.
- GraphAge: https://github.com/bojack-horseman91/GraphAge (no license).
- graphage-seq (Li et al.): https://github.com/yaoli2022/graphage-seq (no license in the repo we
  ran). Since 2026-10-12 the authors' cleaned-up copy https://github.com/anonymous-26-coder/seq-graph-aging
  has an MIT license. It can be reused with its copyright and license notice.
- RelAge-GNN: https://anonymous.4open.science/r/RelAge-GNN-F1E3/ (no license, no commit ID).
- The GraphAge and graphage-seq authors gave permission by email to use, run and test their code
  (`LOG.md`: permission by email, 2026-10-10; Leonardo confirmed on 2026-10-12 that both author
  groups agreed). For RelAge-GNN we proceed as if the authors allowed it (Leonardo's decision,
  2026-10-14). Permission is not a license: the code stays under `Data/external/code/`, outside
  git and out of the blog. Before anything public, list what would be redistributed and ask
  Leonardo.
- The P3-P5 weights chosen on validation rows are in `Data/checkpoints/` (see its `README.md`).
  They were trained with this code, so they are team-internal too.

### Graph formulations
- (a) CpG graph: nodes are selected CpGs (start with 1,000-5,000); the node feature is the beta
  value; edges from co-methylation (|corr| >= threshold, computed on training studies only), same
  gene, and same chromosome, kept as edge types or attributes.
- (b) Heterogeneous graph: CpG-to-gene membership plus STRING gene-gene edges (RGCN or HeteroConv).
- (c) Gene-level graph: mean beta per gene, with STRING edges.
- Use one shared edge_index for all samples and batch efficiently.

### Models (same features and splits for all)
- Baselines: ElasticNet (Horvath-style), Graph-EN (a Laplacian-regularized linear model in the
  style of GLMgraph, our own code), an MLP (AltumAge-like), and LightGBM.
- GNNs: GCN, GAT, GIN, GraphSAGE, PNA, RGCN.

### Evaluation
- Two split protocols: random (5 folds over people; samples of one person stay together) vs
  leave-study-out (5 folds of whole cohorts, balanced by sample count). Report the gap between
  them. Fold IDs are in `results/splits/outer_folds.csv`; every model reuses them.
- Metrics: MAE, median absolute error, bias (median signed error, prediction - true age), and
  Pearson r. Use the ComputAgeBench AA1/AA2 tasks on the benchmark set.
- Graph controls: degree-preserving rewiring and Erdos-Renyi graphs with the same edge count; no
  edges; edge-type ablations; a correlation threshold sweep (include 0.3 and 0.45).
- Subsets: age groups (for example <20, 20-40, 40-60, 60+), platform, tissue.
- Explainability: top genes from GNNExplainer or Captum, tested for enrichment in GenAge and
  CellAge (hypergeometric test), compared with the random-graph models.
- Use at least 3 seeds and report mean and standard deviation. The exception is P3-P5: the
  protocol fixes one run per arm there.
- Leakage rules and the reading rules for results: `AGENTS.md`.

## 5. PyG pull request (extra credit)

- Goal: a reusable builder that turns a samples-by-features matrix into a shared
  feature-correlation graph (threshold or top-k; Pearson or Spearman; optional absolute value). It
  returns edge_index and edge_weight, plus per-sample Data objects that share one edge_index. It
  has a fit/transform style so it is fit on training data only.
- Status: in PyG master (latest commit 2026-09-01) there was no correlation-graph builder.
  KNNGraph and RadiusGraph work on node positions, and `torch_geometric/contrib/transforms` was
  empty. Re-check before starting. As of 2026-10-18 no TA contact was recorded.
- Optional second piece: a degree-preserving edge rewiring (double-edge swap) transform for the
  graph controls.
- Process: agree on scope with a TA, fork pyg-team/pytorch_geometric, create a branch, add the code
  where the TA and the PyG guide suggest (likely `torch_geometric/contrib`), add tests under
  `test/`, write docstrings and docs, run pytest and the linters, then open the PR. Keep the PR
  small. Use the same code in our experiments.
- Ask Leonardo before opening the PR or posting anything public.

## 6. Plan by milestone

Done by Oct 20: environment, data download, common CpGs, ElasticNet baseline (random vs LSO), GNN
pilot, P0-P7 (see section 7), reproductions of GraphAge and graphage-seq with the authors' code,
and the proposal.

Oct 21 to Nov 10 (milestone):
- The P2 and P7 results (PNA, GAT, GIN, GraphSAGE) and P3-P6 (published models under LSO, with
  baselines fitted on the same rows) in the report draft.
- The reproductions.
- RGCN with its controls (the control definition is still open).
- The PyG PR draft, after a TA agrees on its scope.
- Code and a report draft.

Nov 11 to Dec 10 (final):
- Matched tuning, edge-type ablations, and the threshold and degree-cap sweeps.
- P8 (GraphAge- and RelAge-style heads in our pipeline), if it is not done earlier.
- P9: AA1/AA2 for the new GNNs, explanations against random-graph controls, and subset tables.
- Optional P10 (robustness runs).
- The blog post, the Colab and PR polish. Keep exam week (Nov 16-18) light.

## 7. Current status

- The newest entry in `LOG.md` is "Session 12, continued - 2026-10-19 14:47 to 2026-10-20 23:00:
  P4 and P5 complete and analyzed". Newer work is in `log/` (one file per session).
- Quote any result only with its scope, its MAE scale and the reading rule in `AGENTS.md`.

| Step | What it is | Status (2026-10-23) |
|---|---|---|
| P0 | The analysis protocol, fixed in advance | done |
| P1 | GCN with graph controls, 10 seeds | done |
| P2 | PNA with graph controls, 3 seeds | done |
| P3 | GraphAge under LSO on the Kaggle data | done and analyzed |
| P4 | RelAge-GNN under LSO on the Kaggle data | done and analyzed |
| P5 | graphage-seq under LSO on the Kaggle data | done and analyzed |
| P6 | Baselines on the same Kaggle folds and rows | done |
| P7 | GAT, GIN and GraphSAGE with the four graph arms | done; RGCN, matched tuning, edge-type ablations and the degree-cap sweep not run |
| P8 | GraphAge- and RelAge-style heads in our pipeline | not run |
| P9 | AA1/AA2 for the new GNNs, explanations, subset tables | not run |
| P10 | Optional robustness runs | not run |
