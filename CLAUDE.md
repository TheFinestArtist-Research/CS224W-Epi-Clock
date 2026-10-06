# CS224W Project Guide for Claude Code

Owner: Leonardo (Taehwan) Kim. Stanford CS224W, Fall 2026. Remote (NDO) student who works full-time.
Project: "Do Graphs Help Epigenetic Clocks?" A Type 1 (real-world application) project plus one small PyG pull request.
Team: forming now. 1-2 teammates may join, so write code and notes that a new person can pick up quickly.

## 1. Key documents

Open these in a browser (Google Docs need a login):

| Document | Link |
|---|---|
| CS224W project description (Fall 2026) | https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit |
| Grading rubric | https://docs.google.com/document/d/1ge_KFb3BxPFRYFKUy5WrUjRLrgOHEGQxzMYxts_mpS0/edit |
| Our one-pager | https://docs.google.com/document/d/1hVGMYDrSh9NeXHjxX0UlS9j3A4bRC3wMHVsKN4ddqlk/edit |
| Course site and schedule | https://web.stanford.edu/class/cs224w/ |
| PyG contrib package | https://pytorch-geometric.readthedocs.io/en/latest/modules/contrib.html |
| PyG contributing guide | https://github.com/pyg-team/pytorch_geometric/blob/master/.github/CONTRIBUTING.md |

Notes:
- `.gdoc` files in the synced folder are shortcuts. You cannot read their text from disk. Use the summaries in sections 2-4.
- The one-pager is shared as "anyone with the link can view", so its text can be fetched from:
  https://docs.google.com/document/d/1hVGMYDrSh9NeXHjxX0UlS9j3A4bRC3wMHVsKN4ddqlk/export?format=txt

## 2. Deadlines (11:59pm PT)

- Proposal: Tue Oct 20, 2026. Two pages in NeurIPS'22 style (references excluded, no abstract) plus team members.
- Milestone: Tue Nov 10. Credit/no credit. Show substantial work (code and a report draft).
- Exam: Wed Nov 18. Keep that week light.
- Final: Thu Dec 10. Private Medium draft link, Medium account name, Colab notebook. The PyG PR is separate extra credit.

## 3. Course requirements for Type 1 (paraphrased)

- Real-world use case, a PUBLIC dataset (strict requirement), and a clear graph ML formulation.
- Applying an existing GNN to a new dataset is not enough. The project needs novelty OR comprehensive analyses (ablations, multiple architectures). We take the comprehensive-analysis route.
- The proposal must cover: application domain; dataset(s) and whether they are public; task and metric with citations; why this dataset; which graph ML models (cite them); model description with figures and equations; why the models fit the data.
- Final grading (80 points):
  - Blog post, 50:
    - Motivation and data/task, 10. Top score: innovative or a lot of implementation effort, well motivated.
    - Appropriateness and explanation of models, 10. Top score: the problem clearly maps to the model design.
    - Insights and results, 10. Top score: multiple well-executed analyses such as ablations, architecture comparisons, explainability, and performance across data subsets.
    - Figures, 10. High quality, informative captions, and a variety of types (diagrams, flowcharts, code outputs).
    - PyG code snippets, 10. Several well-chosen, clean snippets.
  - Colab, 25: code correctness and design, 15 (organized, efficient PyG code); documentation, 10 (docstrings and comments).
  - Medium account name, 5.
- Blog rules: the first line is "By <names> as part of the Stanford CS224W course project."; readers know ML, deep learning, and PyTorch but not graph ML; use many visuals (GIF > image > text); about a 10-minute read; cite as [1], [2]; do not criticize other research or research groups (present findings neutrally); the Colab must reproduce every result, with comments for each cell. Do NOT publish the Medium post before the course staff review it.
- Extra credit: an approved PR to PyG, OGB, or GraphGym can add up to 1-3% of the course grade. Talk to a TA before starting the PR.

## 4. Research plan

Research question: under leave-study-out evaluation, do GNN epigenetic clocks beat strong non-graph baselines, and does any gain survive when the graph is randomized?

Background:
- GNN clocks that report gains: GraphAge (PNAS Nexus 2025), RelAge-GNN (arXiv 2605.07175), Li et al. (arXiv 2605.10541). They evaluate on held-out samples from the same studies they train on.
- In other omics tasks, GNNs often do not beat MLPs, and randomized priors often match real ones: Brouard et al. (Brief Bioinform 2024), OgBench (arXiv 2605.15511), "Sparsity is all you need" (Brief Bioinform 2026).
- AltumAge (npj Aging 2022) reports leave-one-dataset-out results for a deep clock vs ElasticNet.

Data:
- ComputAgeBench: https://huggingface.co/datasets/computage/computage_bench (CC BY-SA 4.0).
  - The whole repo is about 38.6 GB. Download what the experiments need; downloading all of it is fine if needed.
  - Meta files: `computage_train_meta.tsv` (about 434 kB) and `computage_bench_meta.tsv` (about 635 kB).
  - `data/train/*.parquet`: healthy training samples (7,419 samples from 46 studies).
  - `data/benchmark/*.parquet`: about 10,400 samples from 65 studies, with aging-accelerating conditions (AAC) and healthy controls (HC).
  - Parquet layout: rows are CpG sites and columns are GEO sample IDs, so transpose after loading. Values are beta values (0-1); NaN means missing.
  - Meta columns: DatasetID, PlatformID (GPL8490 = 27K; GPL13534 and GPL16304 = 450K; GPL21145 and GPL23976 = EPIC; GPL29753 = EPICv2), Tissue, CellType, Gender, Age, Condition, Class.
  - `pip install computage` provides `run_benchmark` and reference clocks (HorvathV1, Hannum, PhenoAgeV2, and others).
- STRING v12 human protein links (taxon 9606) for gene-gene edges. Start with combined_score >= 700.
- Illumina manifests for CpG-to-gene mapping (450K: GPL13534; EPIC).
- GenAge (human) and CellAge for explanation checks: https://genomics.senescence.info/download.html
- Reference code, read only: https://github.com/yaoli2022/graphage-seq. It has no license file, so read it for ideas but do not copy code.

Graph formulations:
- (a) CpG graph: nodes are selected CpGs (start with 1,000-5,000); node feature is the beta value; edges from co-methylation (|corr| >= threshold, computed on training studies only), same gene, and same chromosome, kept as edge types or attributes.
- (b) Heterogeneous graph: CpG-to-gene membership plus STRING gene-gene edges (RGCN or HeteroConv).
- (c) Gene-level graph: mean beta per gene, with STRING edges.
- Use one shared edge_index for all samples and batch efficiently.

Models (same features and splits for all):
- Baselines: ElasticNet (Horvath-style), a Laplacian-regularized linear model in the style of GLMgraph (implement it ourselves), an MLP (AltumAge-like), and LightGBM.
- GNNs: GCN, GAT, GIN, PNA, RGCN.

Evaluation:
- Two split protocols: random (within-study) vs leave-study-out (GroupKFold by DatasetID). Report the gap between them.
- Metrics: MAE, median absolute error, bias (median signed error), and Pearson r. Use the ComputAgeBench AA1/AA2 tasks on the benchmark set.
- Graph controls: degree-preserving rewiring and Erdos-Renyi graphs with the same edge count; edge-type ablations; a correlation threshold sweep (include 0.3 and 0.45).
- Subsets: age groups (for example <20, 20-40, 40-60, 60+), platform, tissue.
- Explainability: top genes from GNNExplainer or Captum, tested for enrichment in GenAge and CellAge (hypergeometric test), compared with the random-graph models.
- Use at least 3 seeds and report mean and standard deviation.

Leakage rules (important):
- Fit feature selection, imputation statistics, normalization, and correlation edges on training studies only.
- Never use the test fold to choose thresholds or hyperparameters.

## 5. PyG pull request (extra credit)

- Goal: a reusable builder that turns a samples-by-features matrix into a shared feature-correlation graph (threshold or top-k; Pearson or Spearman; optional absolute value). It returns edge_index and edge_weight, plus per-sample Data objects that share one edge_index. It should have a fit/transform style so it is fit on training data only.
- Status: in PyG master (latest commit 2026-09-01) there was no correlation-graph builder. KNNGraph and RadiusGraph work on node positions, and `torch_geometric/contrib/transforms` was empty. Re-check before starting.
- Optional second piece: a degree-preserving edge rewiring (double-edge swap) transform for the graph controls.
- Process: agree on scope with a TA, fork pyg-team/pytorch_geometric, create a branch, add the code where the TA and PyG guide suggest (likely `torch_geometric/contrib`), add tests under `test/`, write docstrings and docs, run pytest and the linters, then open the PR. Keep the PR small. Use the same code in our experiments.
- Ask Leonardo before opening the PR or posting anything public.

## 6. Workspace and environment rules

The Projects folder is synced by Google Drive for desktop. Many small files slow sync, so keep environments and caches out of it.

Layout:
```
Projects/
  Agent/             (Claude Code works here)
    CLAUDE.md        (this file)
    src/  notebooks/  results/  figures/  reports/proposal/  reports/blog/  LOG.md
  Data/              (downloads: raw/, processed/, external/; this is ../Data from Agent/)
```

Rules:
- Put downloads in `../Data`. Downloads up to 100 GB total are fine. Ask Leonardo only before anything that would push the total data over 100 GB.
- Keep processed files compact (for example, float32 parquet of selected CpGs).
- Never put Python virtual environments, pip or Hugging Face caches, or model checkpoints larger than 100 MB inside the synced folder. Create the venv outside, for example `C:\venvs\cs224w`.
- Machine: Windows 11, Ryzen 7 9800X3D, 32 GB RAM, RTX 5070 Ti with 16 GB VRAM (Blackwell, sm_120), 1 TB SSD.
  - Install a PyTorch build with CUDA 12.8 or newer (required for RTX 50-series), then `torch_geometric`.
  - Skip optional compiled extensions (pyg-lib, torch-scatter, torch-sparse) unless they are needed and available for the installed torch/CUDA.
  - With 32 GB RAM, load parquet files one study at a time, select CpGs early, and use float32.
- Git: init a repo in `Agent/` with a .gitignore that excludes data, venvs, and caches. Commit often and push to a private GitHub repo, because Drive sync can conflict with .git files.
- Never write tokens or keys into the synced folder.
- After each work session, append to `LOG.md`: what changed, results (with numbers), open questions, next steps.
- Ask before: data over 100 GB total, paid cloud resources (GCP), changes outside the Projects folder, and anything that sends messages or opens PRs.
- Write in English with simple, direct sentences.

## 7. Plan by milestone

Now to Oct 20 (proposal):
1. Set up the environment and check that PyTorch sees the GPU.
2. Download both meta TSV files. Summarize studies, platforms, tissues, ages, and conditions (a table and a figure).
3. Download the training parquet files (and benchmark files when needed).
4. Build the common-CpG set and a missing-value report.
5. ElasticNet baseline: random split vs leave-study-out, giving first numbers and a figure.
6. Draft the proposal (LaTeX, NeurIPS'22 style) in `reports/proposal/` with the required sections and the preliminary results.

Oct 21 to Nov 10 (milestone): graph construction, GNN training loop, graph controls, PR draft.

Nov 11 to Dec 10 (final): full experiments, explainability, figures, blog draft, Colab, PR polish.
