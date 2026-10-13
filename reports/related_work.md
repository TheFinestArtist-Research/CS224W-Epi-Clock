# GNN epigenetic clocks: methods, evaluation, and code availability

Checked 2026-10-07 by a multi-agent search (one agent per paper, then an independent agent that tried
to refute each claim against the primary sources: 31/37, 31/33, and 27/34 claims confirmed; the
refuted ones were minor or are corrected below). Papers in the last section were found by a search
agent and were NOT independently re-checked.

Tone for the blog: present these as differences in evaluation protocol, not as errors (course rule).

## Summary

| | GraphAge | RelAge-GNN | Li et al. |
|---|---|---|---|
| Venue | PNAS Nexus 4(6) pgaf177, 2025 (arXiv 2408.00984) | arXiv 2605.07175, May 2026 | arXiv 2605.10541, May 2026 |
| Data | 37 public blood studies, 3,707 samples, 27K + 450K (Kaggle `salehsakibahmed/all-organs4`, MIT) | same Kaggle data | same Kaggle data |
| Nodes | 20,318 AltumAge CpGs; node features = beta + 9 annotations from the 27K manifest | same CpGs and node features; 3 graphs: G1 co-methylation (|r| > 0.70), G2 same chromosome AND |r| > 0.70 (code), G3 same gene (clique per gene symbol) | same; adds sequence features of each CpG |
| Edges | co-methylation from training rows (|r| > 0.70, lower thresholds on the same chromosome / within 100 kb); about 4.6M directed edges | 3 relation graphs | GraphAge co-methylation graph |
| Model | 1 PNAConv layer (10 -> 1 per CpG), then an 8-layer MLP on the 20,318 node outputs (about 21.7M parameters); batch size 1 | multi-graph PNA network | PNA-GNN + sequence branch |
| Split | random 20% of each study -> 756-sample test set; 5-fold CV on the rest, only fold 2 reported; one seed | same (fold 2, seed 42) | same (fold 2) |
| Held-out studies | no | no | no |
| Graph controls (random / rewired / no edges) | none (only a co-methylation threshold sweep: more edges, lower MAE) | none (only drop-one-graph ablations) | none |
| Headline MAE | 3.207 vs AltumAge retrained 3.296 | 3.43 vs AltumAge 3.30, GraphAge 3.42 (AltumAge best on MAE and MSE in its own table) | 3.149 vs DeepMAge-style MLP 3.222; graph-only PNA 3.845 |
| Checkpoint choice | saved when val loss improves AND test loss < 5.5 | saved when test loss improves (`if test_loss < best_test_loss`; validation loss only printed) | 3.149 is the epoch with the lowest test MAE (epoch 84); the validation-best epoch gives 3.192 |
| Code | github.com/bojack-horseman91/GraphAge, NO license (read only); notebooks on Kaggle | anonymous.4open.science/r/RelAge-GNN-F1E3, NO license; data and weights are Git LFS pointers that cannot be fetched | github.com/yaoli2022/graphage-seq (official link in the abstract), NO license; scripts, no GNN weights; test predictions and per-epoch log are in git history (commit 7dd72fe). Since 2026-10-12 also an MIT-licensed cleaned-up copy, github.com/anonymous-26-coder/seq-graph-aging (same computations; see third_party/README.md) |
| Trained weights | public on Kaggle (`sakibahmedthesis/checkpoint`, 2 x 86.8 MB, license unknown) | not retrievable | not public; the authors shared their fold-2 checkpoint with us by email (2026-10-12) |

## What this means for our project

- All three papers use the same public data and the same within-study random split, report one
  fold and one seed, and compare against baselines whose gap is about 0.1 years or less. None
  holds out whole studies or tests a randomized graph. Our two protocol changes (leave-study-out
  and graph controls) are steps these papers did not include.
- GraphAge applies one PNA graph layer followed by a large MLP head. A "same MLP, no PNA layer"
  ablation would show how much the graph layer adds.
- Reproduction plan options:
  1. Re-score GraphAge's published checkpoint on its own test split (data and weights are public).
  2. Re-implement the GraphAge architecture ourselves (no license, so we read the code but do not
     copy it), run it on the Kaggle data with their split but several seeds and folds and
     validation-only checkpoint selection, with graph controls.
  3. Run the same re-implementation on ComputAgeBench under leave-study-out.
  13,152 of the 20,318 GraphAge CpGs are in our 180,335-CpG common set; only 9 of the 37 GraphAge
  studies are in ComputAgeBench (5 train, 4 benchmark).
- Licensing: the three code repositories have no license. Asking the authors for a license (or
  permission) is an outward action; ask Leonardo first.
- Permission (2026-10-10): Leonardo emailed the GraphAge authors (M. Sohel Rahman, Md. Abul
  Hassan Samee) and the graphage-seq / RelAge-GNN authors (Yao Li, Xikun Zhang), and per Leonardo
  both groups allowed us to use their code. Keep those emails. Before publishing any of their code
  (Colab, blog), confirm that the permission covers redistribution, or link to their repositories
  instead of copying. The original code lives outside our repo (`../Data/external/code/`); our
  changes are listed in `third_party/README.md`.
- Update (2026-10-12): Yao Li added an MIT license to a cleaned-up copy of the graphage-seq code
  (github.com/anonymous-26-coder/seq-graph-aging) and shared the trained checkpoint by email
  (`../Data/external/graphage_seq_authors_checkpoint/`). The MIT copy does the same computations as
  the code we ran, but it no longer runs some module-level shape checks before building the model,
  so the same seed gives other initial weights. The checkpoint's stored degree histogram equals
  that of our rebuilt graph. Still open: whether we may redistribute the weights, and the
  RelAge-GNN code license (asked in the first email, not answered).
- Reproduction status (details in `third_party/README.md` and LOG.md sessions 4-6):
  - graphage-seq: the released test predictions give MAE 3.149 (epoch with the lowest test MAE)
    and 3.192 (epoch with the lowest validation MAE). One retraining run with the authors' script
    (2026-10-12; same split, graph, seed and 150 epochs) gives 3.471 at the validation-chosen
    epoch (the authors' rule picks the same epoch) and 3.305 at the last epoch. The two runs
    start almost the same (epoch-1 training loss: ours 788.61, theirs 788.55) but drift apart, and the
    learning-rate scheduler, which reacts to the noisy validation MAE, first lowered the rate at
    epoch 31 in our run vs epoch 54 in the authors' run. One run per side cannot say how
    typical either result is. On the same test rows our AltumAge-style MLP gives 3.156 as a
    3-seed ensemble and 3.384 as a single seed (mean of 3), trained on all 2,951 training rows
    (graphage-seq trains on 2,361); at about that training size (80% subsets) the ensemble
    gives 3.305 +- 0.083.
  - GraphAge: the released checkpoint gives MAE 3.43-4.35 on the published test split, depending
    on the order in which the Kaggle study files are read (the training graph depends on it). In
    the file order used by Li et al. it gives 3.8450 (MSE 35.035, R2 0.9491), the same values as
    their "PNA-GNN" row (their text does not say whether that row was retrained). One retraining
    run with the authors' code (150 epochs, on the graph of Li et al.'s file order) gives test MAE
    3.258 at the epoch chosen by validation (the authors' rule picks the same epoch) and 3.141 at
    the last epoch, close to the paper's 3.207. On the same test set our AltumAge-style MLP gives
    3.156 as a 3-seed ensemble and 3.384 as a single seed (all training rows).

## Other graph or knowledge-guided clocks (not independently re-checked)

- GT-Mamba (Bioinformatics 42(7) btag401, 2026; code github.com/NENUBioCompute/GT-Mamba, MIT):
  external validation on 5 held-out cohorts, but baselines are published pre-trained clocks, not
  models retrained on the same data.
- DL-XAI / agingXAI (Scientific Reports 2025, doi 10.1038/s41598-025-89646-1; code
  github.com/Frank-qlu/agingXAI, MIT): trained on GSE56047 monocytes, tested on an independent
  BLUEPRINT study; the GNN beat ElasticNet and GLMgraph only on median absolute error, not on
  correlation.
- "Epigenetic Age Prediction with Sequence-Conditioned Co-Methylation Graph Networks" (ICLR 2027
  submission, openreview.net/forum?id=0aQ3BxKLuQ): 37 blood studies; shuffles sequence features
  (gain disappears) but not the graph.
- "A Network Approach to DNA Methylation Clocks" (bioRxiv 2026.06.18.733218): 12 pooled 450K
  studies for training, 3 held-out EPIC studies for validation.
- XAI-AGE (Scientific Reports 2024) and a buccal Reactome-masked model (Frontiers in Genetics 2025):
  knowledge-masked networks; the second reports a modest accuracy drop from the biology-guided
  sparsity.

Sources: the URLs above, plus the PNAS Nexus full text (Europe PMC PMC12203532), arxiv.org/abs/2605.07175,
arxiv.org/abs/2605.10541, the GitHub REST API (`/repos/<owner>/<repo>` and `/license`), and the
Kaggle dataset pages.
