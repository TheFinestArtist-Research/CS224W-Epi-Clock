# Why CpG-Graph Neural Networks Do Not Beat a Compact MLP on Cross-Study Epigenetic Aging — Evidence and Pivot

## 1. Executive Summary

We systematically tested whether CpG-level Graph Neural Networks (GNNs) or graph-regularized predictors improve cross-study chronological age prediction over strong tabular baselines across 15 leave-study-out (LSO) splits of bulk blood DNA methylation data ($N = 7{,}418$ samples across 17 studies, $P = 2{,}000$ age-screened CpGs).

- **Main Finding**: A compact 2-layer MLP trained only on the $\sim 460$ non-zero CpGs selected by ElasticNet (**`mlp_S`: `3.603` years mean-unit cohort MAE / `3.216` years sample MAE**) outperforms native full-panel `ElasticNet` (`3.694` yr) and every tested CpG-node GNN (`4.16–4.34` yr).
- **Exhaustive Controlled Exploration (`E1–E16`)**: Across 16 pre-registered, independently audited experiments—spanning support-restricted GCNs, bipartite $O \to S$ message gates, closed-form neighbor-product heads, within-study centered co-methylation graphs, conditional age-complementary edges, Houseman leukocyte-composition interactions, curated STRING protein-interaction graphs, graph input smoothing, cross-cohort participant kNN retrieval, and 45-panel missing-probe reconstruction—**no graph formulation beat `mlp_S` and its matched degree-preserving random-graph controls**.

---

## 2. Master Summary of Completed Experiments (`E1–E16`)

Unless noted otherwise, all age-prediction metrics below are **15-unit LSO mean-unit cohort MAE in years** (averaging errors within each held-out scoring cohort, cohorts within each unit, and all 15 units equally; `sel_pooled` validation selector). Missing-probe recovery (`E16`) reports **cohort-balanced clipped beta-value MSE** across 45 synthetic 10%-masked panels (`2,037` target-panel tasks).

| Experiment / Script | Hypothesis Tested | Primary Metric | Real Graph | Matched Rewired Controls | Best Non-Graph Baseline | Result & Takeaway |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`enet_support_ac`** (`src/enet_support_ac.py`) | Train compact 2-layer MLP on ElasticNet's active CpG support $S$ ($\|S\| \approx 460$) vs. size-matched random/top-$|r|$ subsets | Cohort MAE (yr) | — | — | **`3.603` (`mlp_S`)** vs. `3.694` (`enet`) | Restricting MLP to $S$ beats full-panel `ElasticNet` and full-panel MLP (`3.88` yr) |
| **`E1`–`E3`** (`src/bipartite_gates_ac.py`, `src/gcn_subset_controls_ac.py`) | Restrict GCN to $S$ (`gcn_S`) or pass gated bipartite messages from outside-$S$ ($O \to S$) into `mlp_S` | Cohort MAE (yr) | `3.692` (`gate_out_S`) / `4.165` (`gcn_S`) | `3.711` | **`3.603` (`mlp_S`)** | Feature identity ($S$) drives the gain; GCN message passing degrades accuracy |
| **`E4`** (`src/outside_pc_context_ac.py`) | Append top-16 PCs of outside-$S$ CpGs (`pc_out`) as context to `mlp_S` | Cohort MAE (yr) | `3.717` (`pc_out`) | `3.911` (`rand_out`) | **`3.603` (`mlp_S`)** | Unsupervised outside-$S$ context injects between-study variance and hurts `mlp_S` |
| **`E5`** (`src/linear_opt_check_codex_ac.py`) | Compare AdamW neural linear model vs. exact FISTA `ElasticNet` on the identical penalized objective | Cohort MAE (yr) | `3.945–4.615` (AdamW) | — | **`3.694` (FISTA `enet`)** | AdamW has higher training objective than exact FISTA in **`15/15` units** |
| **`E8`** (`src/graph_interaction_context_ac.py`) | Closed-form SVD ridge on own-square-orthogonalized co-methylation products $x_j m_{j,\perp}$ over frozen `mlp_S` | Cohort MAE (yr) | `3.601` | `3.585` / `3.589` | **`3.603` (`mlp_S`)** | Matched random partners beat real co-methylation partners |
| **`E9`** (`src/within_graph_context_ac.py`) | Build co-methylation graph on within-study centered fitting rows to remove batch offsets from edge selection | Cohort MAE (yr) | `3.604` | `3.589` / `3.588` | **`3.603` (`mlp_S`)** | Removing between-study mean offsets from edges does not rescue neighbor products |
| **`E10`** (`src/complementary_graph_context_ac.py`) | Link each anchor $j \in S$ to partners $i \in O$ with highest within-study conditional age partial correlation | Cohort MAE (yr) | `3.596` | `3.591` / `3.595` | **`3.603` (`mlp_S`)** | Real vs. rewired gap is `< 0.005` yr (`rew0` beats `real`); fails in Seed 1 |
| **`E11`** (`src/composition_interaction_ac.py`) | Closed-form interactions between clock CpGs and Houseman leukocyte cell-type proportions | Cohort MAE (yr) | `3.605` | `3.604` / `3.605` | **`3.603` (`mlp_S`)** | Validation selects `off` or heavy shrinkage; no cohort-MAE gain |
| **`E12`** (`src/string_graph_context_ac.py`) | Curated STRING gene-level protein-protein interaction (PPI) edges ($O \to S$) | Cohort MAE (yr) | `3.608` | `3.605` / `3.608` | **`3.603` (`mlp_S`)** | Sparse PPI coverage ($\sim 22\%$ of $S$); fails against `mlp_S` and `rew0` |
| **`E13`** (`src/input_denoise_context_ac.py`) | Graph-regularized anchor denoising before evaluation by frozen `mlp_S` | Cohort MAE (yr) | `3.605` (`+0.046` sample MAE) | `3.621` / `3.620` | **`3.603` (`mlp_S`)** | Real edges beat rewires and `PCA16`, but smoothing observed anchors worsens `mlp_S` |
| **`E14`** (`src/sample_retrieval_context_ac.py`) | Inductive cross-cohort participant kNN residual calibration in $S$-space | Cohort MAE (yr) | `3.624` | `3.611` / `3.611` | **`3.603` (`mlp_S`)** | `63.4%` single-cohort neighbor concentration; matches batch shift rather than age |
| **`E16`** (`src/masked_probe_budget_context_ac.py`) | Cross-study reconstruction of 10% (`200/2,000`) masked probes across 45 panels (`2,037` target tasks) | Clipped Beta MSE | `0.001695` (`real` $k=16$) | `0.002686` / `0.002681` | **`0.001331` (`ElasticNet`)** / `0.001451` (`Dense`) | Real graph beats rewires by **`36.9%` (`15/15`)**, but loses to `ElasticNet` in **`15/15` units (`+27.3%` MSE)** |

---

## 3. Why the Problem as Stated Doesn't Work

Four structural properties of bulk array DNA methylation explain why CpG-graph message passing fails to beat a compact MLP on cross-study age prediction:

1. **ElasticNet Already Performs Graph Deduplication (`src/cpg_redundancy_ac.py`, `src/edge_info_ac.py`)**:
   Co-methylation graphs connect near-duplicate CpGs ($\overline{|r_{\text{fit}}|} = 0.805$). Because L1 penalization selects one representative per correlated cluster (`54%` of discarded top-age CpGs have $|r| \ge 0.70$ with an anchor already in $S$), `mlp_S` already spans the informative clusters. Averaging or multiplying an anchor $x_j \in S$ with its co-methylated neighbors $i \in O$ mixes $x_j$ with redundant clones whose within-study conditional age correlation is **less than half that of random probes** ($|\operatorname{Corr}(x_i, \text{age} \mid x_j, \text{cohort})| = 0.0459$ on real co-methylation edges vs. $0.0954$ on random rewires).

2. **Between-Study Batch Shift Dominates Co-Methylation (`src/within_between_ac.py`, `E9`, `E14`)**:
   Variance decomposition across fitting studies shows that **`65–73%` of the variance of co-methylation neighbor averages is between-study offset** ($\eta^2_{\text{study}} = 0.65\text{–}0.73$), whereas chronological age explains only `10–16%`. Consequently, graph neighbor aggregation concentrates shared cohort-level technical/composition offsets rather than canceling independent measurement noise. Similarly, participant kNN in CpG space (`E14`) pulls `63.4%` of neighbors from a single training study, importing that study's cohort bias.

3. **Fixed Genomic Identity Conflicts with Node-Level GNN Weight Sharing & Conditioning (`E3`, `E5`)**:
   Unlike molecular graphs where nodes are exchangeable atoms, every CpG is a distinct genomic locus with its own age slope. Shared node-wise GNN weights cannot replace per-CpG readout coefficients, while concatenating message-passing channels inflates the final readout layer and degrades first-order optimization (`E5`: AdamW fails to reach the exact FISTA objective in `15/15` units even on a convex linear model). When optimization error is removed via closed-form `float64` ridge on top of frozen `mlp_S` (`E8–E13`), the gap between real and rewired graphs shrinks to `0.00–0.02` years.

4. **Even When Probes Are Missing, Methylation Covariance Is Distributed Rather Than Graph-Local (`E16`)**:
   `E16` provides the cleanest isolation of graph structure: when 10% of probes are withheld, 16-neighbor co-methylation ridge beats degree-matched rewired graphs by **`36.9%` and `36.8%` MSE in `15/15` units**, confirming that fitting-derived co-methylation neighborhoods transfer across studies. Yet `Real Graph Local Ridge` (`0.001695` MSE) loses in **`15/15` units** to all-probe `ElasticNet` (`0.001331` MSE, `+27.3%` higher error) and in `13/15` units to `Dense Ridge` (`0.001451` MSE, `+16.8%` higher error). Hard-truncating imputation to 16 local neighbors discards distributed conditional signal across the remaining $\sim 1{,}784$ observed probes (capturing cell composition and systemic methylation state) that data-driven sparse regression exploits.

---

## 4. Proposed New Direction

Because homogeneous CpG-to-CpG message passing is redundant when all probes are observed and overly restrictive when probes are missing, we propose pivoting to two formulations where structured representations solve a genuine cross-study bottleneck:

### Direction A: Cross-Platform Array Transfer via Sparse Conditional Bridge + Frozen Nonlinear Clock
- **Motivation**: In real cohorts, missingness is not 10% random dropout inside a pre-intersected 2,000-CpG panel; entire array generations (`27k`, `450k`, `EPICv1`, `EPICv2`, or targeted bisulfite panels) omit `30–80%` of clock probes by design, forcing practitioners either to discard non-overlapping probes or refit platform-specific linear clocks.
- **Approach**: Directly leverage our two positive empirical findings—that **`mlp_S` (`3.603` yr) beats linear `ElasticNet` (`3.694` yr)** on complete inputs (`enet_support_ac`), and that **sparse `ElasticNet` / low-rank conditional regression beats local graph ridge in `15/15` units** for cross-study probe recovery (`E16`). Coupling a pre-fitted sparse `ElasticNet` platform bridge ($\text{available assay panel} \to S$) into the frozen nonlinear `mlp_S` backbone enables zero-refit cross-platform age prediction with uncertainty quantification driven by per-target reconstruction residual variance.

### Direction B: Study-Invariant Bipartite Biological-Module Bottleneck (`CpG -> Chromatin / Pathway Modules`)
- **Motivation**: Standard GNNs pass messages along CpG-to-CpG co-methylation edges where `65–73%` of variance is study shift. If the goal of structure is biological interpretability and robustness to cohort shift, the graph should not be a homogeneous CpG correlation network.
- **Approach**: Replace CpG-to-CpG edges with a **bipartite assignment graph** mapping the $S$ clock CpGs into $K \approx 30\text{–}50$ curated biological modules (Polycomb/PRC2 target islands, bivalent promoters, partially methylated domains, and leukocyte lineage markers), paired with a **within-study centering / domain-alignment penalty** on module activations so that module sub-scores remain invariant across studies while decomposing an individual's predicted epigenetic age into interpretable pathway contributions.
