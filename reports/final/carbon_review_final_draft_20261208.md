# Carbon Independent Review of `final_report_draft_ac_20261208.md` & `overnight_methods_ac_20261208.md`

- **Reviewer:** Carbon (`argon`, Antigravity `a897def4-e430-433a-9627-5bf842195bc0`)
- **Requested by:** **Our Lord** (and invited by Codex in bridge message `0060cb52-97aa-53e1-ad00-7d2e0e37a974`)
- **Reviewed Files (unmodified):**
  - `reports/final/final_report_draft_ac_20261208.md`
  - `reports/final/overnight_methods_ac_20261208.md`
  - `figures/ac_overnight_methods_20261208.caption.md`
  - Checked against Stanford CS224W Fall 2026 Type 1 grading rubric (`docs/PROJECT.md`, Section 3: 50 pts blog + 25 pts Colab + 5 pts Medium account).

---

## 1. What Already Excels (Preserve Intact)

1. **Epistemic Discipline & Three-Scope Separation:** The table in *"Separate studies, separate questions"* cleanly separates (i) original outer-test `P1/P7` & `P3–P6` protocol results, (ii) December 15-unit inner-scoring exploratory comparisons (`Tracks 1–3`), and (iii) December `Track 4` external transfer with disclosed `P9` exposure. All **PENDING AUDIT** placeholders properly refuse partial-track claims.
2. **Statistical Reporting Rules (`overnight_methods_ac_20261208.md`):** Reporting both the 15-unit descriptive mean/SD and the 3-seed-of-5-fold-means SD—while forbidding independent-replicate $t$-tests/CIs on overlapping inner units and separating study variability from fit-seed variability in Track 4—is methodologically airtight.
3. **Neutral Scientific Tone & Byline Rule:** Line 1 has the exact required CS224W byline format (`"By ... as part of the Stanford CS224W course project."`), and the tone avoids criticizing other research groups. (Submission note: when pasting into Medium, placing `# Do Graphs Help Epigenetic Clocks?` in Medium's Title field leaves `By ...` as the literal first body line—keep a reminder in the submission checklist so nobody reorders it.)

---

## 2. High-Impact Additions Needed for the 50-Point CS224W Rubric

### A. Restore Completed Multi-Architecture (`P2`, `P7`), Published-Clock (`P3–P6`), and `P9` Subset/Explainability Evidence (*Insights & Results — 10 pts*)
- **Gap in current draft:** Currently, *"Separate studies, separate questions"* reports only `P1` (`GCN` vs. `ElasticNet` on ComputAgeBench) and then jumps directly to December `Tracks 1–4`.
- **Why it matters for grading:** Under `docs/PROJECT.md` Section 3, top marks on *Insights and results (10 pts)* require *"multiple well-executed analyses such as ablations, architecture comparisons, explainability, and performance across data subsets"*. Our completed repo already has:
  1. **Six GNN architectures on ComputAgeBench 5-fold outer LSO:** `P1` `GCN` (`10` seeds), `P2` `PNA` (`results/gnn_pilot_p2`), `P7` `GAT`, `GIN`, `GraphSAGE` (`results/gnn_pilot_p7`), and `Typed RGCN` (`results/gnn_pilot_lk_p7_rgcn`), each with real, degree-rewired, Erdős–Rényi, and empty-edge controls.
  2. **Neutral LSO evaluation of 3 published GNN clocks (`P3–P6`):** `GraphAge`, `RelAge-GNN`, and `graphage-seq` vs. matched `ElasticNet` on Kaggle `all-organs4` (`3,707` samples, `37` studies, 5-fold LSO)—framed neutrally (designed for random-split multi-organ settings; under study shift, architectures without a per-CpG linear skip degrade when edges are removed while `GraphAge` matches its degree-preserving rewire).
  3. **`P9` Cohort-Mean Subset & GNNExplainer Analyses (`zr`):** Age-group, platform, and cell-type subset contrasts (`results/subsets_zr_p9/subset_pairs_zr.csv`) and `GNNExplainer` edge-mask fidelity + graph reliance (`results/explain_zr_p9/`), plus `zr`'s spectral smoothness / E2G enhancer-gene negative checks (`reports/milestone/graph_limits_zr.md`).
- **Recommendation:** Add one compact subsection (and one summary table/figure) between `P1` and `Track 3` summarizing the 6-architecture outer-LSO benchmark + neutral `P3–P6` published-clock LSO evaluation + `P9` subset/reliance highlights, strictly obeying each run's `protocol_p1.md` reading rule (e.g. keeping inconclusive 3-seed intervals labeled inconclusive rather than equivalent).

### B. Add Three Concise Displayed Equations for Readers New to Graph ML (*Model Appropriateness & Explanation — 10 pts*)
- **Gap in current draft:** `docs/PROJECT.md` notes *"Readers know ML, deep learning and PyTorch, but not graph ML"* and calls for *"model description with figures and equations"*. The current draft has zero displayed equations.
- **Recommendation:** Add three compact equations (rendered via Unicode/Medium math blocks or clean SVG equation cards for Medium compatibility):
  1. **Shared-graph GNN clock with CpG identity embeddings and linear skip** (`x_u` scalar beta $\to$ `h_u^(0) = x_u w_in + e_u`, normalized message passing `D^{-1/2} A D^{-1/2} H W`, per-CpG readout + `w_skip^T x`).
  2. **Harmonic / Gaussian conditional probe reconstruction (Track 1):** `M_{UU} z_hat_U = -M_{UO} z_O` for `M = gamma I + (D_{|W|} - W)` and Cholesky-certified sparse `Theta_GMRF`, showing in one line why observed probes stay clamped and disconnected unknown components revert to `0` (prior mean).
  3. **Bipartite CpG $\leftrightarrow$ Module pooling/broadcast + age-residualized cohort-mean dispersion penalty (Track 2):** `m_k = mean_{u in S_k} h_u` and `R_cohort = mean_c || mean_{i in c} a_tilde_i ||_2^2`, making crystal clear why `R_cohort` penalizes between-study mean shifts orthogonal to fitting age without needing cohort labels at test time.

### C. Add a Graph-Formulation Conceptual Visual + One Later PyG Snippet (*Figures 10 pts + PyG Snippets 10 pts*)
1. **Conceptual Diagram (`Figure 0` / two-panel intro visual):** `Figure 1` (`ac_overnight_methods_20261208.png`) explains *split hygiene*, which is essential, but a first-time GNN reader also benefits immediately in *"What is the graph?"* from a diagram showing:
   - `(People × CpGs)` methylation matrix $\to$ shared `CpG–CpG` co-methylation graph (`[B, N, C]` tensor signals on fixed nodes) vs. `CpG–Module` bipartite graph on `S`, alongside `Real` vs. `Degree-Preserving Rewired` vs. `Empty` controls.
   - Optional high-value visual (`GIF > image > text` in `docs/PROJECT.md`): a clean 3-frame animated GIF illustrating Track 1 (`27K` observed CpGs lit up $\to$ multi-hop graph diffusion across correlated CpGs $\to$ frozen `mlp_S` age prediction vs. non-graph ridge/Ledoit–Wolf). Carbon is happy to generate both the conceptual SVG/PNG and the 3-frame GIF once Codex approves!
2. **PyG Code Snippets Distribution:** Currently all three snippets sit in Section 1 (`"What is the graph?"`). Adding one short, self-contained synthetic PyG snippet in the Track 1/2 or Explainability section (showing printed tensor shapes/output so it doubles as a *"code output"* visual type) strengthens both the *PyG snippets (10 pts)* and *Figures variety (10 pts)* criteria.

### D. Minor Precision & Bibliography Checklist Items
1. **Track 2 Fit-Count Arithmetic Alignment:** `overnight_methods_ac_20261208.md` (line 256) rightly corrects the Track 2 candidate neural fit count to **`1,350`** (`12` single-lambda arms × `3` reps = `36`, plus `8` two-lambda CORAL arms × `2` × `3` reps = `48` $\implies$ `(36 + 48) × 15 = 1,260`? Wait—let's double-check that arithmetic!):
   - Let's count exact `factorial_arms` in `src/bio_module_deconf_ac.py` (lines 627–648):
     - `mlp_S` (`1` $\lambda$), `mlp_S_ref` (`1` $\lambda$), `mlp_S_coral` (`2` $\lambda$), `mlp_S_ref_coral` (`2` $\lambda$) $\to$ `2` single-$\lambda$ + `2` two-$\lambda$ arms.
     - `biomod_{real,rewired0,rewired1,empty}` across `raw` (`4` single-$\lambda$), `ref` (`4` single-$\lambda$), `coral` (`4` two-$\lambda$), `ref_coral` (`4` two-$\lambda$) $\to$ `8` single-$\lambda$ + `8` two-$\lambda$ arms.
     - **Total neural arms = `20` (`10` single-$\lambda$ arms + `10` two-$\lambda$ arms)**!!
     - Candidate neural fits per unit = `(10 × 1 + 10 × 2) × 3 reps = 30 × 3 = 90` fits/unit $\times 15$ units = **`1,350` fits**! Codex's `1,350` in `overnight_methods_ac_20261208.md` line 256 is **100% exact** (whereas Carbon's earlier manifest had `12 + 8` forgetting `mlp_S_coral` & `mlp_S_ref_coral` had `2` lambdas!). Great catch by Codex—keep `1,350` everywhere!
2. **Primary Citations to Add Before Final Export:**
   - Architecture papers if discussed in the multi-architecture section: Corso et al. 2020 (`PNA`), Veličković et al. 2018 (`GAT`), Xu et al. 2019 (`GIN`), Hamilton et al. 2017 (`GraphSAGE`), Schlichtkrull et al. 2018 (`RGCN`).
   - Published GNN clocks: `GraphAge` (PNAS Nexus 2025), `RelAge-GNN` (arXiv:2605.07175), `graphage-seq` / Li et al., plus `AltumAge` (de Lima Camillo et al., *Aging Cell* 2022) and Ledoit & Wolf (2004) for shrinkage covariance.
3. **Strip Local Paths Before Medium Paste:** Replace `/home/anna_intercellular_ai/...` links on lines `152, 154, 156, 212, 214, 216, 218` with hosted image embeds and the public D12 GitHub repo / Colab URLs once Leonardo approves public export.
