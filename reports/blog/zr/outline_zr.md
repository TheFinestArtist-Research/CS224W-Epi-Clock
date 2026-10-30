By Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren as part of the Stanford CS224W course project.

# Do Graphs Help Epigenetic Clocks? Blog outline

Draft prepared by zr from commit `7c639d86052bd69cb4ea1ebb2c50230fe6cb703b`. This is a private editorial outline for team review. The prose, figure selection, bibliography and Colab still need review; do not publish before course-staff review and Leonardo's approval.

Audience: readers who know ML, deep learning and PyTorch but are new to graph ML. Target: approximately a ten-minute final article, with short code blocks and visuals doing part of the explanation. The word budgets below are editorial targets, not measured reading times.

## Grading map

| Blog criterion | Where addressed | Evidence or planned deliverable |
|---|---|---|
| Motivation and data/task | Sections 1-2 | Age-regression task, public datasets, cohort-held-out evaluation, leakage boundaries |
| Appropriateness and explanation of models | Sections 2-3 | CpGs as nodes, methylation as features, edge meaning, message passing, baseline and model rationale |
| Insights and results | Sections 4-6 | Graph ablations, architecture comparison, construction sweep, subgroup plots; explanations explicitly pending |
| Figures | Throughout; visual ledger below | Existing pipeline, primary-control plot, subgroup view; planned node/message-passing illustration |
| PyG code snippets | Section 3 and code ledger | Three compact examples grounded in our graph/model code, with runnable synthetic verification |

Source: [project guide, section 3](../../../docs/PROJECT.md). All five blog criteria receive equal weight in that guide. The outline is not a claim that the final grading requirements have already been satisfied.

## 1. Why ask whether edges help? (about 150 words)

Opening question: if a graph-based clock predicts age accurately, how much of that accuracy comes from the edges? Introduce DNA methylation as a feature vector and chronological-age prediction as a regression task. Explain the motivation for connecting related CpGs: correlated features and gene-level relationships may support useful information sharing. Present this as a modeling hypothesis, not a demonstrated biological mechanism.

Explain the two questions separately: does a GNN improve on a strong nongraph baseline, and does the real graph improve on controlled alternatives? Close the opening with the evaluation challenge: samples from a previously unseen study can differ from samples sharing a study with the training set.

Reference candidates: the ComputAgeBench dataset resource and the cited clock papers in [project guide, section 4](../../../docs/PROJECT.md). Verify publication metadata before converting these candidates into numbered references.

## 2. From methylation samples to a graph-learning problem (about 250 words)

- A node is one selected CpG, not a person. Each person's methylation values supply the node features; people share the fold's graph.
- Explain beta values and age labels without assuming an epigenetics background. Standardization and age transformation are preprocessing choices; the model output is not automatically an age in years.
- Show why whole-cohort LSO differs from a random split. Explain donor-overlap grouping and why cohorts, not rows, are the unit held out in our main dataset.
- Walk through inner train -> validation -> outer test: select CpGs, fit imputation/scaling and correlation edges on inner-training rows; select models on validation; score chosen models on held-out cohorts.
- State that ComputAgeBench and the reused Kaggle data answer related but separate questions. Kaggle data are third-party-imputed, include disease cases, and overlap the main dataset; do not call them an independent healthy-only external test.

**Existing visual V1:** [pipeline diagram](../../../figures/fig_pipeline_zr.png). Draft caption: "Within each outer LSO fold, whole cohorts define the held-out test set. Feature selection, preprocessing and graph construction use inner-training rows; validation chooses the model before test scoring. Repeat across the fixed folds and seeds."

Sources: [protocol sections 1-3 and 6](../../plan/protocol_p1.md); [dataset and split scope in the milestone draft](../../milestone/zr/results_draft_zr.md).

## 3. What message passing adds (about 300 words, plus compact code)

Start with a small illustrative CpG graph: a node combines its own state with messages from neighbors. Explain one layer before naming the architecture families. Distinguish learned CpG identity from methylation values, then introduce our residual updates, node-specific readout and linear skip. Explain why ElasticNet and an MLP on the same selected features are useful comparators.

Use GCN as the worked example; briefly contrast attention (GAT), aggregation variants (GIN, GraphSAGE, PNA), and typed relations (RGCN). Detailed model descriptions belong in references or a supplement, not a catalog of acronyms. Our correlation edges describe statistical association and do not demonstrate causality. Typed RGCN's same-gene and STRING edges have different construction rules from co-methylation edges.

**Planned visual V2:** a CpG-node / shared-graph / message-passing / readout diagram. Keep it separate from the existing evaluation pipeline. Do not label the diagram as an existing artifact or as learned biological interactions.

Insert snippets S1-S2 from the code ledger. Source: [graphs.py: CorrelationGraph.fit](../../../src/graphs.py) and [gnn_models.py: GNNClock.forward and make_conv](../../../src/gnn_models.py). Do not present the proposed PyG contribution's future API as already implemented: the current CorrelationGraph has fit(), not the planned transform() interface.

## 4. The graph needs a control group (about 250 words)

Explain the interventions before presenting the results:

| Arm | What it changes | What to explain |
|---|---|---|
| Real | Uses the fold's fitted graph | Features and preprocessing remain paired across arms |
| Rewired | Randomizes pairs, preserving each node's degree | Degree sequence and edge count remain fixed; topology changes |
| Erdos-Renyi | Draws random pairs with the same expected edge count | Exact edge counts and degrees need not match |
| No edges | Removes neighbor edges | The GNN still has its own architecture, linear skip and layer behavior; it is not automatically the MLP baseline |

For RGCN, controls operate on each relation separately; relation-label shuffling is secondary. Clarify that paired initialization does not remove all GPU refit noise. Define the two separate scales before any numerical claim: pooled MAE for sample-weighted performance; cohort-mean paired differences for the primary graph test.

Introduce the prespecified decision in plain language: a directional family conclusion requires agreement across all primary controls; equivalence requires all corresponding intervals to fit within the fixed margin. An inconclusive result is not equivalence. Use the exact current protocol wording and keep confidence level, unit of clustering and seed scope in captions or a nearby note.

Insert S3 here. Source: [protocol sections 3-4 and section 8 RGCN amendments](../../plan/protocol_p1.md).

## 5. What the completed experiments support (about 350 words)

Use [milestone draft Tables A-D](../../milestone/zr/results_draft_zr.md) and its [source audit](../../milestone/zr/sources_zr.json) as the starting point for any displayed number; recheck sources when the final article is assembled. Do not transfer a pooled headline into a cohort-mean inferential sentence.

1. **P1:** the default GCN supports no useful graph effect within its tested scope and prespecified margin. Name the dataset, LSO design, graph definition and seed count next to the claim. It does not establish that graphs never help methylation prediction.
2. **P2/P7 architecture families:** the recorded PNA, GAT, GIN, GraphSAGE and typed RGCN comparisons are inconclusive under their family-level rule. Do not turn an individual comparison into a conclusion about the whole architecture family.
3. **GCN construction sweep:** sparse and dense cells are inconclusive; the strong-correlation cell meets the primary equivalence rule near the margin and becomes inconclusive in the stated cohort-exclusion sensitivity analysis. The sweep does not establish that P1's conclusion holds across constructions. Its design review remains pending in the protocol snapshot.
4. **P3-P6:** GraphAge real versus rewired gives no clear difference; its no-edge comparison is unavailable. RelAge-GNN and graphage-seq improve on their empty-edge variants under the tested settings, which does not establish superiority to randomized edges or ElasticNet. Against matched ElasticNet, the fixed readings are no clear difference for GraphAge and RelAge-GNN, and model worse for graphage-seq. These one-run comparisons do not support equivalence.

**Existing visual V3:** [P1 cohort-control plot](../../../figures/fig_graph_controls_cohort_p1.png). Draft caption: "Default-setting GCN on ComputAgeBench under five-fold LSO, ten seeds. Differences are control minus real-graph cohort-mean MAE; positive favors the real graph. Read significance and equivalence intervals under the prespecified family rule. The conclusion is restricted to this experiment."

**Existing optional V4:** [construction sweep](../../../figures/fig_sweep_lk_p7_sweep.png). Draft caption: "GCN graph-construction cells beside the P1 reference, with ten seeds per cell. Cells are interpreted separately; no correction spans all cells. Two new cells remain inconclusive, so the sweep does not generalize P1's equivalence finding."

**Planned visual V5:** a compact main-text table separating dataset, model, pooled MAE, seed/run scope and inferential reading. Its source rows already exist in the milestone audit; the publication layout itself is not yet created. Preserve separate dataset blocks and show unavailable comparisons explicitly.

## 6. Where errors vary, and what remains uncertain (about 250 words)

**Existing V6:** [age-group plot](../../../figures/fig_subsets_zr_age_group.png). Draft caption: "Descriptive subgroup pooled MAE, calculated within each seed and averaged across seeds, for the existing GCN/PNA/GAT/GIN/GraphSAGE runs and their same-run baselines and controls. These source tables provide no subgroup sample counts or seed-level uncertainty; visual gaps do not establish significance."

**Existing optional appendix V7:** [platform plot](../../../figures/fig_subsets_zr_platform.png), same scope and metric. Draft caption: "Errors across all recorded platforms in these subgroup inputs; descriptive means rather than a platform-specific graph-effect test."

**Existing optional appendix V8:** [cell-type heatmap](../../../figures/fig_subsets_zr_celltype.png). Draft caption: "All cell types in the subgroup inputs, on a shared color scale. Darker cells alone do not demonstrate a graph benefit or harm; group sizes cannot be recovered from these tables. RGCN is outside these inputs."

Use [full existing captions](../../../figures/captions_subsets_zr.md), not just these shortened editorial versions, when assembling the final article. Choose the final subgroup visual for clarity and coverage, not because it makes a preferred model look better.

Discuss default settings versus matched tuning, few seeds and dependent folds, GPU nondeterminism, architecture dependence of empty-edge behavior, and the limitations of reused Kaggle data. Explainability and GenAge/CellAge enrichment are **planned**, not completed findings in this outline. A proposed explanation figure must state its universe, top-N selection, seed treatment and graph controls before interpretation.

## 7. What readers can reproduce (about 150 words)

Explain where the final Colab will obtain public data and our own code, and which expensive results it will load as saved tables under D12. State that the Colab is **planned and not validated by this task**; a fresh-runtime demonstration and TA confirmation of the saved-results approach remain needed. P3-P5 authors' code and weights stay team-internal; do not embed them in the article or public notebook.

Conclude with the scoped contribution: controlled comparisons and careful LSO evaluation can distinguish predictive accuracy from evidence for useful graph structure. Do not claim completed matched tuning, AA1/AA2 experiments, enrichment, robustness experiments or an accepted PyG PR.

## Code ledger and executable examples

[snippets_zr.py](snippets_zr.py) contains synthetic CPU demonstrations using our own code. They do not train a clock, load project data or report research performance. Run from the repo root:

```powershell
py -3.11 -B reports/blog/zr/snippets_zr.py
```

| Snippet | Function / placement | Teaching point | Conditions the final article must retain |
|---|---|---|---|
| S1 | fit_training_graph(), section 3 | One graph fitted across inner-training samples, shared by people | Inputs have already been selected, imputed and standardized using inner-training fits. Synthetic partner cap differs from the research setting. Graph correlations use absolute magnitude for selection but store signed weights. Our GNNClock invocation passes edge_index only; do not imply it consumes those weights. |
| S2 | predict_batch(), section 3 | A batch of people uses one edge_index; output has one value per person | This creates an untrained demonstration model. Outputs are in transformed-age coordinates. Show no accuracy or biological interpretation. GCN static mode does not describe every architecture's batching implementation. |
| S3 | make_control_models(), section 4 | Change graph structure while pairing fresh models' initial parameters | Fresh instances avoid sharing cached GCN normalization across graph arms. Matching parameters alone is not a complete paired training protocol: actual training also needs paired minibatch order, validation selection and model settings. Empty edges still permit GCN self-loop behavior. |

For the final post, excerpt each named function with its required imports and surrounding context, rather than pasting the entire check harness. Keep each block short. These are explanatory wrappers, not new model or graph implementations. Current code sources: [graphs.py](../../../src/graphs.py), [gnn_models.py](../../../src/gnn_models.py).

## Citation and publication handoff

The final prose should use numbered references such as [1], [2], with verified titles, authors, venues, years and direct sources. The following are a bibliography work queue, not finalized references:

- ComputAgeBench: dataset and evaluation setting; verify the pinned dataset resource and its paper metadata.
- Relevant methylation clocks and GraphAge, RelAge-GNN, graphage-seq: neutral descriptions of their tasks and settings, using the papers already identified in the project guide.
- GCN and any architecture explained in detail: cite the original model paper.
- PyTorch Geometric: cite the library paper and document the actual API used.
- Clustered inference and equivalence: retain the sources underlying the fixed protocol, explaining the practical meaning without expanding the article into a statistics tutorial.

Our internal protocol, results CSVs and provenance are evidence for our experiments, not substitutes for literature references. See [results index](../../../results/INDEX_zr.md) for navigation. No external publication metadata was newly verified in this outline task.

Before final assembly: team review of claims and figure choices; Leonardo review of the milestone results and sweep design; complete the bibliography; test the public Colab and confirm D12 with a TA; review exactly which code/data artifacts may be redistributed. Confirm the final author names/order and Medium account with the team. Keep the article private until staff review and publication approval.
