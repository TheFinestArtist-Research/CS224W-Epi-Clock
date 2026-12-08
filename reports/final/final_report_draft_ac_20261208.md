By Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren as part of the Stanford CS224W course project.

# Do Graphs Help Epigenetic Clocks?

> **Private narrative draft, 8 December 2026.** The historical comparisons, all four main tracks and the complete rotation extension have passed their recorded audits and are integrated. The complete saved-result workflow also passed a fresh Linux Jupyter kernel with all 35 CSV outputs matching exactly. This is not a published article or a completed Colab submission.

Can relationships between DNA methylation sites make an age predictor more reliable across studies? Epigenetic clocks predict age from methylation measurements, and established clocks show that these measurements carry age-related information. [1](https://link.springer.com/article/10.1186/gb-2013-14-10-r115) Our project asks whether a graph neural network (GNN) can use relationships among sites to improve prediction beyond strong linear and multilayer perceptron (MLP) baselines.

That question has two parts. A GNN might predict age accurately without using the particular biological or statistical relationships encoded by its edges. We therefore compare both **prediction methods** and **graph structures**: does a GNN improve on a well-tuned non-graph model, and does its real graph improve on matched randomized or empty graphs? These comparisons address chronological-age prediction. They do not establish that a model measures biological aging or is suitable for clinical use.

## What is the graph?

Our inputs are beta values at CpG sites, where DNA methylation is measured. A person's measurements form one feature vector. **CpGs are nodes; people are separate examples using the same graph.** A co-methylation edge connects sites whose measurements correlate in the fitting data. A biological-module graph instead connects selected sites to annotation-derived groups.

A graph convolution passes information between neighboring sites and transforms their representations. [3](https://arxiv.org/abs/1609.02907) In our shared-graph implementation, node states have shape `[people, CpGs, channels]`. Each site has a learned identity embedding as well as its measured value, so two sites with the same methylation value need not look identical. The model combines message passing, a site-specific readout and a linear skip connection. The skip gives the neural model direct access to a linear prediction; its presence alone does not guarantee equal capacity or optimization across different model families.

A participant supplies a signal on the same CpG graph used for every participant. In the plain GCN configuration, each standardized methylation value gets a learned value projection and a CpG identity embedding:

$$
h_{b,i}^{(0)}=x_{b,i}v+e_i,\qquad
h^{(\ell+1)}=h^{(\ell)}+\operatorname{Dropout}\!\left(\operatorname{ReLU}\!\left(\operatorname{LayerNorm}\!\left(\operatorname{GCNConv}_{\ell}(h^{(\ell)},E)\right)\right)\right).
$$

PyG accepts the shared `edge_index` with states shaped `[people, CpGs, channels]`. A learned, site-specific readout preserves which CpG contributed; a linear skip also uses the standardized inputs:

$$
\widehat q_b=\sum_i r_i^\top h_{b,i}^{(L)}+w_{\rm skip}^\top x_b+b_{\rm skip},\qquad
\widehat F_b=\mu_F+\sigma_F\widehat q_b,\qquad
\widehat{\mathrm{age}}_b=F^{-1}(\widehat F_b).
$$

Here $F$ is the Horvath age transform; its fitting-set mean and standard deviation restore transformed-age units before conversion to years. The co-methylation GCN uses binary connectivity, without correlation weights. Track 1's imputation operator instead retains signed correlations.


![Shared CpG graph and biological-module formulations](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_concept_ab_codex_20261208.png)

**Synthetic graph formulations.** Each participant supplies a separate signal on the fitting-estimated graph. The readout sketch suppresses the mean/SD restoration made explicit in the equations: the raw network output is standardized transformed age, not years. The bottom panel distinguishes CpG–CpG edges from binary CpG–module incidence. [Full caption](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_concept_ab_codex_20261208.caption.md).

The following small examples illustrate the implementation using our graph helpers and PyTorch Geometric (PyG). [4](https://arxiv.org/abs/1903.02428) They use synthetic standardized features and untrained layers; they produce no research accuracy estimate.

```python
import torch
from graphs import CorrelationGraph

torch.manual_seed(7)
latent = torch.randn(32, 1)
x_fit = latent + 0.05 * torch.randn(32, 8)
graph = CorrelationGraph(threshold=0.45, max_degree=3).fit(x_fit)
```

Only fitting rows construct the graph. The degree cap of three keeps this example small; it is not the research configuration. In a real fold, feature selection, filling and scaling also precede this step and use fitting data only.

```python
from torch_geometric.nn import GCNConv

layer = GCNConv(16, 16, cached=True)
node_states = torch.zeros(4, 8, 16)  # four people, eight shared nodes
updated = layer(node_states, graph.edge_index_)
assert updated.shape == node_states.shape
```

This illustrates one PyG layer, not the complete clock. A degree-preserving rewire tests whether the particular connections matter while retaining each node's degree. A random graph with matched edge count and an empty-edge graph provide additional comparisons. We create a fresh model for each graph, because a cached graph convolution can retain its normalized adjacency.

```python
from graphs import rewire_degree_preserving
from gnn_models import GNNClock

edges = {
    "real": graph.edge_index_,
    "rewired": rewire_degree_preserving(graph.edge_index_, 8, seed=7),
    "empty": torch.empty((2, 0), dtype=torch.long),
}
models = {}
for arm in edges:
    torch.manual_seed(7)
    models[arm] = GNNClock(num_nodes=8, conv="gcn")
```

Matching initial parameters is one part of a controlled comparison. The full experiment also fixes split roles, training budgets and selection rules. The empty-edge GNN retains its architecture and self transformations; it is not interchangeable with the separately fitted MLP. These snippets pass edge indices, not signed correlation weights, to the GCN.

![Real, rewired, random and empty graph controls](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_concept_controls_codex_20261208.png)

**Synthetic topology controls.** Matching degrees or expected edge count retains different properties of the real graph; empty edges retain self transformations in the co-methylation GNN. Track 2 uses two margin-preserving bipartite rewires and has a different empty-edge computation. [Full caption](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_concept_controls_codex_20261208.caption.md).

## Separate studies, separate questions

Our main resource is the public ComputAgeBench dataset. [2](https://huggingface.co/datasets/computage/computage_bench) The project's training matrix contains 7,418 samples from 46 studies, grouped into 44 cohorts after merging studies with shared participants, and a common panel of 180,335 CpGs. Beta values lie between zero and one; missing measurements require explicit handling.

Study-level evaluation asks how a method transfers across collection conditions as well as people. Our original experiments used leave-study-out evaluation, with whole cohorts held out. The milestone also explored feature restriction, model families and graph controls. Those explorations motivated the follow-ups below; they are not independent confirmation of their outcomes. In particular, study variation is a possible explanation for model behavior, not a causal mechanism demonstrated by the milestone.

The final report keeps three evaluation scopes separate:

| Evidence | Evaluation scope | Permitted interpretation |
|---|---|---|
| Original P1/P7 and published-model comparisons | Their original datasets, selectors, seeds and outer-test protocols | Apply each run's fixed reading rule; do not pool incompatible baselines or turn an inconclusive comparison into equivalence. |
| December Tracks 1–3 | Previously used development cohorts, with separate fitting, validation and inner scoring groups | Controlled exploratory comparisons; no new outer-test confirmation. |
| December Track 4 | Frozen final fits evaluated on the external benchmark, previously inspected in P9 | Exploratory external transfer with disclosed exposure. |

For each of the 15 December development units—three fold seeds crossed with five outer folds—we first exclude the designated outer-test fold. The remaining cohorts form six groups: four fit models, one selects settings, and one scores the selected predictions. The outer-test rows are never scored by these runners. We screen up to 2,000 CpGs on fitting rows, then define `S` as the nonzero support of an ElasticNet fitted there with a validation-selected penalty. Scaling, fill statistics and methylation-derived edges also use fitting rows.

These groups are disjoint within a unit, but people and cohorts recur across units. We report each metric as a mean across the 15 units with its descriptive unit SD, and also show the five-fold mean for each seed and SD across the three seed means. Neither SD is a confidence interval over independent studies. A unit's pooled sample MAE and its equal-cohort MAE remain separate; averaging unit-level pooled MAEs does not create a global pooled-sample estimate.

![Evaluation design for the December exploratory follow-ups](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_overnight_methods_20261208.png)

**Figure 1. Evaluation roles and the benchmark phase boundary.** Panel A excludes a whole-cohort outer fold and separates fitting, validation and inner scoring within the remaining cohorts; it produces no new outer-test predictions. Panel B uses new final fitting/validation partitions and verifies saved artifacts before external scoring. Repeated development cohorts and prior P9 benchmark exposure limit confirmation claims. Group sizes are schematic; the five-rotation extension is omitted. [Full caption and scope](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_overnight_methods_20261208.caption.md) · [Reproducible SVG/PNG generator](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/draw_overnight_methods_ac_20261208.py).

Original P1 supports **no useful graph effect within the predeclared ±0.3-year margin** for the default GCN under five-fold ComputAgeBench LSO, with ten seeds and all 44 cohorts. This GCN used 32 hidden channels, two layers and 2,000 fitting-selected CpGs; its co-methylation graph used `|r| ≥ 0.45` and up to ten partners per CpG before symmetrization. Epoch selection used pooled validation age MAE. For **control minus real-graph cohort-mean MAE** (positive favors the real graph), the two-way cluster-robust 90% intervals were [−0.146, 0.229] years for rewiring, [−0.039, 0.259] for Erdős–Rényi and [−0.180, 0.121] for empty edges. All lie inside the margin, and neither directional significance rule was met. Separately, the secondary **pooled sample MAE** was 4.416 ± 0.349 years for the real-graph GCN and 3.353 ± 0.120 for P1's same-run, 2,000-CpG ElasticNet, whose alpha was selected by validation MSE; these are means ± sample SD across ten seeds. The equivalence conclusion concerns the GCN's graph controls, not its comparison with ElasticNet, and is restricted to this model, feature panel, graph construction and LSO experiment. [Historical sources and independent replay](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/historical_p1_provenance_ac_20261208.md).

## What the broader historical experiments add

Beyond the P1 GCN experiment discussed above, P2/P7 asked whether the result changed with PNA, GAT, GIN, GraphSAGE, or a relational GCN. These experiments used the ComputAgeBench training data, the same cohort-held-out partitions, and three seeds (0–2), retaining all 44 cohorts. Within each outer fold, screening selected 2,000 CpGs using inner-training data; preprocessing and co-methylation graphs also used only those rows. Validation MAE selected the neural checkpoint. These were fixed-setting architecture comparisons, rather than a completed nested architecture search.

The table reports **pooled sample MAE in years, mean ± sample SD across three seeds**. The reading in the last column instead follows the original **cohort-equal** graph-control test. ElasticNet fitted in the same runs achieved 3.42 ± 0.17 pooled MAE.

| Architecture | Real graph | Rewired | ER | No edges | Primary graph-control reading |
|---|---:|---:|---:|---:|---|
| PNA | 4.72 ± 0.07 | 4.45 ± 0.32 | 4.71 ± 0.36 | 4.34 ± 0.46 | Inconclusive |
| GAT | 4.91 ± 0.50 | 4.87 ± 0.39 | 4.98 ± 0.74 | 4.88 ± 0.58 | Inconclusive |
| GIN | 4.57 ± 0.09 | 5.25 ± 0.80 | 4.97 ± 0.36 | 4.35 ± 0.22 | Inconclusive |
| GraphSAGE | 4.75 ± 0.56 | 4.40 ± 0.42 | 4.45 ± 0.14 | 4.72 ± 0.39 | Inconclusive |
| RGCN | 4.63 ± 0.56 | 4.67 ± 0.39 | 4.68 ± 0.57 | 4.58 ± 0.49 | Inconclusive |

For each architecture, the primary contrast was control MAE minus real-graph MAE, averaged equally across cohorts and seeds. The uncertainty estimate clustered by both seed–fold and cohort; Holm correction covered the three controls within that architecture. The fixed rule required a positive difference and Holm p < 0.05 against every control to conclude that the graph helped; all-negative differences with the same significance requirement meant it hurt. Only if neither directional rule held did equivalence require every control's 90% interval to lie inside ±0.3 years. All five architecture families were inconclusive: the experiments established neither the required consistent advantage nor equivalence. The low power of these three-seed comparisons is part of that conclusion. The [complete tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/codex_historical_breadth_tables_20261208.md) retain every control contrast and the sensitivity excluding GSE147740.

RGCN added co-methylation, same-gene/same-chromosome, and STRING relations. Its rewired and ER controls acted separately within each relation. The full three-seed result remains primary; seed 0 real/rewired outcomes had already been seen in the pilot, so we also report the separate seeds 1–2 sensitivity. That sensitivity was inconclusive. Relation-label shuffling kept the CpG pairs and was a secondary comparison outside the three-control Holm family.

The secondary GCN graph-construction sweep used ten seeds per cell. The correlation-threshold/partner-cap settings (0.45, 3) and (0.45, 30) were inconclusive. Only (0.80, 10) met the original ±0.3-year equivalence rule on the full cohort set. Its no-edge 90% interval, [-0.2995, 0.0963] years, was just inside the boundary, and the sensitivity excluding GSE147740 was inconclusive. The cap applies before symmetrization, so it is not a maximum final degree. There was no correction across sweep cells. This is a scoped result for one construction and estimator, not evidence that all graph choices are equivalent.

We also evaluated [GraphAge](https://academic.oup.com/pnasnexus/article/4/6/pgaf177/8156039), [RelAge-GNN](https://arxiv.org/abs/2605.07175), and [Li et al.'s graphage-seq](https://arxiv.org/abs/2605.10541) on the separate Kaggle collection: 37 studies and 3,707 samples, with five leave-study-out folds and one published-model run per arm. Whole studies formed the inner validation set. Validation MAE selected the epoch, with patience 20 and an original cap of 100 epochs. These results therefore have no across-seed SD for the published models.

The fixed published-model rule used the study-equal reference-minus-model MAE difference, with a 95% interval clustered over the five outer folds (four degrees of freedom). “Model better/worse” required that interval to exclude zero and a pooled-MAE gap greater than 0.35 years in the same direction. All pairs were descriptive, without multiplicity correction; “no clear difference” does not establish equivalence.

| Published model, real graph | Pooled MAE (years) | Study-equal MAE (years) | Graph-control reading | Versus P6 ElasticNet | Versus refit ElasticNet |
|---|---:|---:|---|---|---|
| GraphAge | 6.20 | 5.81 | Rewired: no clear difference; no edges: unavailable | no clear difference | no clear difference |
| RelAge-GNN | 6.14 | 6.57 | No edges: model better | no clear difference | no clear difference |
| graphage-seq | 5.75 | 6.55 | No edges: model better | model worse | no clear difference |

The ElasticNet versions are distinct: P6 selected its penalty using the published models' inner-training/validation split; the refit version selected it by inner five-fold CV on all outer-training rows, then refit. For graphage-seq versus P6 ElasticNet, the pooled reference-minus-model gap was -0.356 years and the study-equal 95% interval was [-1.552, -0.022], producing “model worse.” The comparison with refit ElasticNet produced “no clear difference.” All real-graph comparisons with LightGBM and the MLP seed ensemble likewise gave no clear difference. The linked tables include every planned pair, including control arms versus P6 ElasticNet.

RelAge and graphage-seq improved over their empty-edge versions under the fixed rule; this tests removing all edges, not superiority to degree-matched rewiring. GraphAge's no-edge arm had no completed folds because of the recorded stall rule, so that contrast is unavailable. All its completed planned comparisons gave no clear difference. Some original RelAge and graphage-seq runs reached the epoch cap. The audited artifacts do not verify completion of the proposed cap-200 sensitivity; the original outcomes remain the reported results.

Finally, the historical interpretability and graph-prior analyses are exploratory. P9 attribution summaries aggregate source-reported explanations; they do not regenerate checkpoints or rankings. All 15 RGCN GNNExplainer attempts failed and cannot support interpretation. Enrichment calculations were checked from reported counts, while gene rankings, annotations, and universe membership remained source inputs. Laplacian and E2G diagnostics summarize 15 correlated inner-validation units: their SDs are neither SDs across three seed means nor outer-test confidence intervals. These diagnostics can motivate later experiments, but do not supply independent biological validation or confirmatory test-set evidence.

## Can matched tuning or blending reveal a useful graph contribution?

Track 3 compares support-restricted MLP and GCN clocks. The real, degree-rewired, random and empty GCNs share a model family and paired model seeds. Each neural arm receives four learning-rate/weight-decay configurations and three fitting repetitions. Validation cohort-mean MAE chooses checkpoints and the configuration ensemble. A historical MLP selected by pooled validation MAE remains a separately labeled reference. ElasticNet and Ridge retain their own documented searches; “matched tuning” here describes the neural comparison, not identical search procedures for every baseline.

A graph model might contribute information even if its standalone error is higher. We therefore blend it with ElasticNet and compare the same procedure with MLP–ElasticNet and linear-model blends. We include both validation-selected weights and a fixed 50/50 blend. Predictions are blended in the project's transformed-age coordinates before conversion to years. This tests complementarity without selecting the weight on scoring outcomes.

The separate rotation extension holds the scoring group fixed, rotates validation among the other five groups, and refits preprocessing and models. It uses fixed 50/50 blends. Its correlated components do not create five additional evaluation datasets. All 15 rotation units are now complete and independently audited, with their full results below. Optional GIN/GraphSAGE expansions are not part of the primary frozen comparison.

<!-- T3N01 -->
Track 3 completed all 15 predefined inner units: three fold seeds × five folds. Each unit excludes its designated outer-test fold and separates fitting, validation and scoring cohorts inside the remaining data. The support MLP and four GCN graph arms received the same four learning-rate/weight-decay configurations and three model repetitions. Checkpoints and configuration choices used validation cohort-mean MAE. ElasticNet and Ridge retained their different linear searches; the historical pooled-selector MLP is a separate one-repetition reference. These are exploratory development comparisons on previously used cohorts.

<!-- T3N02 -->
The tuned support MLP gave a mean of within-unit cohort-mean age MAEs of 3.549 years, compared with 3.759 for the in-run ElasticNet, 3.749 for Ridge, and 3.753 for the real support GCN. The MLP-minus-ElasticNet paired difference was -0.210 years, with lower error in 12/15 units. The historical MLP gave 3.635 years. Its comparison with the tuned ensemble changes both selection and fitting budget, so it does not isolate the validation metric.

<!-- T3N03 -->
The real GCN’s paired differences against rewired, ER and empty-edge GCNs were -0.060, -0.030 and -0.328 years, with lower error in 6/15, 9/15 and 9/15 units. Differences are arm minus reference, so negative favors the arm. Against the tuned MLP, the real GCN’s difference was +0.204 years, with higher error in 11/15 units. The MLP is an alternative architecture; the within-GCN controls are the direct graph comparisons.

<!-- T3N04 -->
Validation-weight EN+MLP and EN+real-GCN blends gave 3.497 and 3.625 years. Their fixed 50/50 counterparts gave 3.527 and 3.611 years. The GCN-blend-minus-MLP-blend differences were +0.128 and +0.084 years, respectively, with the GCN blend higher in 12/15 units in each mode. The validation-weight EN+MLP blend’s difference from ElasticNet was -0.262 years, with lower error in 13/15 units.

<!-- T3N05 -->
The fixed-weight rewired-GCN blend also had lower mean error than ElasticNet: 3.612 years, with a paired difference of -0.147 years. The real-GCN-minus-rewired-GCN blend differences were -0.077 years with validation weights and -0.001 with fixed 50/50 weights. The latter is a small descriptive mean difference, not an equivalence result. Both modes, every graph control, and the Ridge blends remain in the figures and complete tables.

<!-- T3N06 -->
Mean validation-selected component weights were 0.720 for MLP and 0.673 for the real GCN; each had 0/15 zero-weight units. The companion retains all 180 unit/component/mode weight records. An independent replay also verified all 180 distinct Pearson/Spearman validation-error coefficients; their two blend-mode copies gave 360 passing comparisons, with none undefined. These are correlations of validation residuals, not scoring-row correlations. Nonzero weights and correlated errors do not by themselves establish graph-specific or biological complementarity, and the arithmetic audit does not certify weight optimality.

<!-- T3N07 -->
The separate mean of within-unit pooled MAEs was 3.250 years for ElasticNet, 3.129 for the tuned MLP, and 3.298 for the real GCN. This is not a global pooled-sample estimate. The tables retain the original descriptive SD across 15 units, all three five-fold seed means and their separate SD, plus all 45 fixed paired contrasts on both scales. Overlapping units do not support independent-replicate confidence intervals or equivalence claims. Within this search space, the tuned MLP and its ElasticNet blends had lower mean errors than the corresponding real-GCN models; unselected candidate scores and the separately run five-rotation block supply no findings in this section.

![Track 3 selected standalone clocks, cohort-mean age MAE](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track3_verified_ac_20261208/figures/track3_standalone_cohort.png)

*Every selected standalone clock, with the historical one-repetition pooled-selector MLP separated. Points show the three five-fold seed means; bars show their descriptive sample SD, not confidence intervals.*

![Track 3 validation-weight and fixed-weight ElasticNet blends](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track3_verified_ac_20261208/figures/track3_blends_cohort.png)

*All six components appear under both blend modes in fixed order. Predictions are combined in transformed-age space before inversion. The shared horizontal scale makes the two modes directly comparable.*

**Table A. Complete cohort-mean table.** All values are years. The equal mean across the 15 unit values is also the mean of the three seed means. Unit SD and seed-mean SD describe different dispersion.

### Within-unit cohort-mean age MAE

All values below use the cohort-mean scale. The companion retains the separate pooled-scale tables.

#### Selected standalone clocks

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| In-run ElasticNet | 3.759 ± 1.074 | 4.698 | 3.323 | 3.257 | 0.813 |
| Ridge | 3.749 ± 1.039 | 4.581 | 3.248 | 3.416 | 0.726 |
| Tuned support MLP | 3.549 ± 0.979 | 4.350 | 3.197 | 3.100 | 0.695 |
| Real support GCN | 3.753 ± 1.045 | 4.457 | 3.456 | 3.347 | 0.612 |
| Rewired support GCN | 3.813 ± 0.969 | 4.312 | 3.415 | 3.713 | 0.457 |
| ER support GCN | 3.783 ± 1.103 | 4.544 | 3.439 | 3.364 | 0.661 |
| Empty-edge support GCN | 4.081 ± 0.915 | 4.327 | 3.932 | 3.986 | 0.214 |

#### Separate historical reference

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Historical pooled-selector MLP (one repetition) | 3.635 ± 0.927 | 4.269 | 3.403 | 3.233 | 0.556 |

#### Validation-selected component weights

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Validation-weight EN + Ridge | 3.731 ± 1.053 | 4.625 | 3.235 | 3.333 | 0.776 |
| Validation-weight EN + Tuned support MLP | 3.497 ± 1.000 | 4.346 | 3.080 | 3.067 | 0.735 |
| Validation-weight EN + Real support GCN | 3.625 ± 0.984 | 4.364 | 3.257 | 3.253 | 0.640 |
| Validation-weight EN + Rewired support GCN | 3.702 ± 1.003 | 4.311 | 3.126 | 3.668 | 0.593 |
| Validation-weight EN + ER support GCN | 3.650 ± 1.120 | 4.522 | 3.154 | 3.275 | 0.757 |
| Validation-weight EN + Empty-edge support GCN | 3.857 ± 0.946 | 4.305 | 3.397 | 3.870 | 0.454 |

#### Fixed 50/50 blends

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| 50/50 EN + Ridge | 3.676 ± 1.062 | 4.574 | 3.206 | 3.248 | 0.778 |
| 50/50 EN + Tuned support MLP | 3.527 ± 1.054 | 4.433 | 3.086 | 3.061 | 0.785 |
| 50/50 EN + Real support GCN | 3.611 ± 1.039 | 4.450 | 3.187 | 3.195 | 0.727 |
| 50/50 EN + Rewired support GCN | 3.612 ± 0.987 | 4.379 | 3.210 | 3.246 | 0.665 |
| 50/50 EN + ER support GCN | 3.622 ± 1.122 | 4.505 | 3.181 | 3.180 | 0.765 |
| 50/50 EN + Empty-edge support GCN | 3.764 ± 0.858 | 4.374 | 3.484 | 3.435 | 0.529 |

The [complete companion tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track3_results_tables_ac_20261208.md) retain both MAE scales, every fixed contrast, blend-weight metadata and all validation-error correlations.

## Five-rotation extension: complete development results

In the completed five-rotation development extension, the matched rotated MLP had lower descriptive equal-cohort MAE (3.234 years) than rotated ElasticNet (3.475) and the rotated real-graph GCN (3.419). The real GCN minus ElasticNet difference was -0.056 years, while real GCN minus matched MLP was +0.185. With fixed 50/50 ElasticNet blends, the real-GCN blend scored 3.368 versus 3.275 for the matched MLP blend (paired difference +0.093).

The within-GCN topology controls did not yield a consistently lower error for the real graph. On equal-cohort MAE, standalone real-minus-rewired, real-minus-Erdős–Rényi, and real-minus-empty differences were +0.071, -0.028, -0.049 years, respectively. In the fixed 50/50 ElasticNet blends, the corresponding differences were +0.024, -0.035, -0.033. These descriptive directions do not establish equivalence or a general absence of graph information.

On the separate mean within-unit sample-pooled MAE scale, rotated ElasticNet, matched MLP, and real GCN scored 2.938, 2.717, and 2.891 years. Their fixed ElasticNet–MLP and ElasticNet–real-GCN blends scored 2.745 and 2.831, respectively. Standalone real-minus-rewired/ER/empty differences were +0.038/+0.074/-0.034 years; the blend differences were +0.006/+0.013/-0.032. This scale weights samples within a unit and then averages unit MAEs; it is not a global pooled-sample MAE.

Each of the 15 units is one of three fold seeds × five outer-fold contexts. Within each unit, the scoring dataset is fixed at group 1 while validation rotates over groups 0, 2, 3, 4, and 5; each fit uses the other four nonscoring groups. The designated outer-test group is excluded. The five component fits overlap in data and are correlated; they do not create five independent evaluation replicates. The units themselves also share cohorts across seeds.

The neural setting is fixed at `cfg0_lr1e-3_wd1e-4`, repetition 0. Linear regularization is chosen on each rotation's validation rows. Each arm first averages its five transformed-age predictions and then inverts to years. Each fixed 50/50 blend averages the rotated ElasticNet and the named rotated arm in transformed-age space before inversion; no blend weight is selected in this extension.

These are descriptive development comparisons on the existing cohorts. No new outer-test confirmation, inferential graph-effect or equivalence reading follows. Primary Track 3 used a tuned configuration and three repetitions, whereas this extension fixes cfg0 and repetition 0 and changes fitting/selection; the between-track difference is not an estimate of improvement caused by rotation.

### All 13 arms, both MAE scales

Every mean and SD is in years. Mean is the equal-weight average of 15 unit scores. SD units is the sample SD of those 15 scores; SD seed means is the sample SD of three five-fold seed averages. These are different descriptive dispersions, neither a confidence interval. Their means coincide because every seed has five units. Both SDs use denominator n−1.

| Arm | Equal-cohort mean | SD units | SD seed means | Mean within-unit pooled | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| Rotated ElasticNet | 3.475 | 1.115 | 0.929 | 2.938 | 0.675 | 0.343 |
| Rotated Ridge | 3.506 | 1.021 | 0.767 | 2.988 | 0.676 | 0.289 |
| Rotated MLP | 3.234 | 0.881 | 0.708 | 2.717 | 0.623 | 0.273 |
| Rotated GCN real | 3.419 | 1.014 | 0.878 | 2.891 | 0.540 | 0.229 |
| Rotated GCN rewired | 3.348 | 1.044 | 0.881 | 2.853 | 0.663 | 0.369 |
| Rotated GCN Erdős–Rényi | 3.447 | 1.194 | 0.957 | 2.817 | 0.675 | 0.294 |
| Rotated GCN empty | 3.468 | 0.939 | 0.770 | 2.925 | 0.592 | 0.190 |
| 50/50 EN + Ridge | 3.445 | 1.057 | 0.841 | 2.915 | 0.663 | 0.305 |
| 50/50 EN + MLP | 3.275 | 1.030 | 0.852 | 2.745 | 0.672 | 0.356 |
| 50/50 EN + GCN real | 3.368 | 1.073 | 0.933 | 2.831 | 0.618 | 0.311 |
| 50/50 EN + GCN rewired | 3.345 | 1.091 | 0.929 | 2.825 | 0.688 | 0.391 |
| 50/50 EN + GCN Erdős–Rényi | 3.403 | 1.148 | 0.953 | 2.818 | 0.675 | 0.340 |
| 50/50 EN + GCN empty | 3.401 | 1.010 | 0.864 | 2.862 | 0.592 | 0.274 |

### All 29 fixed comparisons, both MAE scales

Deltas are arm minus reference; negative means lower MAE for the arm. Each SD is computed from the paired differences at the indicated level, not from separate-arm SDs. The [full tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/rotations_results_tables_ac_20261208.md) additionally show all three seed means, both grand means, and lower/equal/higher unit counts for every fixed contrast.

#### Each remaining arm minus rotated ElasticNet

| Arm − reference | Equal-cohort delta | SD units | SD seed means | Mean within-unit pooled delta | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| Rotated Ridge − Rotated ElasticNet | +0.032 | 0.280 | 0.210 | +0.050 | 0.214 | 0.122 |
| Rotated MLP − Rotated ElasticNet | -0.240 | 0.300 | 0.226 | -0.221 | 0.240 | 0.190 |
| Rotated GCN real − Rotated ElasticNet | -0.056 | 0.375 | 0.052 | -0.047 | 0.297 | 0.125 |
| Rotated GCN rewired − Rotated ElasticNet | -0.127 | 0.231 | 0.116 | -0.085 | 0.147 | 0.068 |
| Rotated GCN Erdős–Rényi − Rotated ElasticNet | -0.028 | 0.297 | 0.084 | -0.121 | 0.211 | 0.111 |
| Rotated GCN empty − Rotated ElasticNet | -0.007 | 0.418 | 0.173 | -0.013 | 0.394 | 0.162 |
| 50/50 EN + Ridge − Rotated ElasticNet | -0.030 | 0.139 | 0.106 | -0.023 | 0.110 | 0.061 |
| 50/50 EN + MLP − Rotated ElasticNet | -0.199 | 0.151 | 0.108 | -0.192 | 0.127 | 0.094 |
| 50/50 EN + GCN real − Rotated ElasticNet | -0.106 | 0.175 | 0.006 | -0.107 | 0.142 | 0.033 |
| 50/50 EN + GCN rewired − Rotated ElasticNet | -0.130 | 0.117 | 0.051 | -0.113 | 0.077 | 0.053 |
| 50/50 EN + GCN Erdős–Rényi − Rotated ElasticNet | -0.072 | 0.144 | 0.061 | -0.120 | 0.106 | 0.055 |
| 50/50 EN + GCN empty − Rotated ElasticNet | -0.073 | 0.197 | 0.066 | -0.076 | 0.184 | 0.074 |

#### Each other standalone arm minus the matched rotated MLP

| Arm − reference | Equal-cohort delta | SD units | SD seed means | Mean within-unit pooled delta | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| Rotated ElasticNet − Rotated MLP | +0.240 | 0.300 | 0.226 | +0.221 | 0.240 | 0.190 |
| Rotated Ridge − Rotated MLP | +0.272 | 0.287 | 0.093 | +0.271 | 0.264 | 0.068 |
| Rotated GCN real − Rotated MLP | +0.185 | 0.342 | 0.180 | +0.173 | 0.272 | 0.111 |
| Rotated GCN rewired − Rotated MLP | +0.113 | 0.267 | 0.178 | +0.136 | 0.292 | 0.160 |
| Rotated GCN Erdős–Rényi − Rotated MLP | +0.212 | 0.406 | 0.250 | +0.100 | 0.242 | 0.079 |
| Rotated GCN empty − Rotated MLP | +0.234 | 0.308 | 0.123 | +0.208 | 0.347 | 0.121 |

#### Each other fixed 50/50 blend minus the matched ElasticNet–MLP blend

| Arm − reference | Equal-cohort delta | SD units | SD seed means | Mean within-unit pooled delta | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| 50/50 EN + Ridge − 50/50 EN + MLP | +0.169 | 0.169 | 0.020 | +0.170 | 0.176 | 0.065 |
| 50/50 EN + GCN real − 50/50 EN + MLP | +0.093 | 0.193 | 0.114 | +0.085 | 0.168 | 0.095 |
| 50/50 EN + GCN rewired − 50/50 EN + MLP | +0.069 | 0.116 | 0.082 | +0.079 | 0.118 | 0.085 |
| 50/50 EN + GCN Erdős–Rényi − 50/50 EN + MLP | +0.128 | 0.181 | 0.104 | +0.073 | 0.103 | 0.040 |
| 50/50 EN + GCN empty − 50/50 EN + MLP | +0.126 | 0.207 | 0.086 | +0.117 | 0.219 | 0.101 |

#### Within-GCN real graph minus each topology control

| Arm − reference | Equal-cohort delta | SD units | SD seed means | Mean within-unit pooled delta | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| Rotated GCN real − Rotated GCN rewired | +0.071 | 0.328 | 0.112 | +0.038 | 0.296 | 0.140 |
| Rotated GCN real − Rotated GCN Erdős–Rényi | -0.028 | 0.383 | 0.118 | +0.074 | 0.341 | 0.074 |
| Rotated GCN real − Rotated GCN empty | -0.049 | 0.273 | 0.123 | -0.034 | 0.179 | 0.039 |
| 50/50 EN + GCN real − 50/50 EN + GCN rewired | +0.024 | 0.141 | 0.055 | +0.006 | 0.143 | 0.081 |
| 50/50 EN + GCN real − 50/50 EN + GCN Erdős–Rényi | -0.035 | 0.179 | 0.063 | +0.013 | 0.184 | 0.056 |
| 50/50 EN + GCN real − 50/50 EN + GCN empty | -0.033 | 0.124 | 0.070 | -0.032 | 0.084 | 0.042 |

### Figures and verification

[Equal-cohort figure](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/rotations_verified_ac_20261208/score_cohort_mae.svg) · [within-unit pooled figure](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/rotations_verified_ac_20261208/score_pooled_mae.svg). Each file has standalone arms above and fixed 50/50 ElasticNet blends below, in fixed method order. Colored points are five-fold means for seeds 0, 1, and 2; black diamonds show their mean and bars show the sample SD across the three seed means. The bars are descriptive SDs, not confidence intervals. Axes use years; the two panels have separately determined horizontal limits. The full tables retain the distinct SD over 15 units.

Both actual PNGs were inspected at 700×525 pixels. Titles, arm labels, axes, and plotted points fit without overlap or clipping. The legend is small at that size, so its point/bar definitions are repeated here. The close method differences should be read from the numeric tables. The plots do not encode significance or rank methods.

The complete report replayed 390 MAEs, covering 13 ensembles × 15 units × two scales, and retained all 29 fixed contrasts on each scale. Arithmetic matched the saved six-decimal MAEs within 5.1×10⁻⁷ years. This validates saved-prediction arithmetic and declared provenance consistency; it does not independently refit the models or prove every fitting, selection, or raw-data preprocessing step. This full-block interpretation includes all 15 predefined units.

The approved [complete report receipt](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/rotations_verified_ac_20261208/report_receipt.json) has SHA-256 `de81efb7d49659af8781357f9d8fb515d42c26bc51ff3cf478919ebcba84a80a`. The exact numeric ledger for this insertion and the reader paragraph is `agent_exchange/reviews/rotation_final_reporting_20261208/inserts_numeric_provenance.json`; the full-table cell ledger is `agent_exchange/reviews/rotation_final_reporting_20261208/fulltables_numeric_provenance.json`.

## Can a graph recover useful information when probes are missing?

<!-- T1N01 -->
Track 1 compared reconstruction methods using the frozen support-MLP clock (`mlp_S`) under the primary GPL8490/27K mask. All 15 predefined inner units completed: three fold seeds, each with five folds. Each unit excludes its designated outer-test fold, then separates fitting, validation and scoring cohorts inside the remaining data. Clocks were fitted and selected on unmasked data before imputer comparison; the mask itself participates in imputer validation selection. This is therefore an exploratory comparison on previously used development cohorts, not an unseen-mask experiment or a new outer-test evaluation.

![Synthetic eight-node signed imputation example](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_diffusion_teaching_codex_20261208.gif)

**Synthetic imputation example.** The animation shows observed inputs, a signed conditional solve, and clipping/clamping back to methylation values. The disconnected missing component stays at the fitting mean. It illustrates the operator and makes no performance claim. [Caption and exact toy assumptions](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_diffusion_teaching_codex_20261208.caption.md).

<!-- T1N02 -->
Dense Ledoit–Wolf and panel Ridge gave primary cohort-mean age MAEs of 5.508 and 5.495 years, respectively, compared with 16.122 for mean imputation. Each had lower error than mean imputation in 15/15 paired units. The unmasked reference gave 3.999 years. It provides a comparison with available measurements, not a deployable imputer on the sparse platform. Table B retains every method in the fixed inventory, with the reference separated from the imputers.

<!-- T1N03 -->
Real co-methylation diffusion gave 10.995 years. Its mean paired differences against rewired, rewired-plus-permuted-weight and ER diffusion were -4.842, -4.503 and -4.808 years, respectively; it had lower error in 15/15, 14/15 and 15/15 units. Here and below, differences are arm minus reference, so negative favors the arm. Real diffusion had lower descriptive downstream age error than these randomized controls within this setting, while both dense non-graph imputers had lower mean error.

<!-- T1N04 -->
The real mask-aware GNN gave 9.670 years, with paired differences of -4.527, -4.687 and -6.259 years against its rewired, ER and empty-edge controls. It nevertheless had higher error than the mask-aware MLP (7.887 years): the paired difference was +1.783 years, with the GNN higher in 13/15 units. Its differences against dense Ledoit–Wolf and panel Ridge were +4.163 and +4.175 years; it was higher in all 15 units against each. The mask-aware MLP has a different architecture, so that comparison does not isolate the graph alone.

<!-- T1N05 -->
The sparse GMRF result was less consistent: its primary mean was 16.124 years, and its real-minus-rewired difference was -0.645 years, with lower error in 9/15 units. Its variation across units was large. This does not support treating every sparse graph construction as interchangeable, or inferring equivalence from a small average control difference.

<!-- T1N06 -->
Table B reports the original mean ± descriptive SD across 15 units, then the three five-fold seed means and their separate SD. Figure 3a displays the latter dispersion. These overlapping units reuse people and cohorts; neither SD is a confidence interval. The separate mean of within-unit pooled MAEs was 5.472 for dense Ledoit–Wolf, 5.453 for panel Ridge and 9.867 for the real mask-aware GNN. This estimator is not a global pooled-sample MAE. The companion tables retain all 28 predefined paired contrasts on both scales, including unit win/tie/loss counts.

<!-- T1N07 -->
These results support a narrow conclusion: real diffusion and the real mask-aware GNN had lower mean downstream age errors than their listed randomized or empty controls, while dense Ledoit–Wolf, panel Ridge and the mask-aware MLP had lower mean errors than those real-graph methods. The separate native-27K transfer analysis concerns only two healthy-control studies; it cannot turn this development comparison into a general claim about graphs or platforms. All findings here use independently replayed primary-mask age endpoints. Secondary masks and reconstruction MSE require separate certification and supply no findings in this section.

**Table B. Primary GPL8490/27K masking, frozen support-MLP clock.** All values are years. Each unit first averages scoring-cohort MAEs equally; the table then averages all 15 unit values equally. “Unit SD” is the sample SD across those 15 values. Each seed mean averages that seed’s five units; “Seed-mean SD” is the sample SD across the three seed means. Because every seed has five units, both summaries share the same grand mean. The two SDs describe different dispersion and are not inferential uncertainty. Methods remain in the fixed inventory order. GMRF denotes Gaussian Markov random field; ER denotes Erdős–Rényi.

**Unmasked reference (not a deployable imputer)**

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Unmasked reference | 3.999 ± 1.082 | 4.552 | 3.600 | 3.844 | 0.495 |

**All 14 imputation methods**

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Mean imputation | 16.122 ± 4.408 | 17.602 | 15.906 | 14.859 | 1.384 |
| Dense Ledoit–Wolf | 5.508 ± 1.388 | 6.452 | 5.520 | 4.551 | 0.950 |
| Panel Ridge | 5.495 ± 1.395 | 6.451 | 5.515 | 4.518 | 0.967 |
| Co-methylation diffusion | 10.995 ± 5.261 | 11.290 | 14.033 | 7.660 | 3.197 |
| Rewired diffusion | 15.836 ± 5.607 | 15.864 | 19.358 | 12.286 | 3.536 |
| Rewired + permuted weights | 15.497 ± 5.040 | 16.798 | 15.504 | 14.189 | 1.304 |
| ER diffusion | 15.802 ± 5.404 | 15.758 | 19.370 | 12.279 | 3.546 |
| Sparse GMRF | 16.124 ± 7.139 | 15.231 | 21.459 | 11.682 | 4.949 |
| Rewired sparse GMRF | 16.769 ± 8.404 | 14.837 | 23.737 | 11.733 | 6.231 |
| Mask-aware MLP | 7.887 ± 2.568 | 8.701 | 7.902 | 7.059 | 0.821 |
| Mask-aware GNN | 9.670 ± 4.631 | 10.645 | 10.886 | 7.480 | 1.901 |
| Rewired mask GNN | 14.197 ± 4.075 | 14.989 | 14.839 | 12.763 | 1.244 |
| ER mask GNN | 14.357 ± 3.954 | 15.479 | 14.681 | 12.912 | 1.314 |
| Empty-edge mask GNN | 15.929 ± 3.683 | 16.326 | 16.198 | 15.263 | 0.580 |

![Primary-mask age error for all imputers and the unmasked reference](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_verified_ac_20261208/figures/track1_cohort.png)

**Figure 3a. Primary-mask downstream age error.** [Complete cohort panel](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_verified_ac_20261208/figures/track1_cohort.png) shows all 14 imputers and the separately shaded unmasked reference. Points show each seed’s five-fold mean; diamonds and bars show the mean ± sample SD across those three seed means. The original 15-unit SD is retained in Table B. These are descriptive inner-scoring results with prior development exposure; no outer-test performance is displayed.

[Complete pooled and paired tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_tables_ac_20261208.md) retain the second scale and all 28 contrasts. [Numeric source and SHA256 ledger](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_insert_provenance_ac_20261208.json) records the primary-only filter, exact CSV row keys, original values and rounded displays. Frozen implementation and exposure details remain in the [methods companion](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/overnight_methods_ac_20261208.md).

## Do biological modules add more than extra measurements or regularization?

Track 2 replaces purely correlation-derived structure with a bipartite graph over the fixed support `S` and biological modules. The modules use CpG-island/promoter annotations from the [Infinium annotation resource](https://zwdzwd.github.io/InfiniumAnnotation), curated [GenAge](https://genomics.senescence.info/genes/index.html) and [CellAge](https://genomics.senescence.info/cells/) sets, and communities derived from [STRING](https://string-db.org/) associations. [6–9] Two margin-preserving rewires and an empty-edge model test the value of their specific connections.

The design also varies access to reference features and an age-conditioned cohort penalty. Reference features come from outside the screened 2,000-site panel and have low age correlation in fitting data. They are additional measurements, so the matched reference-enabled ElasticNet and MLP comparators receive them too. Low fitting-age correlation does not make them demonstrably age-neutral.

The penalty called `coral` in the implementation measures age-residualized **cohort-mean activation dispersion**. It is not general covariance alignment. Comparing reference access off/on and the penalty off/on helps separate these contributions from graph topology. This observational design does not establish causal deconfounding, and training-age information used by the penalty is not an inference-time input.

Track 2 uses binaryCpG–module incidence $B\in\{0,1\}^{N\times M}$, with $N=|S|$. Its normalized pooling and broadcast operators are

$$
P_{c\to m}=D_m^{-1}B^\top,\qquad P_{m\to c}=D_c^{-1}B.
$$

Degree denominators are clamped at one, leaving isolated rows zero. Within each topology, reference access off/on crosses penalty off/on. On fitting batches, the penalty ridge-residualizes activations against an intercept and standardized transformed age, then averages squared cohort residual means over eligible cohorts and features. Cohorts need four samples and at least two must qualify. This penalizes remaining cohort means; it does not establish causal deconfounding.

<!-- T2N01 -->
Track 2 tested whether annotated modules help age prediction beyond matched graph controls. All 15 predefined inner units completed: three fold seeds and five folds per seed, with each designated outer-test fold excluded. Within the remaining data, fitting, validation and scoring cohorts are disjoint. The units overlap with one another and reuse previously examined development cohorts; these are exploratory inner-scoring results. Each neural arm averages three model repetitions in transformed-age space before conversion to years.

<!-- T2N02 -->
The bipartite graphs connect support CpGs to CpG-island/promoter annotations, curated aging/senescence sets and STRING communities. Two rewires preserve both CpG degrees and module sizes; the empty-edge model retains its self-update path. The four settings cross reference-feature access with a validation-selected age-residualized cohort-mean activation penalty. Reference features are additional measurements selected outside the screened CpG panel using fitting-only missingness and low age correlation, and supplied equally to all reference-enabled comparators. The in-run ElasticNet anchors use the screened panel; neural clocks use its ElasticNet support. The same ElasticNet anchor, fitted without the added cohort penalty, is reused across penalty settings. The graph-control differences below are real minus control, so negative favors the real-module clock.

<!-- T2N03 -->
**No reference features or cohort penalty.** The real-module clock gave cohort-mean MAE 3.730 years, compared with 3.525 for the access- and penalty-matched MLP and 3.759 for this run’s access-matched ElasticNet anchor. Its paired differences against rewire 1, rewire 2 and empty edges were -0.083, -0.138, -0.010 years, with lower error in 10/15, 8/15, 7/15 units, respectively.

<!-- T2N04 -->
**Reference features only.** The real-module clock gave cohort-mean MAE 3.794 years, compared with 3.608 for the access- and penalty-matched MLP and 3.796 for this run’s access-matched ElasticNet anchor. Its paired differences against rewire 1, rewire 2 and empty edges were -0.111, -0.056, -0.013 years, with lower error in 9/15, 9/15, 7/15 units, respectively.

<!-- T2N05 -->
**Cohort penalty only.** The real-module clock gave cohort-mean MAE 3.827 years, compared with 3.580 for the access- and penalty-matched MLP and 3.759 for this run’s access-matched ElasticNet anchor. Its paired differences against rewire 1, rewire 2 and empty edges were -0.011, -0.010, +0.043 years, with lower error in 11/15, 9/15, 7/15 units, respectively.

<!-- T2N06 -->
**Reference features and cohort penalty.** The real-module clock gave cohort-mean MAE 3.954 years, compared with 3.720 for the access- and penalty-matched MLP and 3.796 for this run’s access-matched ElasticNet anchor. Its paired differences against rewire 1, rewire 2 and empty edges were +0.145, -0.023, +0.158 years, with lower error in 7/15, 10/15, 6/15 units, respectively.

<!-- T2N07 -->
For the real-module clock, adding reference features changed cohort-mean MAE by +0.064 years without the penalty and +0.127 with it. Adding the penalty changed it by +0.097 years without reference features and +0.161 with them. These on-minus-off comparisons describe the implemented recipe; they do not identify causal deconfounding. The penalty called `coral` in the code acts on age-residualized cohort-mean activations and is not a general covariance-alignment procedure.

<!-- T2N08 -->
Table C retains all 22 arms, the original mean and descriptive SD across 15 units, all three five-fold seed means, and their separate SD. The companion retains all 41 fixed paired contrasts on both scales, including reference-feature and penalty comparisons for every neural graph control and the MLP. Pooled values are means of within-unit sample-pooled MAEs, not a global pooled-sample estimate. Overlapping units and shared cohorts preclude interpreting these SDs or win counts as independent replications, confidence intervals or equivalence tests. Only scoring age endpoints were independently replayed; no validation-outcome findings are claimed.

**Table C. Biological modules and matched comparator access.** Values are years. Each unit first averages its scoring-cohort MAEs equally; the displayed mean then weights all 15 units equally. Unit SD is the sample SD of those 15 values. Each seed mean averages five units, and seed-mean SD is the sample SD of the three seed means. The complete balanced design gives the same grand mean under either summary, with different descriptive dispersion. Neither SD is a confidence interval. “Reference” denotes extra low-fitting-age-correlation measurements; “penalty” denotes the age-residualized cohort-mean activation penalty. ElasticNet has no penalty variant. All 22 arms are shown in fixed inventory order.

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| In-run ElasticNet | 3.759 ± 1.074 | 4.698 | 3.323 | 3.257 | 0.813 |
| In-run ElasticNet + reference features | 3.796 ± 1.051 | 4.676 | 3.426 | 3.287 | 0.765 |
| MLP (raw) | 3.525 ± 1.025 | 4.318 | 3.148 | 3.109 | 0.687 |
| MLP (reference) | 3.608 ± 0.877 | 4.275 | 3.240 | 3.310 | 0.579 |
| MLP (penalty) | 3.580 ± 1.133 | 4.404 | 3.210 | 3.127 | 0.715 |
| MLP (reference + penalty) | 3.720 ± 1.071 | 4.450 | 3.481 | 3.228 | 0.645 |
| Real modules (raw) | 3.730 ± 0.980 | 4.378 | 3.402 | 3.409 | 0.562 |
| Real modules (reference) | 3.794 ± 0.893 | 4.307 | 3.576 | 3.498 | 0.446 |
| Real modules (penalty) | 3.827 ± 1.007 | 4.371 | 3.409 | 3.701 | 0.493 |
| Real modules (reference + penalty) | 3.954 ± 0.947 | 4.252 | 4.051 | 3.561 | 0.356 |
| Rewire 1 (raw) | 3.813 ± 1.040 | 4.494 | 3.443 | 3.501 | 0.591 |
| Rewire 1 (reference) | 3.905 ± 0.976 | 4.420 | 3.525 | 3.770 | 0.462 |
| Rewire 1 (penalty) | 3.838 ± 0.979 | 4.416 | 3.630 | 3.468 | 0.507 |
| Rewire 1 (reference + penalty) | 3.810 ± 0.913 | 4.370 | 3.451 | 3.609 | 0.491 |
| Rewire 2 (raw) | 3.867 ± 1.017 | 4.502 | 3.681 | 3.419 | 0.565 |
| Rewire 2 (reference) | 3.850 ± 0.976 | 4.481 | 3.590 | 3.479 | 0.549 |
| Rewire 2 (penalty) | 3.837 ± 1.024 | 4.548 | 3.542 | 3.420 | 0.619 |
| Rewire 2 (reference + penalty) | 3.978 ± 0.999 | 4.323 | 3.669 | 3.942 | 0.329 |
| Empty edges (raw) | 3.739 ± 0.866 | 4.296 | 3.373 | 3.548 | 0.490 |
| Empty edges (reference) | 3.807 ± 0.865 | 4.199 | 3.871 | 3.351 | 0.428 |
| Empty edges (penalty) | 3.784 ± 0.871 | 4.244 | 3.768 | 3.340 | 0.453 |
| Empty edges (reference + penalty) | 3.797 ± 0.771 | 4.268 | 3.561 | 3.561 | 0.408 |

![Biological-module clocks and matched controls in every reference-feature and cohort-penalty setting](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_verified_ac_20261208/figures/track2_cohort.png)

**Figure 3b. Biological-module factorial comparison.** [Complete cohort panel](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_verified_ac_20261208/figures/track2_cohort.png) shows the four reference-feature × penalty settings, each with real modules, two margin-preserving rewires, empty edges, the matched MLP and the corresponding ElasticNet anchor without the added cohort penalty. The same ElasticNet row is reused in both panels with the same reference access. In the figure, “unpenalized” means no added cohort penalty; ElasticNet retains its L1/L2 regularization. Seed dots show five-fold means; diamonds and bars show their mean ± sample SD across three seeds. All panels share the same axis. The original 15-unit SD remains in Table C.

[Complete pooled and paired tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_results_tables_ac_20261208.md) retain all 41 fixed contrasts on both scales. [Numeric provenance ledger](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_results_insert_provenance_ac_20261208.json) binds every numerical cell to its source export. The [frozen methods companion](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/overnight_methods_ac_20261208.md) records implementation and prior exposure.

## External transfer: complete benchmark results

Track 4 completed all three final fitting seeds, saved every clock and all 13 imputers, and passed source, artifact-hash and reload checks before benchmark scoring. The scoring phase performed inference without fitting or reselection. Two independent audits then reconstructed the age and AA/composite endpoints from the exported predictions. Prior P9 exposure to this benchmark remains a limitation: this is an exploratory transfer comparison, not a previously unseen confirmatory dataset.

The chronological-age endpoint contains **2,830 unique healthy-control samples from 40 studies**, restricted to the declared Blood/Saliva/Buccal tissues and finite age. Study-equal MAE gives each study equal weight after sample-weighting any platform cells within it. Pooled MAE gives each eligible sample equal weight. The three fitting seeds use the same external samples. Every ± below is the sample SD across those three seeds, not a confidence interval or variation over independent benchmark datasets.

Among the seven standalone clocks, this run's ElasticNet had the lowest mean error on both scales: **5.786 ± 0.304 years study-equal**, compared with **5.865 ± 0.204** for MLP(S) and **6.339 ± 0.139** for the real-graph GCN(S). The GCN-minus-ElasticNet paired study-equal difference was 0.553 ± 0.431 years; the GCN had lower three-seed mean error in 7 of 40 studies. This is a descriptive comparison, not a new significance or equivalence test.

The graph controls did not show a consistent advantage for the real topology. The real GCN's mean study-equal error was higher than the rewired GCN's 6.197 ± 0.046 years and lower than the ER and empty controls' 6.430 ± 0.169 and 6.392 ± 0.225. The validation-selected EN–MLP blend averaged 5.865 ± 0.204 years study-equal MAE, compared with 5.782 ± 0.281 for the validation-selected EN–Ridge blend. The fixed 50/50 EN–MLP blend reached 5.724 ± 0.184 years. Its paired difference from EN was -0.062 ± 0.183 years, with lower error in 19 of 40 studies. The corresponding real-GCN blend averaged 5.944 ± 0.097 years. All selected-weight and fixed-weight blends remain visible in Table D1; the external results were not used to choose their weights.

**Table D1. Complete final-clock benchmark block.** All 19 clocks, three fit seeds, 2,830 HC samples and 40 studies. EN denotes this Track 4 ElasticNet, fitted on the screened panel; S is its nonzero support. Lower MAE is better.

| Clock | Study-equal MAE (years) | Pooled-sample MAE (years) |
|---|---:|---:|
| ElasticNet | 5.786 ± 0.304 | 5.273 ± 0.285 |
| Ridge | 5.885 ± 0.104 | 5.535 ± 0.242 |
| MLP(S) | 5.865 ± 0.204 | 5.508 ± 0.411 |
| GCN(S), real | 6.339 ± 0.139 | 6.006 ± 0.405 |
| GCN(S), rewired | 6.197 ± 0.046 | 5.906 ± 0.114 |
| GCN(S), ER | 6.430 ± 0.169 | 6.048 ± 0.411 |
| GCN(S), empty | 6.392 ± 0.225 | 6.056 ± 0.495 |
| EN + Ridge (validation weight) | 5.782 ± 0.281 | 5.295 ± 0.267 |
| EN + Ridge (fixed 50/50) | 5.785 ± 0.196 | 5.362 ± 0.210 |
| EN + MLP(S) (validation weight) | 5.865 ± 0.204 | 5.508 ± 0.411 |
| EN + MLP(S) (fixed 50/50) | 5.724 ± 0.184 | 5.249 ± 0.145 |
| EN + GCN(S), real (validation weight) | 6.339 ± 0.139 | 6.006 ± 0.405 |
| EN + GCN(S), real (fixed 50/50) | 5.944 ± 0.097 | 5.495 ± 0.094 |
| EN + GCN(S), rewired (validation weight) | 6.165 ± 0.099 | 5.863 ± 0.104 |
| EN + GCN(S), rewired (fixed 50/50) | 5.874 ± 0.170 | 5.450 ± 0.122 |
| EN + GCN(S), ER (validation weight) | 6.392 ± 0.194 | 5.997 ± 0.393 |
| EN + GCN(S), ER (fixed 50/50) | 5.985 ± 0.102 | 5.504 ± 0.048 |
| EN + GCN(S), empty (validation weight) | 6.344 ± 0.144 | 5.991 ± 0.404 |
| EN + GCN(S), empty (fixed 50/50) | 5.956 ± 0.143 | 5.508 ± 0.151 |

![Standalone final clocks on the study-equal healthy-control endpoint](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_standalone.png)

**Figure 4a. Standalone clocks.** Dots show each fit seed; diamonds and bars show their mean and descriptive SD. The [validation-selected blends](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_validation_blends.png) and [fixed 50/50 blends](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_fixed_blends.png) use the same axis scale; all 19 methods appear in Table D1. The [pooled figure](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/hc_pooled_sample_mae.png), [full seed values](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/hc_per_seed.csv) and [27 predeclared paired comparisons on both scales](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/hc_paired_summary.csv) retain the alternative weighting and comparison details.

### Native 27K transfer: age-error comparisons on two studies

The native GPL8490 age endpoint is much smaller: **103 unique eligible HC samples from only two studies**. The benchmark has 145 GPL8490 samples in total, but they are not all eligible healthy controls. The three seeds do not increase the number of studies. These counts limit how broadly this transfer result can be generalized.

For the frozen support MLP clock, mean imputation gave 13.698 ± 0.087 years study-equal MAE. Real co-methylation diffusion gave 8.964 ± 1.858, versus 12.191 ± 0.328 and 12.416 ± 0.226 for its rewired and ER controls. The real mask-aware GNN imputer gave 8.265 ± 0.909, while its rewired, ER and empty controls had means of 12.746, 14.004 and 14.106 years. On these two studies, real-graph diffusion and the real-graph mask-aware GNN had lower mean downstream age errors than their listed randomized or empty counterparts. The mask-aware MLP, panel Ridge and dense Ledoit–Wolf imputers nevertheless had lower mean errors than those two real-graph methods: the mask-aware MLP imputer gave 7.106 ± 0.424, panel Ridge 7.487 ± 1.439, and dense Ledoit–Wolf 7.507 ± 1.437 years. These are downstream age errors; they are not an independent reconstruction-MSE audit.

**Table D2. All 13 imputers applied to the frozen support MLP clock.** Each result uses the same 103 HC samples from two native-27K studies and three fit seeds. All corresponding ElasticNet and fixed 50/50 clock-blend endpoints are retained in the [complete native table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/native_summary.csv); this table shows the support-MLP endpoint.

| Imputer → frozen MLP(S) clock | Study-equal MAE (years) | Pooled-sample MAE (years) |
|---|---:|---:|
| Mean | 13.698 ± 0.087 | 13.474 ± 0.225 |
| Dense Ledoit–Wolf | 7.507 ± 1.437 | 7.468 ± 1.537 |
| Panel Ridge | 7.487 ± 1.439 | 7.443 ± 1.542 |
| Co-methylation diffusion, real | 8.964 ± 1.858 | 8.880 ± 2.044 |
| Diffusion, rewired | 12.191 ± 0.328 | 11.868 ± 0.330 |
| Diffusion, ER | 12.416 ± 0.226 | 12.128 ± 0.176 |
| Sparse GMRF, real | 12.244 ± 0.434 | 11.758 ± 0.337 |
| Sparse GMRF, rewired | 12.460 ± 0.412 | 11.956 ± 0.378 |
| Mask-aware MLP | 7.106 ± 0.424 | 7.221 ± 0.531 |
| Mask-aware GNN, real | 8.265 ± 0.909 | 8.388 ± 1.128 |
| Mask-aware GNN, rewired | 12.746 ± 1.408 | 12.494 ± 1.921 |
| Mask-aware GNN, ER | 14.004 ± 1.253 | 13.929 ± 1.677 |
| Mask-aware GNN, empty | 14.106 ± 0.792 | 14.107 ± 1.458 |

![Native-27K imputation with the frozen support MLP clock](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_mlp_S.png)

**Figure 4b. All 13 imputers on the support-MLP endpoint.** Counts are unique eligible HC samples and studies; the three fitting seeds reuse the same two studies. Separate [ElasticNet](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_enet.png) and [fixed-blend](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_blend50.png) panels retain the other clock endpoints with the same axis scale. Pooled endpoints and all seed values remain in the [complete native table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/native_summary.csv).

### AA endpoints remain distinct from age accuracy

The independent benchmark audit evaluated 24 AA1 and 41 AA2 tasks per clock and fit seed; one of 66 declared tasks was skipped by the fixed eligibility rules. AA1 tests whether mean case prediction-minus-age is greater than zero using a one-sided one-sample t test. AA2 uses a one-sided Welch test of whether case prediction-minus-age is greater than the corresponding HC mean. Benjamini–Hochberg correction is applied separately within each clock, seed and task type, with adjusted p < 0.05 counted as significant. Ordinary AA tasks use ages 18–90 inclusive; the frozen PGS exception removes both age bounds for cases and controls in the whole task. These definitions differ from the healthy-control age endpoint.

The dimensionless composite is `AA2 + AA1 × (1 − max(0, HC median signed error) / HC median absolute error)`. ElasticNet averaged 12.641 ± 2.923 and the real GCN 9.471 ± 1.821; neither is measured in years. The [full AA table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_complete_tables_ac_20261208.md) retains all 19 clocks, significant-task counts, task denominators and seed SDs. These exploratory scores do not establish biological-aging or clinical validity.

Integrated Gradients and enrichment files were produced during fitting, but ranking, gene-universe and annotation checks are still separate from the completed prediction audits. No new enrichment claim is made here.

## What the evidence can support

Our central comparison is whether specified relationships among CpGs contribute beyond strong alternatives under a stated evaluation design. The final discussion must distinguish a real-graph advantage over controls from a general neural-model advantage, a blend benefit from standalone accuracy, and reconstruction quality from downstream age prediction.

Several limits remain even after technically correct execution: reused development cohorts, overlapping units, limited architecture and graph searches, differing linear and neural tuning procedures, GPU nondeterminism, sparse native-platform coverage and prior external-benchmark exposure. The December follow-ups occurred after the earlier planned training cutoff and do not replace the original P1/P7 analyses or the planned fully nested F1a study. They also do not implement F1a's separate Kaggle shared-sample exclusion, so they support no new donor-independent cross-dataset claim.

Within the tested recipes and budgets, real graphs did not provide a consistent advantage over strong non-graph alternatives. The original ten-seed default-GCN comparison met its narrow equivalence rule against graph controls; the broader historical architecture comparisons remained inconclusive. In the December development comparisons, matched support MLPs had lower mean age errors than real-graph clocks, including the separate rotation extension. Biological modules did not show a consistent descriptive advantage over their controls. Real-graph diffusion and mask-aware GNN imputers improved on some graph controls, while dense statistical alternatives had lower downstream age error. Benchmark transfer favored the standalone ElasticNet on mean study-equal age error, and the blend comparisons retained matched non-graph alternatives.

These results distinguish useful prediction from evidence that particular edges help. Their strengths are the retained controls, complete predefined comparisons and independent prediction audits. Their limits include reused and overlapping development cohorts, differing linear and neural searches, only two native-27K studies and prior benchmark exposure. They do not establish universal graph failure, causal explanations or clinical validity.

## Reproduction and submission notes

The [methods companion](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/overnight_methods_ac_20261208.md) records the frozen implementations: primary Tracks 1–3 at `6758b83300e6d1497be5f8f714946d21373210ad`, rotations at `80d67afe351f7fad2ef4d537fdd7a20a5ef6c221`, and Track 4 at `363fc6fae82aa314535f9b05781040e1be97c1f7`. All 45 primary units, all 15 rotation units and all three benchmark fitting seeds completed. The primary and rotation arithmetic checks cover 3,210 and 390 age MAEs respectively, alongside separate benchmark age and AA/composite audits. The [final working-file index](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/README_ac_final_20261208.md) links every complete comparison and its evidence. The earlier results scaffold is retained as planning history.

**Private editorial handoff:** The [course requirements](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/docs/PROJECT.md) call for a private Medium draft link, account name and documented Colab by **10 December, 11:59 p.m. Pacific**. The article must retain the author line, explain graph models to readers familiar with PyTorch, and include clear figures and runnable PyG examples. The Colab must make the reported results reproducible, with public-data access and permitted project code; a fresh Colab-runtime check remains pending. The proposed live-fold plus saved-heavy-results approach still needs the documented course-staff confirmation. Medium link/account and Colab link remain **PENDING**. A PyG contribution is separate extra credit, not an implemented deliverable claimed here. Public release awaits the required review; this file publishes nothing.

The [private reproduction notebook](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/notebooks/ac_final_reproduction_20261208.ipynb) provides synthetic PyG examples, an optional isolated public-data fold and saved-result audit/plotting paths. All 17 default code cells passed in a fresh Jupyter kernel with optional workflows disabled. A separate public-data demonstration completed download, matrix construction and one ElasticNet/GCN fold; fitting took 111.03 minutes on four logical CPUs and all 13 required artifacts were verified. Its numeric matrix matches the production training input exactly, while the two text inputs match after accounting for line endings. A setup correction and an unexplained external SIGTERM retry are documented; scientific settings were unchanged.

The complete enabled saved-result workflow then ran all 17 delivered code cells and one verification cell in a fresh Linux Jupyter kernel against a separate staged package. It passed in 62.70 seconds. All 35 regenerated CSVs were byte-identical to approved originals, all 360 correlation comparisons passed, and the historical replay had zero numeric difference. Fresh benchmark audit contents matched exactly apart from relocated input paths. All 838 source and 977 result members remained unchanged, as did the delivered notebook; the owned kernel exited. The [final verification note](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/reproduction_verified_ac_20261208.md) links the executed notebook, exact receipt and comparisons. The [private source/result packages](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/private_delivery_ac_20261208.md) preserve those inputs. This reproduces saved-result arithmetic and reporting; it does not refit all research models or establish fresh Colab compatibility.

The [existing editorial outline](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/blog/zr/outline_zr.md) and [synthetic snippet module](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/blog/zr/snippets_zr.py) remain supporting materials. Replace local implementation links with appropriate reader-facing references in the submitted article; do not redistribute unlicensed third-party model code or weights.

## References

[1] Steve Horvath. “DNA methylation age of human tissues and cell types.” *Genome Biology*, 2013. [Original article](https://link.springer.com/article/10.1186/gb-2013-14-10-r115).

[2] ComputAge. *ComputAgeBench* dataset card, CC BY-SA 4.0. [Official dataset](https://huggingface.co/datasets/computage/computage_bench). Exact data revision and artifact hashes belong in the reproduction manifest.

[3] Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” ICLR, 2017. [Original paper](https://arxiv.org/abs/1609.02907).

[4] Matthias Fey and Jan Eric Lenssen. “Fast Graph Representation Learning with PyTorch Geometric.” ICLR workshop, 2019. [Original paper](https://arxiv.org/abs/1903.02428).

[5] Mukund Sundararajan, Ankur Taly and Qiqi Yan. “Axiomatic Attribution for Deep Networks.” ICML, 2017. [Original paper](https://proceedings.mlr.press/v70/sundararajan17a.html).

[6] Zhou Lab. *Infinium DNA Methylation BeadChip Annotation*. [Official resource](https://zwdzwd.github.io/InfiniumAnnotation). The frozen local annotation file and its hash, rather than the current website release, identify the run input.

[7] Human Ageing Genomic Resources. *GenAge: The Ageing Gene Database*. [Official resource](https://genomics.senescence.info/genes/index.html).

[8] Human Ageing Genomic Resources. *CellAge: The Cell Senescence Gene Database*. [Official resource](https://genomics.senescence.info/cells/).

[9] STRING Consortium. *STRING functional protein association networks*. [Official resource](https://string-db.org/). The run used the project's cached gene-edge input derived from version12.0; the current site may serve a later release.

[10] GraphAge. *PNAS Nexus*, 2025. [Article](https://academic.oup.com/pnasnexus/article/4/6/pgaf177/8156039); [author/funding correction](https://academic.oup.com/pnasnexus/article/4/9/pgaf294/8256918).

[11] RelAge-GNN. [Preprint](https://arxiv.org/abs/2605.07175).

[12] Li et al. Graphage-seq. [Preprint](https://arxiv.org/abs/2605.10541).

The [primary-reference checks](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/reference_checks_ac_20261208.md) also identify the PNA, GAT, GIN, GraphSAGE and RGCN papers. These references identify model families; the exact frozen local implementations and evaluation protocols define the experiments reported here.
