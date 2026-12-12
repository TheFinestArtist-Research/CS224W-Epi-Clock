By Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren as part of the Stanford CS224W course project.

# Do Graphs Help Epigenetic Clocks?

> **Private editorial note.** This shorter article contains the reviewed historical, Track 1 and Track 4 findings. Track 2, Track 3, rotations and the final conclusion remain placeholders. Keep the [detailed working draft](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/final_report_draft_ac_20261208.md) as the reference. Do not publish before course-staff review.

<!-- R01 -->
An epigenetic clock predicts age from DNA methylation measurements. Established clocks show that these measurements carry age-related information [1]. Our question is whether relationships between measurement sites help a model predict age across studies. A graph neural network could learn from these relationships—but an accurate graph model alone does not show that its particular edges are useful.

<!-- R02 -->
We therefore ask two questions: does a graph model improve on strong linear and multilayer perceptron (MLP) baselines, and does its real graph improve on randomized or empty graphs? We examine ordinary age prediction, missing measurements and transfer across studies. These are chronological-age endpoints; they do not establish biological-aging or clinical validity.

## CpGs are the nodes; people are the examples

<!-- R03 -->
Each person provides methylation beta values, between zero and one, at CpG sites. **CpGs are nodes; people are independent prediction examples sharing one graph.** A co-methylation graph connects sites that correlate across fitting samples. Graph convolution mixes a site's representation with those of its neighbors [3]. It does not connect one participant to another.

![Shared CpG graph and biological-module formulations](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_concept_ab_codex_20261208.png)

<!-- R04 -->
**Figure 1. One graph, many methylation signals.** The upper panel shows the shared CpG graph; the lower panel introduces CpG–module connections. This is a synthetic schematic. The readout also restores the fitted mean and standard deviation of transformed age before inversion to years. [Full caption](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_concept_ab_codex_20261208.caption.md).

<!-- R05 -->
Our GCN starts with a learned projection of each standardized methylation value plus a CpG identity embedding. Residual message-passing layers update these states. A site-specific readout preserves which CpG contributed, while a linear skip supplies a direct prediction from the inputs. The network predicts standardized transformed age: we restore transformed-age units, then apply the inverse age transform [1]. This GCN uses binary connectivity, without correlation weights. The [equations and implementation companion](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/codex_equations_and_pyg_insert_20261208.md) gives the full computation.

<!-- R06 -->
These three examples run in the [notebook's prepared environment](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/notebooks/ac_final_reproduction_20261208.ipynb), using project helpers and PyTorch Geometric (PyG) [4]. They use synthetic features and untrained layers. First, construct edges from fitting rows only:

```python
import torch
from graphs import CorrelationGraph

torch.manual_seed(7)
latent = torch.randn(32, 1)
x_fit = latent + 0.05 * torch.randn(32, 8)
graph = CorrelationGraph(threshold=0.45, max_degree=3).fit(x_fit)
```

<!-- R07 -->
The small degree cap is for demonstration. Research preprocessing, feature selection and graph construction all use fitting rows. PyG applies the shared edges to states shaped `[people, CpGs, channels]`:

```python
from torch_geometric.nn import GCNConv

layer = GCNConv(16, 16, cached=True)
node_states = torch.zeros(4, 8, 16)  # four people, eight shared nodes
updated = layer(node_states, graph.edge_index_)
assert updated.shape == node_states.shape
```

<!-- R08 -->
To test specific connections, we preserve node degrees while rewiring edges. We also use Erdős–Rényi (ER) random graphs with matched expected edge counts and empty graphs. Each topology needs a fresh cached convolution; here matching seeds gives the models matching initial parameters:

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

![Real, rewired, random and empty graph controls](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_concept_controls_codex_20261208.png)

<!-- R09 -->
**Figure 2. What each control preserves.** The empty-edge GCN retains self transformations and its readout, so it is not interchangeable with an MLP. Training budgets, splits and selection rules must also be controlled. [Full caption, including the distinct module controls](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_concept_controls_codex_20261208.caption.md).

## What the original study-held-out experiments established

<!-- R10 -->
Our main resource is public ComputAgeBench [2]. The training matrix contains 7,418 samples from 46 studies, merged into 44 cohorts where participants overlap, and 180,335 shared CpGs. Leave-study-out (LSO) evaluation holds out whole cohorts, testing transfer across collection settings as well as people. Feature selection and graph estimation happen inside each training fold.

<!-- R11 -->
The original P1 experiment supports **no useful graph effect within the predeclared ±0.3-year margin** for one default GCN: ten seeds, five-fold ComputAgeBench LSO, all 44 cohorts, 2,000 selected CpGs, two layers and 32 hidden channels. Its graph used `|r| ≥ 0.45` and up to ten partners before symmetrization. The 90% intervals for control-minus-real cohort-mean MAE were [−0.146, 0.229] years for rewiring, [−0.039, 0.259] for ER and [−0.180, 0.121] for empty edges. All fit inside the margin; neither directional rule was met. This equivalence concerns those graph controls, not all GNNs or the ElasticNet comparison. [Full P1 evidence](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/historical_p1_provenance_ac_20261208.md).

Separately, P1's pooled sample MAE was 4.416 ± 0.349 years for the real GCN and 3.353 ± 0.120 for its same-run, 2,000-CpG ElasticNet, with SD across ten seeds. Neural checkpoints used validation age MAE; this ElasticNet selected its penalty by validation MSE. That baseline comparison and the graph-equivalence result answer different questions.

<!-- R12 -->
P2/P7 extended the fixed-setting comparison to five architectures, with three seeds each and all cohorts retained. The complete primary four-arm inventory is below. Pooled sample MAE weights people equally; the graph-control decision instead uses the original cohort-equal rule, with clustering by seed–fold and cohort and Holm correction over three controls.

| Architecture | Real | Rewired | ER | Empty | Graph-control reading |
|---|---:|---:|---:|---:|---|
| PNA | 4.72 ± 0.07 | 4.45 ± 0.32 | 4.71 ± 0.36 | 4.34 ± 0.46 | Inconclusive |
| GAT | 4.91 ± 0.50 | 4.87 ± 0.39 | 4.98 ± 0.74 | 4.88 ± 0.58 | Inconclusive |
| GIN | 4.57 ± 0.09 | 5.25 ± 0.80 | 4.97 ± 0.36 | 4.35 ± 0.22 | Inconclusive |
| GraphSAGE | 4.75 ± 0.56 | 4.40 ± 0.42 | 4.45 ± 0.14 | 4.72 ± 0.39 | Inconclusive |
| RGCN | 4.63 ± 0.56 | 4.67 ± 0.39 | 4.68 ± 0.57 | 4.58 ± 0.49 | Inconclusive |

<!-- R13 -->
**Table 1. Pooled MAE in years, mean ± SD across three seeds.** These inconclusive results establish neither the required advantage nor equivalence. The [complete historical tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/codex_historical_breadth_tables_20261208.md) preserve every contrast, RGCN's secondary relation-label shuffle, its prior seed-0 exposure and sensitivities. The secondary ten-seed GCN construction sweep was inconclusive for `(0.45, 3)` and `(0.45, 30)`; `(0.80, 10)` met equivalence only at the margin's edge, with an inconclusive cohort-exclusion sensitivity.

RGCN adds typed co-methylation, same-gene/same-chromosome and STRING relations; its randomized controls act separately within relations. The separate seeds 1–2 sensitivity was also inconclusive. The construction sweep changes correlation threshold and partner cap, not the model family. It had no correction across cells and cannot establish that arbitrary graph constructions are equivalent.

<!-- R14 -->
We also ran GraphAge [5], RelAge-GNN [6] and Li et al.'s graphage-seq [7] on their own Kaggle collection under five-fold LSO: 37 studies, 3,707 samples, one run per arm. This reused collection is not an independent external test. The published models have no across-seed SD. Their fixed rule requires a study-equal 95% interval excluding zero and a pooled-MAE gap over 0.35 years in the same direction.

| Published model | Pooled MAE, years | Graph-control reading | Versus P6 ElasticNet | Versus refit ElasticNet |
|---|---:|---|---|---|
| GraphAge | 6.20 | Rewired: no clear difference; empty unavailable | No clear difference | No clear difference |
| RelAge-GNN | 6.14 | Better than empty | No clear difference | No clear difference |
| graphage-seq | 5.75 | Better than empty | Model worse | No clear difference |

<!-- R15 -->
**Table 2. Original published-model comparisons.** P6 ElasticNet selected its penalty on the published-model validation split; refit ElasticNet used inner five-fold CV on all outer-training rows before refitting. They are distinct baselines. Removing edges tests a different question from degree-matched rewiring. GraphAge's empty arm stalled; some other runs reached the epoch cap. [All planned pairs and limitations](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/codex_historical_breadth_tables_20261208.md) remain available. “No clear difference” is not equivalence.

All real-graph comparisons with LightGBM and the MLP seed ensemble also gave no clear difference. These published-model pairs were descriptive, without multiplicity correction. Validation selected the epoch; the original results remain primary, with no verified completion claim for the proposed longer-training sensitivity.

## Follow-up questions, with a different evaluation scope

<!-- R16 -->
December Tracks 1–3 use previously explored development cohorts. Each of 15 units—three fold seeds × five folds—first excludes its outer-test fold. Of the remaining six cohort groups, four fit models, one selects settings and one scores predictions. Fitting rows determine preprocessing, up to 2,000 screened CpGs, and the nonzero ElasticNet support `S`. These runners produce no new outer-test predictions.

<!-- R17 -->
People and cohorts recur across units. We retain SD across all 15 units and separately calculate each seed's five-fold mean and SD across those three means. Neither is a confidence interval. Cohort-mean MAE gives scoring cohorts equal weight; the separate average of within-unit pooled MAEs is not a global pooled-sample estimate.

![Evaluation roles and external transfer phase](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_overnight_methods_20261208.png)

<!-- R18 -->
**Figure 3. Separate fitting, selection and scoring roles.** Development groups overlap across units. Final benchmark fits are frozen before external scoring, but the benchmark had prior P9 exposure. [Methods and exposure details](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/overnight_methods_ac_20261208.md).

> **EDITORIAL PLACEHOLDER — Track 3, 150–180 words after full audit.** Explain matched neural tuning, all four GCN topologies, the historical MLP reference and both validation-selected/fixed blends. Insert the complete figure and table links; report both MAE scales, paired denominators and weights. Linear searches differ from neural searches. Do not imply new outer-test confirmation.

> **EDITORIAL PLACEHOLDER — Rotations, 80–100 words after its own full audit.** Explain fixed scoring cohorts, five training/validation allocations and fixed 50/50 blends. Keep every predefined arm. Correlated fitted components are not additional evaluation datasets. Omit this result paragraph if its independent complete block is unavailable.

## Can relationships recover missing measurements?

<!-- R19 -->
Track 1 applies the primary GPL8490/27K mask to development samples, then compares imputers through a frozen support-MLP clock. The clock was selected on unmasked data; imputer selection used the masked validation endpoint. This tests downstream age error under a known mask, not unseen-mask transfer.

Every imputer restores genuinely observed beta values, clips predictions to the valid range and uses the same fitted scaling. The comparison includes dense statistical alternatives, sparse graph operators and neural imputers. A lower age error here does not by itself establish better recovery of every missing methylation value.

![Synthetic signed imputation animation](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_diffusion_teaching_codex_20261208.gif)

<!-- R20 -->
**Figure 4. Synthetic missing-probe example.** Signed correlations enter a conditional solve; outputs are clipped and observed values restored. A disconnected missing component stays at the fitting mean. This illustrates the operator, not measured performance. [Toy assumptions](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_diffusion_teaching_codex_20261208.caption.md).

<!-- R21 -->
Across the complete 15 units, panel Ridge and dense Ledoit–Wolf reached cohort-mean age MAEs of **5.495 ± 0.967** and **5.508 ± 0.950 years**, versus **16.122 ± 1.384** for mean imputation. Here ± is SD across the three seed means. Both dense methods had lower error than mean imputation in every paired unit.

<!-- R22 -->
Real diffusion (**10.995 ± 3.197**) and the real mask-aware GNN (**9.670 ± 1.901**) had lower mean error than their listed randomized or empty counterparts. Yet the dense methods and mask-aware MLP (**7.887 ± 0.821**) had lower mean error than both. The MLP has a different architecture, so that comparison alone does not isolate topology. Sparse GMRF varied widely; its small mean real–rewired difference does not establish equivalence.

![Every primary-mask imputer and the separate unmasked reference](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_verified_ac_20261208/figures/track1_cohort.png)

<!-- R23 -->
**Figure 5. All 14 imputers and the unmasked reference.** Dots are seed means; diamonds/bars show their mean ± SD. The unmasked reference is not deployable on the sparse platform. [Complete table, including 15-unit SD](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_insert_ac_20261208.md) and [all 28 paired contrasts on both MAE scales](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_tables_ac_20261208.md) retain every method. These findings concern primary-mask age prediction; secondary masks and reconstruction MSE supply no findings here.

> **EDITORIAL PLACEHOLDER — Track 2, 120–150 words after full audit.** Explain the biological-module graph, both margin-preserving rewires and empty topology, crossed with reference-feature access and the age-conditioned cohort-mean penalty. Keep matched EN/MLP controls and all factorial cells visible. Separate topology, extra measurements and regularization; infer no causal deconfounding or independent validation from recovery of a set used to construct the graph.

## Transfer to the benchmark

<!-- R24 -->
Track 4 froze final clocks and imputers before benchmark inference, with no external reselection. The healthy-control age endpoint contains **2,830 unique samples from 40 studies**, with eligible Blood/Saliva/Buccal tissues and finite age. Study-equal MAE weights studies equally after sample-weighting their platform cells. Every ± here is SD across three fitting seeds on the same benchmark, not uncertainty over new studies. Prior P9 exposure makes this exploratory transfer.

<!-- R25 -->
This Track 4 ElasticNet had the lowest mean error among standalone clocks: **5.786 ± 0.304 years** study-equal MAE, versus **5.865 ± 0.204** for MLP(S) and **6.339 ± 0.139** for real GCN(S). The real GCN was higher than rewired and lower than ER/empty controls. This pattern provides no consistent real-topology advantage; it is a descriptive comparison, not a significance or equivalence result.

![All standalone benchmark clocks](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_standalone.png)

![Every validation-selected blend](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_validation_blends.png)

![Every fixed 50/50 blend](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_fixed_blends.png)

<!-- R26 -->
**Figure 6. All 19 standalone and blended clocks, on a common axis scale.** Dots show fit seeds; bars show descriptive SD. The [complete benchmark tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_complete_tables_ac_20261208.md) retain pooled MAE; the [paired table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/hc_paired_summary.csv) retains all 27 predeclared comparisons on both scales.

<!-- R27 -->
The validation-selected EN–MLP blend averaged **5.865 ± 0.204**, versus **5.782 ± 0.281** for EN–Ridge. Fixed 50/50 EN–MLP gave **5.724 ± 0.184**, a paired difference from EN of **−0.062 ± 0.183 years**, with lower error in 19/40 studies. Its corresponding real-GCN blend gave **5.944 ± 0.097**. Benchmark results selected none of these weights.

<!-- R28 -->
Native 27K transfer is narrower: **103 eligible healthy-control samples from only two studies**. With the frozen MLP(S) clock, real diffusion and mask-GNN gave **8.964 ± 1.858** and **8.265 ± 0.909 years**, lower mean errors than their listed randomized/empty counterparts. Mask-MLP (**7.106 ± 0.424**), panel Ridge (**7.487 ± 1.439**) and dense Ledoit–Wolf (**7.507 ± 1.437**) were lower still. Three fitting seeds do not increase the study count.

![All native-27K imputers evaluated through the frozen support MLP clock](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_mlp_S.png)

<!-- R29 -->
**Figure 7. All 13 native-27K imputers.** Study-equal age MAE on the same two studies; dots/bars show fit seeds and their descriptive SD. The [ElasticNet panel](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_enet.png), [fixed-blend panel](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_blend50.png) and [complete native table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/native_summary.csv) preserve the other endpoints. These are age errors, not reconstruction-MSE validation.

<!-- R30 -->
The [AA/composite appendix](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_results_insert_ac_20261208.md#aa-endpoints-remain-distinct-from-age-accuracy) addresses a different endpoint from chronological-age accuracy; its composite is dimensionless. The complete definitions and all clock results appear in that companion. Attribution and enrichment checks do not supply a new biological-mechanism claim here.

> **EDITORIAL PLACEHOLDER — Final conclusion, 100–120 words after complete-block review.** Integrate the historical scope and all completed follow-ups. Distinguish topology from architecture, blending from standalone accuracy, and downstream prediction from reconstruction. Retain development reuse, overlapping units, limited search, two-study native coverage and prior benchmark exposure. These follow-ups do not replace the original outer-test results or the planned fully nested F1a experiment. Make no universal graph, causal or clinical claim.

## References

[1] Steve Horvath. “DNA methylation age of human tissues and cell types.” *Genome Biology*, 2013. [Article](https://link.springer.com/article/10.1186/gb-2013-14-10-r115).

[2] ComputAge. *ComputAgeBench*, public dataset, CC BY-SA 4.0. [Dataset card](https://huggingface.co/datasets/computage/computage_bench).

[3] Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” ICLR, 2017. [Paper](https://arxiv.org/abs/1609.02907).

[4] Matthias Fey and Jan Eric Lenssen. “Fast Graph Representation Learning with PyTorch Geometric.” ICLR workshop, 2019. [Paper](https://arxiv.org/abs/1903.02428).

[5] GraphAge. *PNAS Nexus*, 2025. [Article](https://academic.oup.com/pnasnexus/article/4/6/pgaf177/8156039).

[6] RelAge-GNN. [Paper](https://arxiv.org/abs/2605.07175).

[7] Li et al., graphage-seq. [Paper](https://arxiv.org/abs/2605.10541).

> **Private editorial handoff.** Replace local links with approved reader destinations during submission preparation. Medium draft link, account name and fresh Colab link remain pending. The [notebook notes](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/notebooks/README_ac_final_reproduction_20261208.md) distinguish passing saved-result replays for Tracks 1/4 from a fresh Jupyter/Colab run; the CPU demo was still active at this handoff. Recheck these statuses before delivery. The live-fold plus saved-heavy-results approach still requires documented course-staff confirmation. No publication or upload is performed by this draft. The adjacent source-to-claim sidecar pins this candidate and its approved inputs; regenerate it after substantive edits.
