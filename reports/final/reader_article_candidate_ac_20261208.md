By Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren as part of the Stanford CS224W course project.

# Do Graphs Help Epigenetic Clocks?

> **Private editorial note.** This article contains the reviewed historical results, all four main follow-up tracks and the completed rotation sensitivity. Keep the [detailed working draft](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/final_report_draft_ac_20261208.md) as the reference. Do not publish before course-staff review.

<!-- R01 -->
An epigenetic clock predicts age from DNA methylation measurements. Established clocks show that these measurements carry age-related information [1]. Our question is whether relationships between measurement sites help a model predict age across studies. A graph neural network could learn from these relationships—but an accurate graph model alone does not show that its particular edges are useful.

<!-- R02 -->
We therefore ask two questions: does a graph model improve on strong linear and multilayer perceptron (MLP) baselines, and does its real graph improve on randomized or empty graphs? We examine ordinary age prediction, missing measurements and transfer across studies. These are chronological-age endpoints; they do not establish biological-aging or clinical validity.

## CpGs are the nodes; people are the examples

<!-- R03 -->
Each person provides methylation beta values, between zero and one, at CpG sites. **CpGs are nodes; people are separate prediction examples sharing one graph.** A co-methylation graph connects sites that correlate across fitting samples. Graph convolution mixes a site's representation with those of its neighbors [3]. It does not connect one participant to another.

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
| [PNA](https://arxiv.org/abs/2004.05718) | 4.72 ± 0.07 | 4.45 ± 0.32 | 4.71 ± 0.36 | 4.34 ± 0.46 | Inconclusive |
| [GAT](https://arxiv.org/abs/1710.10903) | 4.91 ± 0.50 | 4.87 ± 0.39 | 4.98 ± 0.74 | 4.88 ± 0.58 | Inconclusive |
| [GIN](https://arxiv.org/abs/1810.00826) | 4.57 ± 0.09 | 5.25 ± 0.80 | 4.97 ± 0.36 | 4.35 ± 0.22 | Inconclusive |
| [GraphSAGE](https://arxiv.org/abs/1706.02216) | 4.75 ± 0.56 | 4.40 ± 0.42 | 4.45 ± 0.14 | 4.72 ± 0.39 | Inconclusive |
| [RGCN](https://arxiv.org/abs/1703.06103) | 4.63 ± 0.56 | 4.67 ± 0.39 | 4.68 ± 0.57 | 4.58 ± 0.49 | Inconclusive |

<!-- R13 -->
**Table 1. Pooled MAE in years, mean ± SD across three seeds.** These inconclusive results establish neither the required advantage nor equivalence. The [complete historical tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/codex_historical_breadth_tables_20261208.md) preserve every contrast, RGCN's secondary relation-label shuffle, its prior seed-0 exposure and sensitivities. The secondary ten-seed GCN construction sweep was inconclusive for `(0.45, 3)` and `(0.45, 30)`; `(0.80, 10)` met equivalence only at the margin's edge, with an inconclusive cohort-exclusion sensitivity.

RGCN adds typed co-methylation, same-gene/same-chromosome and STRING relations; its randomized controls act separately within relations. The separate seeds 1–2 sensitivity was also inconclusive. The construction sweep changes correlation threshold and partner cap, not the model family. It had no correction across cells and cannot establish that arbitrary graph constructions are equivalent.

<!-- R14 -->
We also ran GraphAge [5], RelAge-GNN [6] and Li et al.'s graphage-seq [7] on the separate Kaggle collection under five-fold LSO: 37 studies, 3,707 samples, one run per arm. This reused collection is not an independent external test. The published models have no across-seed SD. Their fixed rule requires a study-equal 95% interval excluding zero and a pooled-MAE gap over 0.35 years in the same direction.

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

<!-- R31 -->
Across 15 overlapping development units (three fold seeds × five folds), MLP and all four GCN topologies received matched neural tuning and three-repetition ensembles; linear searches differed. The historical one-repetition, pooled-selector MLP remains separate. Cohort-mean MAE was **3.549 ± 0.695 years** for the tuned support MLP, **3.759 ± 0.813** for this run’s ElasticNet, and **3.753 ± 0.612** for the real GCN (± SD across three seed means). The separate mean within-unit pooled MAEs were **3.129**, **3.250** and **3.298**, respectively.

Validation-weight EN+MLP and EN+real-GCN blends reached cohort means **3.497** and **3.625**; fixed 50/50 blends reached **3.527** and **3.611**. Mean selected component weights were **0.720** for MLP and **0.673** for GCN. The fixed GCN blend’s real-minus-rewired difference was **−0.001 years** (negative favors real), a descriptive gap that does not establish equivalence. All real, rewired, ER and empty graphs, both blend modes and all 45 contrasts per scale remain in the [complete tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track3_results_tables_ac_20261208.md). SDs, paired denominators, weights and validation-error correlations accompany them. Reused cohorts and overlapping units make these exploratory comparisons, not new outer-test confirmation.

![All tuned standalone clocks and the separate historical MLP reference](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track3_verified_ac_20261208/figures/track3_standalone_cohort.png)

![All six components under validation-selected and fixed-weight blending](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track3_verified_ac_20261208/figures/track3_blends_cohort.png)

<!-- R32 -->
**Figure 4. Tuning and blending, with every graph control.** Upper: standalone clocks, with the historical MLP separate. Lower: validation-selected and fixed-weight blends. Dots show five-fold seed means; bars show their descriptive SD. Both blend modes retain all six components on a shared scale. Predictions combine in transformed-age space before inversion. [Full tables and both MAE scales](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track3_results_tables_ac_20261208.md).

<!-- R36 -->
Within each of 15 development units, scoring cohorts stayed fixed across five correlated fitting/validation allocations. Predictions were averaged in transformed-age space before inversion. Equal-cohort MAE (mean ± SD across three seed means) was 3.475±0.929 years for rotated ElasticNet, 3.234±0.708 for matched MLP and 3.419±0.878 for real GCN. Fixed 50/50 ElasticNet blends scored 3.275±0.852 with MLP and 3.368±0.933 with real GCN. Mean within-unit pooled MAEs were 2.938, 2.717, 2.891 for ElasticNet, MLP and real GCN. Topology-control differences were mixed. Neural models used one fixed configuration and repetition; linear regularization used validation selection. Different fitting and selection prevent a causal improvement claim over Track 3. These remain development results, without new outer-test confirmation.

[Complete rotation tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/rotations_results_tables_ac_20261208.md) retain all 13 arms and 29 contrasts per scale, with both 15-unit and three-seed-mean SDs.

## Can relationships recover missing measurements?

<!-- R19 -->
Track 1 applies the primary GPL8490/27K mask to development samples, then compares imputers through a frozen support-MLP clock. The clock was selected on unmasked data; imputer selection used the masked validation endpoint. This tests downstream age error under a known mask, not unseen-mask transfer.

Every imputer restores genuinely observed beta values, clips predictions to the valid range and uses the same fitted scaling. The comparison includes dense statistical alternatives, sparse graph operators and neural imputers. A lower age error here does not by itself establish better recovery of every missing methylation value.

![Synthetic signed imputation animation](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_diffusion_teaching_codex_20261208.gif)

<!-- R20 -->
**Figure 5. Synthetic missing-probe example.** Signed correlations enter a conditional solve; outputs are clipped and observed values restored. A disconnected missing component stays at the fitting mean. This illustrates the operator, not measured performance. [Toy assumptions](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/figures/ac_graph_diffusion_teaching_codex_20261208.caption.md).

<!-- R21 -->
Across the complete 15 units, panel Ridge and dense Ledoit–Wolf [8] reached cohort-mean age MAEs of **5.495 ± 0.967** and **5.508 ± 0.950 years**, versus **16.122 ± 1.384** for mean imputation. Here ± is SD across the three seed means. Both dense methods had lower error than mean imputation in every paired unit.

<!-- R22 -->
Real diffusion (**10.995 ± 3.197**) and the real mask-aware GNN (**9.670 ± 1.901**) had lower mean error than their listed randomized or empty counterparts. Yet the dense methods and mask-aware MLP (**7.887 ± 0.821**) had lower mean error than both. The MLP has a different architecture, so that comparison alone does not isolate topology. Sparse GMRF varied widely; its small mean real–rewired difference does not establish equivalence.

![Every primary-mask imputer and the separate unmasked reference](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_verified_ac_20261208/figures/track1_cohort.png)

<!-- R23 -->
**Figure 6. All 14 imputers and the unmasked reference.** Dots are seed means; diamonds/bars show their mean ± SD. The unmasked reference is not deployable on the sparse platform. [Complete table, including 15-unit SD](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_insert_ac_20261208.md) and [all 28 paired contrasts on both MAE scales](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_tables_ac_20261208.md) retain every method. These findings concern primary-mask age prediction; secondary masks and reconstruction MSE supply no findings here.

## Do biological modules provide a different signal?

<!-- R33 -->
Track 2 connects support CpGs to biological modules: CpG-island/promoter annotations, aging/senescence sets and STRING communities. Two rewires preserve each CpG's degree and each module's size; empty graphs retain self-updates. A factorial comparison crosses extra reference measurements with an age-residualized cohort-mean activation penalty. Reference-enabled baselines receive the same added measurements; the MLP also receives the matched penalty setting.

<!-- R34 -->
Biological module graphs showed no consistent descriptive advantage over their controls across these 15 inner-scoring units. Without reference features or the cohort penalty, real modules gave cohort-mean MAE 3.730 ± 0.562 years, compared with 3.525 ± 0.687 for the access-matched MLP and 3.759 ± 0.813 for this run’s ElasticNet (mean ± SD of three five-fold seed means). Real-minus-control differences against rewire 1, rewire 2 and empty edges were -0.083, -0.138, -0.010 years; with both reference features and penalty they were +0.145, -0.023, +0.158. The MLP had lower mean error than real modules in all four settings: real-minus-MLP differences were +0.205, +0.185, +0.247, +0.235 years (raw, reference only, penalty only, both). Adding reference features or the penalty increased the real-module clock’s mean error in the corresponding on-minus-off comparisons. All 22 arms and 41 fixed contrasts remain in the full tables. These overlapping, previously examined development units provide descriptive findings, not confidence intervals, equivalence evidence or causal deconfounding.

![All biological-module topologies and matched baselines in the four factorial settings](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_verified_ac_20261208/figures/track2_cohort.png)

<!-- R35 -->
**Figure 7. Biological modules, reference measurements and cohort penalty.** All settings retain real modules, both rewires, empty edges and matched baselines. Dots/bars show seed means and descriptive SD. The subtitle’s “unpenalized EN anchor” means no added cohort penalty; ElasticNet retains L1/L2 regularization. [Complete tables, both MAE scales and all paired contrasts](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_results_tables_ac_20261208.md).

## Transfer to the benchmark

<!-- R24 -->
Track 4 froze final clocks and imputers before benchmark inference, with no external reselection. The healthy-control age endpoint contains **2,830 unique samples from 40 studies**, with eligible Blood/Saliva/Buccal tissues and finite age. Study-equal MAE weights studies equally after sample-weighting their platform cells. Every ± here is SD across three fitting seeds on the same benchmark, not uncertainty over new studies. Prior P9 exposure makes this exploratory transfer.

<!-- R25 -->
This Track 4 ElasticNet had the lowest mean error among standalone clocks: **5.786 ± 0.304 years** study-equal MAE, versus **5.865 ± 0.204** for MLP(S) and **6.339 ± 0.139** for real GCN(S). The real GCN was higher than rewired and lower than ER/empty controls. This pattern provides no consistent real-topology advantage; it is a descriptive comparison, not a significance or equivalence result.

![All standalone benchmark clocks](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_standalone.png)

![Every validation-selected blend](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_validation_blends.png)

![Every fixed 50/50 blend](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_fixed_blends.png)

<!-- R26 -->
**Figure 8. All 19 clocks, on a common axis scale.** Top: standalone clocks. Middle: validation-selected blends. Bottom: fixed 50/50 blends. Dots show fit seeds; bars show SD across three fitting seeds. The [complete benchmark tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_complete_tables_ac_20261208.md) retain pooled MAE; the [paired table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/hc_paired_summary.csv) retains all 27 predeclared comparisons on both scales.

<!-- R27 -->
The validation-selected EN–MLP blend averaged **5.865 ± 0.204**, versus **5.782 ± 0.281** for EN–Ridge. Fixed 50/50 EN–MLP gave **5.724 ± 0.184**, a paired difference from EN of **−0.062 ± 0.183 years**, with lower error in 19/40 studies. Its corresponding real-GCN blend gave **5.944 ± 0.097**. Benchmark results selected none of these weights.

<!-- R28 -->
Native 27K transfer is narrower: **103 eligible healthy-control samples from only two studies**. With the frozen MLP(S) clock, real diffusion and mask-GNN gave **8.964 ± 1.858** and **8.265 ± 0.909 years**, lower mean errors than their listed randomized/empty counterparts. Mask-MLP (**7.106 ± 0.424**), panel Ridge (**7.487 ± 1.439**) and dense Ledoit–Wolf (**7.507 ± 1.437**) were lower still. Three fitting seeds do not increase the study count.

![All native-27K imputers evaluated through the frozen support MLP clock](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_mlp_S.png)

<!-- R29 -->
**Figure 9. All 13 native-27K imputers.** Study-equal age MAE on the same two studies; dots/bars show fit seeds and their descriptive SD. The [ElasticNet panel](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_enet.png), [fixed-blend panel](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_blend50.png) and [complete native table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/native_summary.csv) preserve the other endpoints. These are age errors, not reconstruction-MSE validation.

<!-- R30 -->
The [AA/composite appendix](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_results_insert_ac_20261208.md#aa-endpoints-remain-distinct-from-age-accuracy) addresses a different endpoint from chronological-age accuracy; its composite is dimensionless. The complete definitions and all clock results appear in that companion. Attribution and enrichment checks do not supply a new biological-mechanism claim here.

## What these comparisons establish

<!-- R37 -->
Within this search space and budget, strong non-graph alternatives had lower mean standalone age errors in the December comparisons. P1's default GCN met its scoped equivalence rule; broader architecture and graph-construction studies did not establish general equivalence. Blends need matched non-graph comparators, and imputation needs its own endpoint: graph methods improved on some controls, while dense alternatives had lower downstream age errors. Reused cohorts, overlapping scoring units, limited tuning, two-study native coverage and prior benchmark exposure constrain these findings. These exploratory follow-ups do not replace the original outer-test results or the planned fully nested F1a experiment, and they establish neither universal graph failure nor clinical validity.

## References

[1] Steve Horvath. “DNA methylation age of human tissues and cell types.” *Genome Biology*, 2013. [Article](https://link.springer.com/article/10.1186/gb-2013-14-10-r115).

[2] ComputAge. *ComputAgeBench*, public dataset, CC BY-SA 4.0. [Dataset card](https://huggingface.co/datasets/computage/computage_bench).

[3] Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” ICLR, 2017. [Paper](https://arxiv.org/abs/1609.02907).

[4] Matthias Fey and Jan Eric Lenssen. “Fast Graph Representation Learning with PyTorch Geometric.” ICLR workshop, 2019. [Paper](https://arxiv.org/abs/1903.02428).

[5] Ahmed et al. “GraphAge: Unleashing the power of graph neural network to decode epigenetic aging.” *PNAS Nexus* 4(6), pgaf177, 2025. [Article](https://academic.oup.com/pnasnexus/article/4/6/pgaf177/8156039). The [September 2025 correction](https://academic.oup.com/pnasnexus/article/4/9/pgaf294/8256918) corrects the third author’s name to Md Abul Hassan Samee and adds a funding acknowledgment; it does not report a correction to results.

[6] Qing Qing et al. “Learning Multi-Relational Graph Representations for DNA Methylation-Based Biological Age Estimation.” Preprint, 2026. [Paper](https://arxiv.org/abs/2605.07175).

[7] Yao Li et al. “Bridging Sequence and Graph Structure for Epigenetic Age Prediction.” Preprint, 2026. [Paper](https://arxiv.org/abs/2605.10541).

[8] Ledoit and Wolf. “A well-conditioned estimator for large-dimensional covariance matrices.” *Journal of Multivariate Analysis* 88(2), 365–411, 2004. DOI: 10.1016/S0047-259X(03)00096-4. [Publisher](https://www.sciencedirect.com/science/article/pii/S0047259X03000964).

> **Private editorial handoff.** Replace local links with approved reader destinations during submission preparation. Medium draft/account and fresh Colab links remain pending. The public-data CPU demonstration completed its fresh fit in 111.03 minutes with 13 verified artifacts. The complete saved-result workflow then passed all 17 delivered code cells in a fresh Linux Jupyter kernel using a separate source/result copy; all 35 regenerated CSVs matched byte for byte. See the [reproduction verification](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/reproduction_verified_ac_20261208.md) and [execution receipt](/home/anna_intercellular_ai/DBDS/agent_exchange/notebook_complete_relocation_20261208/execution1/execution_receipt.json) for scope. The saved-result replay does not refit models. The live-fold plus saved-heavy-results approach still requires documented course-staff confirmation. No fresh Colab reproduction, Medium submission, publication or upload is claimed. The adjacent source-to-claim sidecar pins this candidate and its approved inputs; regenerate it after substantive edits.
