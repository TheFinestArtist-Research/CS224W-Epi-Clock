By Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren as part of the Stanford CS224W course project.

# Do Graphs Help Epigenetic Clocks?

<!-- T01; sources R01 R02 R37 -->
An epigenetic clock predicts a person's age from DNA methylation measurements. Could a graph help it use relationships between those measurements? Our experiments give a conditional answer: real connections help some methods when measurements are missing, but strong nongraph methods still have lower mean age errors in those comparisons. The useful distinction is between **helping a particular model** and **outperforming the alternatives**. We build a graph clock, show how to test its connections, and follow that distinction through the results. Reproduce the results in [Colab](https://colab.research.google.com/drive/1pNmT0EARobpF7h2VfuGbyPLo8N2OJAwn).

The notebook offers a small public-data live fit, saved-result replay, and selected full GPU training for the tuning and five-rotation experiments.

![On the benchmark, ElasticNet and the MLP have lower mean age errors than the real-graph GCN.](track4_publication_panels_ac_20261208/hc_study_equal_mae_standalone.png)

<!-- T02; sources R24 R25 R26 -->
**Figure 1. The benchmark answer at a glance.** All standalone clocks, including graph controls, on 2,830 healthy-control samples from 40 studies. Lower study-equal mean absolute error (MAE) is better. Dots show three fitting seeds; bars show their SD. This benchmark had been examined earlier in the project, so this is exploratory transfer rather than an untouched confirmation set.

## What the measurements mean

<!-- T03; sources R01 R02 R03 -->
A methylation assay measures beta values between zero and one at DNA sites called CpGs. A clock maps a person's vector of values to their chronological age, and established clocks show that these measurements contain age-related information [1]. We measure prediction error in years; that endpoint alone does not establish biological-aging or clinical validity.

An MLP can learn interactions among CpGs directly from the measurement vector. A graph neural network adds a proposed structure: connected sites exchange information. In a co-methylation graph, a connection means that two sites correlate across fitting samples. Such relationships might help when a measurement is noisy or missing; whether they improve predictions is an experimental question.

**CpGs are the nodes; people are separate prediction examples sharing one graph.** Each person supplies different values on those nodes. There are no edges between participants.

## Why hold out whole studies?

<!-- T04; sources R10 -->
Our main resource is the public ComputAgeBench dataset [2]. Its training matrix contains 7,418 samples from 46 studies and 180,335 shared CpGs; studies with overlapping participants are merged into 44 cohorts. Leave-study-out evaluation holds out whole cohorts, so the model must transfer across collection settings as well as people. Feature selection, imputation statistics, scaling and graph estimation all happen inside the fitting portion of each split.

Held-out people supply new signals on the fitted shared topology. This tests transfer across studies, rather than the unseen graph structures discussed in the course's [inductive-split examples](https://web.stanford.edu/class/cs224w/slides/05-GNN3.pdf).

<!-- T05; sources R16 R17 R18 -->
The original experiments use outer held-out cohorts. Our follow-up experiments reuse development cohorts instead: each of 15 evaluations (three fold seeds times five folds) excludes its outer-test fold, then assigns the remaining six cohort groups to four fitting groups, one validation group and one scoring group. They produce no new outer-test predictions. An ElasticNet fitted within this process selects the CpGs used by the follow-up MLP and graph models.

For these follow-ups we report **cohort-mean MAE**, which gives each scoring cohort equal weight; pooled MAE gives each person equal weight instead. In their figures, dots show the three five-fold seed means and bars show the SD across them. People and cohorts overlap across evaluations, so these are descriptive spreads, not confidence intervals.

## From measurements to a PyG graph

<!-- T06; sources R03 R04 R06 R07 -->
For each fitting split, we correlate the selected CpGs. A threshold removes weak connections, and a partner cap limits each site's strongest connections before the graph is made undirected. The default research graph uses absolute correlation at least 0.45 and up to ten partners before symmetrization, so the final degree can exceed ten.

In PyTorch Geometric (PyG) [4], `edge_index` stores source and destination node indices in a tensor shaped `[2, edges]`. The GCN uses this binary connectivity, not the signed correlation values.

Run the notebook's setup and preparation cells first. This compact live example uses 112 people from six public studies and 64 CpGs selected by fitting-row age correlation from 4,096 fixed candidates; its printed results are separate from the research experiments. Setup provides the standardized values `x`, the labels `ages` and `study_ids`, row indices for fitting, validation and held-out studies, plus `device`, `TEACHING_SEED` and the transformed fitting targets `y_fit`.

```python
# A: Build the shared CpG graph from fitting rows only, following src/graphs.py.
import torch
from torch_geometric.utils import to_undirected

def correlation_edges(x_fit, threshold=0.45, max_partners=10):
    """Return binary undirected edges selected by fitting-sample Pearson correlations."""
    centered = x_fit - x_fit.mean(dim=0)
    normalized = centered / centered.norm(dim=0).clamp_min(1e-12)
    correlation = normalized.T @ normalized
    correlation.fill_diagonal_(0)
    values, partners = correlation.abs().topk(max_partners, dim=1)
    keep = values >= threshold
    source = torch.arange(x_fit.shape[1], device=x_fit.device).repeat_interleave(max_partners)
    return to_undirected(torch.stack([source[keep.flatten()], partners.flatten()[keep.flatten()]]),
                         num_nodes=x_fit.shape[1])

real_edges = correlation_edges(x[fit_rows])
assert real_edges.shape[0] == 2 and real_edges.dtype == torch.long
print('edge_index:', tuple(real_edges.shape), '| mean degree:', real_edges.shape[1] / x.shape[1])
```

A PyG `Data` object can hold one person's standardized CpG values and the shared edges. During training, our GCN processes many people together with node states shaped `[people, CpGs, channels]`; PyG reuses the same connectivity across them.

```python
# B: One participant has scalar node values and shares the same CpG connectivity.
from torch_geometric.data import Data

person_graph = Data(x=x[fit_rows[0], :, None], edge_index=real_edges,
                    y=torch.tensor([ages[fit_rows[0]]], device=device), num_nodes=x.shape[1])
print(person_graph)
print('Node feature shape:', tuple(person_graph.x.shape), '| graph-level age shape:', tuple(person_graph.y.shape))
```

Example output:

```text
Data(x=[64, 1], edge_index=[2, 970], y=[1], num_nodes=64)
Node feature shape: (64, 1) | graph-level age shape: (1,)
```

![Each person supplies different values on the same CpG graph; the second panel shows the biological-module alternative.](../../figures/ac_graph_concept_ab_codex_20261208.png)

**Figure 2. One graph, many signals.** The upper panel follows CpG values through a graph clock. The lower panel shows connections through biological modules. Both are synthetic schematics.

## A clock that exchanges messages

<!-- T07; sources R05 plus codex_equations_and_pyg_insert_20261208.md -->
Each node begins with its standardized measurement multiplied by a learned vector, plus an embedding identifying the CpG, so sites with the same value can have different representations. Following the course's [message-and-aggregation view](https://web.stanford.edu/class/cs224w/slides/04-GNN2.pdf), GCNConv [3] linearly transforms neighboring states and combines them through a degree-normalized sum, including self-loops. Our residual update also preserves the previous state:

$$
h_{b,i}^{(0)}=x_{b,i}v+e_i,\qquad
h^{(\ell+1)}=h^{(\ell)}+\operatorname{Dropout}\!\left(\operatorname{ReLU}\!\left(\operatorname{LayerNorm}\!\left(\operatorname{GCNConv}_{\ell}(h^{(\ell)},E)\right)\right)\right).
$$

Here, $b$ indexes people and $i$ indexes CpGs. A site-specific readout preserves which CpG contributed, and a linear skip predicts directly from the input vector:

$$
\widehat q_b=\sum_i r_i^\top h_{b,i}^{(L)}+w_{\rm skip}^\top x_b+b_{\rm skip},\qquad
\widehat{\mathrm{age}}_b=F^{-1}(\mu_F+\sigma_F\widehat q_b).
$$

The graph readout starts at zero, so the initial prediction comes from the trainable linear skip. The output predicts standardized, transformed age: we restore the fitting-set mean $\mu_F$ and standard deviation $\sigma_F$, then invert the age transform $F$ to obtain years [1].

```python
# C: A compact implementation of GNNClock's binary-GCN computation.
from torch import nn
from torch_geometric.nn import GCNConv

class TeachingGCN(nn.Module):
    """Shared CpG GCN with residual updates, site-specific readout and linear skip."""
    def __init__(self, nodes, hidden=16, layers=2):
        """Create the compact fixed architecture; readout starts at zero."""
        super().__init__()
        self.value_proj = nn.Parameter(torch.randn(hidden) * 0.1)
        self.node_emb = nn.Parameter(torch.randn(nodes, hidden) * 0.1)
        self.convs = nn.ModuleList(GCNConv(hidden, hidden, cached=True) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.dropout = nn.Dropout(0.2)
        self.readout = nn.Parameter(torch.zeros(nodes, hidden))
        self.skip = nn.Linear(nodes, 1)

    def forward(self, values, edge_index):
        """Map [people, CpGs] values to one standardized transformed-age prediction each."""
        h = values[..., None] * self.value_proj + self.node_emb
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.dropout(torch.relu(norm(conv(h, edge_index))))
        return (h * self.readout).sum(dim=(1, 2)) + self.skip(values).squeeze(-1)

torch.manual_seed(TEACHING_SEED)
example_model = TeachingGCN(x.shape[1]).double().to(device).eval()
with torch.no_grad():
    example_prediction = example_model(x[fit_rows[:4]], real_edges)
    torch.testing.assert_close(example_prediction, example_model.skip(x[fit_rows[:4]]).squeeze(-1))
print('Four people -> prediction shape:', tuple(example_prediction.shape))
```

## How we test the edges

<!-- T08; sources R08 R09 -->
An accurate GNN does not show that its particular connections helped. We therefore compare the real graph with three controls: degree-preserving rewiring changes neighbors while retaining each node's degree; an Erdős–Rényi graph matches the expected edge count; and an empty graph removes connections between different CpGs. The empty-edge GCN keeps self transformations and its readout, so it remains distinct from the MLP baseline.

```python
# D: Change neighbors without changing degrees, and initialize fresh matched models.
import networkx as nx
from torch_geometric.utils import erdos_renyi_graph

undirected = real_edges[:, real_edges[0] < real_edges[1]].cpu().T.tolist()
rewired_graph = nx.Graph()
rewired_graph.add_nodes_from(range(x.shape[1]))
rewired_graph.add_edges_from(undirected)
nx.double_edge_swap(rewired_graph, nswap=10 * len(undirected),
                    max_tries=1000 * len(undirected), seed=TEACHING_SEED)
rewired = to_undirected(torch.tensor(list(rewired_graph.edges()), dtype=torch.long).T,
                       num_nodes=x.shape[1]).to(device)
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(TEACHING_SEED)
    random_edges = erdos_renyi_graph(x.shape[1], 2 * len(undirected) / (x.shape[1] * (x.shape[1] - 1)))
edges = {'real': real_edges, 'rewired': rewired, 'ER': random_edges.to(device),
         'empty': torch.empty((2, 0), dtype=torch.long, device=device)}
assert torch.equal(torch.bincount(real_edges[0], minlength=x.shape[1]),
                   torch.bincount(rewired[0], minlength=x.shape[1]))
models = {}
for name in edges:
    torch.manual_seed(TEACHING_SEED)
    models[name] = TeachingGCN(x.shape[1]).double().to(device)
print({name: edge.shape[1] // 2 for name, edge in edges.items()}, 'undirected edges')
print('Degree preservation checked; each topology has a fresh model.')
```

Example output:

```text
{'real': 485, 'rewired': 485, 'ER': 489, 'empty': 0} undirected edges
Degree preservation checked; each topology has a fresh model.
```

![Rewiring preserves node degrees, random graphs preserve expected density, and empty graphs remove inter-CpG connections.](../../figures/ac_graph_concept_controls_codex_20261208.png)

**Figure 3. Each control asks a different question.** Comparing real and rewired edges tests connection identity while holding degrees fixed.

<!-- T09; sources R16 R17 R18 -->
Splits, training budgets and checkpoint selection also need to match. The follow-up neural age-prediction clocks optimize a transformed-age loss and select checkpoints using validation cohort-mean MAE in years; the scoring cohorts are used after selection. The original experiments retain their own recorded selection rules, described with their results below.

The notebook defines `years_from_standardized`, which reverses age scaling and transformation, and `equal_study_mae`, which averages errors within each study and then across studies. The training loop below uses those helpers and restores its best validation checkpoint. The submission run fits the frozen `GNNClock` and `MLPClock` classes; the compact class above exposes the GCN computation.

```python
# E: Fit with validation stopping; the held-out study is not an argument.
import copy

def fit_with_validation(model, edge_index, x_train, target, x_val, val_age, val_study):
    """Restore the checkpoint with lowest validation-study MAE; return its training history."""
    torch.manual_seed(TEACHING_SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.001)
    best_mae, stale, history, best_state = float('inf'), 0, [], None
    for epoch in range(60):
        model.train()
        optimizer.zero_grad()
        loss = (model(x_train, edge_index) - target).square().mean()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prediction = years_from_standardized(model(x_val, edge_index))
        val_mae = equal_study_mae(val_prediction, val_age, val_study)
        history.append({'epoch': epoch + 1, 'train_mse': float(loss.detach()), 'validation_mae': val_mae})
        if val_mae < best_mae:
            best_mae, stale, best_state = val_mae, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= 8:
            break
    model.load_state_dict(best_state)
    return history

histories = {name: fit_with_validation(model, edges[name], x[fit_rows], y_fit,
              x[val_rows], ages[val_rows], study_ids[val_rows]) for name, model in models.items()}
print('Completed training epochs:', {name: len(history) for name, history in histories.items()})
```

![Fitting, validation, development scoring and benchmark evaluation have separate roles.](../../figures/ac_overnight_methods_20261208.png)

**Figure 4. Keep model selection separate from scoring.** Follow-up development groups overlap across evaluations. Final benchmark models are frozen before inference, but prior benchmark exposure remains relevant.

## Four questions for the results

### 1. Do the original study-held-out comparisons isolate a graph benefit?

<!-- T10; sources R11 -->
For one default GCN, the original experiment supports **no useful graph effect within its predeclared ±0.3-year margin**: ten seeds, five-fold ComputAgeBench evaluation, all 44 cohorts, 2,000 selected CpGs, two layers and 32 hidden channels. The 90% intervals for control-minus-real cohort-mean MAE were [−0.146, 0.229] years for rewiring, [−0.039, 0.259] for random graphs and [−0.180, 0.121] for empty edges. All lay within that margin, and neither directional rule was met. This equivalence applies to that model, graph and protocol.

On the separate pooled-sample scale, that GCN gave 4.416 ± 0.349 years versus 3.353 ± 0.120 for its same-run, 2,000-CpG ElasticNet, with SD across ten seeds. Neural checkpoints used validation age MAE; ElasticNet selected its penalty by validation MSE.

<!-- T11; sources R12 R13 -->
Broader three-seed comparisons of [PNA](https://arxiv.org/abs/2004.05718), [GAT](https://arxiv.org/abs/1710.10903), [GIN](https://arxiv.org/abs/1810.00826), [GraphSAGE](https://arxiv.org/abs/1706.02216) and [relational GCN](https://arxiv.org/abs/1703.06103) were inconclusive under their graph-control rule. A ten-seed graph-construction sweep was also inconclusive for two settings; a third met equivalence only at the margin's edge. These findings do not extend the default GCN's equivalence to arbitrary architectures or graphs.

<!-- T12; sources R14 R15 -->
We also evaluated GraphAge [5], RelAge-GNN [6] and graphage-seq [7] on their separate Kaggle collection: 37 studies, 3,707 samples, five-fold study-held-out evaluation and one run per arm. Under their fixed rule (a study-equal 95% interval excluding zero and a pooled-MAE gap over 0.35 years in the same direction), RelAge-GNN and graphage-seq performed better than their empty-edge versions; GraphAge's real-versus-rewired comparison gave no clear difference, and its empty arm stalled. Against nongraph baselines, graphage-seq had higher error than the ElasticNet selected on the published-model validation split; comparisons with the separately refitted ElasticNet, LightGBM and MLP ensemble gave no clear difference. These are descriptive comparisons without multiplicity correction; no clear difference is not equivalence.

### 2. Does tuning, ensembling or biological structure change the answer?

<!-- T13; sources R31 R32 -->
With matched neural tuning and three-repetition ensembles on the 15 development evaluations, the MLP averaged **3.549 ± 0.695 years**, the real GCN **3.753 ± 0.612**, and this run's ElasticNet **3.759 ± 0.813** in cohort-mean MAE. Linear searches used a different budget. Validation-weight ElasticNet–MLP and ElasticNet–GCN blends gave 3.497 and 3.625 years; fixed 50/50 blends gave 3.527 and 3.611. The fixed graph blend's real-minus-rewired difference was −0.001 years, a descriptive gap rather than equivalence evidence.

![The tuned MLP has lower mean development error than the real GCN, with every graph control retained.](track3_verified_ac_20261208/figures/track3_standalone_cohort.png)

**Figure 5. Tuning retains the nongraph comparison.** The historical MLP used a separate one-repetition budget.

<!-- T14; sources R36 -->
We also averaged predictions over five fitting/validation allocations with fixed scoring cohorts. The resulting cohort means were 3.234 ± 0.708 years for MLP, 3.419 ± 0.878 for real GCN and 3.475 ± 0.929 for ElasticNet, and graph-control differences were mixed. These rotations used one fixed neural configuration and repetition; their different fitting and selection scheme prevents attributing the change from the preceding experiment to ensembling alone.

<!-- T15; sources R33 R34 R35 -->
Biological modules offer another structure: CpGs connect through island/promoter annotations, aging/senescence sets and STRING communities. Conceptually, this is a bipartite [heterogeneous graph](https://web.stanford.edu/class/cs224w/slides/09-hetero.pdf) with CpG and module node types: CpGs pool into modules, which broadcast back to member CpGs. Two rewires preserve CpG degrees and module sizes. We crossed access to additional reference measurements with a regularizer discouraging cohort-level activation differences after adjusting for age. Reference-enabled baselines received the same added measurements; the MLP also matched the cohort-penalty setting. Real modules showed no consistent descriptive advantage over controls: without either addition, their cohort-mean MAE was **3.730 ± 0.562 years**, versus **3.525 ± 0.687** for the matched MLP. The MLP had lower mean error in all four settings.

![Real biological modules show no consistent advantage across the four reference-feature and penalty settings.](track2_verified_ac_20261208/figures/track2_cohort.png)

**Figure 6. Biological modules and matched controls.** The figure's “unpenalized EN anchor” means no added cohort penalty; ElasticNet still has L1/L2 regularization. This regularizer does not establish causal deconfounding.

### 3. Can graph relationships help when measurements are missing?

<!-- T16; sources R19 R20 -->
An imputer produces values at individual CpGs (node-level outputs); the clock produces one age per person (a graph-level output). We applied the primary GPL8490/27K missing-probe mask to development samples, then fed each imputed vector through the same frozen MLP clock. The clock was selected on unmasked data; imputer settings used masked validation data. Every method restores observed values and clips predictions to the valid beta range. Our endpoint is downstream age error, not demonstrated reconstruction accuracy or a mechanism explaining the graph-control differences.

![Signed correlations provide information for missing CpGs while observed values remain fixed.](../../figures/ac_graph_diffusion_teaching_codex_20261208.gif)

**Figure 7. A synthetic imputation example.** Unlike the binary GCN graph, this conditional solve retains signed correlations. A disconnected missing component stays at the fitting mean. The animation explains the operator; its values are not experimental results.

<!-- T17; sources R21 R22 R23 -->
Across all 15 development evaluations, real diffusion gave **10.995 ± 3.197 years** and the mask-aware real GNN **9.670 ± 1.901** in cohort-mean MAE. Both had lower mean error than their listed randomized or empty counterparts. Yet panel Ridge (**5.495 ± 0.967**), dense Ledoit–Wolf [8] (**5.508 ± 0.950**) and the mask-aware MLP (**7.887 ± 0.821**) were lower still, and mean imputation gave **16.122 ± 1.384**. The same-model graph controls show why connections can matter even when another method performs better.

![Real graph methods improve on their controls under the primary mask, while dense alternatives have lower age errors.](track1_verified_ac_20261208/figures/track1_cohort.png)

**Figure 8. All 14 imputers and the unmasked reference.** The unmasked reference is unavailable on a sparse platform. Secondary masks and reconstruction MSE supply no findings here.

### 4. Do the findings transfer to the benchmark?

<!-- T18; sources R24 R25 R26 -->
For the 2,830 eligible healthy-control samples shown in Figure 1, we froze all final clocks and imputers before inference. Study-equal MAE first sample-weights platform cells within each study, then weights studies equally. This final-fit ElasticNet gave **5.786 ± 0.304 years**, the MLP **5.865 ± 0.204**, and real GCN **6.339 ± 0.139**, with SD across three fitting seeds on the same benchmark. The real GCN had higher mean error than its rewired control and lower error than its random and empty controls.

<!-- T19; sources R27 plus verified saved-bundle blend-weight evidence -->
The fixed 50/50 ElasticNet–MLP blend gave **5.724 ± 0.184 years**, versus **5.944 ± 0.097** for the corresponding real-GCN blend. Its paired difference from ElasticNet was **−0.062 ± 0.183 years**, with lower error in 19 of 40 studies: a modest descriptive difference, not an established general improvement. Weights were fixed or selected on validation data before benchmark scoring.

Validation assigned all the weight to the MLP and real GCN in each of the three final fits, so their validation-selected blends reproduce those standalone predictions exactly. The fixed 50/50 blends remain distinct comparisons.

![The fixed ElasticNet–MLP blend has a small mean benchmark-error gap to ElasticNet.](track4_publication_panels_ac_20261208/hc_study_equal_mae_fixed_blends.png)

**Figure 9. Fixed blends preserve every graph control.** Dots show fitting seeds and bars their SD.

<!-- T20; sources R28 R29 -->
The native 27K check covers only **103 eligible samples from two studies**. Through the frozen MLP clock, real diffusion and mask-GNN gave **8.964 ± 1.858** and **8.265 ± 0.909 years** study-equal MAE, below their listed randomized/empty controls. Mask-MLP (**7.106 ± 0.424**), panel Ridge (**7.487 ± 1.439**) and dense Ledoit–Wolf (**7.507 ± 1.437**) again had lower means. Three fitting seeds do not increase the number of studies.

![On the two native-27K studies, the real graph imputers improve on controls while nongraph alternatives have lower mean error.](track4_publication_panels_ac_20261208/native_study_equal_mae_mlp_S.png)

**Figure 10. All 13 native-platform imputers.** Dots and bars show fitting seeds and their SD.

<!-- T21; sources R30 plus approved historical P9, audited Track 4 subgroup tables, and count-replayed historical P9 enrichment -->
**Performance across subsets.** For the final-fit ElasticNet, healthy-control MAE ranged from **4.79 ± 0.53 to 6.66 ± 0.58 years across all four age bands**, and from **3.77 ± 0.34 to 13.79 ± 0.34 across all five platforms**. These are subgroup-pooled means ± SD across three fitting seeds, distinct from the headline study-equal MAE. The comparisons below describe differences between three-seed means, not tests of subgroup effects.

The real GCN had higher mean error than the MLP in **eight of the nine overlapping age/platform subgroups**. The GCN–MLP gap increased from **+0.22 years at ages 20–40** to **+0.43 at 40–60** and **+0.72 at 60+**. It was within 0.03 years under age 20 (**−0.01**, 41 samples) and on mean-filled 27K arrays (**+0.03**, GPL8490, 103 samples). The real-GCN minus rewired-GCN gap varied in direction, from **−0.26 to +0.77 years** across these subgroups.

The absolute error scale also matters: across ElasticNet, MLP and real GCN, subgroup mean MAE was **3.77–6.02 years on 450K/EPIC arrays**, versus **about 13.5–13.8 years on mean-filled 27K arrays**. These platform groups contain different samples, so this comparison does not isolate a platform effect.

**Exploratory explanation checks.** Earlier analyses sliced performance by age, platform and tissue, and used Integrated Gradients for CpG attribution; all 15 RGCN GNNExplainer attempts failed. These summaries reuse saved explanations without regenerating checkpoints or rankings. Attribution does not establish causality, and enrichment in a graph-defining gene set would not be independent validation. These historical checks are separate from the final benchmark, and a separate age-acceleration analysis addresses another endpoint.

Across all **540 GenAge and CellAge tests on those saved rankings**, we found no significant enrichment among top-attributed genes after joint Benjamini–Hochberg correction (**all q = 1.0**). This null result does not show that aging biology is absent.

## What we learned

<!-- T22; sources R02 R21 R22 R25 R27 R37 -->
**Why might an MLP remain competitive?** The course introduces [permutation invariance](https://web.stanford.edu/class/cs224w/slides/03-GNN1.pdf) to handle arbitrary graph-node ordering. Here every column has a fixed CpG identity, so an MLP can learn site-specific effects directly. Our GCN also has identity embeddings and site-specific readout. One hypothesis is that correlation-based aggregation adds limited complementary information when those paths already use every measurement. These experiments do not isolate that mechanism.

**Test the connections, as well as the model.** Real-versus-randomized comparisons separate the value of specific edges from the rest of a GNN's architecture.

**Keep strong nongraph baselines.** In these follow-ups, MLP and statistical alternatives had lower mean errors than the corresponding real graph methods. A graph's advantage over its own controls does not settle that comparison.

**Match the conclusion to the task.** Connections helped some missing-measurement methods, while ordinary age prediction gave narrower or inconclusive graph findings. Imputation, age prediction and age acceleration answer different questions.

## Limitations

<!-- T23; sources R13 R14 R15 R17 R24 R28 R37 -->
The follow-up cohorts were previously examined, their 15 evaluations overlap, and the benchmark had prior project exposure. Their SDs describe variation rather than confidence intervals. Tuning was limited, and the native 27K check covers only two studies. The published-model comparisons use one run per arm on a reused collection; stalled and capped runs remain disclosed in their tables. The default GCN's equivalence result retains its predeclared scope, while broader architecture and graph-construction results remain inconclusive. These follow-ups neither replace the original outer-test results nor complete the planned fully nested confirmation experiment. They establish neither universal graph failure nor biological-aging or clinical validity.

## References

[1] Steve Horvath. “DNA methylation age of human tissues and cell types.” *Genome Biology*, 2013. [Article](https://link.springer.com/article/10.1186/gb-2013-14-10-r115).

[2] ComputAge. *ComputAgeBench*, public dataset, CC BY-SA 4.0. [Dataset card](https://huggingface.co/datasets/computage/computage_bench).

[3] Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” ICLR, 2017. [Paper](https://arxiv.org/abs/1609.02907).

[4] Matthias Fey and Jan Eric Lenssen. “Fast Graph Representation Learning with PyTorch Geometric.” ICLR workshop, 2019. [Paper](https://arxiv.org/abs/1903.02428).

[5] Ahmed et al. “GraphAge: Unleashing the power of graph neural network to decode epigenetic aging.” *PNAS Nexus* 4(6), pgaf177, 2025. [Article](https://academic.oup.com/pnasnexus/article/4/6/pgaf177/8156039). The [September 2025 correction](https://academic.oup.com/pnasnexus/article/4/9/pgaf294/8256918) corrects the third author's name to Md Abul Hassan Samee and adds a funding acknowledgment; it does not report a correction to results.

[6] Qing Qing et al. “Learning Multi-Relational Graph Representations for DNA Methylation-Based Biological Age Estimation.” Preprint, 2026. [Paper](https://arxiv.org/abs/2605.07175).

[7] Yao Li et al. “Bridging Sequence and Graph Structure for Epigenetic Age Prediction.” Preprint, 2026. [Paper](https://arxiv.org/abs/2605.10541).

[8] Ledoit and Wolf. “A well-conditioned estimator for large-dimensional covariance matrices.” *Journal of Multivariate Analysis* 88(2), 365–411, 2004. DOI: 10.1016/S0047-259X(03)00096-4. [Publisher](https://www.sciencedirect.com/science/article/pii/S0047259X03000964).
