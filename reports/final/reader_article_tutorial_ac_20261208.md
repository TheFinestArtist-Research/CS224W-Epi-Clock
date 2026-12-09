By Anna Chukaeva, Taehwan (Leonardo) Kim, and Zhiyun Ren as part of the Stanford CS224W course project.

# Do Graphs Help Epigenetic Clocks?

<!-- T01; sources R01 R02 R37 -->
Your DNA carries chemical tags that can affect how genes are used. Patterns in these tags contain information about age [1]. An **epigenetic clock** uses those measurements to estimate a person's age. Could connecting related DNA sites in a graph make that prediction more accurate? Follow our experiments in [Colab](https://colab.research.google.com/drive/1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql).

In our tests, graph clocks did not consistently beat strong models without graphs. Real connections lowered age errors for some methods that fill in missing measurements, although other methods still had lower errors. The distinction matters: useful connections do not automatically make a model the best predictor.

The notebook fits a small example live and rebuilds the research tables from saved results. Full research training is optional.

![On the benchmark, ElasticNet and the MLP have lower mean age errors than the real-graph GCN.](track4_publication_panels_ac_20261208/hc_study_equal_mae_standalone.png)

<!-- T02; sources R24 R25 R26 -->
**Figure 1. How well do the clocks predict age in another collection of studies?** The comparison includes all standalone clocks and versions with changed or removed connections: 2,830 healthy-control samples from 40 studies. We average error within each study, then give every study equal weight. Exact mean errors in years: linear model (ElasticNet) **5.786 ± 0.304**, plain neural network (MLP) **5.865 ± 0.204**, real-graph clock (GCN) **6.339 ± 0.139**. Dots are three model-fitting runs; bars and ± values show their standard deviation (SD), a measure of run-to-run spread. This collection had been examined earlier, so the comparison is exploratory rather than a new blind test.

## What is the clock measuring?

<!-- T03; sources R01 R02 R03 -->
[DNA methylation](https://www.genome.gov/genetics-glossary/Methylation) means attaching chemical tags called methyl groups to DNA. Such changes can influence how genes are used without changing the DNA sequence; this is part of [epigenetics](https://www.genome.gov/genetics-glossary/Epigenetics). Our measurements come from particular locations called **CpG sites**. At each site, the assay gives a value between zero and one summarizing methylation. One sample becomes a long row of numbers.

We compare three ways to use that row:

- **ElasticNet**, a linear model, learns a weighted sum of the measurements. A penalty discourages large weights and can set some to zero.
- A **multilayer perceptron (MLP)** is an ordinary neural network that learns combinations of the measurements without an input graph.
- A **graph neural network (GNN)** lets connected measurement sites exchange information. Our main version is a **graph convolutional network (GCN)**.

In our graph, CpG sites are **nodes**, and proposed connections between sites are **edges**. Everyone uses the same graph, but their node values differ. There are no edges between people.

The target is chronological age—years since birth. Predicting it accurately does not by itself establish a measure of health or biological aging.

## Why test on whole studies?

<!-- T04; sources R10 -->
People measured in the same study may share collection conditions. Mixing them across training and testing could reward patterns specific to that study. **Leave-study-out evaluation** asks a harder question: can the clock predict people from studies it was not trained on?

Our main dataset, ComputAgeBench [2], contains 7,418 samples from 46 studies and 180,335 shared CpG sites. We merge studies with overlapping participants into 44 **cohorts**, groups kept together during evaluation. The model learns which sites to use, how to fill missing values, how to rescale inputs and which graph connections to make from the fitting data only.

The held-out people supply new values on the same graph. Unlike the course's [examples involving unseen graph structures](https://web.stanford.edu/class/cs224w/slides/05-GNN3.pdf), this tests transfer to new people and studies, not to a new graph layout.

<!-- T05; sources R16 R17 R18 -->
We keep three jobs separate: fitting data teach the model; **validation** data choose settings and when training should stop; **scoring** data assess the chosen model afterward.

The original experiments reserve whole cohorts for testing. Our later comparisons reuse development data. Each of 15 rounds—three split seeds times five folds—sets aside its original test group, called the outer-test fold. The remaining data form six cohort groups: four for fitting, one for validation and one for scoring. These rounds produce no new outer-test predictions. ElasticNet selects the sites used by the follow-up neural models within this process.

We measure **mean absolute error (MAE)**: average distance from the correct age, ignoring whether a prediction is too high or low. For example, errors of two and four years average to three years. For the follow-ups, we average within each cohort and then across cohorts, so larger cohorts do not dominate. This is **cohort-mean MAE**. **Pooled MAE** instead gives every person equal weight.

Each dot in a follow-up plot averages one seed's five folds; bars show the SD of those three means. Because people and cohorts recur across rounds, these spreads are descriptive, not confidence intervals.

## Build the graph in PyTorch Geometric

<!-- T06; sources R03 R04 R06 R07 -->
We connect sites whose values vary together across fitting samples. Weak relationships are dropped, and each site selects up to ten strong partners. The default research graph keeps absolute correlation of at least 0.45. We then make connections work in both directions. A site can finish with more than ten neighbors because other sites can also choose it.

**PyTorch Geometric (PyG)** [4] is a library for graph models. Its `edge_index` is a two-row list of connections: one row gives source nodes, the other destinations. Our GCN uses whether a connection exists, not the correlation's sign or magnitude.

Run the Colab setup first. This small example uses 112 people from six studies and 64 CpGs, selected from 4,096 candidates using fitting-data age correlations. Its scores are separate from the research results. Setup creates the rescaled measurements `x`, ages and study labels, fitting/validation/test row indices, and other variables used below.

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

A PyG `Data` object represents one person: their measurements on the nodes, the shared connections and their age. During training, we process many people together as `[people, CpGs, channels]`, reusing those connections.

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

**Figure 2. One graph, many signals.** The upper panel shows how a person's measurements enter a graph clock. The lower panel introduces connections through biological groups. Both are synthetic diagrams.

## How the graph clock uses its neighbors

<!-- T07; sources R05 plus codex_equations_and_pyg_insert_20261208.md -->
Each node starts with a short list of learned numbers—an **embedding**—that combines its measurement with its identity. This lets the model treat two CpG sites differently even when their measured values match.

A graph layer then lets neighbors exchange information. In the course's [message-passing framework](https://web.stanford.edu/class/cs224w/slides/04-GNN2.pdf), nodes send messages, **aggregate** incoming messages and update their own state. `GCNConv` [3] uses a weighted sum that accounts for how many neighbors each node has, including the node itself. Our layer also carries the previous state forward:

$$
h_{b,i}^{(0)}=x_{b,i}v+e_i,\qquad
h^{(\ell+1)}=h^{(\ell)}+\operatorname{Dropout}\!\left(\operatorname{ReLU}\!\left(\operatorname{LayerNorm}\!\left(\operatorname{GCNConv}_{\ell}(h^{(\ell)},E)\right)\right)\right).
$$

Here, $b$ labels a person and $i$ a CpG site. The **readout** combines the final node states into one prediction, with separate learned weights for each site. A **linear skip** adds a direct path from the original measurements:

$$
\widehat q_b=\sum_i r_i^\top h_{b,i}^{(L)}+w_{\rm skip}^\top x_b+b_{\rm skip},\qquad
\widehat{\mathrm{age}}_b=F^{-1}(\mu_F+\sigma_F\widehat q_b).
$$

We transform and rescale ages for training, so the last equation converts the prediction back to years using the fitting-data mean $\mu_F$, standard deviation $\sigma_F$ and the inverse of the age transformation $F$ [1]. Initially the graph readout is zero; the direct linear path makes the prediction. Both paths learn during training.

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

## Test whether the particular connections matter

<!-- T08; sources R08 R09 -->
A good graph model might succeed because of its other components. To test the connections themselves, we train matched versions with three alternatives:

- **Rewired:** change each site's neighbors but keep its number of connections.
- **Random:** use an Erdős–Rényi graph with the same expected number of connections.
- **Empty:** remove connections between different sites.

The empty version still transforms each site's values and combines them into a prediction. It is therefore different from the plain neural network. Each version below gets a freshly initialized model; we never reuse a cached graph layer with different edges.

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

**Figure 3. Change the connections, keep the comparison fair.** The rewired graph preserves each site's connection count, letting us test whether the identities of its neighbors matter.

<!-- T09; sources R16 R17 R18 -->
The real-graph model and its controls must also use the same data splits and training budgets. For the follow-up neural clocks, we train in transformed-age units but choose the saved model with the lowest validation error in years, weighting cohorts equally. Scoring happens only after that choice. The original experiments retain their own selection rules, described with their results.

The code below saves the best validation state and restores it at the end. `years_from_standardized` converts predictions to years; `equal_study_mae` averages error within each study and then across studies. The held-out scoring study is never passed to this function.

The Colab's live comparison fits the actual `GNNClock` and `MLPClock` classes. The compact class above makes the graph computation visible.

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

**Figure 4. Learning, choosing and scoring are different jobs.** The follow-up groups overlap across rounds. Models for the final benchmark are fixed before predicting its samples, but that benchmark had already been examined during the project.

## Four questions for the results

### 1. Did changing the graph change the age prediction?

<!-- T10; sources R11 -->
Before running this test, we defined a difference smaller than **0.3 years** in either direction as practically negligible. Changing the connections in one default graph clock produced uncertainty intervals entirely inside that **±0.3-year margin**. This supports no useful graph effect within that margin. The conclusion applies only to this setup.

**Original test details.** We used ten fitting seeds, five held-out folds, all 44 ComputAgeBench cohorts, 2,000 CpGs, two GCN layers and 32 hidden channels. The 90% intervals for control-minus-real error, giving each cohort equal weight, were [−0.146, 0.229] years for rewiring, [−0.039, 0.259] for random edges and [−0.180, 0.121] for empty edges. Neither predeclared rule for favoring the real graph or a control was met.

Giving each person equal weight instead, GCN and this run's 2,000-CpG ElasticNet gave **4.416 ± 0.349 versus 3.353 ± 0.120** years (mean ± SD across ten seeds). GCN checkpoints used validation age MAE; ElasticNet's penalty used validation mean-squared error.

<!-- T11; sources R12 R13 -->
We also tried five other graph architectures—[PNA](https://arxiv.org/abs/2004.05718), [GAT](https://arxiv.org/abs/1710.10903), [GIN](https://arxiv.org/abs/1810.00826), [GraphSAGE](https://arxiv.org/abs/1706.02216) and [relational GCN](https://arxiv.org/abs/1703.06103)—with three seeds. Those comparisons were **inconclusive**. A ten-seed test of three graph-building settings was inconclusive for two; the third met the equivalence rule only at its boundary. The default GCN's finding therefore does not extend to every architecture or graph.

<!-- T12; sources R14 R15 -->
For three published clocks, we used a different collection: **37 studies and 3,707 samples**, with five held-out folds and one run per version. A difference counted only if a study-equal 95% interval excluded zero **and** the person-weighted error gap exceeded 0.35 years in the same direction.

Under that rule, RelAge-GNN [6] and graphage-seq [7] had lower errors with real edges than without edges. GraphAge [5] showed no clear real-versus-rewired difference, and its empty-edge run stalled. Graphage-seq had higher error than the ElasticNet selected on the published-model validation split. Comparisons with a separately refitted ElasticNet, LightGBM and an MLP ensemble gave no clear difference. These comparisons were not adjusted for their number; “no clear difference” does not establish equivalence.

### 2. Does tuning, ensembling or biological structure change the answer?

<!-- T13; sources R31 R32 -->
We gave both neural models the same tuning budget and averaged three fits. Giving each cohort equal weight, the plain network averaged about **3.5 years** of age error; the graph clock and this experiment's linear clock about **3.8**. Blending linear and neural predictions changed the means only modestly.

![The tuned MLP has lower mean development error than the real GCN, with every graph control retained.](track3_verified_ac_20261208/figures/track3_standalone_cohort.png)

**Figure 5. Tuning keeps the plain-network comparison ahead.** Across 15 development evaluations, mean ± SD of the three five-fold seed averages: MLP **3.549 ± 0.695**, real GCN **3.753 ± 0.612**, ElasticNet **3.759 ± 0.813** years. Linear searches had a different budget; the historical MLP used one repetition. Additional blend results, not shown here: validation-weight linear–MLP/linear–GCN errors **3.497/3.625**; fixed 50/50 errors **3.527/3.611**. The fixed graph blend's real-minus-rewired gap was **−0.001** years, not evidence of equivalence.

<!-- T14; sources R36 -->
We also averaged predictions from five fitting/validation allocations, keeping scoring groups fixed. The plain network again had lower mean error; graph-control differences went both ways. These rotations changed fitting and selection, so their difference from Figure 5 cannot be attributed to averaging alone.

**Separate rotation results:** MLP **3.234 ± 0.708**, real GCN **3.419 ± 0.878**, ElasticNet **3.475 ± 0.929** years in cohort-mean MAE. These used one fixed neural configuration and repetition and are not plotted in Figure 5.

<!-- T15; sources R33 R34 R35 -->
We then formed biological groups, or modules, from DNA-region annotations, aging-related gene lists and protein-interaction networks. CpGs send information to a group, which sends a summary back to its members. This follows the course's [heterogeneous-graph idea](https://web.stanford.edu/class/cs224w/slides/09-hetero.pdf), with CpGs and groups as two node types.

We tested adding measurements from other CpGs chosen for weak age correlation in the fitting data, called reference features. We also tested a penalty discouraging study-related differences in learned signals after allowing for age. Baselines received matching measurements; the plain network used the same penalty. Real groups did not consistently have lower mean errors than scrambled groups. The plain network had lower mean error in all four settings.

![Real biological modules show no consistent advantage across the four reference-feature and penalty settings.](track2_verified_ac_20261208/figures/track2_cohort.png)

**Figure 6. Biological groups and matched controls.** Groups use island/promoter annotations, aging/senescence sets and STRING communities. Two rewires preserve CpG degrees and group sizes. Without either addition, cohort-mean errors were **3.730 ± 0.562** years for real modules and **3.525 ± 0.687** for MLP. “Unpenalized EN anchor” means no added cohort penalty; ElasticNet retains its own L1/L2 penalties. The added penalty does not establish causal adjustment.

### 3. Can graph relationships help when measurements are missing?

<!-- T16; sources R19 R20 -->
Some laboratory panels measure fewer DNA sites than a clock expects. We hid development-sample measurements following the older GPL8490/27K panel's pattern, then filled the gaps—a process called **imputation**.

**Diffusion** uses positive and negative correlations to carry information from observed sites to missing ones. A **mask-aware GNN** learns to predict hidden values while receiving a flag for which measurements are missing.

Every method fed its filled-in measurements through the same frozen plain-network clock. Clock selection used complete data; filling-method settings used masked validation data. Methods restored observed values and clipped filled values to 0–1. We measured resulting **age error**, not reconstruction accuracy. In course terms, filling each CpG is node-level prediction; one age per person is graph-level prediction.

![Signed correlations provide information for missing CpGs while observed values remain fixed.](../../figures/ac_graph_diffusion_teaching_codex_20261208.gif)

**Figure 7. A toy missing-value example.** This calculation uses positive and negative correlations, unlike the GCN's binary edges. A missing component disconnected from observed values stays at the fitting mean. The animation illustrates the calculation; its values are not experimental results.

<!-- T17; sources R21 R22 R23 -->
Here, connections helped: both graph filling methods had lower mean age error than their listed scrambled/empty controls. Methods without a graph did better still. Panel Ridge, a penalized linear method, and dense Ledoit–Wolf [8], which stabilizes estimates of how measurements vary together, both gave errors of about **5.5 years**, versus roughly **9.7–11.0** for the real graph methods.

![Real graph methods improve on their controls under the primary mask, while dense alternatives have lower age errors.](track1_verified_ac_20261208/figures/track1_cohort.png)

**Figure 8. All 14 filling methods and the complete-data reference.** Cohort-mean MAE across all 15 development evaluations: real diffusion **10.995 ± 3.197**, mask-aware real GNN **9.670 ± 1.901**, panel Ridge **5.495 ± 0.967**, dense Ledoit–Wolf **5.508 ± 0.950**, mask-aware MLP **7.887 ± 0.821**, mean filling **16.122 ± 1.384** years. The complete-data reference is unavailable on a sparse panel. We make no findings here from other masks or reconstruction error.

### 4. Do the findings transfer to the benchmark?

<!-- T18; sources R24 R25 R26 -->
We froze final clocks and filling methods before applying them to **2,830 eligible healthy-control samples from 40 studies** (Figure 1). We combined platform results by sample count within studies, then weighted studies equally. The linear and plain-network clocks were off by about **5.8 and 5.9 years**, compared with **6.3** for the real graph clock. Real edges had higher mean error than rewired edges but lower error than random or empty edges. Figure 1 gives the exact three-seed means and SDs.

<!-- T19; sources R27 plus verified saved-bundle blend-weight evidence -->
A half-and-half average of linear and plain-network predictions had slightly lower mean error than the linear clock. Only **19 of 40 studies** improved, so this is not an established general gain.

Validation-selected weights assigned everything to the MLP or real GCN in all three final fits: these “blends” reproduce their neural component's predictions exactly. Fixed 50/50 blends remain different comparisons. All weights were fixed or selected before benchmark scoring.

![The fixed ElasticNet–MLP blend has a small mean benchmark-error gap to ElasticNet.](track4_publication_panels_ac_20261208/hc_study_equal_mae_fixed_blends.png)

**Figure 9. Fixed blends, with every graph control retained.** Study-equal MAE across three fitting seeds: ElasticNet–MLP **5.724 ± 0.184**, ElasticNet–real-GCN **5.944 ± 0.097** years. The paired linear–MLP blend minus ElasticNet difference was **−0.062 ± 0.183** years. Dots show seeds; bars show their SD.

<!-- T20; sources R28 R29 -->
The same broad pattern appeared in **103 people from two studies measured on the actual 27K panel**. Through the frozen plain-network clock, the real graph methods had lower mean age errors than their listed scrambled/empty controls, while nongraph alternatives had lower means. Three fitting seeds do not increase the number of independent studies.

![On the two native-27K studies, the real graph imputers improve on controls while nongraph alternatives have lower mean error.](track4_publication_panels_ac_20261208/native_study_equal_mae_mlp_S.png)

**Figure 10. All 13 methods for filling missing values on native 27K data.** Study-equal MAE: real diffusion **8.964 ± 1.858**, mask-GNN **8.265 ± 0.909**, mask-MLP **7.106 ± 0.424**, panel Ridge **7.487 ± 1.439**, dense Ledoit–Wolf **7.507 ± 1.437** years. Dots and bars show three fitting seeds and their SD.

<!-- T21; sources R30 plus approved historical P9, audited Track 4 subgroup tables, and count-replayed historical P9 enrichment -->
**Different ages and laboratory panels.** The real graph clock had higher mean error than the plain network in **eight of nine overlapping age/panel subgroups**. Its extra error increased across the older age bands. They were nearly tied under age 20 and on mean-filled 27K data. Real-versus-rewired differences went both ways.

Here, every person within a subgroup has equal weight, and we average three fitting seeds. These overlapping groups are not independent tests of an age or platform effect. Across ElasticNet, MLP and real GCN, mean errors were **3.77–6.02 years on 450K/EPIC**, versus **about 13.5–13.8 on mean-filled 27K**. The platform groups contain different people.

**Subgroup details.** GCN minus MLP was **−0.01 years** under age 20 (41 people), **+0.22 at 20–40**, **+0.43 at 40–60** and **+0.72 at 60+**; it was **+0.03** on GPL8490/27K (103 people). GCN minus rewired ranged from **−0.26 to +0.77 years**. For final-fit ElasticNet, mean ± SD ranged from **4.79 ± 0.53 to 6.66 ± 0.58** years across four age bands and **3.77 ± 0.34 to 13.79 ± 0.34** across five platforms. These subgroup-pooled errors differ from the headline study-equal metric; the SDs are not SDs of paired model gaps.

**Explaining predictions.** Earlier analyses compared ages, platforms and tissues, and ranked CpGs with Integrated Gradients: an input's contribution relative to a reference input. All 15 relational-GCN attempts with GNNExplainer, another explanation tool, failed. We reuse saved explanations, not regenerated checkpoints or rankings. Attribution is not causation, and testing against genes used to build a graph would not be independent validation. These historical checks and the separate age-acceleration analysis—whether predicted age is unusually high or low for a person's chronological age—address different questions from the final benchmark.

Across all **540 GenAge and CellAge tests on those saved rankings**, we found no significant excess of aging-related genes among top-attributed genes after joint Benjamini–Hochberg correction (**all q = 1.0**). This does not show that aging biology is absent.

## What we learned

<!-- T22; sources R02 R21 R22 R25 R27 R37 -->
**A possible explanation.** The course's [permutation-invariance discussion](https://web.stanford.edu/class/cs224w/slides/03-GNN1.pdf) addresses graphs whose node order is arbitrary. Here, each input column always names the same CpG. A plain network can therefore learn which sites matter directly. Our graph clock also identifies each site and has a direct input-to-age path. Correlations might add little beyond these paths, but we did not isolate that explanation experimentally.

**Test the connections.** An accurate graph model does not prove that its chosen edges helped. Scrambled-edge controls ask that question.

**Keep strong alternatives.** A graph can improve a particular model and still lose to a model without one.

**Match the graph to the task.** Connections helped some missing-value methods reduce age error. Ordinary age prediction gave narrower or inconclusive findings. Filling missing measurements, predicting chronological age and studying age acceleration are different tasks.

## Limitations

<!-- T23; sources R13 R14 R15 R17 R24 R28 R37 -->
We had already examined the follow-up cohorts and benchmark, and the 15 development evaluations overlap. Their SDs describe variation, not confidence intervals. Our search for good settings was limited, and the native 27K check includes only two studies. Published-model comparisons use one run per arm on a reused collection; stalled and capped runs remain reported.

The default GCN's equivalence finding applies only to its predeclared setup. Broader architecture and graph-building tests remain inconclusive. These follow-ups do not replace the original held-out tests or complete the planned fully nested confirmation, with all model choices made inside each training split before independent scoring. Predicting chronological age also does not establish biological-aging or clinical validity. None of these results means that graphs never help.

## References

[1] Steve Horvath. “DNA methylation age of human tissues and cell types.” *Genome Biology*, 2013. [Article](https://link.springer.com/article/10.1186/gb-2013-14-10-r115).

[2] ComputAge. *ComputAgeBench*, public dataset, CC BY-SA 4.0. [Dataset card](https://huggingface.co/datasets/computage/computage_bench).

[3] Thomas N. Kipf and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” ICLR, 2017. [Paper](https://arxiv.org/abs/1609.02907).

[4] Matthias Fey and Jan Eric Lenssen. “Fast Graph Representation Learning with PyTorch Geometric.” ICLR workshop, 2019. [Paper](https://arxiv.org/abs/1903.02428).

[5] Ahmed et al. “GraphAge: Unleashing the power of graph neural network to decode epigenetic aging.” *PNAS Nexus* 4(6), pgaf177, 2025. [Article](https://academic.oup.com/pnasnexus/article/4/6/pgaf177/8156039). The [September 2025 correction](https://academic.oup.com/pnasnexus/article/4/9/pgaf294/8256918) corrects the third author's name to Md Abul Hassan Samee and adds a funding acknowledgment; it does not report a correction to results.

[6] Qing Qing et al. “Learning Multi-Relational Graph Representations for DNA Methylation-Based Biological Age Estimation.” Preprint, 2026. [Paper](https://arxiv.org/abs/2605.07175).

[7] Yao Li et al. “Bridging Sequence and Graph Structure for Epigenetic Age Prediction.” Preprint, 2026. [Paper](https://arxiv.org/abs/2605.10541).

[8] Ledoit and Wolf. “A well-conditioned estimator for large-dimensional covariance matrices.” *Journal of Multivariate Analysis* 88(2), 365–411, 2004. DOI: 10.1016/S0047-259X(03)00096-4. [Publisher](https://www.sciencedirect.com/science/article/pii/S0047259X03000964).
