# Verified Model Formulations, Conceptual Visuals & Self-Contained PyG Block

*Drop-in technical & pedagogical section prepared by Carbon (`argon`) (`2026-12-08 04:30:57 PST`). All equations are anchored to the exact frozen production commits (`6758b83300e6d1497be5f8f714946d21373210ad`, `80d67afe351f7fad2ef4d537fdd7a20a5ef6c221`, `363fc6fae82aa314535f9b05781040e1be97c1f7`), all schematics/animations are strictly synthetic (`0` empirical result files opened), and the PyTorch Geometric snippet was executed on CPU to verify exact output parity.*

---

## 1. Core Formulations Anchored to Frozen Production Source

### 1.1 Shared-Graph Epigenetic Clock (`src/gnn_models.py:148–175`, commit `6758b83`)

Unlike molecular property prediction—where each sample is a distinct graph—every participant $b \in \{1,\dots,B\}$ here is a **signal vector** $\mathbf{x}_b \in \mathbb{R}^N$ of standardized CpG methylation values (`fit`-row center and scale) over one shared, fitting-estimated CpG graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ (`edge_index` of shape `[2, E]`, built strictly on fitting rows so held-out cohorts never enter feature screening, standardization, or edge estimation). Because scalar standardized values $x_{b,i}$ do not identify *which* genomic locus node $i$ represents, `GNNClock` combines a learned value projection $\mathbf{v} \in \mathbb{R}^H$ with a learned per-CpG identity embedding $\mathbf{e}_i \in \mathbb{R}^H$:

$$
\mathbf{h}_{b,i}^{(0)} = x_{b,i}\mathbf{v} + \mathbf{e}_i \in \mathbb{R}^H, \qquad
\mathbf{h}_b^{(\ell+1)} = \mathbf{h}_b^{(\ell)} + \operatorname{Dropout}\!\left(\operatorname{ReLU}\!\left(\operatorname{LayerNorm}\!\left(\operatorname{Conv}_\ell(\mathbf{h}_b^{(\ell)}, \mathcal{E})\right)\right)\right), \quad \ell = 0,\dots,L-1.
$$

For static-graph operators (`GCNConv`, `SAGEConv`, `GINConv`), $\operatorname{Conv}_\ell$ executes directly on `[B, N, H]` tensors without duplicating the graph across people; for operators requiring 2D node tables (`GATConv`, `PNAConv`, `RGCNConv`), `_disjoint` caches $B$ block-diagonal copies of `edge_index` (`[B*N, H]`). Predictions are formed in Horvath transformed-age space $y = F(\text{age})$ via a per-CpG readout $\mathbf{r}_i \in \mathbb{R}^H$ plus a **direct standardized-input linear skip** (`self.skip(x)`, shared identically with `MLPClock`):

$$
\hat{y}_b = \sum_{i=1}^N \langle \mathbf{r}_i, \mathbf{h}_{b,i}^{(L)}\rangle + \mathbf{w}_{\text{skip}}^\top \mathbf{x}_b + b_{\text{skip}}, \qquad \widehat{\text{age}}_b = F^{-1}(\hat{y}_b).
$$

![Article-width Panels A and B](../../figures/ac_graph_concept_ab_20261208.png)

*Caption (`figures/ac_graph_concept_ab_20261208.caption.md`):* **Synthetic schematic of shared-graph clock formulations (not empirical data).** **(A) People as signals on a shared CpG graph.** Selected CpG sites ($i = 1,\dots,N$) are fixed graph nodes, while each participant ($b = 1,\dots,B$) supplies a standardized methylation vector $\mathbf{x}_b \in \mathbb{R}^N$ evaluated on one fitting-estimated `edge_index`. `GNNClock` combines scalar value projection $x_{b,i}\mathbf{v}$ with a learned per-CpG identity embedding $\mathbf{e}_i$, applies $L$ residual message-passing layers (`[B, N, H]` static batching for `GCN`/`GraphSAGE`/`GIN`; disjoint `[B\cdot N, H]` copies for `GAT`/`PNA`/`RGCN`), and sums a node-specific readout $\langle \mathbf{r}_i, \mathbf{h}_{b,i}^{(L)}\rangle$ with a direct standardized-input linear skip $\mathbf{w}_{\text{skip}}^\top \mathbf{x}_b + b_{\text{skip}}$ in Horvath transformed-age space before inverse transformation to years. **(B) Co-methylation versus biological-module structure.** Our default first-party co-methylation graph (`P1`, `P2`, `P7` architectures, `Track 1`, `Track 3`) connects CpGs with fitting-row $|r_{ij}| \ge 0.45$ capped at $k = 10$ partners per site (`P7` also sweeps $\tau \in \{0.45, 0.80\}, k \in \{3, 10, 30\}$, whereas published clocks `P3–P5` use their own released graphs). Track 2 instead links active-support CpGs ($S$) to annotated modules (`HM450` CGI/promoter bins, `GenAge`, `CellAge`, and `STRING` v12 communities) via incidence $\mathbf{B} \in \{0,1\}^{|S|\times M}$ with row-normalized pooling $\mathbf{P}_{\text{c}\to\text{m}} = \mathbf{D}_{\text{m}}^{-1}\mathbf{B}^\top$ and broadcast $\mathbf{P}_{\text{m}\to\text{c}} = \mathbf{D}_{\text{c}}^{-1}\mathbf{B}$ (degrees clamped at $1$ for isolated entries), crossed in a $2\times 2$ design with extra-panel $|r| < 0.02$ reference summaries (supplied equally to matched `ElasticNet` and `MLP` comparators) and a fitting-only age-residualized cohort-mean dispersion penalty.

![Article-width 2x2 Matched Controls](../../figures/ac_graph_concept_controls_20261208.png)

*Caption (`figures/ac_graph_concept_controls_20261208.caption.md`):* **Synthetic `2 × 2` schematic of paired-initialization topology controls (not empirical data).** Within each neural graph family, all arms share paired initialization seeds: **(1) Real graph** uses the fitting-estimated co-methylation, typed-relation, or bipartite CpG–module edges; **(2) Degree-preserving rewired** applies double-edge swaps keeping exact node degrees (or exact CpG degrees and module sizes across two independent rewires `rewired0`, `rewired1` in Track 2); **(3) Erdős–Rényi $G(N, p)$** matches expected edge count in co-methylation and typed-relation experiments (`P1`, `P2`, `P7`, `Track 1`, `Track 3`; `RGCN` additionally includes a secondary relation-label shuffle, while Track 2 omits Erdős–Rényi in favor of two margin-preserving bipartite rewires); and **(4) Empty edges (`[2, 0]`)** removes neighbor messages (`GNNClock` retains self/root updates, `node_emb`, `LayerNorm`, readout, and standardized-input skip, whereas Track 2 `empty_edges=True` bypasses module pooling for a CpG-only self-update path despite retaining allocated parameters).

*(Full combined overview also available at `figures/ac_graph_concept_20261208.svg` and `figures/ac_graph_concept_20261208.png`.)*

---

### 1.2 Cross-Platform Conditional Graph Imputation (`src/cross_platform_prop_ac.py:155–258`, commit `6758b83`)

When a target cohort is assayed on a legacy or reduced array (e.g., `GPL8490` Illumina `27K`), each sample $b$ observes only the subset $O_b = \{j \in S : j \in \mathcal{P}_{\text{panel}} \text{ and } \beta_{b,j}^{\text{raw}} \text{ is finite}\}$, leaving $U_b = S \setminus O_b$ unmeasured. Using fitting-row signed correlations $W_{jk} = r_{jk}$ on active support $S$, Track 1 defines the positive-semidefinite **signed graph Laplacian**

$$
\mathbf{L}_{\text{signed}} = \mathbf{D}_{|\mathbf{W}|} - \mathbf{W}, \qquad (\mathbf{D}_{|\mathbf{W}|})_{jj} = \sum_{k=1}^{|S|} |W_{jk}|, \qquad \mathbf{z}^\top \mathbf{L}_{\text{signed}} \mathbf{z} = \frac{1}{2}\sum_{j,k} |W_{jk}|\,(z_j - \operatorname{sgn}(W_{jk})z_k)^2 \ge 0,
$$

which preserves anti-correlated probe pairs ($W_{jk} < 0$) without losing positive-semidefiniteness. For any SPD system matrix $\mathbf{M} \succ \mathbf{0}$—either regularized signed diffusion $\mathbf{M} = \mathbf{L}_{\text{signed}} + \gamma\mathbf{I}$ ($\gamma > 0$ selected on inner validation) or a Cholesky-guarded sparse Gaussian Markov random field precision matrix $\mathbf{M} = \boldsymbol{\Theta} \succ \mathbf{0}$ minimizing $-\log\det\boldsymbol{\Theta} + \operatorname{tr}(\mathbf{S}_{\text{shrunk}}\boldsymbol{\Theta})$ subject to $\Theta_{jk} = 0$ outside $\mathcal{E} \cup \operatorname{diag}$—the conditional Gaussian mean on $U_b$ given standardized $\mathbf{z}_{b,O_b}$ solves the exact block system (`solve_conditional_system`):

$$
\mathbf{M}_{U_b U_b} \hat{\mathbf{z}}_{b, U_b} = -\mathbf{M}_{U_b O_b} \mathbf{z}_{b, O_b}.
$$

If a connected component $C \subseteq U_b$ has zero edges into $O_b$, then $\mathbf{M}_{C, O_b} = \mathbf{0}$ and $\mathbf{M}_{C, C} \succ \mathbf{0}$ force $\hat{\mathbf{z}}_{b, C} = \mathbf{0}$ (the exact fitting-set mean). All linear, shrinkage, neural (`MaskDenoisingMLP`, `MaskGraphImputer`), and graph-control imputers apply the identical post-processing contract before scoring frozen unmasked clocks (`mlp_S`, `enet`, `blend50`): map $\hat{\boldsymbol{\beta}}_b = \operatorname{clip}(\hat{\mathbf{z}}_b \odot \mathbf{s} + \mathbf{c}, 0, 1)$, clamp genuinely observed finite raw measurements $\hat{\beta}_{b,j} \leftarrow \beta_{b,j}^{\text{raw}}$ for $j \in O_b$, and re-standardize with $(\mathbf{c}, \mathbf{s})$.

![Synthetic 3-Frame Conditional Diffusion Teaching GIF](../../figures/ac_graph_diffusion_teaching_20261208.gif)

*(Static 3-panel contact sheet for non-animated viewers: `figures/ac_graph_diffusion_teaching_20261208.png`.)*

*Caption (`figures/ac_graph_diffusion_teaching_20261208.caption.md`):* **Synthetic three-frame teaching illustration of conditional graph imputation (`solve_conditional_system`; not an empirical result).** Shown is an 8-node toy graph ($O = \{0, 3\}$ observed, $U = \{1, 2, 4, 5, 6, 7\}$ unobserved, $\gamma = 0.10$) solved in `float64` to illustrate how Track 1's regularized signed-Laplacian solver $(\mathbf{L}_{\text{signed}} + \gamma\mathbf{I})_{UU}\hat{\mathbf{z}}_U = -(\mathbf{L}_{\text{signed}} + \gamma\mathbf{I})_{UO}\mathbf{z}_O$ operates mechanically. **Frame 1:** Observed finite probes on a sparse target panel are standardized with fitting parameters ($z_0 = +1.40, z_3 = -1.10$), while unobserved panel probes start at $0.00$ (fitting mean). **Frame 2:** Solving the SPD block system propagates signals across fitting edges according to edge sign ($w_{0,1} = +0.82$ yields $\hat{z}_1 = +0.59$; negative correlations $w_{0,2} = -0.76$ and $w_{3,5} = -0.80$ invert sign to $\hat{z}_2 = -1.24$ and $\hat{z}_5 = +0.98$, since $\mathbf{L}_{\text{signed}} = \mathbf{D}_{|\mathbf{W}|} - \mathbf{W}$), whereas the disconnected unobserved component $\{6, 7\}$ has zero coupling to $O$ and provably remains at $\hat{z}_6 = \hat{z}_7 = 0.00$. **Frame 3:** All imputers map $\hat{\mathbf{z}}$ to $\hat{\boldsymbol{\beta}} = \operatorname{clip}(\hat{\mathbf{z}}\odot\mathbf{s}+\mathbf{c}, 0, 1)$, clamp genuinely observed finite raw measurements $\beta_O^{\text{raw}}$ exactly, and re-standardize before scoring the frozen unmasked clock (`mlp_S`, `enet`, `blend50`). This synthetic animation illustrates operator mechanics only; whether graph-based imputation outperforms mean imputation, dense Ledoit–Wolf, panel Ridge, `mask_mlp`, or randomized-graph controls on real cohorts is tested empirically in Tracks 1 and 4.

---

### 1.3 Bipartite CpG–Module Clock & Fitting-Only Cohort Dispersion Penalty (`src/bio_module_deconf_ac.py:331–415`, commit `6758b83`)

In Track 2, active-support CpGs ($i = 1,\dots,|S|$) connect to $M$ curated biological/annotation modules (`12` `HM450` CGI $\times$ promoter/gene-body bins, `GenAge`, `CellAge`, and `STRING` v12 communities with $\ge 3$ active CpGs) through binary incidence $\mathbf{B} \in \{0,1\}^{|S|\times M}$. With zero-safe clamped degrees $d_i^{\text{c}} = \max\!\left(1, \sum_{m=1}^M B_{im}\right)$ and $d_m^{\text{m}} = \max\!\left(1, \sum_{i=1}^{|S|} B_{im}\right)$, row-normalized CpG-to-module pooling and module-to-CpG broadcast matrices are defined (`bio_module_deconf_ac.py:333–337`) as:

$$
\mathbf{P}_{\text{c}\to\text{m}} = (\mathbf{B}\mathbf{D}_{\text{m}}^{-1})^\top = \mathbf{D}_{\text{m}}^{-1}\mathbf{B}^\top \in \mathbb{R}^{M\times |S|}, \qquad
\mathbf{P}_{\text{m}\to\text{c}} = \mathbf{D}_{\text{c}}^{-1}\mathbf{B} \in \mathbb{R}^{|S|\times M}.
$$

Starting from $\mathbf{h}_{\text{c},b,i}^{(0)} = x_{b,i}\mathbf{v} + \mathbf{e}_i^{\text{c}} + \mathbf{z}_{b,\text{ref}}\mathbf{W}_{\text{cov}}$ and $\mathbf{h}_{\text{m},b,m}^{(0)} = \mathbf{e}_m^{\text{m}}$, each bipartite layer $\ell$ pools CpG states into modules and broadcasts module context back to CpGs:

$$
\mathbf{h}_{\text{m},b}^{(\ell+1)} = \mathbf{h}_{\text{m},b}^{(\ell)} + \operatorname{Dropout}\!\left(\operatorname{ReLU}\!\left(\operatorname{LN}_{\text{m},\ell}\!\left(\mathbf{W}_{\text{c}\to\text{m},\ell}\bigl(\mathbf{P}_{\text{c}\to\text{m}}\mathbf{h}_{\text{c},b}^{(\ell)}\bigr)\right)\right)\right),
$$
$$
\mathbf{h}_{\text{c},b}^{(\ell+1)} = \mathbf{h}_{\text{c},b}^{(\ell)} + \operatorname{Dropout}\!\left(\operatorname{ReLU}\!\left(\operatorname{LN}_{\text{c},\ell}\!\left(\mathbf{W}_{\text{m}\to\text{c},\ell}\bigl(\mathbf{P}_{\text{m}\to\text{c}}\mathbf{h}_{\text{m},b}^{(\ell+1)}\bigr)\right)\right)\right).
$$

*(Under `empty_edges=True`, module pooling is bypassed and $\mathbf{h}_{\text{c},b}$ updates via the self-only residual $\mathbf{W}_{\text{m}\to\text{c},\ell}(\mathbf{h}_{\text{c},b}^{(\ell)})$, whereas `rewired0` and `rewired1` preserve both exact CpG degrees $d_i^{\text{c}}$ and exact module sizes $d_m^{\text{m}}$ via bipartite curveball swaps.)*

When the fitting-only cohort dispersion penalty (`coral` factor in the $2\times 2$ design) is active, mini-batch representations $\mathbf{A} \in \mathbb{R}^{B\times D}$ on **fitting cohorts only** are linearly residualized against transformed fitting age $\mathbf{X}_{\text{age}} = [\mathbf{1}, \mathbf{y}_{\text{fit}}] \in \mathbb{R}^{B\times 2}$ so true age differences between younger and older studies are preserved while age-adjusted study-mean offsets across fitting cohorts $\mathcal{C}_{\ge 4} = \{c : n_c \ge 4\}$ ($|\mathcal{C}_{\ge 4}| \ge 2$) are penalized:

$$
\widetilde{\mathbf{A}} = \mathbf{A} - \mathbf{X}_{\text{age}}\left(\mathbf{X}_{\text{age}}^\top \mathbf{X}_{\text{age}} + 10^{-3}\mathbf{I}_2\right)^{-1}\mathbf{X}_{\text{age}}^\top \mathbf{A}, \qquad
\mathcal{L}_{\text{cohort}} = \frac{1}{|\mathcal{C}_{\ge 4}|\,D}\sum_{c \in \mathcal{C}_{\ge 4}} \left\|\frac{1}{n_c}\sum_{b : c_b = c} \widetilde{\mathbf{A}}_b\right\|_2^2.
$$

---

## 2. Self-Contained Synthetic PyTorch Geometric Block (`verify_pyg_snippet_carbon_20261208.py`)

Medium and Colab readers can run the following standalone `PyTorch + PyTorch Geometric` script on CPU in under two seconds (`0` dataset downloads or project imports) to see static `[B, N, H]` shared-graph message passing, exact observation clamping, and paired-initialization degree-preserving vs. empty-edge controls in action:

```python
#!/usr/bin/env python3
"""Self-contained synthetic PyG snippet verifier for CS224W final blog insert.

Runs purely on synthetic CPU tensors using standard PyTorch and PyTorch Geometric
(no project data, no trained checkpoints, no research metrics).
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected


class ToyMaskGraphBlock(nn.Module):
    """Minimal static-graph [B, N, H] masked-probe block with observation clamping."""

    def __init__(self, num_nodes: int, hidden: int = 16):
        super().__init__()
        self.in_proj = nn.Linear(2, hidden)
        self.node_emb = nn.Parameter(torch.randn(num_nodes, hidden) * 0.05)
        self.conv = GCNConv(hidden, hidden, cached=False)
        self.norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, 1)

    def forward(self, z_obs: torch.Tensor, obs_mask: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x_in = torch.stack([z_obs * obs_mask, obs_mask], dim=-1)      # [B, N, 2]
        h0 = self.in_proj(x_in) + self.node_emb.unsqueeze(0)          # [B, N, H]
        h1 = h0 + torch.relu(self.norm(self.conv(h0, edge_index)))    # static [B, N, H]
        z_hat = self.out_proj(h1).squeeze(-1)                         # [B, N]
        return torch.where(obs_mask > 0.5, z_obs, z_hat)              # clamp observed sites


def main() -> None:
    torch.manual_seed(224)
    B, N = 3, 6
    z_true = torch.randn(B, N)
    obs_mask = torch.tensor([[1, 0, 1, 0, 0, 1],
                             [1, 1, 0, 0, 1, 0],
                             [0, 1, 0, 1, 0, 1]], dtype=torch.float32)
    z_obs = z_true * obs_mask

    # Real 6-node graph (deg = [3, 2, 3, 2, 1, 1]) vs degree-preserving swap vs empty [2, 0]
    ei_real = to_undirected(torch.tensor([[0, 0, 0, 1, 2, 3], [1, 2, 3, 2, 4, 5]]), num_nodes=N)
    ei_rew = to_undirected(torch.tensor([[0, 0, 0, 1, 2, 2], [1, 2, 4, 3, 3, 5]]), num_nodes=N)
    ei_empty = torch.empty((2, 0), dtype=torch.long)

    deg_real = torch.bincount(ei_real[0], minlength=N).tolist()
    deg_rew = torch.bincount(ei_rew[0], minlength=N).tolist()
    assert deg_real == deg_rew == [3, 2, 3, 2, 1, 1]

    outs = {}
    ref_state = None
    for name, ei in (("real", ei_real), ("rewired", ei_rew), ("empty", ei_empty)):
        torch.manual_seed(7)  # identical initial parameters across all graph arms
        model = ToyMaskGraphBlock(num_nodes=N, hidden=16).eval()
        if ref_state is None:
            ref_state = model.state_dict()
        else:
            assert all(torch.equal(ref_state[k], v) for k, v in model.state_dict().items())
        with torch.no_grad():
            outs[name] = model(z_obs, obs_mask, ei)
        assert outs[name].shape == (B, N)
        assert torch.equal(outs[name][obs_mask > 0.5], z_obs[obs_mask > 0.5])

    hidden_mask = obs_mask < 0.5
    diff_real_rew = float((outs["real"][hidden_mask] - outs["rewired"][hidden_mask]).abs().mean())
    diff_real_emp = float((outs["real"][hidden_mask] - outs["empty"][hidden_mask]).abs().mean())
    print(f"Batch output shape: {tuple(outs['real'].shape)} | degrees real={deg_real}, rewired={deg_rew}")
    print(f"Observed-site clamp max|err|: {float((outs['real'] - z_obs)[obs_mask > 0.5].abs().max()):.1e}")
    print(f"Untrained hidden-site mean|diff|: real vs rewired = {diff_real_rew:.4f}, real vs empty = {diff_real_emp:.4f}")


if __name__ == "__main__":
    main()
```

**Verified CPU output (`python reports/final/verify_pyg_snippet_carbon_20261208.py`):**

```text
Batch output shape: (3, 6) | degrees real=[3, 2, 3, 2, 1, 1], rewired=[3, 2, 3, 2, 1, 1]
Observed-site clamp max|err|: 0.0e+00
Untrained hidden-site mean|diff|: real vs rewired = 0.0657, real vs empty = 0.0654
```
