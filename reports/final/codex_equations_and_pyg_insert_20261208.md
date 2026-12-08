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

Track 2 uses binary CpG–module incidence $B\in\{0,1\}^{N\times M}$, with $N=|S|$. Its normalized pooling and broadcast operators are

$$
P_{c\to m}=D_m^{-1}B^\top,\qquad P_{m\to c}=D_c^{-1}B.
$$

Degree denominators are clamped at one, leaving isolated rows zero. Within each topology, reference access off/on crosses penalty off/on. On fitting batches, the penalty ridge-residualizes activations against an intercept and standardized transformed age, then averages squared cohort residual means over eligible cohorts and features. Cohorts need four samples and at least two must qualify. This penalizes remaining cohort means; it does not establish causal deconfounding.

The [shared-graph diagram](../../figures/ac_graph_concept_ab_codex_20261208.png) and [topology controls](../../figures/ac_graph_concept_controls_codex_20261208.png) summarize these comparisons. The [eight-node animation](../../figures/ac_graph_diffusion_teaching_codex_20261208.gif) illustrates observed inputs, a signed conditional solve, and clipping/clamping back to methylation values. Its disconnected missing component stays at the fitting mean. All animation values are synthetic, with no performance claim.
