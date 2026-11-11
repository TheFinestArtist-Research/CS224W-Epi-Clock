# CS224W lectures 1-8: techniques and how they apply to the epigenetic-clock GNN

Made on 2026-11-10 from the structured results of eight lecture readers (one agent per
lecture PDF, each read in full). Pages are PDF page numbers. The text is the readers' own
judgment; nothing here was run. "ElasticNet" means the project's sparse linear baseline.
The pages were not checked by a second reader.

## 01-intro.pdf

Title: CS224W Lecture 1: Introduction to Machine Learning for Graphs (course logistics, why graphs,
  choice of graph representation, applications and task levels)
Pages read: 68 of 68.

### Techniques rated high or medium

- [high] Edge direction, weights and attributes; per-sample edge features (contrast edges) (p. 38,
  65-66)
  How it applies: Put a sample-dependent attribute on each edge: the difference x_i - x_j. Use
    directed edges from reference CpGs to signal CpGs. Choose references j for signal CpG i on
    training rows only: high correlation with i after removing age, near-zero correlation with age.
    Message into i: x_i - mean_j x_j, or a small shared MLP on the differences, plus the linear
    skip. The node set must include reference probes that the label screen currently discards.
  Against ElasticNet: An additive offset shared by i and its neighbours cancels in the difference;
    the diagnostics say 65-73% of neighbour-mean variance is such an offset. All graph uses tried so
    far are low-pass (smoothing, Laplacian penalties) and keep the offset; this is high-pass and
    uses neighbours as local negative controls. Limit: the difference is linear in x, so ElasticNet
    on all CpGs can already express it. The design changes the prior (built-in invariance), not the
    hypothesis class, so expect a small effect or none.
  Overlap with work already done: Age-adjusted graphs are planned; this gives them a purpose
    (selecting references). Gates mixing in outside-S neighbours were tried without gain, but as
    extra signal, not as subtracted references; that result still lowers the prior. Product features
    along edges were tried; differences are not listed.
- [medium] Choice of representation: what are nodes, what are edges (p. 37 (examples 50, 61, 63,
  65))
  How it applies: Treat "nodes = screened CpGs, edges = co-methylation, one scalar feature" as one
    row in a table of representations. Add rows whose edges come from a source other than the
    training matrix: genomic proximity, annotation membership (CpG-gene or CpG-island bipartite),
    and sample / study nodes. Report results per representation.
  Against ElasticNet: No mechanism by itself. It identifies the variable to change: the diagnostics
    say the edges are redundant and batch-dominated, so a new edge source or a new use of edges has
    a possible mechanism, while a new layer type on the same edges does not.
  Overlap with work already done: STRING edges (an external source) were tried as product features
    without gain. Signed and age-adjusted graphs are planned but are still derived from the training
    matrix.
- [medium] Fixed node order: the stated difficulty of graph learning does not apply to our data (p.
  29-31)
  How it applies: Every sample has the same 2,000 CpGs in the same order with the same edges, so
    none of the listed difficulties holds. Use this as a diagnosis in the report: weight sharing
    across CpGs is a restriction here, and the 2,000 x 32 embedding and readout exist only to undo
    it. Design consequence: give per-CpG parameters directly (per-node linear weights first, graph
    terms as a small correction).
  Against ElasticNet: Cannot add accuracy. It explains a measured gap: a GCN with no edges on S
    (4.16) is far behind an MLP on S (3.73) because the GNN pays for a permutation symmetry the data
    does not have. ElasticNet and the MLP use the fixed order directly.
  Overlap with work already done: The linear skip and the ElasticNet-anchored family (planned)
    already follow this logic.
- [medium] Bipartite graphs and folded (projected) networks (p. 39)
  How it applies: (1) Diagnosis: the co-methylation graph is a folded projection of the bipartite
    sample-CpG matrix, built from the same matrix that supplies the node features. (2) Model: a
    bipartite CpG-to-group graph with groups from annotation (gene, CpG island) or modules; one
    pooling step CpG -> group and one broadcast step group -> CpG.
  Against ElasticNet: The diagnosis explains why neighbours are redundant given S (0.046 vs 0.095),
    why 65-73% of neighbour-mean variance is study offset, and why dense ridge beats graph
    neighbourhoods at reconstruction: the edges contain no information a dense linear model on X
    lacks. The bipartite model could only gain by averaging probe noise within a group; ElasticNet's
    L2 part already groups correlated probes, so the expected gain is small.
  Overlap with work already done: Outside-S principal components (another group summary) were tried
    without gain. An annotation-based CpG-group bipartite model is not in the tried or planned
    lists.
- [medium] Relational view: samples and studies as nodes, labels attached to nodes (p. 26-28, 46,
  68)
  How it applies: Schema: Study (44 rows), Sample (7,418 rows, foreign key to Study), CpG
    (annotation). Age becomes a node-level label on Sample nodes. A Study node connected to its
    samples pools their unlabeled features into a cohort summary (from age-uncorrelated reference
    probes) and sends it back to each sample to condition or correct the prediction. For a held-out
    cohort the Study node is built from that cohort's unlabeled samples.
  Against ElasticNet: It is the only representation in the lecture where the nuisance variable (the
    study) is an explicit node. One sample cannot separate "older person" from "shifted cohort"; a
    set of samples from the cohort can estimate the shift. ElasticNet as run sees one row at a time.
    A non-graph baseline (per-cohort centering, then ElasticNet) uses the same information and may
    capture the whole gain.
  Overlap with work already done: The participant kNN retrieval graph was tried; it links samples by
    similarity, not by cohort membership, so it does not isolate the cohort offset.

### Techniques rated low

- Heterogeneous graphs G = (V, E, R, T) (p. 35-36 (example 56))
- Spatial graph: edges from proximity (p. 50 (context 29-31))
- Task levels: node, link, subgraph, graph (p. 41-42, 44, 52, 59)
- Embedding distance objective (PinSage) (p. 54 (context 52-53))
- Node-level structure features: degree, centrality, local substructure (p. 45)
- Encoder-processor-decoder with additive skips; multi-mesh message passing; supersegments (p. 62,
  66-67)
- Tools: PyG and GraphGym (p. 6)
- The lecture's claim as the project hypothesis (p. 28 (qualifier 37))

### Top ideas from this lecture

1. Offset-cancelling contrast graph: neighbours as local negative controls (p. 37, 38, 65-66)
   Design: Node set = signal CpGs (ElasticNet support S or the label screen) plus reference CpGs
     that the label screen currently discards. For each signal CpG i choose up to k reference
     neighbours j on training rows only: high correlation with i after regressing out age, near-zero
     correlation with age. Directed edges j -> i with edge feature x_i - x_j. Simplest version is
     linear and fitted with native ElasticNet: age ~ sum_i w_i (x_i - mean_j x_j). The GNN version
     applies a small shared MLP to the differences and keeps the linear skip. This is my application
     of the slides (edge attributes, graph built from the input state); the slides do not propose
     it.
   Mechanism: An additive study offset shared by a CpG and its references cancels in the difference,
     and 65-73% of neighbour-mean variance is such an offset. Every graph use tested so far smooths
     over neighbours and therefore keeps the offset. A model that is invariant to the shared offset
     by construction may transfer better to an unseen cohort. Honest limit: the contrast is linear
     in x, so full ElasticNet can already represent it; the earlier negative result with outside-S
     gates lowers the prior. Expect a small effect or none.
   Controls: (1) Rewired: same number of references per node, chosen at random with matched degree.
     (2) No edges: signal CpGs only. (3) Global reference: x_i minus the sample's mean over all
     reference probes, to test whether the offset is local or global. (4) Same-input MLP and
     same-input ElasticNet given the difference features. (5) Before any model: share of
     between-study variance in x_i versus x_i - mean_j x_j on training rows, real graph versus
     rewired; if there is no drop relative to rewired, stop. The graph matters only if real beats
     both rewired and the global reference.
2. Edges that are not derived from the training matrix (annotation and genomic-position graph) (p.
  35-36, 39, 50)
   Design: Replace or complement co-methylation with relations from the array annotation: genomic
     adjacency within a distance window, same CpG island, same gene. Use them as separate relation
     types (heterogeneous graph) or as a bipartite CpG-to-group graph with one pooling step and one
     broadcast step. Include context CpGs from outside the 2,000-node screen, otherwise most nodes
     have no neighbour.
   Mechanism: The co-methylation graph is a folded projection of the same sample-CpG matrix that
     supplies the features, so it adds no information and carries the batch structure. Annotation
     edges are external, identical across folds and cannot leak. Any gain would come from pooling
     probe-level noise within a region. Honest limit: weak. STRING, also external, did not help, and
     ElasticNet can already weight several probes of one region. The main value is a cleaner test of
     "does the graph matter" that is not confounded by edges built from X.
   Controls: Rewired graph with the same degree sequence; groups of the same sizes with random
     membership; no edges; same-input MLP on the same CpG set; ElasticNet on the same CpG set plus
     group means.
3. Cohort as a node: sample-study graph that estimates the study offset (p. 26-28, 35, 46, 68)
   Design: Add one Study node per cohort, connected to its samples. The Study node pools a summary
     of its samples' unlabeled features (mean and spread of age-uncorrelated reference probes) and
     sends it to each sample, where it conditions the prediction or is subtracted from the inputs.
     For a held-out cohort the Study node is built from that cohort's unlabeled samples.
   Mechanism: The main nuisance is a study-level offset. A single-sample graph cannot observe it; a
     set of samples from the cohort can. This is information the current ElasticNet does not use.
     Honest limits: it is transductive at cohort level, so the team must decide whether the
     test-blindness rule allows it before anything is run; the offset is confounded with cohort mean
     age on age-related probes; and per-cohort centering followed by ElasticNet uses the same
     information without a graph and may capture the whole gain, in which case the result is a
     better baseline and not evidence for graphs.
   Controls: ElasticNet and MLP given the same cohort summary; per-cohort centering then ElasticNet;
     shuffled cohort membership (the rewired control for sample-study edges); no Study node; small
     cohorts examined separately because their summaries are noisy.

## 02-nodeemb.pdf

Title: Stanford CS224W: Node Embeddings (encoder-decoder, random-walk embeddings, node2vec,
  embedding entire graphs, matrix factorization, limits of shallow embeddings)
Pages read: 74 of 74.

### Techniques rated high or medium

- [high] Shallow embedding lookup (per-node table) (p. 20-23, 65)
  How it applies: Our per-node embedding (2,000 x 32) is exactly this table, trained from labels. It
    is what tells CpGs apart. Two checks: (1) how the scalar beta x_i is combined with the identity
    vector e_i. If added or concatenated, all nodes share one slope on x_i and identity only shifts
    the bias, so per-CpG slopes must be built through ReLU gating. A multiplicative encoder h_i =
    x_i * e_i + c_i gives per-CpG slopes directly and makes the no-edge model contain the linear
    model. (2) Parameter count: 64,000 (table) + 64,000 (readout) fitted from about 4,900 rows,
    against about 460 ElasticNet weights.
  Against ElasticNet: None by itself. A lookup table adds no information beyond CpG identity, which
    ElasticNet already has as one weight per CpG. Fixing it can only close the gap between the
    no-edge GCN on S (4.16) and the MLP on S (3.73), i.e. the embedding / readout / optimization
    failure mode.
  Overlap with work already done: The linear skip and the skip initialised at ElasticNet weights
    (planned) cover the linear part. Low-rank readouts are planned.
- [medium] Choice of node similarity (encoder-decoder framing) (p. 16-19, 24, 56-57)
  How it applies: Our similarity is |Pearson r| >= 0.45 on pooled training rows, and 65-73% of
    neighbour-mean variance is a between-study offset, so an edge mostly means "these probes shift
    together from study to study". Build two graphs from training rows: G_within (correlation after
    centring each CpG within each training cohort) for message passing, and G_between (the current
    pooled graph or cohort-mean correlation) for offset removal only.
  Against ElasticNet: Smoothing along G_between imports the study offset; along G_within it averages
    probe noise among CpGs that co-vary inside a study, without adding offset. ElasticNet's L1
    penalty keeps one representative per correlated group and does not get this averaging for free.
    Addresses the study-offset failure mode. Caveat: within-study co-variation is largely cell
    composition, which ElasticNet likely already captures.
  Overlap with work already done: Signed and age-adjusted graphs are planned. Within-study centring
    is not in the list given. Composition-dependent CpG slopes were tried and failed.
- [medium] Task-independent features plus a separate downstream learner (p. 7, 10-12, 26, 70)
  How it applies: Compute graph-derived per-sample features (module means, edge differences,
    neighbour-centred values) with fixed label-free arithmetic and give them to native ElasticNet
    (coordinate descent) with the raw CpGs. Use this as the first cheap gate before any GNN run,
    always beside the same features from a rewired graph.
  Against ElasticNet: It removes the neural optimization deficit from the comparison. It cannot
    create signal. The graph-Laplacian ElasticNet (3.942 vs 3.945) is one member of this family and
    gave nothing, so the prior for a gain is low.
  Overlap with work already done: Graph-Laplacian ElasticNet, ridge-corrected product features,
    outside-S principal components.
- [medium] Pair operators on node pairs (concatenate, Hadamard, sum/avg, distance) (p. 70)
  How it applies: My adaptation, not on the slide: apply the operators to the two ends of an edge
    inside one sample. Hadamard = product features along edges (tried, no gain). Sum / average =
    neighbour smoothing (tried, no gain). Difference = x_i minus the signed mean of its neighbours,
    which cancels an additive offset shared by both ends; this is the one operator not yet tested
    according to the brief. Hadamard also describes the feature-times-identity encoder.
  Against ElasticNet: Weak for a linear learner when the difference is added as a feature, because
    [x, x - neighbour mean] spans the same space as [x, neighbour mean]. Only the replace form (the
    model sees differences only, a hard invariance to module-wide shifts) is a different model.
    Addresses the study-offset failure mode.
  Overlap with work already done: Product features and smoothing are done. Difference features
    overlap with neighbour-mean features in the linear case.
- [medium] Graph embedding by sum / average of node embeddings (p. 59-60, 62)
  How it applies: Our readout is a node-specific weighted sum, which is correct: a plain sum or mean
    forgets which CpG is which. Because all samples share one topology, any structure-only z_G is
    identical for every sample; all sample-level signal must enter through the beta values.
  Against ElasticNet: None. It is a statement about what cannot work: structure-only graph
    embeddings carry zero age information here.
  Overlap with work already done: Low-rank and MLP readouts are planned.
- [medium] Virtual node / super-node (p. 61-62)
  How it applies: Add one virtual node per co-methylation module (or per probe design type, or one
    global node). Its state summarizes the module in the current sample, i.e. estimates the module's
    offset; member CpGs read it back in one hop and can subtract it.
  Against ElasticNet: A learned per-sample normalization that uses many probes outside S, which
    ElasticNet does not see. Addresses the study-offset failure mode. Caveat: a global virtual node
    is close to the first outside-S principal component, which gave no gain. More useful as the
    implementation of offset cancellation than as an idea of its own.
  Overlap with work already done: Outside-S principal components; gates that mix in outside-S
    neighbours.
- [medium] Matrix-factorization view of DeepWalk / node2vec (p. 64-69)
  How it applies: (1) It predicts that node2vec vectors on our thresholded-correlation graph are
    close to a spectral embedding, so nearly redundant with the planned Laplacian positional
    encodings and with principal-component loadings. (2) For 2,000 nodes the matrix can be built
    densely and factorized by truncated SVD: label-free CpG embeddings without walks, negative
    sampling or SGD, identical on every run up to sign.
  Against ElasticNet: None by itself. It saves effort (do not add node2vec on top of Laplacian
    encodings) and gives a stable way to build frozen CpG embeddings, which helps the
    numerical-instability failure mode.
  Overlap with work already done: Planned Laplacian positional encodings; tried outside-S principal
    components.
- [medium] Limits of shallow embeddings (transductive, no structural similarity, no features) (p.
  72-74)
  How it applies: Our CpG set is the same in training and test cohorts, so a per-CpG table is
    legitimate. Embeddings from different seeds or folds are not aligned, so seed ensembles must
    average predictions, never tables or readout weights. Because shallow embeddings ignore
    features, they describe a CpG, never a sample.
  Against ElasticNet: None. Theory that rules out structure-only approaches and parameter averaging
    across seeds.
  Overlap with work already done: Seed ensembles are planned.

### Techniques rated low

- Hierarchical pooling (DiffPool preview) (p. 63)
- DeepWalk random-walk embedding objective (p. 28-39, 44-45)
- node2vec biased second-order walks (p, q) (p. 46-54)
- Other random-walk ideas (attribute-biased, learned weights, LINE, struct2vec, HARP) (p. 55)
- Negative sampling (p. 40-41)
- Gradient descent / stochastic gradient descent (p. 42-43)
- Graphlets / Graphlet Degree Vector (p. 8-9)

### Top ideas from this lecture

1. Use the graph to cancel the study offset, not to borrow signal (p. 57, 60-63, 70)
   Design: Standardize each CpG on training rows. For each CpG i in S compute c_i = x_i minus the
     signed mean of its neighbours (or of its module's virtual node; neighbours may lie outside S).
     Version A (replace): the model sees only c_S, so its prediction cannot change when a whole
     module shifts by a constant. Version B (augment): the model sees [x_S, c_S]; for a linear
     learner this spans the same space as [x_S, neighbour means], so it is only new for nonlinear
     models. Fit with native ElasticNet first, then the MLP on S, then as the GNN input encoding.
     Gate before training, on inner development units only: the between-study variance share of c_i
     must fall well below that of x_i, and the age correlation of x_i must largely survive in c_i;
     otherwise stop. Check first whether the earlier input-reconstruction experiment gave a model
     both x and its reconstruction; if so only Version A is new.
   Mechanism: Every graph use tested so far averages over neighbours, but the diagnostics say what
     neighbours share is mostly the study offset (65-73%). Subtracting the neighbour mean cancels an
     additive offset that is smooth over the graph. ElasticNet can learn opposite-sign weights on
     neighbours, but must estimate those directions from only about 35 training cohorts of offset
     realizations and pay L1 for each; Version A imposes the invariance instead. The cost is that
     age signal shared with neighbours is subtracted too. Expect lower cohort-level bias and higher
     within-cohort noise, which may suit cohort-mean MAE and the planned GNN-ElasticNet blend.
     Chance of beating ElasticNet outright: low. Chance of a clear real-versus-rewired difference:
     moderate. The offset application is my adaptation; the slides supply the pair operators, the
     virtual node and the similarity rule.
   Controls: (1) The same construction on a degree-preserving rewired graph: rewired partners do not
     share the offset, so cancellation should fail and the result should be clearly worse. (2)
     Random partners matched on mean beta. (3) Subtracting one global sample mean, to test whether a
     graph is needed at all. (4) No edges. (5) MLP and ElasticNet on the same c_S input.
2. Repair the identity path: beta times a frozen, graph-factorized CpG embedding (p. 20-23, 26,
  65-69, 70, 72)
   Design: Per fold, build Z (2,000 x d, d about 8-16) by truncated SVD of the DeepWalk matrix on
     the training graph; deterministic and label-free; freeze it. Encoder: h_i = x_i * (W1 z_i) + W0
     z_i, so each CpG's slope and intercept are linear functions of its frozen embedding and the GNN
     branch has a few hundred parameters instead of 64,000. Keep the planned free linear skip
     initialised at ElasticNet weights so the linear part is unrestricted. Use a low-rank readout
     through the same Z. First read the current code to see whether beta and the embedding are
     combined additively or multiplicatively.
   Mechanism: The no-edge GCN on S (4.16) is far behind the MLP on S (3.73), so the embedding and
     readout fail before any edge is used; until that is fixed a real-versus-rewired comparison
     measures little. This design adds no information. It removes label-fitted identity parameters
     and one source of seed variance, and ties the nonlinear response of CpGs that are close in the
     graph. If the small nonlinear gain of the MLP on S (3.60 vs 3.69) is real, sharing its shape
     across graph-similar CpGs could make it less selector-sensitive. At best a small gain over
     ElasticNet.
   Controls: (1) Frozen random Z of the same size: if it does as well, freezing helps and the graph
     does not. (2) Z from the rewired graph. (3) The current learned table. (4) Same-input MLP. (5)
     Additive instead of multiplicative encoder.
3. Two graphs, split by what an edge means (within-study versus between-study similarity) (p. 24,
  56-57)
   Design: G_within: centre every CpG within each training cohort, pool the centred rows, keep top
     partners at the same edge density as the current graph (optionally also remove age within
     cohort). G_between: the current pooled graph or correlation of cohort-mean profiles. Use
     G_within for message passing and smoothing; use G_between only for offset cancellation (idea
     1). Gate before training, on inner development units: recompute the two existing diagnostics on
     G_within. The between-study share of neighbour-mean variance should fall well below 65-73%, and
     the residual age correlation of neighbours given S should rise above the random-probe value
     (0.095). Report edge overlap with the current graph. If the residual age correlation stays
     below random, stop.
   Mechanism: The lecture's rule is to choose the similarity that matches the application.
     Pooled-correlation edges mostly mark shared study offset, so smoothing along them imports
     nuisance. Within-study edges connect CpGs that co-vary across individuals in the same batch;
     averaging over them reduces probe-level noise without adding study offset, which a sparse
     linear model does not do for free. Caveat: within-study co-variation is largely cell
     composition, which ElasticNet probably captures, and composition-dependent slopes already
     failed.
   Controls: Rewired G_within at equal degree; the pooled graph; no edges; same-input MLP and
     ElasticNet given neighbour means from each graph.

## 03-GNN1.pdf

Title: Stanford CS224W: Graph Neural Networks (GNN 1) - deep graph encoders, permutation
  invariance/equivariance, GCN, training, inductive capability, GNN vs CNN vs Transformer, appendix
  on basics of deep learning
Pages read: 89 of 89.

### Techniques rated high or medium

- [high] T1. Permutation invariance / equivariance as the GNN design principle (p. 19-34, 44-46)
  How it applies: The premise is false for us: every node is a named CpG, identical in all samples,
    so node permutation is not a symmetry of the problem. A pure GCN (p.43) with one scalar feature
    and shared weights gives two CpGs with equal beta and equal neighbour values the same embedding;
    with an invariant readout the model is a symmetric function of node values and cannot give CpG i
    a positive and CpG j a negative weight. The transferable lesson is the method: build in the
    symmetry the problem does have. Our nuisance symmetry is x -> x + study offset, shared by
    co-methylated neighbours; a feature x_v minus the mean of its neighbours is invariant to any
    offset that is constant on a neighbourhood. (That transfer is my extrapolation; the lecture
    treats only permutations.)
  Against ElasticNet: Permutation equivariance itself adds nothing and removes the information
    ElasticNet uses (which CpG is which). It explains failure mode (a). A possible gain comes only
    from swapping the symmetry for offset invariance (see T4 and top idea 1), which targets failure
    mode (c).
  Overlap with work already done: Explains the existing result that GCN and GCN-without-edges both
    trail ElasticNet; the team already breaks equivariance with per-node embedding and readout
    tables. Nothing to add as a model component.
- [high] T2. Shallow embedding lookup and one-hot node identity (p. 5-6, 16)
  How it applies: Our per-node embedding (2,000 x 32) is a one-hot identity through a learned table,
    and the per-node readout (2,000 x 32) is a second table: about 128,000 unshared parameters
    trained by Adam on about 4,900 rows, against about 460 non-zero ElasticNet weights. Design
    options: replace the free tables by low-dimensional per-fold descriptors computed on training
    rows (ElasticNet coefficient, marginal age slope and correlation, mean, SD, between-study
    variance share, probe annotation, Laplacian positional encodings) and share all weights; or keep
    the tables but start at and penalise toward ElasticNet.
  Against ElasticNet: Cannot add information beyond ElasticNet. It can only reduce variance and
    optimisation difficulty in the GNN family. Addresses failure modes (a) and (e), and the
    development finding that a GCN with no edges on S (4.16) is far behind the MLP on S (3.73).
  Overlap with work already done: Planned: skip initialised at ElasticNet weights, low-rank
    readouts, Laplacian positional encodings. New part: removing the free tables altogether.
- [high] T4. GCN layer: mean of neighbours plus a separate self term (p. 41-43, 48)
  How it applies: (1) The neighbour mean is a low-pass filter: if a value = age signal + study
    offset shared by neighbours + independent noise, averaging d neighbours divides the independent
    noise by d and leaves the shared offset, so the offset share of variance rises. This matches the
    measured 65-73% between-study share of neighbour means. (2) Because W_k and B_k are separate,
    the layer can represent B*(x_v - neighbour mean) with W = -B: a high-pass, offset-cancelling
    feature. Use K = 1, initialise at W = -B, ElasticNet as offset. Check which layer the code calls
    GCN: the usual library Kipf-Welling layer has one weight for self and neighbours with self-loops
    and symmetric normalisation (general knowledge; the p.61 screenshot appears to show this form)
    and cannot form the contrast in one layer; the lecture's form with a separate self weight can.
  Against ElasticNet: ElasticNet can express a contrast (it is linear in X) but the L1 penalty
    charges for every anchor weight, so it prefers single CpGs. Supplying the contrast as one
    feature changes the penalty geometry, and the contrast removes any locally shared offset in an
    unseen study, including directions never seen in training. Addresses failure mode (c). It may
    fail because co-methylated neighbours also share age signal, and ElasticNet's mixed-sign weights
    may already cancel most offsets.
  Overlap with work already done: Graph-Laplacian ElasticNet (3.942 vs 3.945) and signed neighbour
    smoothing were neutral, but both smooth, the opposite of a contrast. Denoising used the
    reconstruction (low-pass); check whether the residual was ever used as an input. Related to
    planned signed and age-adjusted graphs.
- [high] T5. Matrix formulation D^-1 A H and linear collapse of stacked linear layers (p. 49-50, 86)
  How it applies: A GCN without non-linearity is exactly a linear model on [X, A~X, A~^2 X, ...].
    Precompute these once per fold and fit them with the native ElasticNet solver. That gives the
    score of a linear GNN with perfect optimisation and separates the value of graph information
    from the Adam deficit.
  Against ElasticNet: Stated exactly: if all neighbours are already in the feature set, A~X is a
    linear function of X, the hypothesis class is unchanged, and the graph can act only through the
    penalty (as a prior). If neighbours come from outside the feature set it adds information, but
    outside-S neighbour gates were tried and did not help. So expected gain is small; diagnostic
    value is high. Addresses failure mode (e) by avoiding neural fitting.
  Overlap with work already done: Graph-Laplacian ElasticNet is the prior version and was neutral.
    Fixed graph-filter features with the native solver may not have been run as such.
- [medium] T3. The naive MLP on [A, X] and its three objections (p. 17, 32-34)
  How it applies: None of the objections holds: |V| is fixed at about 2,000, the order is canonical,
    and A is the same constant matrix in every sample so it carries no per-sample information ([A,
    X] reduces to X). Any GNN on a fixed graph with node identity is a constrained special case of
    an MLP on X, so it can never have more capacity; it can only win through a better prior. The
    same-input MLP is therefore the correct reference for every GNN variant.
  Against ElasticNet: The MLP is where the only observed non-linear gain appeared (3.60 vs 3.69 on
    development units, selector-sensitive). A GNN can beat it only by lower variance from a prior
    that matches the truth; the measured redundancy of neighbours (0.046 vs 0.095) says the
    co-methylation prior does not.
  Overlap with work already done: The same-input MLP is already a control. Keep it for every new
    design.
- [medium] T6. Computation graphs and depth = K-hop receptive field (p. 36-40)
  How it applies: This fixes the hypothesis class. With no edges, node v's final state depends only
    on (x_v, identity of v), so the prediction is a sum of one-variable functions per CpG: an
    additive model with no cross-CpG interactions (assuming a per-node linear readout and no
    normalisation or pooling that mixes nodes). With K layers it is a sum of functions of K-hop
    neighbourhoods. The MLP has all interactions. So 'MLP on S 3.73 vs GCN-no-edges on S 4.16'
    compares full-interaction with additive, on top of any optimisation gap. With about 10 partners
    per node, two layers mix about 100 CpGs and repeat the offset-concentrating average: use K = 1
    and put extra depth into self transformations.
  Against ElasticNet: Graph-local non-linear interactions are the only thing depth adds. The
    co-methylation graph restricts interactions to the partners found redundant given S, and edge
    product features were no better than rewired, so the evidence is against a gain.
  Overlap with work already done: Depth is part of planned tuning. The additive-versus-interaction
    reading is new as an explanation. Over-smoothing is not covered in this lecture.
- [medium] T7. Parameter sharing and inductive capability (p. 55-60)
  How it applies: There are no unseen nodes or graphs here (test samples are new feature vectors on
    the same graph), so the stated benefit is unused. The side benefit is real: with informative
    node descriptors in place of free identity tables, a shared-weight GNN has a few thousand
    parameters and learns one response rule per kind of CpG, pooling evidence across CpGs. Design:
    node input [beta, standardised beta, descriptor]; one shared layer; prediction = ElasticNet
    offset + sum over nodes of a small shared readout.
  Against ElasticNet: A gain is possible only if a non-linear response shape is common to many CpGs
    (for example saturation of beta near 0 or 1) that a per-CpG linear weight misses and a per-CpG
    free function is too noisy to learn. Edges are not needed for it. Otherwise it only narrows the
    GNN-to-MLP gap. Addresses failure modes (d) and (e).
  Overlap with work already done: ElasticNet-anchored family is planned; the new part is removing
    the free tables.
- [medium] T10. GNN vs CNN: per-neighbour weights when an ordering exists (p. 64-68)
  How it applies: We have the order: every edge joins two named CpGs and is the same in every
    sample. So one weight per edge is legitimate: z_v = sigma( sum over u in N(v) and v of w_vu x_u
    + b_v ), a locally connected layer whose sparsity mask is A + I, about 2,000 x 11 weights per
    channel, 1-4 channels, linear per-node readout, ElasticNet offset.
  Against ElasticNet: Local non-linear interactions with roughly 10-50 times fewer parameters than a
    dense MLP layer, and each neighbourhood can learn its own offset-cancelling contrast instead of
    a uniform mean. It may fail because edge product features along the same edges were no better
    than rewired and neighbours are redundant given S. Addresses failure modes (a) and (b).
  Overlap with work already done: Per-edge weights are new; the question overlaps with the tried
    edge product-feature test.
- [medium] T12. Optimisation basics: gradient descent, SGD, minibatches, learning-rate schedule,
  early stopping, Adam (p. 13, 77-80, 82-85, 88)
  How it applies: With about 4,900 rows by 2,000 features the exact full-batch gradient is trivial,
    so the lecture's reason for minibatch noise is absent. Options: full-batch deterministic
    training to convergence of an explicit penalised objective instead of early stopping on a
    validation set that does not transfer across cohorts; fit every linear part with the native
    solver and train only the non-linear residual. Proximal methods for the L1 term are not in the
    lecture (general knowledge).
  Against ElasticNet: No new information; it only lets a GNN-family model start from, and not fall
    below, the ElasticNet objective. Addresses failure mode (e) and the seed instability.
  Overlap with work already done: Planned: ElasticNet offset or initialisation, cosine schedule,
    seed ensembles. The known Adam-vs-native deficit is the motivation.
- [medium] T13. Non-linearity and the MLP (p. 86-87)
  How it applies: Any gain over ElasticNet must come from a non-linearity. The ladder in top idea 2
    tests whether the MLP's small gain is per-CpG (additive shape functions, which a no-edge GNN or
    a native hinge-basis ElasticNet can express) or needs cross-CpG interactions.
  Against ElasticNet: Per-CpG saturation or cross-CpG interaction are the only two routes; the first
    needs no graph.
  Overlap with work already done: MLP on S already run; MLP readouts planned.

### Techniques rated low

- T8. Supervised loss choice (p. 51, 53-54, 75)
- T9. Unsupervised training with graph structure as supervision (p. 51-52)
- T11. GNN vs Transformer: attention on the complete graph (p. 69-71)
- T14. Node-level framing and new nodes arriving (p. 9, 53-57, 60)
- T15. Regularisation (dropout) (p. 8)

### Top ideas from this lecture

1. Offset-cancelling graph contrast: 'self minus neighbours' as an input, fit first with native
  ElasticNet (p. 43, 48, 49-50, 30, 86)
   Design: Step 0 (label-free, training studies only): compute C = X - D^-1 A X (each CpG minus the
     mean of its graph partners). Per CpG compare the between-study variance share of C with X, and
     the within-study age correlation of C with X, for the real graph, a degree-preserving rewired
     graph, and a random graph matched on probe class and mean beta level. Continue only if the real
     graph removes clearly more between-study variance than the controls while keeping most
     within-study age correlation. Step 1 (no neural fitting): native ElasticNet on [X, C] and on C
     alone, same protocol as the baseline; C is linear in X so any change is purely from penalty
     geometry. Step 2 (GNN): one layer in the lecture's form with separate self and neighbour
     weights, initialised at W = -B, ElasticNet prediction as offset, K = 1. One graph variant: an
     'offset graph' whose edges join CpGs whose age-adjusted study means co-vary across training
     studies, with partners restricted to weakly age-associated CpGs (negative-control anchors that
     share the offset but not the age signal).
   Mechanism: The dominant nuisance under leave-study-out is an offset shared by co-methylated
     neighbours. Mean aggregation concentrates it (independent noise averages out, the shared offset
     does not), which fits the 65-73% between-study share of neighbour means. A difference removes
     it, including offset directions never seen in training, as long as they are locally shared on
     the graph. ElasticNet rarely builds such contrasts because L1 charges for each anchor weight.
     Odds are low but this is the best mechanism in this lecture: neighbours are redundant given S,
     and both smoothing-type graph priors (Laplacian ElasticNet, signed smoothing) were neutral,
     though those smooth rather than contrast.
   Controls: Rewired graph (should not cancel the offset); no edges (C = X); same-input MLP on [X,
     C_real] vs [X, C_rewired]; a non-graph offset remover (project out top between-study principal
     components fit on training studies). The graph matters only if real beats rewired and beats the
     principal-component projection on held-out development units. Step 0 can stop the idea before
     any model is trained.
2. Use the node identity we have: CNN-style per-edge weights inside a three-rung interaction ladder
  (p. 17, 32-33, 40, 43, 65-68, 71, 86-87)
   Design: Same CpG set and same ElasticNet offset, three hypothesis classes. Rung 0, additive (what
     a GNN without edges can express): per-CpG one-variable functions; also fit natively with a few
     hinge or spline basis functions per CpG in S plus ElasticNet (convex, no Adam deficit). Rung 1,
     graph-local: locally connected layer masked by A + I with one weight per edge, 1-4 channels per
     node, linear per-node readout (about 2,000 x 11 weights per channel). Rung 2, complete: the
     existing MLP on the same CpGs. Run rung 1 with the real mask, a degree-preserving rewired mask
     and a random-probe mask.
   Mechanism: Because every edge joins two named CpGs that are the same in every sample, the GNN's
     reason for sharing one weight across neighbours (no ordering, p.67) does not apply and per-edge
     weights are allowed, as in a CNN. If the MLP's non-linear gain needs only graph-local
     interactions, rung 1 captures it with roughly 10-50 times fewer parameters and should be less
     selector-sensitive. If the gain is per-CpG saturation, the native rung-0 model banks it with a
     convex fit. A win for the real graph is unlikely given the edge product-feature result; the
     value is clean attribution plus a low-risk candidate (native rung 0) for the small non-linear
     gain.
   Controls: Reading: native rung 0 about equal to the MLP means the gain is per-CpG and the graph
     is irrelevant. Rung 1 real better than rung 1 rewired and at least equal to the MLP means the
     graph is a useful sparsity prior. MLP better than rung 1 real with rung 1 real about equal to
     rewired means interactions matter but co-methylation is the wrong map. Neural rung 0 vs native
     rung 0 measures the optimisation deficit directly.
3. Replace the free identity tables with shared weights and training-derived node descriptors (p.
  5-6, 16, 51-52, 58-60)
   Design: Per fold, on training rows only, compute a short descriptor per CpG: ElasticNet
     coefficient, marginal age slope and correlation, mean, SD, between-study variance share, probe
     annotation if available, the planned Laplacian positional encodings. Node input = [beta,
     standardised beta, descriptor]. One shared layer in the lecture's form (separate self and
     neighbour weights). Prediction = ElasticNet prediction as a fixed offset + sum over nodes of a
     small shared readout on the node state. A few thousand parameters in place of about 128,000 in
     the two 2,000 x 32 tables.
   Mechanism: The lecture's criticism of lookup embeddings (O(|V|d) parameters, no sharing)
     describes our embedding and readout tables, and the no-edge GCN's gap to the MLP on S points at
     them. Sharing weights reduces variance and pools the learning of a response shape across CpGs
     of the same kind. It adds accuracy beyond ElasticNet only if such a shared non-linear shape
     exists; otherwise it narrows the GNN-to-MLP gap without showing that edges matter.
   Controls: No edges and rewired edges with the same descriptors; the current free-table model; the
     same-input MLP. Descriptors that use labels must be cross-fitted so the GNN's training rows are
     not also the rows that produced the descriptors.

## 04-GNN2.pdf

Title: A General Perspective on Graph Neural Networks (Stanford CS224W; Leskovec, Kanatsoulis)
Pages read: 56 of 56.

### Techniques rated high or medium

- [high] Shared message function (weight sharing across nodes) (p. 15-16, 21, 35)
  How it applies: Our model has about 128,000 free node-specific parameters (2,000 x 32 embedding
    plus 2,000 x 32 readout) against about 1,000 shared per layer, so weight sharing covers about
    1-2% of the model. In the linear regime the free embedding lets the model reach any per-CpG
    coefficient vector with the real graph, a rewired graph or no edges. Design change: drop the
    free per-node vectors; give each node fixed descriptors fit on training rows (ElasticNet
    coefficient, training mean and SD, age correlation, in-support flag, degree) and let a small
    shared network act on [standardised beta, descriptors].
  Against ElasticNet: Variance reduction (1-3k shared parameters for 4,900 rows) and it makes the
    graph a real constraint, so rewired and no-edge controls become informative. It does not add
    accuracy by itself. Addresses the diagnosed gap that comes from the embedding / readout rather
    than the edges.
  Overlap with work already done: Partly: low-rank readout and ElasticNet offset are planned. A
    fully shared model with no free per-node vectors is not on the list I was given.
- [high] Separate self message, combined by concatenation or summation (p. 18-19)
  How it applies: Use h_v = f(B h_v, W * mean over N(v) of h_u, and their difference). Do not fold
    the node into the neighbour mean as GCN with self-edges does.
  Against ElasticNet: Lets one layer form a node-minus-neighbourhood contrast, which cancels the
    study offset that co-methylated neighbours share (failure mode: 65-73% of neighbour-mean
    variance is between-study). A linear contrast is still inside ElasticNet's function class, so
    any linear gain is a prior effect only.
  Overlap with work already done: GraphSAGE and GIN (planned) have this form. No run on my list
    tests the contrast explicitly.
- [high] Over-smoothing and receptive field; choose depth from the necessary receptive field (p.
  45-50)
  How it applies: (i) Keep L = 1, at most 2: with up to 10 partners per node, 3 hops reach about
    1,000 of 2,000 nodes. (ii) Measure per fold before training: degree distribution, share of
    isolated nodes, component sizes, diameter, and edges with both ends in S; if most S nodes are
    isolated, real graph = no edges by construction. (iii) Treat the smoothed signal as a batch
    estimate to subtract, not a feature to keep.
  Against ElasticNet: Mostly explains a failure: in our data the shared component that smoothing
    converges to is dominated by the between-study offset, so more smoothing means more batch
    signal. Point (iii) supplies the offset-cancelling mechanism used in the top ideas.
  Overlap with work already done: Depth was presumably tuned; the graph statistics in (ii) are not
    on my list.
- [high] Residual skip connections, F(x) + x (p. 53-55)
  How it applies: Two uses. Model level: prediction = ElasticNet + F with F zero at the start. Layer
    level: h_v + W * mean over N(v) of h_u with W free to be negative gives node minus neighbourhood
    mean (high-pass). Our current linear skip runs from input to output; it lets the model bypass
    the GNN but does not form a contrast inside it.
  Against ElasticNet: Model level: removes the Adam optimisation deficit for the linear part,
    because the linear solution is never refitted. Layer level: offset cancellation among
    co-methylated neighbours.
  Overlap with work already done: The model-level use is planned (ElasticNet-anchored family). The
    layer-level contrast is not on my list.
- [medium] Aggregator choice: sum, mean, max, pool (MLP then mean/max), LSTM (p. 17, 24)
  How it applies: With a fixed topology, sum vs mean is only a per-node rescale. The useful case is
    a pool aggregator with a nonlinear message on (z_u - z_v): the mean of squared differences is
    the local dispersion of a co-methylation module.
  Against ElasticNet: Local dispersion is a second-order statistic outside a linear model's class
    and is unchanged by an additive offset shared by the module. Epigenetic drift is a plausible age
    signal of this kind. Sum/mean/max swaps alone have no mechanism.
  Overlap with work already done: Product features along co-methylation / STRING edges were tried
    and did not beat the rewired control; squared differences span the same second-order terms in an
    offset-invariant form.
- [medium] GraphSAGE layer (concatenate self with neighbour aggregate) (p. 23-24)
  How it applies: Already planned. Use it as a falsification test in existing runs: if offset
    cancelling matters, SAGE on the real graph should beat SAGE on the rewired graph and beat GCN;
    no gap argues against the contrast mechanism.
  Against ElasticNet: Can represent the node-minus-neighbourhood contrast in one layer (weights on
    self and neighbour blocks of opposite sign). Same limits as the separate-self-message row.
  Overlap with work already done: Planned in the GNN push.
- [medium] Deeper message / aggregation functions (MLP inside the layer) (p. 51)
  How it applies: One message-passing layer with a 2-layer shared MLP message on (z_u - z_v, node
    descriptors). Needed for the local-dispersion idea.
  Against ElasticNet: Lets a single hop compute nonlinear local statistics that a linear model
    cannot represent.
  Overlap with work already done: MLP readouts are planned; an MLP message is not on my list.
- [medium] Pre-processing and post-processing MLP layers (p. 52)
  How it applies: Pre-process: one shared MLP on [beta, descriptors] gives a learned family of
    nonlinear response curves for all CpGs with few parameters. Post-process: a head on the pooled
    graph vector.
  Against ElasticNet: A shared nonlinear per-CpG transform is a small low-variance nonlinear gain of
    the kind the MLP-on-S result suggests (3.60 vs 3.69). It needs no edges, so it belongs in the
    no-edge control and is not evidence for the graph.
  Overlap with work already done: MLP readout is planned.
- [medium] Jumping knowledge: skip directly to the last layer (p. 56)
  How it applies: Concatenate h^(0) and h^(1) per node before the readout, so the readout can form
    h^(0) - h^(1) and discard the smoothest layer. With linear layers these are fixed features X,
    X*A, X*A^2, computed once and given to native ElasticNet.
  Against ElasticNet: Splits the signal into graph-frequency bands; if the between-study offset sits
    mostly in the smooth band, the readout can de-weight it. The linear version does not enlarge
    ElasticNet's function class; it only changes which solutions the penalty prefers.
  Overlap with work already done: Signed neighbour smoothing and Laplacian ElasticNet were tried,
    but both favour the smooth band. High-pass features are not on my list.

### Techniques rated low

- Five-part GNN design space (message, aggregation, layer connectivity, graph augmentation, learning
  objective) (p. 7-12)
- GCN layer: degree-normalised mean with self-edges (p. 21-22)
- L2 normalisation of node embeddings (p. 25)
- Graph attention (GAT) (p. 26-33, 35)
- Multi-head attention (p. 34)
- Activation choice (ReLU, sigmoid, PReLU) (p. 19-20)
- Batch normalisation inside the GNN layer (p. 37-39)
- Dropout in the message function (p. 40-41)
- Suggested layer recipe and GraphGym design search (p. 37-38, 42)
- Graph augmentation (feature and structure); virtual nodes (p. 7, 10, 12)
- Learning objective (supervised / unsupervised; node / edge / graph level) (p. 11)

### Top ideas from this lecture

1. Shared-weight contribution graph: remove the free per-node embedding and readout, start exactly
  at ElasticNet (p. 15-16, 18, 23, 35, 52, 53-55)
   Design: Nodes: ElasticNet support S (about 460 CpGs) plus their co-methylation partners as
     context nodes, per fold. Fixed node descriptors d_v fit on training rows only: ElasticNet
     coefficient b_v (0 for context nodes), training mean and SD, age correlation, in-S flag,
     degree. Per-sample input z_v = (beta_v - mean_v) / SD_v; note that sum_v b_v z_v is the
     ElasticNet prediction, i.e. ElasticNet is a sum readout over node contributions. One layer with
     all weights shared across nodes: s_v = MLP_self([z_v, d_v]); n_v = mean over N(v) of
     MLP_nb([z_u, d_u]); h_v = MLP([s_v, n_v, s_v - n_v]). Output: y = ElasticNet prediction + sum
     over v in S of b_v * delta(h_v), with the last layer of delta initialised to zero. About 1-3k
     trainable parameters and no free per-node vectors.
   Mechanism: The current model has about 128k node-specific parameters and about 1k shared per
     layer; in the linear regime the free embedding reaches any coefficient vector with or without
     edges, so the graph cannot matter. With shared weights the graph becomes a real constraint.
     Context neighbours that carry mostly batch signal and little age signal are good offset
     sensors: the layer can learn one shared rule for how much of the neighbours' deviation from
     their training means to remove from each S node. ElasticNet cannot learn a shared rule. The
     model starts at ElasticNet, so the Adam deficit for the linear part does not apply. Limit:
     cross-fitted residual GCNs and outside-S gates already failed with the per-node-embedding
     architecture; if the needed correction is not a rule shared across CpGs, this model stays at
     ElasticNet.
   Controls: Same model on a degree-preserving rewired graph; no edges (n_v = 0, a shared per-node
     MLP, which isolates the shared nonlinear response curve); global neighbourhood (N(v) = all
     nodes, which tests local structure against a per-sample global offset); same-input MLP with
     free weights on z_S plus the ElasticNet offset at a matched parameter budget; ElasticNet alone.
     The graph matters only if real graph beats both rewired and global neighbourhood on held-out
     cohorts.
2. Graph high-pass (node minus neighbourhood mean) features fitted with native ElasticNet (p. 21-22,
  46-49, 53-55, 56)
   Design: Per fold, build the row-normalised adjacency A from the training-row co-methylation
     graph. Step 0, on training rows only: compare the between-study share of variance and the
     within-study age correlation for X, X*A (neighbour mean) and X - X*A (contrast); continue only
     if the contrast has a clearly lower between-study share than raw X while keeping age
     correlation. Step 1: fit native ElasticNet (existing solver, no Adam) on [X_S, (X - X*A)_S] and
     on the contrast alone. Step 2, only if step 1 is not worse: MLP-on-S with the contrast as a
     second input channel, or a jumping-knowledge readout over [h^(0), h^(1)].
   Mechanism: GCN-style averaging keeps what neighbours share, and 65-73% of neighbour-mean variance
     is a between-study offset; the contrast removes that shared part, so it should be closer to
     invariant under an unseen study's offset. The linear version does not enlarge ElasticNet's
     function class; it changes the penalty geometry to prefer offset-cancelling solutions. This is
     the opposite prior to the Laplacian ElasticNet (3.942), which pushes neighbouring coefficients
     to be equal and so favours the band where the offset lives. Limits: neighbours also share age
     signal, so the contrast may cancel signal; the 65-73% figure needs the raw-X baseline before it
     shows that the graph isolates batch; expected effect is small and may be negative.
   Controls: Rewired adjacency through the same pipeline; global-mean contrast (subtract the
     sample's mean over all nodes) to separate local structure from sample-level centring; raw
     ElasticNet (A = 0); a non-graph invariance baseline that penalises the coefficient vector's
     response to the training cohorts' mean offset vectors. If the non-graph baseline matches the
     graph contrast, the graph is not needed.
3. Local dispersion of co-methylation modules (nonlinear, offset-invariant message) (p. 17, 18, 24,
  51)
   Design: One message-passing layer. Message from u to v: phi(z_u - z_v, d_u, d_v) with a small
     shared MLP phi; aggregation: mean (optionally also max) over N(v). Simplest fixed version: the
     mean over neighbours of (z_u - z_v)^2. Add the pooled dispersion features to the
     ElasticNet-offset model of idea 1, or give the fixed version to native ElasticNet or the
     MLP-on-S as extra columns.
   Mechanism: Disagreement inside a normally co-methylated module is a second-order statistic that a
     linear model cannot represent, and it is unchanged by an additive offset shared by the module,
     so it should transfer across studies better than raw levels. Age-related loss of co-methylation
     (epigenetic drift) would show as rising local dispersion. This is the only route in this
     lecture that adds expressive power rather than a prior. Limit: edge product features were
     already tried and lost to the rewired control; squared differences span the same second-order
     terms, and only the offset-invariant form is new.
   Controls: Rewired graph (dispersion over random partners with the same degrees); same-input MLP
     on S, which can learn second-order terms without a graph; no edges (per-node z_v^2 only);
     global dispersion (one variance over all nodes per sample). The graph matters only if
     real-graph dispersion beats the rewired and global versions.

## 05-GNN3.pdf

Title: Stanford CS224W: GNN Training (GNN Augmentation and Training: graph manipulation, prediction
  heads, labels, losses, metrics, dataset splits)
Pages read: 73 of 73.

### Techniques rated high or medium

- [high] Node identity features: constant vs one-hot IDs (p. 14-16)
  How it applies: CpG identity is fixed across all sample graphs, and a held-out cohort brings new
    graphs, not new nodes, so identity is allowed. The design question is where identity lives and
    what it costs: (A) a free 32-dim embedding per CpG (current, 64,000 parameters); (B) 5-10 static
    descriptors per CpG fit on training rows per fold (ElasticNet coefficient, sign and size of age
    correlation, mean, SD, between-study variance fraction, probe type) fed to a node function
    shared by all CpGs; (C) identity only in the linear ElasticNet path and none in the GNN path.
  Against ElasticNet: None by itself: identity only lets the GNN represent what ElasticNet already
    has (diagnosed issue a). The value of (B) and (C) is that the GNN path stays shared across
    nodes, so it is fit on about 2,000 x 4,900 node observations instead of 4,900 rows. That is the
    only regime where a GNN has more effective data than ElasticNet, and it also attacks the
    optimisation deficit (issue e).
  Overlap with work already done: The per-node embedding already exists. Static descriptors and an
    identity-free GNN path are not in the tried or planned lists; 'skip initialised at ElasticNet
    weights' touches (C).
- [high] Raw input graph is not the computational graph (graph structure manipulation) (p. 11-13)
  How it applies: Replace the pooled |r| >= 0.45 graph, which mostly encodes between-study offsets.
    Per training cohort: centre each CpG, remove the within-cohort age trend, compute correlations;
    keep an edge only if it replicates with the same sign in at least m cohorts (size-weighted),
    with a partner cap. Optionally keep pooled edges as a second edge type. Use edges for contrasts
    (beta minus a learned weighted neighbour mean) in GIN or GraphSAGE layers with separate self and
    neighbour weights, because mean aggregation amplifies the shared (batch) component.
  Against ElasticNet: Neighbours become noise proxies (suppressor variables) pre-selected by the
    graph: 10 candidates per CpG instead of a search over 180,335 that the L1 penalty rarely pays
    for. Edges that replicate inside many cohorts should transfer to an unseen cohort, which targets
    issue (c). Honest view: neighbours carried less residual age correlation than random probes
    given S (0.046 vs 0.095) and the Laplacian ElasticNet tied (3.942 vs 3.945), so the linear form
    is probably exhausted; only the within-cohort construction and a shared nonlinear contrast are
    untested.
  Overlap with work already done: Signed and age-adjusted graphs are planned; signed neighbour
    smoothing, gates, ridge corrections and denoising were tried. The within-cohort consensus
    construction is not listed.
- [high] Node-level prediction head with one shared matrix (p. 30)
  How it applies: Let each CpG emit a scalar contribution through a shared head, then sum. Put
    identity in exactly one place: either in the input (h_v = beta_v * e_v, or [beta_v,
    descriptors_v]) with a shared head, or in the readout as y = b + sum_v a_v * (beta_v + delta_v)
    with a_v the ElasticNet coefficients and delta_v a shared GNN correction. The current model has
    identity in both the embedding (2,000 x 32) and the readout (2,000 x 32): about 128,000
    parameters for about 4,900 rows, with a scale ambiguity between the two.
  Against ElasticNet: Does not add accuracy over ElasticNet. It targets issue (e): fewer identity
    parameters and no scale ambiguity should close part of the gap between the no-edge GCN on S
    (4.16) and the MLP on S (3.73). That causal link is my reading of the diagnostics, not a tested
    result.
  Overlap with work already done: Low-rank and MLP readouts are planned; this goes the other way
    (fewer, shared parameters).
- [high] Global mean / max / sum pooling and its information loss (p. 34-36)
  How it applies: Use sum, not mean: with 2,000 nodes a mean head divides the signal and gradient by
    2,000, while a sum head has the form of a linear model, y = b + sum_v c_v. Do not use max, since
    age signal is spread over hundreds of CpGs. Never pool without identity: ageing raises some CpGs
    and lowers others, so a symmetric sum cancels exactly as in the toy example. Control from this
    slide: permute the CpG identity assignment while keeping edges; if accuracy does not drop, the
    model was not using identity.
  Against ElasticNet: None. ElasticNet is itself sum pooling with node-specific weights. The slide
    explains failure modes (a) and (b) and guides the readout fix.
  Overlap with work already done: The current model uses a per-node readout, which is a flatten +
    linear layer and not a pooling operator. Hierarchical pooling is not covered in this PDF.
- [medium] Virtual node / virtual super node (p. 20, 37)
  How it applies: Use the virtual node as a per-sample state. Feed it from sentinel CpGs outside S
    that are age-invariant on training rows but have high between-study variance; broadcast its
    state to the CpGs in S so a shared node function can subtract an estimated offset, with a
    per-CpG loading given as a static node feature. Variant (my extension, not on the slides): one
    virtual node per co-methylation module.
  Against ElasticNet: An explicit per-sample estimate of the nuisance from many probes that
    ElasticNet never selects because they do not predict age (issue c). The correction is applied
    before the linear readout and needs few parameters.
  Overlap with work already done: High: close to the tried outside-S principal components and
    composition-dependent CpG slopes, neither of which helped. Only the age-invariant sentinel
    choice and end-to-end training are new.
- [medium] Self-supervised signals as auxiliary tasks (p. 39-42)
  How it applies: The natural pretext here is masked beta reconstruction at the node level (my
    analogue; the slides list node statistics and link prediction). Use it as an auxiliary loss on
    the GNN trunk next to the age loss, and report missing-probe reconstruction in the write-up as
    the node-level task where the real graph beats the rewired one.
  Against ElasticNet: Weak. Reconstruction is the one task where the real graph beat the rewired one
    (-36.9% MSE), so it could make real and rewired trunks differ, but neighbours are redundant for
    age given S and dense ridge imputes better than the graph.
  Overlap with work already done: High: graph-based input reconstruction (denoising) and
    missing-probe reconstruction were tried.
- [medium] Regression loss (MSE) and K-way regression (p. 43-47)
  How it applies: The slide's loss weights samples equally (pooled error) and is squared; the
    reported cohort-mean MAE weights cohorts equally and is absolute. The planned cohort-weighted
    Huber loss fixes both mismatches. K targets could be used for auxiliary graph-level outputs such
    as a transformed age or the cross-fitted ElasticNet prediction (my extension of K-way
    regression).
  Against ElasticNet: ElasticNet minimises equally weighted squared error, so a model trained on the
    reported metric can gain a little. This is not graph-specific: a cohort-weighted robust linear
    model would gain the same and is the fair control.
  Overlap with work already done: Cohort-weighted Huber loss is planned.
- [medium] Fixed / random splits, seed averaging and the held-out concern (p. 55-56)
  How it applies: This is the team's test-blindness rule. Every fold-specific object (CpG screen,
    edges, ElasticNet support, static node descriptors, cohort statistics) must be fit on that
    fold's training rows. Since validation gains often fail to transfer, validation must hold out
    whole cohorts and selection should follow a pre-registered rule.
  Against ElasticNet: No accuracy mechanism. It protects against false wins.
  Overlap with work already done: Nested LSO and 10 seeds are already in place.
- [medium] Transductive vs inductive settings (p. 57-63)
  How it applies: LSO is the inductive graph-level setting, with a fixed node set. A
    transductive-style variant would use the unlabelled betas of the held-out cohort (per-cohort
    centring, or a graph over participants). I list it as a protocol question for the team, not a
    recommendation.
  Against ElasticNet: Using unlabelled test-cohort features directly targets the study offset (issue
    c), but it helps ElasticNet equally and centring removes the cohort's mean-age signal. Not a
    graph-specific advantage.
  Overlap with work already done: A participant kNN retrieval graph was tried and did not help.

### Techniques rated low

- Structural feature augmentation (cycle counts) and the limits of message passing (p. 17-19)
- Neighbourhood sampling (p. 21-24)
- Edge-level prediction heads (concat + linear, dot product, bilinear) (p. 31-33)
- Link prediction setup: message edges vs supervision edges (p. 64-72)
- Evaluation metrics: RMSE and MAE (p. 49 (classification metrics on 50-53 do not apply))
- Choosing the task level (node / edge / graph labels) (p. 28-29, 41)
- Design-space view and the GraphGym pipeline (p. 9, 27, 73)

### Top ideas from this lecture

1. Shared, identity-light GNN that corrects inputs, with ElasticNet weights as the readout (p.
  14-16, 30, 34-36)
   Design: y = b + sum over v in S of a_v * (x_v + delta_v), where x_v is the standardised beta and
     a_v are ElasticNet coefficients (frozen first, optionally fine-tuned later at a small learning
     rate). delta_v = g(x_v, neighbour messages, static descriptors of v), with g one small network
     shared by all CpGs and a zero-initialised last layer, so the model equals ElasticNet at step 0.
     Static descriptors are fit on training rows per fold: a_v, age-correlation sign and size, mean,
     SD, between-study variance fraction. No free per-CpG embedding and no per-CpG readout matrix in
     the GNN path; sum pooling. ElasticNet coefficients must be cross-fitted or re-fit in
     alternation, otherwise its in-sample residuals leave nothing to learn.
   Mechanism: g is fit on about 9.8 million (CpG, sample) pairs instead of 4,900 rows, so it can
     learn one rule such as 'move a CpG towards or away from its neighbours depending on how
     batch-prone it is', which ElasticNet would need separate weights per CpG to express. Identity
     parameters fall from about 128,000 to a few thousand, which targets the optimisation deficit
     and seed instability. Honest prior: overlaps with the planned ElasticNet-anchored family and
     the tried residual GCNs and denoising; I expect it to close most of the gap to ElasticNet, and
     a gain beyond it is uncertain.
   Controls: No edges (g sees only x_v and descriptors); degree-preserving rewired edges; random
     partners with matched marginal statistics; same-input MLP on S with the same ElasticNet skip;
     identity permutation test (shuffle descriptors across CpGs); linear control (ElasticNet on x_v
     plus neighbour means for the same S and edges).
2. Rebuild the computational graph: within-cohort consensus edges used for contrasts (p. 11-13,
  20-24, 60-61)
   Design: For each training cohort, centre every CpG, remove the within-cohort age trend and
     compute correlations. Keep an edge only if it replicates with the same sign in at least m
     cohorts (size-weighted), with a partner cap. Optionally keep the pooled graph as a second edge
     type. Messages are contrasts (x_v minus a learned weighted neighbour mean), inside the model of
     idea 1 or in GIN / GraphSAGE layers with separate self and neighbour weights.
   Mechanism: Pooled edges mostly join CpGs that share a cohort offset (65-73% of neighbour-mean
     variance). Edges that replicate inside many cohorts describe variation present inside any
     cohort, so they should transfer to an unseen cohort. Contrasts against such neighbours cancel
     shared non-age variation while keeping age signal, because the age trend was removed before
     edges were chosen. Honest prior: the measured redundancy of neighbours given S (0.046 vs 0.095)
     and the Laplacian ElasticNet tie predict a null for the linear part; only the consensus
     construction and the shared nonlinear contrast are untested.
   Controls: Pooled graph vs consensus graph at equal degree; rewired consensus graph; no edges;
     random-partner contrasts; linear control (ElasticNet with the contrast features added); an
     edge-stability report giving the share of pooled edges that replicate within cohorts.
3. Virtual super node as a per-sample nuisance estimator (p. 20, 37)
   Design: Add one virtual node per sample. Its inputs are sentinel CpGs outside S, chosen on
     training rows as age-invariant with high between-study variance. Its state is broadcast to the
     CpGs in S and enters the shared function g of idea 1, with a per-CpG loading as a static
     descriptor. Variant beyond the slides: one virtual node per co-methylation module.
   Mechanism: A per-sample estimate of the offset from many probes that ElasticNet does not select.
     Applied before the linear readout, it can shift the offset seen by all selected CpGs with a
     handful of parameters. Honest prior: close to the tried outside-S principal components and
     composition-dependent slopes, which did not help; this has the lowest expected value of the
     three but is cheap to run inside idea 1.
   Controls: Sentinel probes vs the same number of random probes vs no virtual node; module virtual
     nodes with true vs shuffled module membership; linear control (ElasticNet with sentinel means
     as unpenalised covariates).

## 06-theory.pdf

Title: How Expressive are Graph Neural Networks? (CS224W lecture 6: expressive power, WL test, GIN,
  sum vs mean vs max aggregation)
Pages read: 64 of 64.

### Techniques rated high or medium

- [medium] Computational graph = rooted subtree; K layers = K hops (p. 17-24, 50, 57)
  How it applies: Each CpG's subtree is identical in every sample; only the beta values at the
    leaves change. A K-layer GNN is therefore a fixed-sparsity nonlinear function of the betas
    within K hops (up to about 100 CpGs per node at K = 2 with 10 partners). Use K = 1. Define the
    same-input MLP control as S plus all CpGs within K hops of S, not S alone.
  Against ElasticNet: None by itself. It fixes a confound in the controls: comparing a GNN on S plus
    neighbours with an MLP on S mixes graph structure with extra inputs. Deeper stacks average more
    of the batch-shared neighbour signal (failure mode c) and worsen optimisation (e).
  Overlap with work already done: Depth is in the tuning plan. Outside-S neighbour gates were tried;
    whether the MLP control received the same outside-S inputs is not stated in the brief.
- [medium] Injectivity criterion, WL equivalence, and GIN as the most expressive message-passing GNN
  (p. 25-30, 32, 46, 48-59, 64)
  How it applies: All our sample graphs are isomorphic and every node has a unique embedding, so
    every WL colour is distinct at step 0 and refinement is trivial. In the lecture's sense GCN, GIN
    and GraphSAGE are equally expressive here. The planned GCN / GIN / GraphSAGE comparison should
    not be expected to separate on expressive-power grounds. An injective map also keeps the study
    offset, the opposite of what leave-study-out needs. (My interpretation of the slides for this
    setting.)
  Against ElasticNet: Cannot add accuracy. The binding constraints are transfer across studies and
    the optimisation deficit, and the lecture addresses neither. Its value is framing: in a
    fixed-topology, identified-node setting a graph can add only an inductive bias, never expressive
    power over the same-input MLP.
  Overlap with work already done: GIN is already in the approved plan.
- [medium] Mean aggregation (GCN) and what it discards (p. 11, 34-37, 40)
  How it applies: The size failure cannot occur for us because a CpG's degree is the same in every
    sample. The relevant loss is different: with a scalar input and a linear message, the mean keeps
    only the neighbour mean of beta, so mean({0.2, 0.8}) = mean({0.5, 0.5}). That neighbour mean is
    the statistic measured as 65-73% between-study offset and redundant with the node's own value
    given S.
  Against ElasticNet: A diagnosis, not a fix. It predicts the observed results: GCN edges do not
    help, and a rewired graph does about as well, because any average of about 10 probes carries
    mostly the shared offset (failure mode c).
  Overlap with work already done: GCN is the current model; signed neighbour smoothing and Laplacian
    ElasticNet are the same low-pass idea and gave no gain.
- [medium] Injective multiset function Phi(sum f(x)): nonlinearity before the sum (p. 41-45)
  How it applies: Slide 56 drops f only because inputs are one-hot; ours are continuous scalars. If
    beta is combined with the node embedding by addition or by concatenation plus a linear map, the
    first aggregation of GCN, GraphSAGE-mean and GIN alike computes const + w * (sum of neighbour
    betas), so no distributional information reaches layer 1. This needs a code check. Design:
    standardise each CpG on training rows, then apply a per-neighbour nonlinear transform before
    summing: (a) soft-bin each neighbour into 6-8 bins and sum (neighbourhood histogram), (b) sum of
    z and z squared (mean and dispersion), or (c) a multiplicative lift h_u = beta_u * e_u + b_u so
    the message sum is a learned CpG-specific weighted sum with negative weights allowed. Features
    can be precomputed because the topology is fixed.
  Against ElasticNet: Histogram and dispersion are nonlinear functions a linear model cannot
    represent, and dispersion around the neighbourhood mean is unchanged by a shared additive offset
    (targets c). Limits: an MLP on S plus neighbours can compute the same thing, the nonlinear gain
    seen so far is small (0.03-0.09) and selector-sensitive, and edge product features span the same
    second-order terms.
  Overlap with work already done: Partial overlap with product features along co-methylation edges.
    Different from the planned MLP readouts, which act after aggregation.
- [medium] GINConv with a learnable root weight (1 + eps), read as a contrast operator (p. 46,
  54-57)
  How it applies: My derivation, not slide content: with 1 + eps = -deg(v) the layer computes sum
    over neighbours of (h_u - h_v), the graph Laplacian applied to the features, which removes any
    additive component shared by a CpG and its neighbours; with eps > 0 it is a smoother. Design:
    one layer, per-CpG weight a_v in [0, 1] (2,000 values), contrast c_v = z_v - a_v * mean of
    neighbour z_u, fed with z_v into an ElasticNet-anchored head initialised to reproduce
    ElasticNet. A fully linear version (ElasticNet on [z, c]) can use the native solver.
  Against ElasticNet: Possible gain only from the prior: offset cancellation is forced instead of
    being learned from 44 cohorts (targets c). A linear contrast is already inside ElasticNet's
    class when the neighbours are in its input. Strong counter-argument: neighbours are redundant
    with S (residual age correlation 0.046), so the contrast may remove age signal along with the
    offset. The Laplacian ElasticNet and neighbour smoothing already tried go in the opposite
    (low-pass) direction.
  Overlap with work already done: GIN is planned, but library GIN uses one scalar eps and a sum,
    i.e. the smoothing regime. Signed and age-adjusted graphs overlap partly (negative edges produce
    differences).
- [medium] Ranking sum > mean > max, and what degree-preserving rewiring keeps (p. 14-16, 27, 47,
  64)
  How it applies: For a given CpG, sum = degree * mean and the degree is constant across samples, so
    sum and mean carry the same information here; sum only rescales hub CpGs, which can hurt the
    unstable optimisation unless normalised. Control insight (my interpretation): degree-preserving
    rewiring keeps every node's degree, i.e. the first WL refinement step, so any benefit through
    degree alone is identical for real and rewired graphs. "Real = rewired" then means "nothing
    beyond degree helps"; the no-edge control tests degree-level information, and a degree-shuffled
    control would separate the two.
  Against ElasticNet: None for accuracy. It sharpens what the rewired control can and cannot show.
  Overlap with work already done: Rewired and no-edge controls exist. A degree-shuffled control is
    not listed.

### Techniques rated low

- A GNN without node identity cannot tell nodes apart (p. 5, 13, 18-21)
- Max aggregation (GraphSAGE max-pool) (p. 12, 34, 38-39, 47)
- Universal approximation theorem and the "hidden size 100 to 500" remark (p. 44-45)
- WL colour refinement / WL graph kernel as non-neural features (p. 48-53, 58)
- Limits of WL: cycles, cliques and quasi-cliques (p. 60-62)
- Improving GNN power beyond WL (citations only) (p. 63)

### Top ideas from this lecture

1. Offset-cancelling contrast layer (GINConv with a negative, per-CpG root weight) (p. 54-57; also
  25, 28-30, 35-37)
   Design: Standardise each CpG on training rows. For each CpG v in S compute c_v = z_v - a_v * mean
     of z_u over its co-methylation partners, with a_v learnable in [0, 1] and initialised so the
     model equals ElasticNet at step 0. One layer only. Head: ElasticNet prediction as an offset
     plus a small linear or MLP head on [z_S, c_S]. Also fit the fully linear version (ElasticNet on
     [z, c] with a_v = 1) with the native solver, so the Adam optimisation deficit is not part of
     the comparison. Before training, run a go / no-go check on training rows only: compare raw z_v
     with c_v on between-study variance fraction and on within-study age correlation, and proceed
     only if the first drops clearly more than the second.
   Mechanism: GINConv weights the root against the neighbour sum through (1 + eps). With a negative
     root weight the layer is a local Laplacian contrast (my derivation from the slide formula).
     Subtracting the neighbourhood mean removes the component a CpG shares with its co-methylated
     partners, which the diagnostics say is mostly a study offset. If the offset is more shared
     within neighbourhoods than the age signal is, the contrast has a better age-to-batch ratio and
     transfers better to unseen studies. Honest limits: a linear contrast is within ElasticNet's
     reach when partners are in its input, and partners are redundant with S, so the contrast may be
     mostly noise. A null result is the likely outcome.
   Controls: (1) Degree-preserving rewired graph: random partners cancel only a global offset. (2)
     Global-centring control: subtract the sample-wide mean or leading principal components instead
     of the neighbourhood mean. (3) No edges (a_v = 0). (4) Same-input MLP and ElasticNet on S plus
     all partners of S. The graph matters only if real beats both rewired and global centring.
2. Distribution-aware aggregation: nonlinearity before the sum, restricted to offset-invariant
  statistics (p. 41-45, 47, 56)
   Design: First check in code whether beta enters the first layer through a linear map; if so, the
     first layer of every current model sees only the neighbour sum. Then add per-CpG neighbourhood
     statistics computed after removing the neighbourhood mean: dispersion (mean squared deviation
     of partners' z-scores), range (max - min), and optionally a soft histogram of deviations with
     6-8 bins. Precompute them (fixed topology) and give them to the ElasticNet-anchored head as
     about |S| extra columns per statistic. Fit the linear variant with the native ElasticNet
     solver.
   Mechanism: The theorem says an injective multiset function needs a nonlinear f before the sum;
     slide 56 drops f only for one-hot inputs, which ours are not. Dispersion and range are
     nonlinear, so ElasticNet cannot represent them, and they are unchanged by an additive offset
     shared within the neighbourhood. They measure how tightly a co-methylated group still moves
     together in one sample; from general knowledge (not the slides), methylation coordination
     weakens with age. Honest limits: overlaps with edge product features already tried, and the
     nonlinear gain of an MLP on S is small and selector-sensitive.
   Controls: (1) Rewired graph: dispersion among unrelated probes. (2) No edges: own squared z-score
     only. (3) Same-input MLP on S plus partners. (4) ElasticNet with and without the new columns,
     native solver.
3. Use the expressiveness theory to tighten the controls and the claim (no accuracy gain expected)
  (p. 5, 13, 14-16, 20-21, 27, 44, 50, 57, 59)
   Design: (a) State in the report that with a fixed topology and identified nodes, WL expressive
     power is saturated, so GCN, GIN and GraphSAGE cannot differ by expressive power and no GNN
     represents more than the same-input MLP; the graph can act only as a prior. (b) Define the
     same-input MLP as S plus all CpGs within K hops. (c) Add a degree-shuffled control next to the
     degree-preserving rewired control. (d) Add a no-identity GNN ablation (scalar beta only, shared
     readout).
   Mechanism: None for accuracy. Degree is the first WL refinement step and degree-preserving
     rewiring keeps it, so the rewired control hides any degree-level effect. With the extra
     controls a negative result becomes the more precise statement "edges add nothing beyond degree,
     and message passing adds nothing beyond per-CpG identity".
   Controls: This idea is the control set: no edges, degree-shuffled, degree-preserving rewired,
     real graph, same-input MLP over the K-hop input set, and the no-identity GNN.

## 07-theory2.pdf

Title: Stanford CS224W: Designing Powerful Graph Encoders - Breaking the Limits of the WL kernel
  (limits of message passing, spectral view of GNN layers, Laplacian eigenvector encodings,
  structural feature augmentation, position-aware GNNs)
Pages read: 68 of 68.

### Techniques rated high or medium

- [high] T3. Matrix form of the layer: tied vs separate self and neighbour weights (GIN vs
  GraphSAGE-sum form) (p. 16-18, 28-30)
  How it applies: GCN averages self and neighbours with one weight matrix, so it is a low-pass
    filter. Since 65-73% of neighbour-mean variance is a between-study offset, GCN feeds mostly
    batch offset into each node. Use a mean-aggregation layer with separate W0 and W1 and no
    self-loop; initialise W1 = -W0 so the layer starts as 'CpG minus neighbour mean'; compare with
    W1 = +W0 and W1 = 0. Check how beta and the identity embedding are combined: with an additive
    combination (e_i + x_i u) a GCN layer can only low-pass the signal.
  Against ElasticNet: A CpG-minus-neighbours difference is unchanged by any offset the neighbours
    share, for an unseen cohort and without a cohort label. ElasticNet can learn contrasts only from
    the training cohorts and pays L1 cost per reference probe. Addresses failure mode (c). May fail
    because neighbours are redundant with S for age (residual age correlation 0.046 vs 0.095 for
    random probes), so the difference can also remove age; hence the age-adjusted graph in T4.
  Overlap with work already done: GIN and GraphSAGE are in the approved push. Signed neighbour
    smoothing and Laplacian ElasticNet were smoothing-type (opposite direction). The difference
    initialisation and explicit difference channel look new.
- [high] T4. Spectral view: the layer acts on V^T C, the graph-Fourier coefficients of the signal
  (p. 31-33, 35, 39, 42)
  How it applies: A study offset shared by co-methylated neighbours is a low-frequency component of
    a sample's beta vector. (a) Pre-check on training rows: per frequency band, between-study
    variance share vs within-study age covariance; continue only if they separate. (b) Fixed
    high-pass filter x_hp = (I - D^-1 A) x on a graph built from age-residualised, study-centred
    training rows; fit ElasticNet and the MLP on S with x, x_hp and [x, x_hp]. (c) Only if (b)
    helps, the learnable layer of T3 or a small filter bank.
  Against ElasticNet: Invariance to neighbourhood-shared offsets built in, with about 10 reference
    probes per CpG at no sparsity cost. Addresses (c). Reasons it may fail: a linear filter only
    re-parametrises a linear model (Laplacian ElasticNet gave 3.942 vs 3.945); in missing-probe
    reconstruction the graph lost to dense ridge, so a dense reference probably cancels offsets
    better than graph neighbours; batch and age may share frequency bands.
  Overlap with work already done: Graph-based input reconstruction (denoising) used the
    reconstruction; its residual is a high-pass feature, so check whether the residual was ever an
    input. Outside-S principal components are the dense analogue of low-frequency coefficients and
    did not help.
- [medium] T2. One-hot node IDs vs constant features (transductive use case) (p. 47-49)
  How it applies: That use case is exactly ours: 2,000 (or about 460) fixed nodes, the same in
    training and test. The identity embedding is the one-hot ID plus a linear layer. So the model
    already has the most expressive option in the lecture, and every other positional or structural
    feature in the lecture is a constant per CpG that the embedding can already represent.
  Against ElasticNet: None for accuracy. It is a diagnosis: embedding plus readout is about 128,000
    parameters fitted on about 4,900 rows against about 460 ElasticNet weights. That fits the
    teammate's finding that a no-edge GCN on S (4.16) is far behind the MLP on S (3.73). Motivates
    T6.
  Overlap with work already done: Current model. Implies the planned Laplacian-PE augmentation is
    redundant by construction.
- [medium] T6. Laplacian eigenvector positional encodings (p. 41-44)
  How it applies: As plain augmentation it is a constant per CpG and redundant with the identity
    embedding, so expect a null. Useful variant: replace the free embedding by E = P B (P = n x k
    eigenvectors, k about 16-64; B learned k x 32), optionally the readout too. Compare bases at
    equal k: real graph, rewired graph, random orthonormal matrix.
  Against ElasticNet: No new information. A regulariser that cuts identity parameters from about
    128,000 to a few thousand; targets the embedding / readout share of the GNN-vs-MLP gap (failure
    mode e, partly). It can at best close the gap to the MLP; it cannot beat ElasticNet by itself,
    and smooth-on-graph readout weights are close to the Laplacian ElasticNet that gave no gain.
  Overlap with work already done: Laplacian positional encodings are already planned. New part:
    replace instead of add, plus basis controls.
- [medium] T9. P-GNN message passing over re-sampled anchor-sets, moved to signal space (relative
  encoding against reference probe sets) (p. 65, 67-68)
  How it applies: My extension: let the message be the beta of CpG v relative to the mean beta of an
    anchor-set of non-S probes in its 1-2 hop neighbourhood (sizes 1, 2, 4, 8; J = 16-32 sets per
    step, re-sampled). Pool z_vj = x_v - mean(x over S_j) over j with a shared MLP and a mean; feed
    [x_v, pooled z_v] to the MLP-on-S head; average several draws at test time.
  Against ElasticNet: Offsets shared by a CpG and its reference set cancel; random references act as
    augmentation so the model cannot rely on one reference probe that behaves differently in a new
    cohort. Addresses (c). Same weakness as T3: references that share the age signal remove it. More
    moving parts for an unstable fitting procedure.
  Overlap with work already done: Gates mixing outside-S neighbours and composition-dependent slopes
    are related and did not help. Relative encoding with random references is new.
- [medium] T10. Consequence of the matrix form: a no-edge GNN is an additive model; edges add only
  graph-local interactions (p. 28-30)
  How it applies: A ladder for the report: ElasticNet (additive linear), no-edge GNN (additive
    nonlinear), real-graph GNN (plus graph-local interactions), rewired GNN (plus random-local
    interactions), MLP (all interactions). An additive spline model on S, fitted without neural
    training, tells whether the MLP-on-S gain is per-CpG nonlinearity or interaction.
  Against ElasticNet: Sample efficiency if the useful interactions are graph-local (about 2,300
    neighbour pairs on S instead of about 105,000). Evidence against: product features along
    co-methylation and STRING edges were not better than rewired ones.
  Overlap with work already done: Product features along edges (tried, null). The additive spline
    diagnostic looks new.

### Techniques rated low

- T1. Same computational graph gives the same embedding; node identity is required (p. 5-9, 11-14,
  46)
- T5. Uniform initial colours and graph symmetry (p. 34-39)
- T7. Structural feature augmentation: cycle counts (ID-GNN-Fast), closed-loop counts diag(A^k),
  clustering coefficient, PageRank, centrality (p. 50-55)
- T8. Anchors, anchor-sets and the Bourgain theorem as positional encoding (p. 60-66)
- T11. Inductive capability vs node-specific storage (what the lecture does not cover) (p. 48-49,
  55, 65)

### Top ideas from this lecture

1. Neighbour-contrast (graph high-pass) inputs on an age-adjusted graph (p. 16-18, 28-33, 35, 39,
  41-42)
   Design: Per fold, on training rows only: remove study means and the age trend per CpG, build the
     kNN graph on residual correlations (same threshold, at most 10 partners). Step 1, no model:
     split training samples into Laplacian frequency bands and report, per band, the between-study
     variance share and the within-study age covariance; stop if they overlap. Step 2: fixed filter
     x_hp = (I - D^-1 A) x; fit ElasticNet and the MLP on S with x, x_hp and [x, x_hp]. Step 3, only
     if step 2 helps: mean-aggregation layer with separate W0 and W1 (the form on pages 17-18), no
     self-loop, W1 initialised to -W0, linear skip kept; compare with GCN.
   Mechanism: A difference between a CpG and its neighbours is unchanged by any offset the
     neighbours share, so it holds for an unseen cohort without a cohort label. GCN is a low-pass
     filter and keeps that offset (65-73% of neighbour-mean variance). ElasticNet can learn
     contrasts only from the training cohorts and pays L1 cost per reference probe. Prior: low to
     moderate. The missing-probe result (graph loses to dense ridge) suggests a dense reference may
     do better, which would mean relative features help but the graph does not.
   Controls: Same filter on a degree-preserving rewired graph; the same number of random reference
     probes per CpG; per-sample mean-centring only; a dense reference (x minus a ridge prediction
     from all other screened probes); the co-methylation graph without age adjustment; same-input
     ElasticNet and MLP for every variant; no-edge model. A graph effect is shown only if real beats
     rewired and beats the dense reference.
2. Positional codes as a replacement for the free identity embedding (p. 41-44, 47-49, 52-55, 60-67)
   Design: Replace the 2,000 x 32 embedding (optionally the readout too) by P B, with P a fixed n x
     k positional matrix and B learned. Bases at equal k: Laplacian eigenvectors of the real graph;
     of the rewired graph; a random orthonormal matrix; closed-loop and centrality features [degree,
     diag(A^2..A^5), clustering, PageRank]; anchor-set distances. Reference points: free embedding,
     and the MLP on the same inputs.
   Mechanism: No new information. It cuts identity parameters from about 128,000 to a few thousand
     for a model fitted on about 4,900 rows, and tests whether CpGs close in the graph play similar
     roles. It targets the embedding / readout share of the GNN-vs-MLP gap (no-edge GCN 4.16 vs MLP
     3.73). It can narrow the gap to the MLP; it is not a route to beating ElasticNet by itself. It
     turns the planned Laplacian-PE item, which is redundant as an augmentation, into a test with a
     clear control.
   Controls: Real vs rewired vs random basis at equal k; k sweep; free embedding; no edges with each
     basis. If the real basis is not better than a random one, graph position says nothing about a
     CpG's role.
3. Anchor-set relative encoding with re-sampled reference sets (P-GNN moved to signal space) (p.
  60-68)
   Design: For each CpG in S and each training step, sample J = 16-32 anchor-sets of non-S probes
     from its 1-2 hop neighbourhood (sizes 1, 2, 4, 8). Feature z_vj = x_v minus the mean of x over
     the anchor-set. Pool over j with a shared MLP and a mean so the result does not depend on the
     order of anchor-sets (the property page 68 asks for). Feed [x_v, pooled z_v] to the MLP-on-S
     head; average several anchor-set draws at test time. This is an extension of the slides, which
     use distances to anchors, not values.
   Mechanism: Same offset-cancelling as idea 1, plus randomised references as augmentation, so the
     model cannot depend on one reference probe that behaves differently in a new cohort. Prior:
     low. It is the most complex of the three and the fitting procedure is already unstable; run it
     only if idea 1 step 2 shows real better than rewired.
   Controls: Anchor-sets drawn uniformly from all non-S probes (no graph); anchor-sets from the
     rewired graph; fixed instead of re-sampled anchor-sets; MLP on S alone; ElasticNet on [x, mean
     z].

## 08-graph-transformer1.pdf

Title: Stanford CS224W: Graph Transformers (Charilaos Kanatsoulis and Jure Leskovec) - Part 1
  Transformers and their relation to message passing; Part 2 design landscape for graph Transformers
  (tokens, positional encoding, modified attention); Part 3 PEARL positional encodings
Pages read: 92 of 92.

### Techniques rated high or medium

- [high] Frequency reading of eigenvectors; GNN layers as functions of eigenvectors (p. 51, 74-75)
  How it applies: My extrapolation: the node signal is the sample's beta vector, so V^T x is a fixed
    orthogonal transform of the input. Smooth components are module means, rough components are
    within-module contrasts. Build contrast features x_i - mean of graph partners (or x - V_k V_k^T
    x) and feed them to ElasticNet, an MLP, or a GraphSAGE/GIN layer whose self and neighbour
    weights start at (+1, -1). First run a training-rows-only gate: between-study variance share and
    within-study age correlation of the contrast, real graph vs rewired graph vs raw probe.
  Against ElasticNet: Targets the main nuisance directly. 65-73% of the variance of neighbour means
    is a between-study offset, and a mean-aggregating GCN is a low-pass filter that keeps exactly
    that component. An offset shared by a probe and its partners cancels in the contrast, giving
    invariance by construction. ElasticNet could represent a contrast with negative partner weights,
    but the pooled loss does not ask for it and L1 removes small partner weights. A graph-Laplacian
    penalty pushes weights to be smooth, i.e. towards the offset-heavy module means, which may be
    why it was neutral.
  Overlap with work already done: Partial. Signed neighbour smoothing, signed graph-Laplacian
    ElasticNet and outside-S principal components were tried and were neutral; those smooth or feed
    the nuisance as extra features. A hard contrast with rewired and global-centring controls is not
    in the tried list. Pairs naturally with the planned age-adjusted graph.
- [medium] Self-attention is message passing on the complete graph; neighbour-masked attention is
  about GAT (p. 23-28)
  How it applies: One model family with a switch on the attention mask, tokens = CpGs in the
    ElasticNet support S (about 460) or the 2,000 screened CpGs. (A) self only = per-token MLP; (B)
    all tokens = graph-free global attention; (C) real neighbours = GAT; (D) rewired neighbours.
    Keep the per-node readout and the linear skip.
  Against ElasticNet: A no-edge GNN with per-node embedding and per-node readout is an additive
    model y = sum_i g_i(x_i): no interaction between CpGs is possible, while an MLP on S has all
    interactions. That is a structural reason for the no-edge GCN on S (4.16) vs MLP on S (3.73)
    gap. Full attention restores interactions between all pairs with shared weights, the one thing a
    sparse linear model cannot do. It addresses the weak GNN skeleton, not the graph question.
    Expected gain is at most the small, selector-sensitive MLP-on-S gain.
  Overlap with work already done: GCN / GIN / GraphSAGE are planned; attention-based (GAT) and
    global-attention models are not in the tried or planned lists.
- [medium] Laplacian eigenvector positional encodings (also for message-passing GNNs) (p. 49-54, 64)
  How it applies: Compute the eigenvectors once per fold on the training-only graph. Replace or
    restrict the free tables: e_i = MLP(P_i), r_i = MLP_r(P_i), with P_i the first k non-trivial
    eigenvector coordinates (k = 8, 16, 32), optionally plus a small free residual under strong
    weight decay. Keep the linear skip free.
  Against ElasticNet: No new information: with a fixed topology the encoding is one constant vector
    per CpG, and the free table can already represent it. The only possible effect is variance
    reduction (parameters drop from about 128,000 to a few thousand; CpGs in the same module share
    response functions), which targets the weak neural fitting. The linear analogue of this prior,
    graph-Laplacian ElasticNet, scored 3.942 vs 3.945, so I do not expect a gain. The lecture's
    gains come from tasks where topology varies between graphs.
  Overlap with work already done: Laplacian positional encodings are already planned. New here: the
    matched control (real vs rewired vs random matrix at the same k) and the handling rules.
- [medium] Eigenvector sign ambiguity, sign-flip augmentation, sign-invariant networks (p. 65-71)
  How it applies: The problem arises when every graph gets its own arbitrary signs. We have one
    graph per fold used by all training and test samples, so the sign is a constant
    re-parametrisation the first linear layer absorbs. No augmentation and no sign-invariant network
    are needed. Do this instead: compute once per fold in float64 on CPU, fix signs by rule
    (largest-magnitude entry positive), save, and reuse for every seed.
  Against ElasticNet: None for accuracy. It removes one avoidable source of run-to-run variation,
    relevant because identical-seed GCN runs already differ.
  Overlap with work already done: Refines the planned Laplacian positional encodings.
- [medium] Edge features as an additive attention bias, with shortest-path extension (p. 57-59)
  How it applies: Because the graph is fixed, c_ij is one N x N matrix per head shared by all
    samples and produced from very few parameters. Edge features: signed Pearson r, |r|,
    age-adjusted r, STRING score, same-gene flag. Non-edges: a learned scalar per shortest-path
    bucket (1, 2, 3, 4+, unreachable). About 5-10 parameters per head. Swapping in the rewired graph
    changes c_ij only, at identical parameter count.
  Against ElasticNet: The graph becomes a prior on which pairs of CpGs interact inside global
    attention, which a linear model cannot use. With the residual connection and a negative value
    projection the block can learn smoothing or contrast, and the learned sign is itself
    informative. Honest view: partners are redundant given S, so the bias will probably learn to be
    flat and real vs rewired will sit inside seed noise.
  Overlap with work already done: Gates mixing in neighbours and product features along
    co-methylation / STRING edges were tried in other architectures and failed. The attention-bias
    route with a parameter-matched rewired control was not tried.
- [medium] Graph Transformer design space as an ablation grid (p. 39-42, 55-56, 60-61, 92)
  How it applies: The graph can enter through exactly three doors: positional encoding, attention
    mask, attention bias. Feed each door the real graph, the rewired graph, or nothing. Model size
    stays constant across the grid, so differences are due to the graph.
  Against ElasticNet: None; this is experimental design that makes the 'does the graph matter'
    answer clean.
  Overlap with work already done: Extends the existing rewired and no-edge controls to a Transformer
    backbone.

### Techniques rated low

- Nodes as tokens: how a scalar node feature becomes a token (p. 10-12, 32-33, 43-44, 60)
- Permutation symmetry ('bag of words') and learned positional vectors (p. 34-39)
- One-hot node IDs (p. 77-79)
- Relative-distance (anchor) positional encodings; random walks (p. 47-48)
- PEARL: learned positional encodings from random node IDs (p. 73, 76-90)
- Sum-pool readout for a graph-level output (p. 12, 37)
- Multi-head attention and the Transformer block (normalisation, feed-forward) (p. 13, 19)
- Subgraph tokens and node+edge tokens (p. 60)

### Top ideas from this lecture

1. Graph-biased global attention on the ElasticNet support, with a five-rung control ladder (p.
  23-28, 43-44, 57-60)
   Design: Tokens = CpGs in S (about 460) per fold; token_i = standardised beta_i x per-CpG scale
     vector + free ID embedding (d = 16 or 32). One or two pre-norm Transformer blocks, 2-4 heads.
     Attention logits a_ij + c_ij, where c_ij comes from edge features (signed r, |r|, age-adjusted
     r) on edges and a learned scalar per shortest-path bucket (1, 2, 3, 4+, unreachable) on
     non-edges, about 10 parameters per head. Output = per-node readout plus linear skip initialised
     at ElasticNet weights with the last non-linear layer at zero, so training starts exactly at the
     ElasticNet prediction (inside the approved ElasticNet-anchored family). Rungs with identical
     tokens, width and recipe: A attention off (per-token MLP, additive model); B full attention
     with c_ij = 0; C full attention + real-graph c_ij; D full attention + rewired-graph c_ij; E
     attention masked to real neighbours (about GAT) and E' masked to rewired neighbours.
   Mechanism: A to B measures what global interactions add once the additive handicap of a no-edge
     per-node GNN is removed; this is the part that could approach the MLP-on-S gain. B to C
     measures what the graph adds as a prior on which CpG pairs interact, through so few parameters
     that capacity cannot explain a difference. The zero-initialised correction on top of ElasticNet
     addresses the optimisation deficit: the model cannot start worse than ElasticNet. Honest
     expectation: B at best matches the MLP on S, and C minus D is likely inside seed noise because
     partners are redundant given S.
   Controls: ElasticNet; same-input MLP on S; rung A (no edges); rung B (graph-free); rung D and E'
     (rewired). The graph matters only if C beats both B and D on the inner development units with
     the same sign in most units and across seeds, under a rule fixed before the runs. If E is worse
     than B, locality itself is a handicap, which would explain the earlier GCN results.
2. Use the graph to define what to remove: offset-contrast (high-pass) features (p. 50-53, 74-75,
  27-28)
   Design: Extrapolation from the spectral slides; the lecture does not discuss offsets. Step 0 gate
     on training rows only: per CpG compute the neighbour mean and the contrast x_i - neighbour mean
     (or use V^T x by eigen-band); measure between-study variance share and within-study age
     correlation for each; repeat on the rewired graph; continue only if the real-graph contrast has
     a clearly lower between-study share than the raw probe and than the rewired contrast while
     keeping useful age correlation. Step 1 features: x_contrast_i = x_i - sum_j A_hat_ij x_j
     (row-normalised, self excluded) or x - V_k V_k^T x, partners allowed from outside S. Step 2
     models on identical rows: ElasticNet on x_S, on x_contrast_S and on both; MLP on the same
     inputs; a GraphSAGE/GIN-form layer with separate self and neighbour weights initialised at (+1,
     -1). Graph variants: current co-methylation graph and the planned age-adjusted graph
     (preferred, since pooled-row edges partly reflect age).
   Mechanism: An offset shared by a probe and its graph partners cancels in the contrast, so the
     model is invariant to the diagnosed nuisance by construction rather than having to learn it
     from about 35 training cohorts. It also explains the existing results: mean aggregation is a
     low-pass filter and the low-pass component is the one that is 65-73% between-study offset.
     ElasticNet could represent a contrast but nothing in its pooled loss asks for it. Risk:
     partners share the age signal (0.046 residual correlation given S), so the contrast may delete
     signal with the offset; closest tried analogues (signed smoothing, Laplacian ElasticNet,
     outside-S principal components) were neutral.
   Controls: Rewired-graph contrast (same degrees, wrong partners); global centring = subtract the
     sample's mean beta over all nodes, which is uniform attention on the complete graph (graph-free
     version of the same operation); random partners matched on mean beta level; no contrast (plain
     x_S). The graph matters only if the real-graph contrast beats all of these. The Step 0 gate can
     end the idea in minutes without any training run.
3. Positional-encoding swap: graph position as a regulariser and as a clean control (p. 38, 49-53,
  65-72, 77-80)
   Design: Keep the architecture; replace the two free tables (embedding and readout, about 128,000
     parameters) by functions of a fixed n x k matrix P: e_i = MLP(P_i), r_i = MLP_r(P_i), optional
     small free residual with strong weight decay; keep the linear skip free. Four choices of P at
     the same k (8, 16, 32): Laplacian eigenvectors of the real graph; Laplacian eigenvectors of the
     rewired graph; a fixed random Gaussian matrix (random node IDs without the PEARL GNN); the free
     table (current). Run on the no-edge model first, then on the GCN, to separate 'graph as
     position' from 'graph as message passing'. Housekeeping: compute once per fold in float64, fix
     signs by rule, save and reuse across seeds; treat connected components separately or add a
     component-ID embedding. No sign-flip augmentation or sign-invariant network is needed with one
     fixed graph.
   Mechanism: Variance reduction only: CpGs close in the graph share response functions and the
     fitted parameter count falls by one to two orders of magnitude, which targets weak neural
     fitting on about 4,900 rows. It adds no information, because with a fixed topology any
     positional encoding is a constant per-CpG vector the free table can already represent. Honest
     expectation: no gain over ElasticNet; the linear analogue (graph-Laplacian ElasticNet, 3.942 vs
     3.945) was neutral. Value: Laplacian encodings are already planned and this turns that run into
     a controlled comparison at almost no extra cost.
   Controls: Real vs rewired vs random P at equal k and equal parameter count, plus the free table
     and the same-input MLP. If real is not better than rewired and random, graph position carries
     nothing useful. If random or the free table wins, identity matters and position does not.

