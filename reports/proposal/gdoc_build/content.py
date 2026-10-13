"""Text of the CS224W proposal, in a small markup that build_docx.py renders.

Markup: **bold**, *italic*, `code`, _{subscript}, ^{superscript}, \\{ and \\} for literal braces,
[@key1,key2] for citations (numbered in order of first use).
Blocks: ("title", text), ("authors", ...), ("h", heading), ("p", paragraph), ("eq", text, number),
("figure", path, caption), ("table", caption, header, rows, notes), ("refs",).
Version 2: fixes from the verification workflow (wf_11b0fd92-4ed) and cut to about 2 NeurIPS pages.
"""

TITLE = "Do Graphs Help Epigenetic Clocks? Graph Neural Networks under Leave-Study-Out Evaluation"

# Alphabetical by first name, as given by the team.
AUTHORS = [("Anna", "achukaev@stanford.edu"), ("Taehwan", "taehwan@stanford.edu"), ("Zhiyun", "zr92@stanford.edu")]
AFFIL = "Stanford University. CS224W (Fall 2026) project proposal, Type 1: real-world application"

FIG_CAPTION = (
    "**Figure 1:** (a) Random split by donor vs leave-study-out (LSO), which holds out whole studies. "
    "(b) GNNClock, Eqs. (1)–(3): all samples share one CpG graph and differ only in their node values. The "
    "linear skip means every GNN contains a linear clock, and the graph controls change only the edges.")

TABLE_CAPTION = (
    "**Table 1:** Test MAE in years, mean ± SD over 3 seeds of pooled out-of-fold predictions (5 folds "
    "each); gap = LSO − random. Benchmark: ComputAgeBench total score (maximum 65). All models use the same "
    "2,000 screened CpGs per fit unless noted.")
TABLE_HEADER = ["Model", "MAE random", "MAE LSO", "Gap", "Benchmark"]
TABLE_ROWS = [
    ("ElasticNet, 10,000 CpGs^{a}", "2.55 ± 0.01", "3.16 ± 0.06", "+0.61", "13.41 ± 1.10"),
    ("ElasticNet", "2.76 ± 0.02", "3.42 ± 0.17", "+0.66", "12.64 ± 2.92"),
    ("LightGBM", "2.81 ± 0.01", "4.06 ± 0.12", "+1.25", "15.91 ± 1.76"),
    ("MLPClock^{b}", "3.26 ± 0.03", "4.23 ± 0.15", "+0.97", "10.97 ± 3.69"),
    ("Graph-EN, co-methylation", "2.71 ± 0.01", "3.41 ± 0.19", "+0.70", "13.22 ± 1.84"),
    ("GCN, co-methylation^{c}", "3.44 ± 0.04", "4.89 ± 0.45", "+1.45", "6.64 ± 2.18"),
    ("GCN, rewired^{c}", "3.50 ± 0.06", "4.64 ± 0.54", "+1.14", "11.22 ± 4.22"),
    ("GCN, Erdős–Rényi^{c}", "3.53 ± 0.06", "4.31 ± 0.23", "+0.78", "–"),
    ("GCN, no edges^{c}", "3.46 ± 0.07", "4.61 ± 0.12", "+1.15", "6.88 ± 2.33"),
    ("GraphSAGE, GAT, GIN, RGCN^{d}", "3.34–3.51", "4.37–4.96", "–", "–"),
]
TABLE_NOTES = (
    "^{a} Penalty by nested 5-fold CV and refit (CV columns); by validation, no refit (benchmark). "
    "^{b} Default settings; tuned per fold: 2.96 / 3.91. ^{c} CV columns: each model had its own seed in this "
    "run, so the GCN and its controls were not init-paired (the benchmark fits were). ^{d} Seed 0 only, "
    "default settings (seed-0 ElasticNet: 2.74 / 3.23); RGCN on typed edges.")

BLOCKS = [
    ("title", TITLE),
    ("authors",),
    ("h", "Application and research question"),
    ("p",
     "Epigenetic clocks predict age from DNA methylation (DNAm) at CpG sites; the gap between predicted and "
     "actual age is a biomarker of biological aging [@horvath2013,hannum2013]. A useful clock must work on "
     "cohorts from unseen labs and arrays. Recent graph neural network (GNN) clocks link CpGs by "
     "co-methylation, genomic position or shared genes and report improvements "
     "[@ahmed2025graphage,qing2026relage,li2026bridging], evaluated on held-out samples of their training "
     "studies (one fold, one seed). We add two protocol steps: unseen studies and randomized graphs. In other "
     "omics tasks, GNNs often do not beat simpler models [@brouard2024,cornelis2026ogbench], and randomized "
     "prior graphs or pathways often match real ones [@brouard2024,caranzano2025sparsity]. We ask: **under "
     "leave-study-out (LSO) evaluation, do GNN clocks beat strong non-graph baselines, and does any gain "
     "survive when the graph is randomized?**"),
    ("h", "Data, task and metrics"),
    ("p",
     "**Dataset.** ComputAgeBench [@kriukov2024computagebench] is public on Hugging Face (CC BY-SA 4.0). Its "
     "training part lists 7,419 healthy blood samples from 46 GEO studies on three Illumina arrays (450K, "
     "EPIC, EPICv2); we drop one with a recorded age of 891 years, leaving 7,418. Its benchmark part has "
     "10,404 samples from 65 other studies (2,830 healthy controls, 7,574 with aging-accelerating "
     "conditions). We use the 180,335 CpGs measured in all training studies and keep samples we identify as "
     "the same person in one fold. Prior knowledge, all public: STRING v12 gene–gene links (score ≥ 700) "
     "[@szklarczyk2023string], CpG-to-gene annotation [@zhou2017infinium], GenAge and CellAge "
     "[@tacutu2018hagr,avelar2020cellage]. **Why this dataset:** study labels let us hold out whole studies, "
     "and the benchmark adds 65 unseen studies."),
    ("p",
     "**Task and protocols.** Graph-level regression: every sample is the same CpG graph with its own node "
     "values (beta values); the target is Horvath's transformed age *F*(age) [@horvath2013], mapped back to "
     "years. We compare a random split (5 folds over donors) with LSO (5 folds of whole study cohorts; "
     "Fig. 1a), each with 3 seeds. About 1/6 of each training fold, split the same way, is for validation; "
     "CpG screening (top 2,000 by correlation with transformed age), imputation, scaling and graph edges use "
     "the rest only."),
    ("p",
     "**Metrics.** MAE, median absolute error, bias (median signed error) and Pearson *r* (mean ± SD over "
     "seeds). On the benchmark, 41 AA2 tasks test whether a condition group has higher age acceleration than "
     "same-study healthy controls and 24 AA1 tasks whether its acceleration exceeds zero (one-sided "
     "*t*-tests; a task passes if its Benjamini–Hochberg adjusted *p* < 0.05). With the healthy controls' median absolute error (MedAE) and bias, the "
     "numbers of tasks passed give a total score, #AA2 + #AA1 × (1 − max(0, bias)/MedAE), out of 65 "
     "[@kriukov2024computagebench]."),
    ("h", "Graphs and models"),
    ("figure", "fig1.png", FIG_CAPTION),
    ("p",
     "**Graphs.** Nodes are the 2,000 screened CpGs. (a) *Co-methylation:* each CpG keeps its 10 strongest "
     "partners with |*r*| ≥ 0.45 on training rows; after symmetrization the mean degree is about 17.7. "
     "(b) *Prior:* CpGs near the same gene or near genes linked in STRING. (c) *Typed:* co-methylation, "
     "same-gene and STRING edges as three relation types for RGCN. *Controls* change only the edges: "
     "degree-preserving rewiring [@maslov2002], an Erdős–Rényi graph with the same expected edge count "
     "[@erdos1959], and no edges."),
    ("p", "**GNNClock** (Fig. 1b). For CpG *i* with standardized beta value *x*_{*i*}, the model computes"),
    ("eq", "*h*_{*i*}^{(0)} = *x*_{*i*} **w** + **e**_{*i*},", "1"),
    ("eq", "*H*^{(ℓ+1)} = *H*^{(ℓ)} + Dropout(ReLU(LayerNorm(Conv(*H*^{(ℓ)}, *A*)))),   ℓ = 0, …, *L* − 1,",
     "2"),
    ("eq", "*ŷ* = Σ_{*i*} ⟨*h*_{*i*}^{(*L*)}, **r**_{*i*}⟩ + **β**^{⊤}**x** + *b*.", "3"),
    ("p",
     "Here **w** is a shared value vector, **e**_{*i*} a learned CpG embedding, **r**_{*i*} a node-specific "
     "readout (which CpG carries which signal) and **β**^{⊤}**x** + *b* a linear skip, so the graph layers "
     "only learn what a linear clock misses. For GCN [@kipf2017gcn], Conv(*H*, *A*) = *ÂHW* with *Â* = "
     "*D̃*^{−1/2}(*A* + *I*)*D̃*^{−1/2}; we swap in GraphSAGE [@hamilton2017graphsage], GAT "
     "[@velickovic2018gat], GIN [@xu2019gin], RGCN [@schlichtkrull2018rgcn] and PNA [@corso2020pna] from PyG "
     "[@fey2019pyg]; all samples share one `edge_index`. Defaults: 2 layers, 32 hidden units, dropout 0.2, "
     "AdamW, best epoch by validation MAE."),
    ("p",
     "**Baselines** use the same CpGs, folds and validation rows: ElasticNet [@zou2005elasticnet]; Graph-EN, "
     "ElasticNet plus the network penalty (λ/2) **β**^{⊤}ℒ**β** of [@li2008network], where ℒ is our signed "
     "version of their normalized Laplacian (edge signs from training correlations); LightGBM [@ke2017lightgbm]; and "
     "MLPClock (hidden layers of 256 and 64 units, ReLU, dropout 0.2, same linear skip)."),
    ("p",
     "**Why these models fit the data.** Co-regulated CpGs have correlated methylation, so message passing "
     "can pool neighbors, reduce single-probe noise and perhaps damp study effects on single probes. Gene and "
     "STRING edges add knowledge that no training study shapes; RGCN keeps edge types apart, and GAT, GIN and "
     "PNA aggregate more flexibly. Graph-EN and the controls separate the effect of the edges from extra "
     "smoothing or capacity."),
    ("h", "Preliminary results"),
    ("table", TABLE_CAPTION, TABLE_HEADER, TABLE_ROWS, TABLE_NOTES),
    ("p",
     "**Study shift is large.** For a Horvath-style ElasticNet on 10,000 CpGs, LSO raises the MAE from 2.55 to "
     "3.16 years (+24%) and adds an over-prediction (bias +0.66 years). Even the screened CpGs shift: inner "
     "screens overlap the outer one by 96% under random splits but 72% under LSO."),
    ("p",
     "**No GNN beats ElasticNet so far, and the real graph is not special.** On the same 2,000 CpGs no neural "
     "model clearly beats ElasticNet, and the GCN loses more under LSO (gap +1.45 vs +0.66 years). Under "
     "random splits, real-graph GNNs and their controls differ by −0.01 to +0.12 years (positive = real graph "
     "better; all 95% intervals include 0); under LSO by about ±1 year either way, mostly in single-seed runs. "
     "Graph-EN's co-methylation graph beats its controls by only 0.004–0.011 years. Refitting the same GCN "
     "changes its LSO MAE by 0.16 ± 0.32 years, so with 3 seeds, GCN differences under LSO below about 0.4 "
     "years are within refit noise, and up to about 0.9 years they need the same sign in every seed."),
    ("p",
     "**External benchmark.** Per seed, each model is fit once on about 5/6 of the training cohorts (1/6 for "
     "validation, no refit). LightGBM scores 15.91 ± 1.76, close to PhenoAge [@levine2018phenoage] (16.00), "
     "the best of the four published clocks we scored with our re-implementation of the benchmark; the GCN "
     "scores 6.64 ± 2.18. "
     "Our clocks predict healthy controls of new studies too old (linear and tree models by 1.1–1.6 years, "
     "the GCN by 3.8), which costs AA1 credit."),
    ("p",
     "**Other inputs.** Blood-cell proportions (as covariates) and probe reliability [@sugden2020reliability] "
     "(as CpG weights or a gate) did not help. Per-sample quantile normalization lowers LSO error for "
     "ElasticNet and LightGBM, but on benchmark healthy controls only LightGBM's gain holds (MAE −0.66 years, "
     "95% interval −1.26 to −0.20) and its total score does not improve; the idea came from LSO test folds, "
     "so it stays exploratory. Reproductions of GraphAge [@ahmed2025graphage] and Li et al. "
     "[@li2026bridging] with the authors' code are in progress."),
    ("h", "Plan"),
    ("p",
     "**By Nov 10 (milestone):** 3 seeds for GraphSAGE, GAT and RGCN; PNA; edge-type ablations; 3 seeds for "
     "the looser threshold |*r*| ≥ 0.3 (seed 0 so far); more seeds or refit ensembles for the GCN; a draft "
     "PyG pull request that turns our `CorrelationGraph` builder into a fit/transform PyG transform with "
     "tests. **By Dec 10 (final):** subset analyses (age group, array, cell type, study); explanations: "
     "integrated gradients [@sundararajan2017ig] and linear coefficients show no GenAge or CellAge enrichment "
     "among any model's top 100 genes so far (hypergeometric test, all *p* > 0.09; low power, as about one "
     "GenAge hit is expected by chance), and we will add "
     "GNNExplainer [@ying2019gnnexplainer], a Captum [@kokhlikyan2020captum] cross-check and the other GNNs, "
     "each against its random-graph controls; the blog post and a Colab that reproduces every result."),
    ("refs",),
]

REFERENCES = {
    "horvath2013": "S. Horvath. DNA methylation age of human tissues and cell types. *Genome Biology*, "
                   "14(10):R115, 2013.",
    "hannum2013": "G. Hannum, J. Guinney, L. Zhao, et al. Genome-wide methylation profiles reveal quantitative "
                  "views of human aging rates. *Molecular Cell*, 49(2):359–367, 2013.",
    "ahmed2025graphage": "S. S. Ahmed, N. Shabab, M. A. H. Samee, and M. S. Rahman. GraphAge: Unleashing the "
                         "power of graph neural network to decode epigenetic aging. *PNAS Nexus*, 4(6):pgaf177, "
                         "2025.",
    "qing2026relage": "Q. Qing, X. Zhang, Z. Zhang, et al. Learning multi-relational graph representations for "
                      "DNA methylation-based biological age estimation. arXiv:2605.07175, 2026.",
    "li2026bridging": "Y. Li, X. Zhang, X. Shen, et al. Bridging sequence and graph structure for epigenetic "
                      "age prediction. arXiv:2605.10541, 2026.",
    "brouard2024": "C. Brouard, R. Mourad, and N. Vialaneix. Should we really use graph neural networks for "
                   "transcriptomic prediction? *Briefings in Bioinformatics*, 25(2):bbae027, 2024.",
    "caranzano2025sparsity": "I. Caranzano, C. Pancotti, C. Rollo, et al. Sparsity is all you need: rethinking "
                             "biologically informed neural networks. *Briefings in Bioinformatics*, "
                             "27(4):bbag425, 2026.",
    "cornelis2026ogbench": "L. Cornelis, J. Mathe, L. Van Langendonck, G. Bernárdez, and N. Miolane. OgBench: "
                           "A framework for evaluating graph neural networks on omics data. arXiv:2605.15511, "
                           "2026.",
    "kriukov2024computagebench": "D. Kriukov, E. Efimov, E. Kuzmina, A. Dudkovskaia, E. E. Khrameeva, and "
                                 "D. V. Dylov. ComputAgeBench: Epigenetic aging clocks benchmark. In *Proc. "
                                 "31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '25)*, "
                                 "pages 5560–5570, 2025. Data: huggingface.co/datasets/computage/computage_bench.",
    "szklarczyk2023string": "D. Szklarczyk, R. Kirsch, M. Koutrouli, et al. The STRING database in 2023: "
                            "protein–protein association networks and functional enrichment analyses for any "
                            "sequenced genome of interest. *Nucleic Acids Research*, 51(D1):D638–D646, 2023.",
    "zhou2017infinium": "W. Zhou, P. W. Laird, and H. Shen. Comprehensive characterization, annotation and "
                        "innovative use of Infinium DNA methylation BeadChip probes. *Nucleic Acids Research*, "
                        "45(4):e22, 2017.",
    "tacutu2018hagr": "R. Tacutu, D. Thornton, E. Johnson, et al. Human Ageing Genomic Resources: new and "
                      "updated databases. *Nucleic Acids Research*, 46(D1):D1083–D1090, 2018.",
    "avelar2020cellage": "R. A. Avelar, J. G. Ortega, R. Tacutu, et al. A multidimensional systems biology "
                         "analysis of cellular senescence in aging and disease. *Genome Biology*, 21:91, 2020.",
    "maslov2002": "S. Maslov and K. Sneppen. Specificity and stability in topology of protein networks. "
                  "*Science*, 296(5569):910–913, 2002.",
    "erdos1959": "P. Erdős and A. Rényi. On random graphs I. *Publicationes Mathematicae Debrecen*, 6:290–297, "
                 "1959.",
    "kipf2017gcn": "T. N. Kipf and M. Welling. Semi-supervised classification with graph convolutional "
                   "networks. In *ICLR*, 2017.",
    "hamilton2017graphsage": "W. L. Hamilton, R. Ying, and J. Leskovec. Inductive representation learning on "
                             "large graphs. In *NeurIPS*, 2017.",
    "velickovic2018gat": "P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio. Graph "
                         "attention networks. In *ICLR*, 2018.",
    "xu2019gin": "K. Xu, W. Hu, J. Leskovec, and S. Jegelka. How powerful are graph neural networks? In *ICLR*, "
                 "2019.",
    "schlichtkrull2018rgcn": "M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov, and M. Welling. "
                             "Modeling relational data with graph convolutional networks. In *The Semantic Web "
                             "(ESWC)*, 2018.",
    "corso2020pna": "G. Corso, L. Cavalleri, D. Beaini, P. Liò, and P. Veličković. Principal neighbourhood "
                    "aggregation for graph nets. In *NeurIPS*, 2020.",
    "fey2019pyg": "M. Fey and J. E. Lenssen. Fast graph representation learning with PyTorch Geometric. In "
                  "*ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019.",
    "zou2005elasticnet": "H. Zou and T. Hastie. Regularization and variable selection via the elastic net. "
                         "*Journal of the Royal Statistical Society: Series B*, 67(2):301–320, 2005.",
    "li2008network": "C. Li and H. Li. Network-constrained regularization and variable selection for analysis "
                     "of genomic data. *Bioinformatics*, 24(9):1175–1182, 2008.",
    "ke2017lightgbm": "G. Ke, Q. Meng, T. Finley, et al. LightGBM: A highly efficient gradient boosting decision "
                      "tree. In *NeurIPS*, 2017.",
    "levine2018phenoage": "M. E. Levine, A. T. Lu, A. Quach, et al. An epigenetic biomarker of aging for "
                          "lifespan and healthspan. *Aging*, 10(4):573–591, 2018.",
    "sugden2020reliability": "K. Sugden, E. J. Hannon, L. Arseneault, et al. Patterns of reliability: Assessing "
                             "the reproducibility and integrity of DNA methylation measurement. *Patterns*, "
                             "1(2):100014, 2020.",
    "sundararajan2017ig": "M. Sundararajan, A. Taly, and Q. Yan. Axiomatic attribution for deep networks. In "
                          "*ICML*, 2017.",
    "ying2019gnnexplainer": "R. Ying, D. Bourgeois, J. You, M. Zitnik, and J. Leskovec. GNNExplainer: "
                            "Generating explanations for graph neural networks. In *NeurIPS*, 2019.",
    "kokhlikyan2020captum": "N. Kokhlikyan, V. Miglani, M. Martin, et al. Captum: A unified and generic model "
                            "interpretability library for PyTorch. arXiv:2009.07896, 2020.",
}
