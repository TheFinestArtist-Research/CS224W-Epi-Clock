"""Text of the CS224W proposal, in a small markup that build_docx.py renders.

Markup: **bold**, *italic*, `code`, _{subscript}, ^{superscript}, \\{ and \\} for literal braces,
[@key1,key2] for citations (numbered in order of first use).
Blocks: ("title", text), ("authors", ...), ("h", heading), ("p", paragraph), ("eq", text, number),
("figure", path, caption), ("table", caption, header, rows, notes), ("refs",).
Version 4 (2026-10-18): concise rewrite, after three verification workflows. Scope agreed with Leonardo: figures and tables do not count
toward the 2 pages; a short results paragraph with a small table; P1 replaces the 3-seed pilot;
P3-P5 appear in the plan only; the benchmark details, "Other inputs", refit-noise and screen-overlap
numbers are cut.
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
    "**Table 1:** Test MAE in years on ComputAgeBench, mean ± SD over 3 seeds of pooled out-of-fold "
    "predictions (5 folds); gap = LSO − random. All rows use the same 2,000 screened CpGs per fit unless "
    "noted.")
TABLE_HEADER = ["Model", "MAE random", "MAE LSO", "Gap"]
TABLE_ROWS = [
    ("ElasticNet, 10,000 CpGs^{a}", "2.55 ± 0.01", "3.16 ± 0.06", "+0.61"),
    ("ElasticNet", "2.76 ± 0.02", "3.42 ± 0.17", "+0.66"),
    ("Graph-EN, co-methylation", "2.71 ± 0.01", "3.41 ± 0.19", "+0.70"),
    ("LightGBM", "2.81 ± 0.01", "4.06 ± 0.12", "+1.25"),
    ("MLPClock", "3.26 ± 0.03", "4.23 ± 0.15", "+0.97"),
    ("GCN, co-methylation", "3.44 ± 0.04", "4.89 ± 0.45", "+1.45"),
]
TABLE_NOTES = "^{a} Horvath-style clock; penalty by nested 5-fold CV, then refit."

BLOCKS = [
    ("title", TITLE),
    ("authors",),
    ("h", "Application and research question"),
    ("p",
     "Epigenetic clocks predict age from DNA methylation (DNAm) at CpG sites. The gap between predicted and "
     "actual age is a biomarker of biological aging [@horvath2013,hannum2013]. A useful clock must also work "
     "on data from labs and arrays it has never seen. Recent graph neural network (GNN) clocks link CpGs by "
     "co-methylation, genomic position or shared genes, and report gains on held-out samples of their "
     "training studies [@ahmed2025graphage,qing2026relage,li2026bridging]. In other omics tasks, GNNs often "
     "do not beat simpler models [@brouard2024,cornelis2026ogbench], and randomized prior graphs or "
     "pathways often match real ones [@brouard2024,caranzano2025sparsity]. We ask: "
     "**under leave-study-out (LSO) evaluation, do GNN clocks beat strong non-graph baselines, and does any "
     "gain survive when the graph is randomized?**"),
    ("h", "Data, task and metrics"),
    ("p",
     "**Data.** ComputAgeBench [@kriukov2024computagebench] is public on Hugging Face (CC BY-SA 4.0). We use "
     "7,418 of the 7,419 healthy blood samples in its training part (one has an invalid age), from 46 GEO "
     "studies on three Illumina arrays, and the 180,335 CpGs measured in all 46 studies. Two pairs of studies "
     "share donors, so we merge them into 44 cohorts. Prior knowledge is public too: STRING v12 links (score "
     "≥ 700) [@szklarczyk2023string], CpG-to-gene annotation [@zhou2017infinium], GenAge and CellAge "
     "[@tacutu2018hagr,avelar2020cellage]. **Why this dataset:** it is large, public and labeled by study, so "
     "we can hold out whole studies. To test the published GNN clocks on their own code and data, we also "
     "split the GraphAge authors' public Kaggle dataset [@ahmed2025graphage] (37 studies, 3,707 samples; MIT "
     "license as listed on Kaggle) by study."),
    ("p",
     "**Task.** Graph-level regression: every sample is the same CpG graph, and only the node values differ "
     "(beta values: the methylated fraction at each CpG, from 0 to 1). The target is Horvath's transformed age *F*(age) [@horvath2013], mapped back to years. "
     "We compare a random split (5 folds by donor) with LSO (5 folds of whole cohorts; Fig. 1a). About 1/6 "
     "of each training fold, split the same way, is held out for validation; CpG screening (top 2,000 by "
     "correlation with transformed age), imputation, scaling and graph edges use only the rest."),
    ("p",
     "**Metrics.** MAE, median absolute error, bias (median of predicted minus actual age) and Pearson *r*, "
     "standard for clocks [@horvath2013,kriukov2024computagebench], as mean ± SD over seeds. On the benchmark part of ComputAgeBench (10,404 samples from 65 other studies), we "
     "will also report its score (maximum 65), built from tasks that test whether people with "
     "aging-accelerating conditions get older predicted ages [@kriukov2024computagebench]."),
    ("h", "Graphs and models"),
    ("figure", "fig1.png", FIG_CAPTION),
    ("p",
     "**Graphs.** Nodes are the 2,000 screened CpGs. (a) *Co-methylation:* each CpG links to at most its 10 "
     "strongest partners with |*r*| ≥ 0.45 on training rows (mean degree about 17.7 once "
     "undirected). "
     "(b) *Prior:* CpGs near the same gene or near genes linked in STRING. (c) *Typed:* co-methylation, "
     "same-gene and STRING edges as three relation types for RGCN. *Controls* keep the model and change only "
     "the edges: degree-preserving rewiring [@maslov2002], an Erdős–Rényi graph with the same expected edge "
     "count [@erdos1959], and no edges."),
    ("p", "**GNNClock** (Fig. 1b). For CpG *i* with standardized beta value *x*_{*i*}, the model computes"),
    ("eq", "**h**_{*i*}^{(0)} = *x*_{*i*} **w** + **e**_{*i*},", "1"),
    ("eq", "*H*^{(ℓ+1)} = *H*^{(ℓ)} + Dropout(ReLU(LayerNorm(Conv(*H*^{(ℓ)}, *A*)))),   ℓ = 0, …, *L* − 1,",
     "2"),
    ("eq", "*ŷ* = Σ_{*i*} ⟨**h**_{*i*}^{(*L*)}, **r**_{*i*}⟩ + **β**^{⊤}**x** + *b*.", "3"),
    ("p",
     "Here **x** holds the sample's 2,000 values, **w** is a learned vector shared by all CpGs, **e**_{*i*} "
     "and **r**_{*i*} are learned embedding and readout vectors of CpG *i*, *H*^{(ℓ)} stacks the node states "
     "**h**_{*i*}^{(ℓ)}, *A* is the adjacency matrix, *L* is the number of layers and *ŷ* predicts *F*(age). "
     "The linear skip **β**^{⊤}**x** + *b* (learned weights **β** and bias *b*) lets the graph layers focus "
     "on what a linear clock misses. For GCN [@kipf2017gcn], Conv(*H*, *A*) = *ÂHW* with a learned matrix "
     "*W*, *Â* = *D̃*^{−1/2}(*A* + *I*)*D̃*^{−1/2}, *I* the identity and *D̃* the degree matrix of *A* + *I*. "
     "We swap in GraphSAGE [@hamilton2017graphsage], GAT "
     "[@velickovic2018gat], GIN [@xu2019gin], RGCN [@schlichtkrull2018rgcn] and PNA [@corso2020pna] from PyG "
     "[@fey2019pyg]; all samples share one `edge_index`. Defaults: 2 layers, 32 hidden units, dropout 0.2, "
     "AdamW, best epoch by validation MAE."),
    ("p",
     "**Baselines** use the same CpGs, folds and validation rows: ElasticNet [@zou2005elasticnet]; Graph-EN, "
     "ElasticNet plus the network penalty (λ/2) **β**^{⊤}ℒ**β** of [@li2008network] on its coefficients "
     "**β**, with strength λ chosen on validation rows, where ℒ is our signed version of their normalized Laplacian (edge signs from training correlations); "
     "LightGBM [@ke2017lightgbm]; and MLPClock (hidden layers of 256 and 64 units, same linear skip)."),
    ("p",
     "**Why these models fit the data.** Co-regulated CpGs have correlated methylation, so message passing "
     "can pool neighbors, reduce single-probe noise and perhaps damp study effects. Gene and STRING edges add "
     "knowledge that no training study shapes. RGCN keeps edge types apart, and GAT, GIN and PNA aggregate "
     "more flexibly. Graph-EN and the controls separate the effect of the edges from extra smoothing or "
     "capacity."),
    ("h", "Preliminary results"),
    ("table", TABLE_CAPTION, TABLE_HEADER, TABLE_ROWS, TABLE_NOTES),
    ("p",
     "**Unseen studies are harder.** LSO raises the error of every model (Table 1). For a Horvath-style "
     "ElasticNet on 10,000 CpGs, MAE rises from 2.55 to 3.16 years (+24%), and predictions become too old "
     "(bias +0.66 years). On the same 2,000 CpGs, no neural model beats ElasticNet, and the GCN has the "
     "highest LSO error."),
    ("p",
     "**The co-methylation graph gave our GCN no useful gain.** With the analysis rules fixed before seeing "
     "any result of this test, the GCN on the real graph faced the same GCN (same initial weights) on a "
     "rewired, an Erdős–Rényi and an empty graph (10 seeds, LSO). The statistic was the mean MAE difference "
     "over the 44 cohorts, with an equivalence margin of ±0.3 years. The differences were +0.04, +0.11 and "
     "−0.03 years (positive = real graph better); all 90% intervals lie inside the margin, and none is "
     "significant. On this cohort-mean scale (equal weight per cohort, so small, hard cohorts count more and "
     "values run higher than in Table 1), ElasticNet has an MAE of 3.95 years and the GCN "
     "4.94 (4.91 without edges), so the GCN's gap to ElasticNet does not come from the graph. The test covers "
     "one GCN at default settings and one graph on ComputAgeBench; it does not show that graphs never help "
     "or test the published clocks. Equivalence holds for the average cohort only: weighted by cohort size "
     "(post hoc), the differences are +0.04, +0.14 and +0.16 years (none significant), so a gain of about 0.3 "
     "years is not excluded, and with a seed-level SE the rewired interval (−0.24 to +0.32) ends just "
     "outside the margin."),
    ("h", "Plan"),
    ("p",
     "**By Nov 10 (milestone).** (1) The published GraphAge, RelAge-GNN and Li et al. models "
     "[@ahmed2025graphage,qing2026relage,li2026bridging] under LSO on the Kaggle data, with the authors' code: "
     "each with its real graph vs a randomized or empty graph, next to baselines fitted on the same rows "
     "(runs under way). (2) The same graph-control test for PNA, GAT, GIN and GraphSAGE (3-seed runs "
     "done) and for RGCN on typed edges. (3) A draft PyG pull request: a transform, fit on training rows only, "
     "that builds a shared feature-correlation graph."),
    ("p",
     "**By Dec 10 (final).** Ablations of edge types, the correlation threshold (|*r*| ≥ 0.3 to 0.45) and the "
     "degree cap. Subsets by age group, array and study. Explanations with integrated gradients "
     "[@sundararajan2017ig] (cross-checked with Captum [@kokhlikyan2020captum]) and GNNExplainer "
     "[@ying2019gnnexplainer]: are the top genes enriched in GenAge and CellAge, and more so than for the random-graph models? The "
     "benchmark score for every model. The blog post and a Colab that reproduces every result."),
    ("refs",),
]

REFERENCES = {
    "horvath2013": "S. Horvath. DNA methylation age of human tissues and cell types. *Genome Biology*, "
                   "14(10):R115, 2013.",
    "hannum2013": "G. Hannum, J. Guinney, L. Zhao, et al. Genome-wide methylation profiles reveal quantitative "
                  "views of human aging rates. *Molecular Cell*, 49(2):359–367, 2013.",
    "ahmed2025graphage": "S. S. Ahmed, N. Shabab, M. A. H. Samee, and M. S. Rahman. GraphAge: Unleashing the "
                         "power of graph neural network to decode epigenetic aging. *PNAS Nexus*, 4(6):pgaf177, "
                         "2025. Data: kaggle.com/datasets/salehsakibahmed/all-organs4.",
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
    "sundararajan2017ig": "M. Sundararajan, A. Taly, and Q. Yan. Axiomatic attribution for deep networks. In "
                          "*ICML*, 2017.",
    "ying2019gnnexplainer": "R. Ying, D. Bourgeois, J. You, M. Zitnik, and J. Leskovec. GNNExplainer: "
                            "Generating explanations for graph neural networks. In *NeurIPS*, 2019.",
    "kokhlikyan2020captum": "N. Kokhlikyan, V. Miglani, M. Martin, et al. Captum: A unified and generic model "
                            "interpretability library for PyTorch. arXiv:2009.07896, 2020.",
}
