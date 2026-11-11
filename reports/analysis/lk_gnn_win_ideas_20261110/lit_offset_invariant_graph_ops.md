# Offset-invariant features and graph operators for batch-robust age prediction

Literature notes, written 2026-11-10. Reading and reasoning only: no experiments were run.
"Opened" means the paper page, its abstract record (Europe PMC / arXiv / PMC) or its full text
was fetched in this session. PubMed itself blocked automated access, so PubMed records were
read through the Europe PMC API (same abstracts). Numbers are quoted with their setting.
Where a statement is my own reasoning and not from a source, it is marked "(reasoning)".

Notation used below: x_i = value of CpG i in one sample; an "offset" is a shift added to
some set of CpGs in all samples of one study.

---------------------------------------------------------------------------------------------

## Part A. Sources

### A1. Relative / within-sample features

**Geman, d'Avignon, Naiman, Winslow (2004).** Classifying gene expression profiles from
pairwise mRNA comparisons. Stat Appl Genet Mol Biol 3: Article 19. PMID 16646797.
URL: https://pubmed.ncbi.nlm.nih.gov/16646797/ (abstract opened via Europe PMC)
- What: the top-scoring pair (TSP) classifier. The rule uses only which of two genes is
  higher inside one sample. Described as parameter-free.
- Numbers: the abstract gives none; it says the prediction rates on standard cancer data
  sets were as high as earlier, more complex methods.
- For us: the original "order of a pair inside a sample" feature. Classification only.

**Tan, Naiman, Xu, Winslow, Geman (2005).** Simple decision rules for classifying human
cancers from gene expression profiles. Bioinformatics 21(20): 3896-3904. PMID 16105897.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC1987374/ (full text opened)
- What: k-TSP, a majority vote over k disjoint gene pairs.
- Stated property: the rules "only use the ordering of the expression values within
  profiles" and are "largely invariant to any monotonic transformation of the data". The
  paper does not test this invariance by experiment; it follows from the rank-based design.
- Numbers (their Tables 3-4): 9 binary data sets, leave-one-out accuracy, k-TSP 92.01%,
  SVM 91.18%, PAM 88.91%, TSP 88.26%. 10 multi-class sets, test accuracy: PAM 88.50%,
  SVM 88.11%, HC-k-TSP 85.12%.
- For us: a vote over pairs is also a robust aggregator (one bad pair cannot move the vote
  much). Order features are binary, so they lose information for a regression target.

**Kim, Lin, Tseng (2016).** MetaKTSP: a meta-analytic top scoring pair method for robust
cross-study validation of omics prediction analysis. Bioinformatics 32(13): 1966-1973.
PMID 27153719. URL: https://doi.org/10.1093/bioinformatics/btw115 (abstract opened)
- What: the abstract says TSP accuracy "drops sharply" in cross-study validation, and
  proposes choosing pairs by combining several training studies. Applied to breast cancer
  and lung fibrosis expression data and to pan-cancer DNA methylation data.
- For us: (i) pair rules are not automatically stable across studies; (ii) choosing pairs
  that are stable across training studies is the same idea as our leave-study-out screens;
  (iii) one of the few uses of TSP on methylation. Classification, not age.

**Li, Jiang, Du, Li, Chen, Cai, Guo, Hong (2021/2022).** Identification of differential DNA
methylation alterations of ovarian cancer in peripheral whole blood based on within-sample
relative methylation orderings. Epigenetics 17(3): 314-326.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8920127 (full text opened)
- What: uses the order of two CpGs inside one blood sample (beta_i > beta_j). Reference
  pairs are those with the same order in all purified leukocyte subtypes, so that the order
  should not change with blood cell composition.
- Numbers: 172,516,852 stable pairs shared by two leukocyte data sets (27K and 450K);
  99.72% and 99.76% of the common pairs kept their order in more than 90% of samples in two
  independent healthy whole-blood sets. Best 5-fold AUC for ovarian cancer 0.773 +/- 0.056.
- For us: direct evidence, in blood methylation arrays, that most pair orders are stable
  across studies and cell composition. But "stable" pairs are mostly pairs that are far
  apart in level (reasoning): those carry no information. Disease classification, not age.

**Yan, He, Guan, ... Guo (2017).** Identifying CpG sites with different differential
methylation frequencies in colorectal cancer tissues based on individualized differential
methylation analysis. Oncotarget 8(29): 47356-47364.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC5564570 (full text opened)
- Numbers: 152,666,734 stable CpG pairs in 142 normal samples (27K) and 218,691,193 in 82
  normal samples (450K); 99.94% of overlapping pairs had the same order on both platforms.
- For us: pair orders transfer between 27K and 450K in normal tissue.

**Altenbuchinger, Rehberg, Zacharias, ..., Spang (2017).** Reference point insensitive
molecular data analysis. Bioinformatics 33(2): 219-226. PMID 27634945.
URL: https://academic.oup.com/bioinformatics/article/33/2/219/2928229 (full text opened)
- What: zero-sum regression. On log data, changing the reference point adds a sample-wise
  shift gamma_i to every feature. The model output changes by gamma_i * sum_j(beta_j), so
  forcing sum_j(beta_j) = 0 makes the prediction exactly independent of the shift. Gives a
  coordinate-descent solver for zero-sum elastic nets (R package zeroSum).
- Numbers: simulation with 500 predictors, 20 training / 80 test samples: zero-sum
  predictions are identical under any reference shift, LASSO predictions are not; when the
  true coefficients do not sum to zero and the shift is small, the LASSO is better.
  Application: 37 stool/urine pairs, 160 genera; zero-sum had the lowest cross-validated
  error (leave-one-out MSE 10.86 in the variant without spike-ins).
- Also: the zero-sum model gave a large negative weight to a spike-in genus; the authors
  read this as the model building its own reference point.
- For us: the cleanest linear way to get exact invariance to a shared shift. It is a
  constraint on a sparse linear model, so it is a linear control, not a graph effect. The
  constraint costs accuracy when the shift is small.
- Software note (https://github.com/rehbergT/zeroSum, opened): the README says the
  constraint gives reference-point insensitivity "only ... on log transformed data".

**Zacharias, Rehberg, ..., Altenbuchinger (2017).** Scale-invariant biomarker discovery in
urine and plasma metabolite fingerprints. arXiv:1703.07724.
URL: https://arxiv.org/abs/1703.07724 (abstract opened)
- What: extends zero-sum regression to logistic regression; NMR metabolomics. No numbers
  in the abstract.

**Lin, Shi, Feng, Li (2014).** Variable selection in regression with compositional
covariates. Biometrika 101(4): 785-797.
URL: https://ideas.repec.org/a/oup/biomet/v101y2014i4p785-797..html (abstract opened)
- What: L1-penalised linear log-contrast model (coefficients constrained to sum to zero)
  for compositional data; consistency theory; microbiome and body-mass-index application.
- For us: the statistical origin of the zero-sum constraint. No methylation use.

**Paquet, Hallett (2015).** Absolute assignment of breast cancer intrinsic molecular
subtype. J Natl Cancer Inst 107(1): dju357. PMID 25479802.
URL: https://doi.org/10.1093/jnci/dju357 (abstract opened)
- What: AIMS, a single-sample subtype classifier built from within-sample expression
  comparisons, so the call does not depend on the other samples in the data set.
- Numbers: built on 4,924 patients; agreed with PAM50 on 76% (cross-validation) and 77%
  (test set); reported as stable across technologies including RNA-seq.
- For us: example of a rank-based single-sample predictor. Classification only.

**Search result (not a paper).** I searched for k-TSP, zero-sum / log-contrast regression or
rank-pair features used for epigenetic AGE prediction and found none. Uses in methylation
that I could verify are for cancer classification (the three papers above). A "pairwise
learning" methylation age model (MAPLE) appeared only in secondary web pages; I could not
open a primary paper, and its pairs are pairs of samples, not pairs of CpGs. Not verified.

### A2. Normalisation with reference or control features; what batch effects depend on

**Gagnon-Bartsch, Speed (2012).** Using control genes to correct for unwanted variation in
microarray data. Biostatistics 13(3): 539-552. PMID 22101192.
URL: https://pubmed.ncbi.nlm.nih.gov/22101192/ (abstract opened via Europe PMC)
- What: RUV-2. Factor analysis restricted to negative control genes (genes known not to be
  associated with the factor of interest); the factors are then used as covariates.
  Compared with ComBat and SVA on brain gender studies: as good or better.
- The abstract itself says that using it outside differential expression "would still
  face substantial challenges".
- For us: the statistical template for "reference nodes estimate the nuisance".

**Jacob, Gagnon-Bartsch, Speed (2016).** Correcting gene expression data when neither the
unwanted variation nor the factor of interest are observed. Biostatistics 17(1): 16-28.
PMID 26286812. URL: https://pubmed.ncbi.nlm.nih.gov/26286812/ (abstract opened)
- What: RUV for global correction (clustering, building a corrected data set) with
  negative controls and replicate samples. Warns that unwanted factors may be correlated
  with the unobserved factor of interest, so a careless correction removes biology.
- For us: the same risk as our neighbour-mean subtraction result (3.71 -> 5.66).

**Maksimovic, Gagnon-Bartsch, Speed, Oshlack (2015).** Removing unwanted variation in a
differential methylation analysis of Illumina HumanMethylation450 array data. Nucleic Acids
Res 43(16): e106. PMID 25990733. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4652745
(full text opened, first 100k characters)
- What: RUVm, two stages. Stage 1 uses the 613 Illumina negative control probes. Stage 2
  uses "empirical control probes": the CpGs least associated with the factor of interest
  in stage 1 (for example the bottom 50% of the ranking). Works on M-values.
- Numbers: merged ageing data with large batch effects (2,238 true positives): RUVm
  recovered almost 80% of them at a low false positive rate. Smoking data mixed with
  another study: about 100 of 187 true CpGs in the top 1000, against about 60 for other
  adjustments and about 30 unadjusted.
- For us: (i) "empirical controls = CpGs least associated with the label" is exactly how
  we could choose reference nodes from our 180,335 CpGs; (ii) the 613 true negative
  control probes are NOT in a beta-value matrix, so they would need raw IDAT files
  (external data we do not assume).

**Fortin, Labbe, Lemire, Zanke, Hudson, Fertig, Greenwood, Hansen (2014).** Functional
normalization of 450k methylation array data improves replication in large cancer studies.
Genome Biology 15: 503. PMID 25599564. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4283580
(full text opened, first 100k characters)
- What: per sample, the quantile function of the intensities is regressed on the first 2
  principal components of 42 summaries of the 848 control probes, and the explained part
  is removed. Done separately for methylated / unmethylated channels and for type I / II
  probes. With all variation removed it equals quantile normalisation; with no covariates
  it does nothing.
- Numbers: 67% overlap with known methylation blocks against 57% for raw data in one
  replication study; results mostly shown as ROC curves. The authors note that the lowest
  technical-replicate variance (dasen was best there) did not mean the best replication.
- For us: a per-sample correction whose shape is a smooth function of the intensity
  level, estimated from reference features. Needs raw intensities and control probes.

**Teschendorff, Marabita, Lechner, Bartlett, Tegner, Gomez-Cabrero, Beck (2013).** A
beta-mixture quantile normalization method for correcting probe design bias in Illumina
Infinium 450k DNA methylation data. Bioinformatics 29(2): 189-196. PMID 23175756.
URL: https://pubmed.ncbi.nlm.nih.gov/23175756/ (abstract opened via Europe PMC)
- What: BMIQ. Inside one array, type II beta values are mapped onto the type I
  distribution (3-state beta mixture, quantile mapping, level-dependent dilation).
  Reported to reduce technical variation and bias of type II values. No numbers in the
  abstract.
- For us: works on beta values and needs only the probe type, so it is possible with our
  matrix plus the public array manifest.

**Maksimovic, Gordon, Oshlack (2012).** SWAN: Subset-quantile within array normalization
for Illumina Infinium HumanMethylation450 BeadChips. Genome Biology 13: R44. PMID 22703947.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC3446316 (abstract opened via Europe PMC)
- What: within-array normalisation of the two probe types; the abstract says it reduces
  technical variation within and between arrays. The abstract does not describe the
  mechanism (matching probes by number of CpGs in the probe body is from my memory, not
  verified here). Needs intensities.

**Dedeurwaerder, Defrance, Calonne, Denis, Sotiriou, Fuks (2011).** Evaluation of the
Infinium Methylation 450K technology. Epigenomics 3(6): 771-784. PMID 22126295.
URL: https://pubmed.ncbi.nlm.nih.gov/22126295/ (abstract opened via Europe PMC)
- What: beta values from Infinium II probes were less accurate and less reproducible than
  those from Infinium I; proposes peak-based correction that rescales type II data using
  type I as the reference.

**Morris, Beck (2015).** Analysis pipelines and packages for Infinium HumanMethylation450
BeadChip (450k) data. Methods 72: 3-8. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4304832
(full text opened)
- What: review. About 30% of probes are type I; the probe type was chosen mainly by the
  CpG density inside the probe, so probe type is confounded with CpG-island context; the
  two types have different dynamic ranges ("type II bias").

**Yousefi, Huen, Aguilar Schall, Decker, Elboudwarej, Quach, Barcellos, Holland (2013).**
Considerations for normalization of DNA methylation data by Illumina 450K BeadChip assay in
population studies. Epigenetics 8(11): 1141-1152.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6242262 (full text opened)
- Numbers (432 blood samples, 36 chips): 12.8% of CpGs were associated with chip in raw
  data. Mean SD across replicates: type I 0.0136, type II 0.0259 (beta units, raw data).
  Normalising against a poor-quality reference sample changed low and high beta values by
  more than 10% on average. Replicate root-MSE of raw data 0.0499 beta units.
- For us: type II probes are about twice as variable, and what a normalisation does
  depends on the methylation level.

**Ross, van Dijk, Phang, Skilton, Molloy, Oytam (2022).** Batch-effect detection, correction
and characterisation in Illumina HumanMethylation450 and MethylationEPIC BeadChip array
data. Clinical Epigenetics 14: 58. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9055778
(full text opened, first 100k characters)
- What: 5 data sets (1,214 450K and 1,094 EPIC arrays; blood, saliva, buccal), slide as
  batch, ComBat and Harman. A probe is "batch-effect susceptible" if correction lowers its
  variance by at least 50% and moves its mean beta by at least 0.01.
- Numbers (427,160 common probes): susceptible in at least one data set 53.8%; in at least
  4 of 5 3.5%; in all five 1.1% (4,649 probes). Of the 4,649, 1,748 (37.6%) are type I
  and 2,901 (62.4%) type II, while type II is 72.6% of all common probes; the paper
  reports a significant difference in the type shares (Fisher p < 2.2e-16). By these
  counts the type I share is higher among the 4,649 than overall; check the direction in
  the paper before quoting it. Enriched: type I probes with at most 2 internal CpGs, type II
  probes with no internal CpG, low melting temperature probes, cross-hybridising (39.7%) and
  multi-mapping (35.4%) probes. 856 probes were "erroneously corrected" in all five sets;
  89.7% of these sit on a SNP.
- Not analysed in the paper: GC content, methylation level and colour channel as such.
- For us: which probes carry batch effects changes a lot from data set to data set (53.8%
  somewhere, 1.1% everywhere). Only a small part of the offset is a fixed property of the
  probe design. This limits any operator that relies on fixed technical classes.

**Du, Zhang, Huang, Jafari, Kibbe, Hou, Lin (2010).** Comparison of Beta-value and M-value
methods for quantifying methylation levels by microarray analysis. BMC Bioinformatics 11:
587. PMID 21118553. URL: https://doi.org/10.1186/1471-2105-11-587 (abstract opened)
- What: beta and M values are related by a logit transform; beta values have "severe
  heteroscedasticity" for highly methylated and unmethylated CpGs; M-values recommended
  for differential analysis.
- For us (reasoning): beta = 2^M / (1 + 2^M), so d(beta)/dM = ln2 * beta * (1 - beta). A
  shift that is constant on the M scale is largest near beta = 0.5 and small near 0 or 1
  on the beta scale. So "an offset shared by probes" holds either on the M scale, or on
  the beta scale only among probes with a similar baseline level.

**Price, Robinson (2018).** Adjusting for batch effects in DNA methylation microarray data,
a lesson learned. Frontiers in Genetics 9: 83. PMID 29616078.
URL: https://doi.org/10.3389/fgene.2018.00083 (abstract opened via Europe PMC)
- Numbers: ComBat on an unbalanced 30-sample 450k design produced 9,612 and 19,214
  significant differences (FDR < 0.05) where there were none before correction.
- For us: batch correction that knows the batch label can create signal. Our operators
  must be per-sample and must not use the label.

**Sugden, Hannon, Arseneault, ..., Mill, Caspi (2020).** Patterns of reliability: assessing
the reproducibility and integrity of DNA methylation measurement. Patterns 1(2): 100014.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC7467214 (full text opened, first 100k chars)
- Numbers: the same 350 blood DNA samples on 450K and EPIC, 438,593 probes: mean probe
  reliability (ICC) 0.21, median 0.09. EPIC-EPIC repeat (n = 28): median 0.26.
- For us: a single probe is a noisy measurement; a predictor must average many.

**McEwen, Jones, Lin, ..., Horvath, Kobor (2018).** Systematic evaluation of DNA methylation
age estimation with common preprocessing methods and the Infinium MethylationEPIC BeadChip
array. Clinical Epigenetics 10: 123. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6192219
(full text opened)
- Numbers (Horvath clock; 172 monocyte samples on both arrays): clock age correlated
  r = 0.91-0.96 between EPIC and 450K, median absolute difference 1.44-3.10 years. The
  single clock CpGs correlated poorly between arrays (44% of probes r <= 0.20, 13% r >
  0.80). Between preprocessing methods (raw, GenomeStudio, quantile, noob), DNAm age minus
  chronological age differed by a median absolute 0.68-5.55 years; the age-acceleration
  residual differed by only 0.52-1.23 years. 12 EPIC replicate pairs: 2.17-3.14 years.
- For us: this is the most relevant number. A change of preprocessing alone shifts a
  linear clock by up to several years as a systematic offset (the residual, which removes
  a per-data-set shift, is stable). Preprocessing differences are smooth functions of
  intensity and probe type, so part of our leave-study-out error may have that form.

**Horvath (2013).** DNA methylation age of human tissues and cell types. Genome Biology 14:
R115. PMID 24138928. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4015143 (full text
opened; the normalisation details are in Additional file 2, which I could not open)
- Numbers: 82 data sets, n = 7,844 non-cancer samples; 353 CpGs; test-set correlation 0.96
  and median absolute error 3.6 years; calibration is logarithmic until adulthood, then
  linear.
- The main text points to supplementary R code that "adapts" the BMIQ functions for
  normalising each data set. That it maps each sample to a fixed gold-standard
  distribution is from my memory and was not verified in the opened text.

**Higgins-Chen, Thrush, Wang, ..., Levine (2022).** A computational solution for bolstering
reliability of epigenetic clocks: implications for clinical trials and longitudinal
tracking. Nature Aging 2(7): 644-661. PMID 36277076.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9586209 (abstract opened via Europe PMC)
- Numbers: technical noise gave deviations of up to 9 years between replicates for six
  clocks; clocks retrained on principal components of CpG-level data agreed within 1.5
  years for most replicates.
- For us: evidence in this exact field that pooling many CpGs before the predictor
  removes probe-level technical noise. Note this is replicate noise, not study offset.

### A3. Graph signal processing and GNN operators

**Shuman, Narang, Frossard, Ortega, Vandergheynst (2013).** The emerging field of signal
processing on graphs. IEEE Signal Processing Magazine. arXiv:1211.0053.
URL: https://arxiv.org/abs/1211.0053 (abstract opened)
- What: tutorial; graph spectral domain, filtering. Background for "low-pass / high-pass".

**Wu, Zhang, Souza, Fifty, Yu, Weinberger (2019).** Simplifying graph convolutional networks.
ICML 2019. arXiv:1902.07153. URL: https://arxiv.org/abs/1902.07153 (abstract opened)
- What: a GCN without nonlinearities is a fixed low-pass filter followed by a linear
  classifier. For us: the justification for "fixed graph operator + ElasticNet readout",
  which keeps ElasticNet's own solver and avoids the Adam optimisation deficit.

**Bo, Wang, Shi, Shen (2021).** Beyond low-frequency information in graph convolutional
networks (FAGCN). AAAI 2021. arXiv:2101.00797.
URL: https://arxiv.org/abs/2101.00797 (abstract and ar5iv full text opened)
- What: low-pass F_L = eps*I + D^-1/2 A D^-1/2 and high-pass F_H = eps*I - D^-1/2 A D^-1/2.
  Edge coefficient alpha_ij = tanh(g^T [h_i || h_j]) in (-1, 1). Update:
  h_i = eps * h_i(0) + sum_j alpha_ij / sqrt(d_i d_j) * h_j. A negative alpha_ij
  corresponds to the difference h_i - h_j.
- Data: node classification, six graphs (Cora ... Actor). No regression, no omics.

**Luan, Hua, Lu, Zhu, Zhao, Zhang, Chang, Precup (2022).** Revisiting heterophily for graph
neural networks (ACM-GNN). NeurIPS 2022. arXiv:2210.07606.
URL: https://arxiv.org/abs/2210.07606 (abstract and ar5iv full text opened)
- What: three channels per layer: aggregation with A_rw = D~^-1 A~ (low-pass),
  diversification with I - A_rw (high-pass), identity. Per-node softmax weights mix them.
  Reported improvements on 10 node-classification benchmarks.

**Chien, Peng, Li, Milenkovic (2021).** Adaptive universal generalized PageRank graph
neural network (GPR-GNN). ICLR 2021. arXiv:2006.07988.
URL: https://arxiv.org/abs/2006.07988 (abstract and ar5iv full text opened)
- What: Z = sum_k gamma_k * A~_sym^k * H(0) with learnable gamma_k that may be negative.
  Weights (-alpha)^k give a high-pass filter; learned weights on heterophilic graphs
  alternate in sign.

**Derr, Ma, Tang (2018).** Signed graph convolutional network. ICDM 2018. arXiv:1808.06354.
URL: https://arxiv.org/abs/1808.06354 (abstract opened)
- What: separate aggregation over positive and negative links using balance theory; task
  is link-sign prediction on social networks.

**Corso, Cavalleri, Beaini, Lio, Velickovic (2020).** Principal neighbourhood aggregation for
graph nets (PNA). NeurIPS 2020. arXiv:2004.05718.
URL: https://arxiv.org/abs/2004.05718 (abstract and ar5iv full text opened)
- What: aggregators mean, max, min and std (sqrt(ReLU(mean(x^2) - mean(x)^2) + eps)),
  combined with degree scalers. The std lets a node "assess the diversity of the signals
  it receives".

**Wang, Sun, Liu, Sarma, Bronstein, Solomon (2019).** Dynamic graph CNN for learning on
point clouds (EdgeConv). ACM Transactions on Graphics. arXiv:1801.07829.
URL: https://arxiv.org/abs/1801.07829 (abstract and ar5iv full text opened)
- What: edge function choices include h(x_j - x_i) ("local only") and the adopted
  h(x_i, x_j - x_i) = ReLU(theta * (x_j - x_i) + phi * x_i) with max aggregation. The
  paper states that phi = 0 gives full translation invariance, and the adopted form only
  partial invariance.

**Cai, Luo, Xu, He, Liu, Wang (2021).** GraphNorm: a principled approach to accelerating
graph neural network training. ICML 2021. arXiv:2009.03294.
URL: https://arxiv.org/abs/2009.03294 (abstract and ar5iv full text opened)
- What: per graph and per feature channel, GraphNorm(h) = gamma * (h - alpha * mu) / sigma
  + beta, where mu is the mean over the nodes of that graph and alpha is learnable.
  alpha = 1 is InstanceNorm. Propositions 4.1-4.2: on regular or complete graphs the full
  mean subtraction removes structural information, hence the learnable alpha.
- Numbers (GIN, graph classification accuracy): MUTAG 91.6 vs InstanceNorm 90.5 vs
  BatchNorm 89.4; PROTEINS 77.4 / 76.5 / 76.2; NCI1 81.4 / 81.2 / 82.7 (BatchNorm best).
  ogbg-molhiv ROC-AUC with GCN: 78.30 / 78.18 / 76.22. Gains over InstanceNorm are within
  the reported standard deviations.
- For us: "the mean itself can carry signal" is their argument too, and it matches our
  neighbour-mean subtraction result.

**Ulyanov, Vedaldi, Lempitsky (2016).** Instance normalization: the missing ingredient for
fast stylization. arXiv:1607.08022. URL: https://arxiv.org/abs/1607.08022 (abstract opened)
- What: per-instance normalisation used at training and test time.

**Zhao, Akoglu (2020).** PairNorm: tackling oversmoothing in GNNs. ICLR 2020.
arXiv:1909.12223. URL: https://arxiv.org/abs/1909.12223 (abstract and ar5iv text opened)
- What: centre the node features over all nodes of the graph, then rescale by the total
  norm (scale s). Variant PairNorm-SI rescales each node to norm s.

### A4. Reference nodes, kriging, missing-data graphs

**Wu, Zhuang, Labbe, Sun (2021).** Inductive graph neural networks for spatiotemporal
kriging (IGNNK). AAAI 2021. arXiv:2006.07527.
URL: https://arxiv.org/abs/2006.07527 (abstract opened)
- What: a GNN that recovers the signal at unsampled sensors from sampled ones; trained on
  random subgraphs by reconstructing all signals; transfers to unseen sensors and data
  sets. No numbers in the abstract.

**Appleby, Liu, Liu (2020).** Kriging convolutional networks. AAAI 2020 (34(04): 3187-3194);
arXiv:2306.09463 (posted 2023). URL: https://arxiv.org/abs/2306.09463 (abstract opened)
- What: a GCN that uses the neighbouring observations directly when predicting; classical
  kriging is a special case; reported better than GCN and kriging.

**You, Ma, Ding, Kochenderfer, Leskovec (2020).** Handling missing data with graph
representation learning (GRAPE). NeurIPS 2020. arXiv:2010.16418.
URL: https://arxiv.org/abs/2010.16418 (abstract opened)
- What: bipartite graph of observation nodes and feature nodes; an observed value is an
  edge. Imputation = edge prediction, label prediction = node prediction.
- Numbers: 9 benchmark data sets, 20% lower MAE for imputation and 10% lower for label
  prediction than the baselines they compared.

**Search result (not a paper).** I searched for GNNs in which negative-control or reference
feature nodes pass messages to signal nodes to remove a nuisance field, and found no such
paper. The nearest verified items are RUV (statistics) and the kriging GNNs above.

**Schneider, Rusak, Eck, Bringmann, Brendel, Bethge (2020).** Improving robustness against
common corruptions by covariate shift adaptation. NeurIPS 2020. arXiv:2006.16971.
URL: https://arxiv.org/abs/2006.16971 (abstract opened)
- Numbers: replacing training batch-norm statistics by statistics of the unlabeled
  corrupted test images lowered ImageNet-C mCE of ResNet-50 from 76.7% to 62.2%.
- For us: a learned normalisation layer can remove a domain offset, but only by using
  statistics of the test domain. Per-cohort statistics of a held-out cohort are
  transductive; the team must decide if its test-blindness rule allows them. All designs
  below use per-sample statistics only.

### A5. Robust aggregation

**Geisler, Zuegner, Guennemann (2020).** Reliable graph neural networks via robust
aggregation. NeurIPS 2020. arXiv:2010.15651.
URL: https://arxiv.org/abs/2010.15651 (abstract opened)
- What: Soft Medoid, a differentiable robust aggregator, breakdown point 0.5.
- Numbers: robustness to structure perturbations improved by a factor of 3 on Cora ML and
  5.5 on Citeseer (adversarial edges, node classification).

**Chen, Li, Peng, Liu, Zheng, Yang (2021).** Understanding structural vulnerability in graph
convolutional networks. IJCAI 2021. arXiv:2108.06280.
URL: https://arxiv.org/abs/2108.06280 (abstract opened)
- What: replaces the weighted mean in GCN by the median or a trimmed mean because the mean
  has a low breakdown point.

**Ilse, Tomczak, Welling (2018).** Attention-based deep multiple instance learning. ICML
2018. arXiv:1802.04712. URL: https://arxiv.org/abs/1802.04712 (abstract opened)
- What: learned attention pooling over instances; histopathology examples.

Evidence in omics for robust aggregation: the k-TSP vote (A1), PC clocks (A2,
Higgins-Chen) and the low single-probe reliability (A2, Sugden; McEwen). I found no omics
paper that uses a median or trimmed mean over sub-predictors of age.

---------------------------------------------------------------------------------------------

## Part B. Answers to the questions

### B1. Relative / within-sample features; any use for methylation or age?

- Three families exist. (a) Order of a pair inside a sample (TSP, k-TSP, AIMS, RMO):
  invariant to any monotone transform applied to the whole sample. (b) Zero-sum /
  log-contrast regression: a linear model whose coefficients sum to zero, exactly
  invariant to a shift shared by all features. (c) Per-sample rank or quantile
  normalisation: the same invariance as (a) but keeps a continuous value.
- Use in DNA methylation: yes for classification (RMO pairs in blood and tissue; MetaKTSP
  on pan-cancer methylation). The blood RMO paper shows that pair orders can be chosen to
  be stable against cell composition.
- Use for age prediction: I found none. This is a gap, not evidence that it fails.
- What the invariance covers (reasoning): only distortions that are the same function for
  all features in the sample. A study offset that differs from probe to probe is not
  removed. Ross et al. show that which probes are batch-prone differs between data sets,
  and McEwen et al. show that single clock CpGs agree poorly between arrays while the sum
  agrees well. So relative features can remove the smooth, shared part only.
- Cost of the invariance: Altenbuchinger et al. show the constraint loses to the LASSO
  when the shift is small. MetaKTSP notes that pair rules drop in cross-study validation
  unless pairs are chosen across several studies.
- Link to our data: per-sample quantile normalisation is family (c). Its exploratory gain
  for ElasticNet (pooled 3.42 -> 3.11, not confirmed) is the only sign so far that a
  shared, level-dependent distortion matters in our data.

### B2. Reference-based normalisation and what batch effects depend on

- RUV / RUVm: estimate nuisance factors from features assumed free of the signal
  (negative controls, or "empirical controls" = the CpGs least associated with the
  label), then remove them. Global and linear.
- Functional normalisation: per-sample correction of the whole quantile function, driven
  by control-probe summaries; separately per probe type and channel.
- BMIQ, SWAN, peak-based correction: within-array mapping of type II values onto type I.
- What we can do with a beta matrix only: RUVm-style empirical controls, BMIQ-like
  quantile mapping within probe type, and quantile normalisation to a training reference.
  What needs raw IDAT files (external data): true control probes, noob, functional
  normalisation, SWAN.
- Dependence on probe properties, as verified: type II probes are less reproducible
  (Dedeurwaerder; Yousefi: replicate SD 0.0259 vs 0.0136) and have a narrower dynamic
  range (BMIQ, Morris and Beck). Probe type is confounded with CpG density. Batch-prone
  probes are enriched for few internal CpGs, low melting temperature, cross-hybridising
  and multi-mapping probes (Ross). Beta values are heteroscedastic at the extremes (Du);
  a constant M-scale shift is level-dependent on the beta scale (reasoning in A2).
- Not verified: a paper that quantifies batch offset as a function of baseline beta level
  or GC content directly. Ross et al. did not analyse these.
- Size of the effect on a clock: McEwen et al., 0.68-5.55 years median absolute
  difference between preprocessing methods for one linear clock. That is the same order
  as our MAE of about 3.9, so the question is worth a diagnostic.

### B3. Which operators are invariant to a shared offset?

Let 1 be the all-ones vector over the nodes of one sample graph and c a constant. All
statements are (reasoning) from the formulas verified in A3.

Exactly invariant to an offset shared by a node and all its neighbours:
- Combinatorial Laplacian L = D - A and random-walk Laplacian I - D^-1 A: rows sum to
  zero. (L x)_i = sum_j a_ij (x_i - x_j).
- The ACM-GNN diversification channel (I - D~^-1 A~) X W: invariant in its first layer.
- EdgeConv with the "local only" edge function h(x_j - x_i): invariant with any
  nonlinearity inside h. This is the only listed operator that is both exactly invariant
  and nonlinear.
- PNA std aggregator, and max minus min: invariant, but they discard the sign.
- x_i minus the median (or trimmed mean) of the neighbours.

Exactly invariant to an offset shared by the whole graph (one sample):
- InstanceNorm = GraphNorm with alpha = 1, and the centring step of PairNorm. They also
  remove a per-sample scale. On a connected graph, all operators in the first list too.

Able to express a difference but NOT constrained to be invariant:
- Symmetric-normalised Laplacian I - D^-1/2 A D^-1/2: its null vector is D^1/2 * 1, not 1.
  It is invariant to a constant only on a regular graph. Our graph caps the degree at 10
  but is not regular.
- GCN: rows of D~^-1/2 A~ D~^-1/2 do not sum to one; a constant is not even preserved.
- FAGCN: invariance would need eps + sum_j alpha_ij / sqrt(d_i d_j) = 0 at every node.
- GPR-GNN: invariance would need the learned polynomial to vanish at the top eigenvalue.
- Signed GCN, GAT: no constraint.
- GraphNorm with alpha != 1: a share (1 - alpha) of the offset remains.
- PNA as a whole: mean, max and min pass the offset on.
- BatchNorm: acts across samples, not inside one; it does not remove a per-sample offset.

Three practical cautions for our model (reasoning):
1. Standardising each CpG by its own training SD turns a common shift c into c / sd_i,
   which is no longer common. Difference operators should act on raw beta (level-matched)
   or M-values, and standardisation should come after.
2. A node-specific identity embedding that multiplies the scalar (h_i = x_i * e_i) turns a
   constant into c * e_i, which no later normalisation layer removes. Apply the offset
   operator to the scalar before the embedding.
3. Invariance to a shared shift is also blindness to a shared signal. The mean of the
   selected age CpGs is itself age-related (the teammate's 3.71 -> 5.66 result; GraphNorm
   Propositions 4.1-4.2 make the same point for structure). So the set over which the
   offset is estimated must not be the set that carries the signal.

### B4. Reference nodes, kriging, learned normalisation

- No paper was found that puts reference (label-free) feature nodes into message passing
  to remove a nuisance. The parts exist separately: RUV / RUVm (which features are
  references, and that the nuisance is estimated from them), kriging GNNs (IGNNK, KCN:
  interpolate a field from observed anchor nodes to unobserved nodes, inductively), and
  GRAPE (bipartite observation-feature graphs).
- A learned normalisation layer can only remove what it can estimate from one sample
  unless it uses cohort statistics. Test-time batch-norm adaptation (Schneider et al.)
  uses the unlabeled test domain and would be transductive in our setting.

### B5. Robust aggregation

- GNN literature: median, trimmed mean, Soft Medoid replace the mean so that a minority
  of corrupted neighbours has bounded influence (adversarial-edge setting, node
  classification). Attention pooling learns the weights instead.
- Omics: the k-TSP vote, and PC clocks (9 years -> 1.5 years between replicates) show
  that pooling many CpGs reduces technical noise. I found no test of a median over
  sub-predictors for age.
- Reasoning: a median over K sub-clocks helps only if, in a given cohort, a minority of
  the sub-clocks is badly shifted and the rest are fine. If the offset moves all
  sub-clocks a little, the median has the same bias as the mean and a higher variance
  (about 57% more variance than the mean for Gaussian errors).

---------------------------------------------------------------------------------------------

## Part C. Idea candidates

Common logic. Write one sample as x_i = b_i + s_i(age) + f(z_i) + d_i + noise, where z_i
are technical properties of probe i (Infinium type, colour channel, baseline level,
number of CpGs in the probe), f is a per-study smooth technical field, and d_i is a
probe-specific study offset. A per-sample operator can remove f only. It can never remove
d_i. The teammate's result says the co-methylation graph is the wrong place to estimate
f, because co-methylated neighbours share s_i(age).

So the graph for offset removal should connect probes that are technically alike but
biologically unrelated ("technical twins"), and the reference end of each edge should be
a probe without age signal. This needs the public Illumina manifest (probe type, colour
channel, probe sequence): a small annotation file, not a large download.

### Step 0 (do first, CPU only): offset exposure audit

Not a model; it decides whether C1-C3 are worth running. Training rows only, per fold.
- (a) For the fitted ElasticNet, compute on the raw-beta scale the coefficient sum inside
  each technical stratum (type x colour x baseline-level bin). Multiply by the spread of
  the stratum-mean study offset among training cohorts. This is the MAE in years that a
  stratum-level offset can cause. If it is small (say below 0.3 years), stop here.
- (b) For each selected CpG, how much of its between-study offset variance is explained
  by the mean of k matched age-null technical twins, compared with k random age-null
  probes and with the per-sample global median? If twins are no better than random, the
  field is global, per-sample centring / quantile normalisation is enough, and no graph
  is needed.

### C1. Reference-anchored common-mode subtraction on a technical-twin graph

- Graph: bipartite. Signal nodes = the selected CpGs. Reference nodes = CpGs outside the
  selection with (i) near-zero within-study age association, (ii) low association with the
  13 cell-type labels, (iii) low within-study variance. Each signal node gets k = 10-30
  reference neighbours that match it in probe type, colour channel and baseline level
  (nearest training mean), with co-methylated partners excluded.
- Operator (one layer, before standardisation and before the embedding):
  r_j = x_j - trainmean_j for reference nodes;
  h_i = x_i - a_i * trimmed_mean over j in N(i) of r_j,
  with a learnable gain a_i that starts at 0, so the model starts as the current one
  (the GraphNorm idea of a learnable shift, but with the mean taken over reference nodes).
- Optional gate: a_i is multiplied by a function of the spread (PNA std) of the r_j in
  the neighbourhood, so that an unreliable estimate is used less.
- Readout: first with ElasticNet on h (fixed operator, native solver: no Adam deficit),
  then inside the GNN / MLP.
- Why it could beat ElasticNet: the correction uses information outside ElasticNet's
  support, with one parameter per node instead of a free weight on each of 178,000 CpGs.
  The number of independent examples for learning an offset correction is the number of
  training cohorts (about 35), so a strong structural prior may generalise where free
  weights do not.
- What a linear model could still do: with a plain mean, sum_i w_i (x_i - a_i * m_s(i))
  is linear in x and in the stratum means m_s. So "ElasticNet plus the stratum reference
  means as extra inputs" and "ElasticNet with a zero-sum constraint inside each stratum"
  reproduce it. These two must be run as controls.
- What stays specific to the graph: the trimmed mean / median (nonlinear), the
  sample-dependent gate, and which reference nodes are attached to which signal node.
- Controls: (1) reference neighbours drawn from other technical strata with the same
  degree (rewired); (2) random age-null references; (3) a_i fixed to 0 (no edges);
  (4) the same reference means given to the MLP as extra inputs; (5) co-methylation
  neighbours as references (expected to hurt, reproduces the teammate's result).
- Leakage: reference selection, strata, training means and k are fit on training rows per
  fold. No statistic of a test cohort is used; the operator is per sample.
- Chance: low. It works only if the audit shows a stratum-level field worth more than
  about 0.3 years and if matched twins predict it better than random probes. Even then the
  linear control with the same inputs will probably match it.

### C2. Differential-pair graph (opposite age slope, same technical class)

- Idea: the teammate removed signal because both ends of a co-methylation edge move the
  same way with age. Choose instead pairs (i, j) in the same technical stratum whose age
  slopes have opposite signs (or j is age-null). Then x_i - x_j cancels the shared field
  and adds the two age signals. This is a signed graph with only "negative" edges, and
  the message is the EdgeConv local form h(x_i - x_j), which is exactly invariant.
- Operator: m_ij = tanh((x_i - x_j - mu_ij) / tau_ij) on raw beta or M-values, with mu_ij
  and tau_ij from training rows; node update = mean (or trimmed mean) of m_ij over the
  partners; then the usual readout. The saturating function gives a soft "order" feature
  in the spirit of k-TSP, bounded against outliers.
- Why it could beat ElasticNet: only through the bounded nonlinearity and the structural
  choice of pairs. A linear x_i - x_j is already available to ElasticNet.
- What a linear model could still do: any linear contrast of the 2,000 inputs. And if the
  soft-order features of the same pairs are given to ElasticNet as inputs, it reproduces
  the whole model. Run "ElasticNet on pair features" as the control.
- What stays specific to the graph: the choice of pairs. The rewired control (same
  degree, random partners; and same-stratum partners with the same slope sign) tests it.
- Leakage: slopes and pairs chosen on training rows per fold; choose pairs that are
  stable across training studies (the MetaKTSP lesson).
- Chance: low. ElasticNet already uses positive and negative weights and may already be
  close to zero-sum inside strata (the audit, step 0a, shows this). Order features lose
  information for a continuous target.

### C3. Offset-field GNN with its own training target (kriging from anchors)

- Idea: do not ask the age loss to discover the offset correction. Train a small GNN
  whose only job is to predict a probe's study offset from the reference probes around it
  in technical space, then freeze it and subtract its output.
- Graph: kNN graph over all probes in technical space (type, colour, baseline level,
  CpGs in probe; optionally genomic distance). Anchors = age-null reference probes with
  observed residuals r_j. Targets = for a masked probe p in a training sample, its
  age-and-cell-type-adjusted residual. The message function is shared by all probes, so
  the training set is (probes x samples), far larger than 4,900 rows, and it never sees
  the age label of the sample as a target.
- Validation of the field model itself: leave-cohort-out reconstruction error against (i)
  the same model on a rewired technical graph, (ii) dense ridge from the same anchors,
  (iii) the per-sample global median. The teammate found that graph neighbourhoods beat
  rewired ones but lost to dense ridge for co-methylation imputation; the same may happen
  here, and then the ridge version (an RUV-like linear correction) is the honest winner.
- Use: age model input = x_i - field_i (and optionally field_i as an extra channel).
- Why it could beat ElasticNet: the correction is learned from a much larger, label-free
  signal and shared across probes; ElasticNet has no access to this auxiliary task.
- What a linear model could still do: if the field is a linear function of the anchors,
  ElasticNet on [selected CpGs, anchors or anchor principal components] can represent it.
  The earlier "outside-S principal components" test was a global linear version and did
  not help, which is a warning sign. The difference here is age-null anchors, technical
  locality and the separate training target.
- What stays specific to the graph: locality in technical space with shared weights
  (inductive, as in IGNNK / KCN), and a nonlinear or robust message function.
- Leakage: residual targets use age and cell-type labels of training rows only; the
  field model is refit per fold; no test-cohort statistics.
- Needs: the Illumina manifest. No other external data.
- Chance: low. Four things must hold together: a technical field exists at the scale of
  tenths of a year; technical neighbours predict it better than global summaries; removing
  it helps the age model; and a linear correction with the same anchors does not do as
  well. It is still the design in which a rewired-graph control is most meaningful.

### C4. Linear gate (control and fallback, not a GNN)

- Stratified zero-sum ElasticNet (coefficients sum to zero inside each technical stratum,
  on M-values or level-matched beta), per-sample centring within strata, and quantile
  normalisation within probe type against a training reference (BMIQ-like).
- Purpose: these are the strongest linear versions of "cancel the shared offset". If they
  do not improve leave-study-out MAE, C1-C3 lose their mechanism. If they do, they become
  the baseline that C1-C3 must beat, and the gain is not a graph effect.
- Chance for "a GNN beats ElasticNet and the graph matters": low by construction. Chance
  that one of them lowers ElasticNet's own MAE: medium, given the exploratory quantile
  normalisation result and the McEwen et al. numbers.

### Side option. Median over stratum-wise sub-clocks

Fit one small clock per technical stratum and combine them per sample by a trimmed mean
or median. It is nonlinear, so a linear model cannot copy it. It helps only if a minority
of strata is badly shifted in a cohort (see B5). Cheap to test after step 0; chance low.

### Overall judgment

All candidates rate low for the stated goal. The literature supports the parts (relative
features are invariant; reference features can estimate nuisance; preprocessing shifts a
clock by years) but also their limits (batch-prone probes differ between data sets; the
invariance removes shared signal; constrained models lose when the shift is small). The
most useful next action is the audit in step 0, because it tells in a few CPU hours
whether a technical field of useful size exists at all.
