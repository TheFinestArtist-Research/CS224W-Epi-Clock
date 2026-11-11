# Literature notes: learning that is robust to study (domain) shift

Scope: graphs and tabular / omics regression. Literature only; no experiments were run.
Date of the session: 2026-11-10.

How to read the "opened" flag: "opened: yes" means the paper page (arXiv abstract, ar5iv full
text, PMC full text, or a conference page) was fetched in this session. "opened: no" means only
search-result snippets were seen; treat those details as unverified.

Venue names marked "(venue from memory)" were not shown on the page that was opened.

---------------------------------------------------------------------------------------------

## Part A. Sources

### A1. Invariance and robust-risk methods

**IRM.** Arjovsky, Bottou, Gulrajani, Lopez-Paz. "Invariant Risk Minimization." arXiv 2019.
URL: https://arxiv.org/abs/1907.02893 (opened: yes, abstract)
- What: learn a representation such that the optimal predictor on top of it is the same in every
  training distribution (environment). The abstract links this to causal structure.
- Numbers: none in the abstract.
- For us: needs environments that differ in the spurious part but share the causal part. The
  abstract does not address regression or the number of environments.

**Risks of IRM.** Rosenfeld, Ravikumar, Risteski. "The Risks of Invariant Risk Minimization."
ICLR 2021. URL: https://arxiv.org/abs/2010.05761 (opened: yes, abstract)
- What: theory for classification. In the linear case they give conditions where IRM recovers the
  invariant predictor and, more often, where it does not. In the nonlinear case IRM "can fail
  catastrophically unless the test data are sufficiently similar to the training distribution".
- They conclude that IRM and its alternatives do not fundamentally improve over ERM in that setting.
- For us: a warning that an IRM penalty on a nonlinear GNN has no guarantee. (From memory, not
  checked on the page: the linear result needs more environments than spurious dimensions.)

**V-REx.** Krueger, Caballero, Jacobsen, Zhang, Binas, Zhang, Le Priol, Courville.
"Out-of-Distribution Generalization via Risk Extrapolation (REx)." ICML 2021 (venue from memory).
URL: https://arxiv.org/abs/2003.00688 (opened: yes, abstract)
- What: penalize the variance of the training risks across domains (V-REx). Assumes that the
  variation between training domains is representative of the (larger) variation at test time.
- For us: the penalty is trivial to add (variance of per-cohort losses). It acts on per-cohort
  RISK, not on the per-cohort mean signed residual; a variant for our case is given in Part C.

**GroupDRO.** Sagawa, Koh, Hashimoto, Liang. "Distributionally Robust Neural Networks for Group
Shifts: On the Importance of Regularization for Worst-Case Generalization." ICLR 2020 (venue from
memory). URL: https://arxiv.org/abs/1911.08731 (opened: yes, abstract)
- What: minimize the worst-group training loss. Key finding: in over-parameterized networks naive
  group DRO does not help, because the training loss is driven to zero in every group. With a
  strong L2 penalty or early stopping they report 10-40 percentage points higher worst-group
  accuracy on one NLI task and two image tasks (classification).
- For us: this point transfers directly. With 180,335 CpGs and about 4,900 rows, every cohort's
  training residual can be made close to zero, so any penalty computed on TRAINING residuals
  (GroupDRO, V-REx, IRM, anchor) is nearly empty unless the model is strongly regularized or the
  penalty is computed on held-out (cross-fitted) predictions.

**CORAL / Deep CORAL.** Sun, Saenko. "Deep CORAL: Correlation Alignment for Deep Domain
Adaptation." arXiv 2016. URL: https://arxiv.org/abs/1607.01719 (opened: yes, abstract)
- What: align second-order statistics (covariances) of source and target activations. Unsupervised
  domain adaptation: it needs unlabeled target data.
- For us: aligning feature distributions across cohorts assumes that the label (age) distribution
  is the same in each cohort. It is not (see Zhao et al. below).

**DANN.** Ganin, Ustinova, Ajakan, Germain, Larochelle, Laviolette, Marchand, Lempitsky.
"Domain-Adversarial Training of Neural Networks." JMLR 17, 2016.
URL: https://arxiv.org/abs/1505.07818 (opened: yes, abstract)
- What: a gradient-reversal layer trains features that a domain classifier cannot separate.
  Needs unlabeled target data in the original (adaptation) form.
- For us: same label-shift problem as CORAL. With 35 cohorts the domain classifier has 35 classes
  and about 140 rows per class; the adversary is hard to train stably.

**Limits of invariant representations.** Zhao, Tachet des Combes, Zhang, Gordon. "On Learning
Invariant Representation for Domain Adaptation." ICML 2019 (venue from search snippet).
URL: https://arxiv.org/abs/1901.09453 (opened: yes, abstract)
- What: an information-theoretic lower bound. When the marginal label distributions differ between
  source and target there is "a fundamental tradeoff between learning invariant representations
  and achieving small joint error" on both domains.
- For us: this is the formal version of the known danger in question (3). Cohorts have different
  age distributions, so forcing cohort-invariant features (CORAL, DANN, per-cohort centering of
  age-related features) must remove part of the age signal.

**Fishr.** Rame, Dancette, Cord. "Fishr: Invariant Gradient Variances for Out-of-Distribution
Generalization." ICML 2022. URL: https://arxiv.org/abs/2109.02934 (opened: yes, abstract)
- What: match the per-domain variances of the loss gradients across training domains. The abstract
  claims state of the art on DomainBed and consistently better than ERM (image classification).
- For us: no regression evidence was found in this session. Cost: per-sample gradients of the
  readout layer.

**Anchor regression.** Rothenhaeusler, Meinshausen, Buehlmann, Peters. "Anchor regression:
heterogeneous data meets causality." JRSS-B 2021 (venue from memory).
URL: https://arxiv.org/abs/1801.06229 and https://ar5iv.labs.arxiv.org/html/1801.06229
(opened: yes, abstract and first part of the full text)
- What: a modified least-squares loss for REGRESSION:
  b(gamma) = argmin E[((I - P_A)(Y - X b))^2] + gamma * E[(P_A (Y - X b))^2],
  where P_A projects on the anchor variables A (exogenous variables such as batch / data-set
  indicators; discrete anchors are dummy coded). gamma = 0 is "partialling out" the anchors,
  gamma = 1 is OLS, gamma -> infinity is 2SLS / IV.
- Guarantee: predictive robustness against a class of shifts, proved for LINEAR models. With
  cohort dummies as anchors, P_A(residual) is the per-cohort mean residual, so the penalty is
  exactly "squared per-cohort mean residual".
- Real data: a GTEx example (53 tissues, 714 donors, n = 11,688, d = 12,948 genes; 13 tissues
  with more than 300 samples are analysed). The numeric result was beyond the part read.
- For us: the best theoretical match in this list (regression, additive shifts, dozens of
  environments). Note the direction: the within-cohort (fixed-effects) estimator is gamma = 0,
  the opposite end from the robust choice gamma > 1.

**DRIG.** Shen, Buehlmann, Taeb. "Causality-oriented robustness: exploiting general noise
interventions." arXiv 2023 (v2 2025). URL: https://arxiv.org/abs/2307.10299 (opened: yes, abstract)
- What: "Distributional Robustness via Invariant Gradients". Generalizes anchor regression
  (which is a special case) to more general interventions; linear theory, finite-sample results;
  validated on simulations, a single-cell data set and an intensive-care data set.
- For us: a second linear, regression-type method with many environments. Still linear theory.

**DomainBed.** Gulrajani, Lopez-Paz. "In Search of Lost Domain Generalization." ICLR 2021 (venue
from memory). URL: https://arxiv.org/abs/2007.01434 (opened: yes, abstract)
- What: a testbed with seven multi-domain data sets, nine baseline algorithms and three model
  selection criteria (image classification).
- Finding: "when carefully implemented, empirical risk minimization shows state-of-the-art
  performance across all datasets". A domain-generalization method without a model-selection
  rule is incomplete.
- For us: the comparison must use one fixed selection rule (inner leave-study-out) for every arm.

**WILDS.** Koh, Sagawa, Marklund, Xie, Zhang, Balsubramani, Hu, Yasunaga, Phillips, Gao, Lee,
David, Stavness, Guo, Earnshaw, Haque, Beery, Leskovec, Kundaje, Pierson, Levine, Finn, Liang.
"WILDS: A Benchmark of in-the-Wild Distribution Shifts." ICML 2021 (venue from memory).
URL: https://arxiv.org/abs/2012.07421 and https://ar5iv.labs.arxiv.org/html/2012.07421
(opened: yes, abstract and first part of the full text)
- What: 10 data sets with real shifts. The paper states: "models trained with CORAL, IRM, and
  Group DRO generally fail to improve over models trained with ERM" (CivilComments is the
  exception).
- Regression case: PovertyMap-wilds (asset wealth index from satellite images; train and test
  countries are disjoint). Metric: Pearson r, worst of urban / rural, out-of-distribution:
  ERM 0.45 (0.06), CORAL 0.44 (0.06), IRM 0.43 (0.07), Group DRO 0.39 (0.06). In-distribution
  ERM: 0.60 (0.06). The number of countries (23; about 13 for training per fold) comes from
  search snippets of later papers, not from the part of the paper that was read.
- For us: the closest public analogue (regression, dozens of domains, whole domains held out).
  None of the three invariance methods beat ERM there.

**TableShift.** Gardner, Popovic, Schmidt. "Benchmarking Distribution Shift in Tabular Data with
TableShift." NeurIPS 2023 Datasets and Benchmarks. URL: https://arxiv.org/abs/2312.07577
(opened: yes, abstract)
- What: 15 binary classification tasks on tabular data. Findings: a linear trend between
  in-distribution and out-of-distribution accuracy; robustness / domain-generalization methods
  can shrink the gap but at the cost of in-distribution accuracy; the size of the gap is strongly
  related to shift in the LABEL distribution.
- For us: tabular evidence that "better in-distribution model" is the reliable route, and that
  label shift (here: age distribution per cohort) is a main driver of the gap.

**Wild-Tab.** Kolesnikov. "Wild-Tab: A Benchmark For Out-Of-Distribution Generalization In Tabular
Regression." arXiv 2023. URL: https://arxiv.org/abs/2312.01792 (opened: yes, abstract)
- What: three industrial tabular REGRESSION data sets, 10 OOD methods. The abstract states that
  ERM, "despite its simplicity, delivers robust performance across all evaluations", rivaling
  the other methods.
- For us: direct regression evidence that ERM is hard to beat on tabular data.

**C-Mixup.** Yao, Wang, Zhang, Zou, Finn. "C-Mixup: Improving Generalization in Regression."
NeurIPS 2022. URL: https://arxiv.org/abs/2210.05775 (opened: yes, abstract)
- What: mixup for regression where pairs are sampled with probability that grows with LABEL
  similarity. The abstract reports average improvements of 6.56% (in-distribution), 4.76% (task
  generalization) and 5.82% (out-of-distribution robustness) over the best prior approach.
- For us: one of the few methods with stated regression OOD gains. It is an augmentation, not a
  graph mechanism: mixing two samples of similar age from DIFFERENT cohorts makes a synthetic
  cohort offset. It would help an MLP as much as a GNN.

### A2. Graph out-of-distribution learning

**EERM.** Wu (Qitian), Zhang, Yan, Wipf. "Handling Distribution Shifts on Graphs: An Invariance
Perspective." ICLR 2022. URL: https://arxiv.org/abs/2202.02466 (opened: yes, abstract)
- What: adversarial "context explorers" (graph-structure editors) create virtual environments;
  the GNN minimizes the mean and variance of risks across them. Designed for NODE-level tasks
  where only one environment (one big graph) is observed.
- For us: our setting is the reverse (fixed topology, many labelled environments). Editing the
  structure does not create the shift we face (feature offsets). Weak fit.

**DIR.** Wu (Ying-Xin), Wang, Zhang, He, Chua. "Discovering Invariant Rationales for Graph Neural
Networks." ICLR 2022. URL: https://arxiv.org/abs/2201.12872 (opened: yes, abstract)
- What: find a subgraph ("rationale") whose relation to the label is stable under interventions
  on the rest of the graph. Graph CLASSIFICATION.
- For us: assumes the shift is in which subgraph is present. All our samples share one topology;
  the shift is in node features. Weak fit.

**GIL.** Li (Haoyang), Zhang (Ziwei), Wang (Xin), Zhu (Wenwu). "Learning Invariant Graph
Representations for Out-of-Distribution Generalization." NeurIPS 2022.
URL: https://neurips.cc/virtual/2022/poster/55398 (opened: yes, abstract page)
- What: a subgraph generator finds invariant subgraphs; the complement is used to INFER latent
  environment labels; an invariance module then trains across the inferred environments.
  Graph classification.
- For us: we already have environment labels (cohorts). Same topology issue as DIR.

**CIGA.** Chen, Zhang, Bian, Yang, Ma, Xie, Liu, Han, Cheng. "Learning Causally Invariant
Representations for Out-of-Distribution Generalization on Graphs." NeurIPS 2022.
URL: https://arxiv.org/abs/2202.05441 (opened: yes, abstract)
- What: an information-theoretic objective extracts the subgraph that keeps the invariant
  "intra-class" information. 16 synthetic and real data sets including DrugOOD. The objective is
  built around classes (contrast within a class).
- For us: classification-oriented and subgraph-oriented. Weak fit.

**GOOD.** Gui, Li, Wang, Ji. "GOOD: A Graph Out-of-Distribution Benchmark." NeurIPS 2022 Datasets
and Benchmarks (venue from memory). URL: https://arxiv.org/abs/2206.08452 and
https://ar5iv.labs.arxiv.org/html/2206.08452 (opened: yes, abstract and first part of full text)
- What: 11 data sets, 17 domain selections, 51 splits (covariate shift, concept shift, no shift),
  10 baselines (ERM, IRM, VREx, GroupDRO, DANN, Deep Coral, Mixup, DIR, EERM, SRGNN), 10 runs.
- Conclusion: "Most OOD algorithms have comparable performances with ERM". VREx is best on 7 of
  34 OOD splits and GroupDRO on 8 of 34; gains are modest; a method can help on covariate shift
  and not on concept shift, or the reverse.
- Graph-level REGRESSION: GOOD-ZINC only (molecule property, MAE, lower is better). OOD test MAE:
  scaffold/covariate ERM 0.1995 vs best 0.1934 (GroupDRO); scaffold/concept ERM 0.1306 vs 0.1256
  (DANN); size/covariate ERM 0.2427 vs 0.2384 (VREx); size/concept ERM 0.1403 vs 0.1339 (DANN).
- For us: on the one graph-regression task the best method differs per split and the gain is
  about 2-5% of the MAE. No method is a reliable win.

**GraphNorm.** Cai, Luo, Xu, He, Liu, Wang. "GraphNorm: A Principled Approach to Accelerating
Graph Neural Network Training." ICML 2021. URL: https://arxiv.org/abs/2009.03294
(opened: yes, abstract)
- What: normalization for GNNs in the style of InstanceNorm. They show that the fixed mean-shift
  of InstanceNorm degrades expressiveness on highly regular graphs and replace it with a
  LEARNABLE shift.
- For us: a published precedent for our own diagnostic. Subtracting the co-methylation neighbour
  mean destroyed signal (3.71 -> 5.66) because the shared component carries age information; a
  learnable amount of subtraction (starting at zero) is the principled form.

### A3. Test-time / transductive adaptation without labels

**Batch-norm adaptation.** Schneider, Rusak, Eck, Bringmann, Brendel, Bethge. "Improving robustness
against common corruptions by covariate shift adaptation." NeurIPS 2020.
URL: https://arxiv.org/abs/2006.16971 (opened: yes, abstract)
- What: replace the batch-norm statistics from training with statistics of the unlabeled shifted
  test images. ImageNet-C (classification): ResNet-50 62.2% mCE with adaptation vs 76.7% without.

**Prediction-time batch norm.** Nado, Padhy, Sculley, D'Amour, Lakshminarayanan, Snoek. "Evaluating
Prediction-Time Batch Normalization for Robustness under Covariate Shift." arXiv 2020.
URL: https://arxiv.org/abs/2006.10963 (opened: yes, abstract)
- What: same idea. The abstract reports limits: mixed results with pre-training, and it "does not
  seem to perform as well under more natural types of dataset shift".

**TENT.** Wang, Shelhamer, Liu, Olshausen, Darrell. "Tent: Fully Test-time Adaptation by Entropy
Minimization." ICLR 2021. URL: https://arxiv.org/abs/2006.10726 (opened: yes, abstract)
- What: at test time re-estimate normalization statistics and update the channel-wise affine
  parameters by minimizing the entropy of the predictions.
- For us: the objective needs a predicted class distribution. A scalar regression output has no
  entropy, so TENT does not apply as it is (see SSA below).

**SSA.** Adachi, Yamaguchi, Kumagai, Hamagami. "Test-time Adaptation for Regression by Subspace
Alignment." ICLR 2025. URL: https://arxiv.org/abs/2410.03263 (opened: yes, abstract)
- What: states that existing test-time adaptation methods are designed for classification and that
  naive feature alignment is ineffective or worse for regression, because regression features lie
  in a small subspace. SSA aligns test features to training features only inside the subspace
  that matters for the output. Evaluated on image and tabular regression (per search snippet:
  UTKFace, Biwi Kinect, California Housing).
- For us: confirms that regression test-time adaptation is an open, recent area. SSA aligns the
  feature distribution, so it still assumes the label distribution of the test domain is similar.

**ARM.** Zhang, Marklund, Dhawan, Gupta, Levine, Finn. "Adaptive Risk Minimization: Learning to
Adapt to Domain Shift." NeurIPS 2021. URL: https://arxiv.org/abs/2007.02931 and
https://ar5iv.labs.arxiv.org/html/2007.02931 (opened: yes, abstract and full text)
- What: meta-train so that the model adapts with an unlabeled batch from ONE domain. Variants:
  ARM-CML (a context network averages a per-sample embedding over the batch and feeds it to the
  predictor), ARM-BN (batch-norm statistics from the batch, with training batches drawn from a
  single domain), ARM-LL (gradient step on a learned loss).
- Numbers: the abstract reports 1-4% test accuracy gains on image classification shift problems.
  On WILDS (their Table 2): PovertyMap worst-case Pearson r ERM 0.45 vs ARM-BN 0.49 (inside the
  error bars; the paper says no method beats ERM by a significant margin on FMoW or PovertyMap);
  FMoW worst-case accuracy ERM 32.3 vs ARM-BN 24.6; Camelyon17 accuracy ERM 70.3 vs ARM-BN 87.2.
- For us: ARM-CML is exactly a "cohort virtual node": a learned set-function of the cohort's
  unlabeled samples fed back to every sample. Evidence on the one regression task is null.

### A4. Batch-effect handling for DNA methylation arrays

**ComBat.** Johnson, Li, Rabinovic. "Adjusting batch effects in microarray expression data using
empirical Bayes methods." Biostatistics 8(1):118-127, 2007.
URL: https://www.bu.edu/jlab/wp-assets/ComBat/Abstract.html (opened: yes, authors' abstract page)
- What: parametric and non-parametric empirical Bayes estimates of a per-batch, per-feature
  location and scale shift; robust for small batches (earlier methods needed more than 25
  samples per batch).
- Assumption: batch labels are known, and biological differences between batches are either
  absent or given as covariates.

**ComBat with a reference batch / mean-only.** Zhang, Jenkins, Manimaran, Johnson. "Alternative
empirical Bayes models for adjusting for batch effects in genomic studies." BMC Bioinformatics
19:262, 2018. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6044013 (opened: yes)
- What: (a) mean-only ComBat; (b) reference-batch ComBat, which maps every other batch onto a
  fixed training batch, so a predictor trained on the reference stays valid. In an EGFR signature
  example standard ComBat kept 40% of the signature genes across two test sets; the reference
  version kept 100%.
- For us: this is the standard "adapt the test cohort to the training data without labels"
  recipe. It needs a set of samples from the test batch, and it has no age covariate at test
  time, so it shifts the test cohort's mean to the reference mean for EVERY CpG, including the
  age CpGs. That is the label-shift danger in its plainest form.

**False signal from ComBat.** Nygaard, Roedland, Hovig. "Methods that remove batch effects while
retaining group differences may lead to exaggerated confidence in downstream analyses."
Biostatistics 17(1):29-39, 2016. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4679072
(opened: yes)
- What: with an unbalanced group-by-batch design, batch adjustment with the group as a covariate
  inflates group differences (F statistics inflated by a factor that depends on the imbalance).
  A re-analysis found 2,011 genes at 5% FDR with ComBat vs 11 with batch as a blocking factor.

**Zindler, Frieling, Neyazi, Bleich, Friedel.** "Simulating ComBat: how batch correction can lead
to the systematic introduction of false positive results in DNA methylation microarray studies."
BMC Bioinformatics 21:271, 2020. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC7328269
(opened: yes)
- What: simulated 450K / EPIC data with no true signal. Unbalanced design: 109,097 FDR-significant
  CpGs after ComBat; balanced design: about 3,160.
- For us (both papers): if we run ComBat on training cohorts with age as a covariate, the
  corrected matrix carries age information injected by the correction. This is label leakage
  inside the training fold and cannot be reproduced for a test cohort without its labels.

**Functional normalization.** Fortin, Labbe, Lemire, Zanke, Hudson, Fertig, Greenwood, Hansen.
"Functional normalization of 450k methylation array data improves replication in large cancer
studies." Genome Biology 15:503, 2014. URL: https://pmc.ncbi.nlm.nih.gov/articles/4283580/
(opened: yes)
- What: quantile normalization that removes only the variation explained by the first m = 2
  principal components of 42 summaries of the 848 control probes (613 negative controls, 186
  normalization probes, 49 others). Unsupervised; applied after noob.
- Needs: the control-probe and out-of-band intensities from the raw IDAT files, and a set of
  samples to fit. NOT computable from deposited beta-value matrices.
- For us: two facts matter. (1) The method is not available on our data as it stands. (2) Two
  principal components were enough: technical variation is LOW RANK.

**noob.** Triche, Weisenberger, Van Den Berg, Laird, Siegmund. "Low-level processing of Illumina
Infinium DNA Methylation BeadArrays." Nucleic Acids Research 41(7):e90, 2013.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC3627582/ (opened: yes)
- What: normal-exponential background correction using out-of-band Infinium I intensities, then
  dye-bias equalization against a reference array. Needs raw intensities (IDAT).

**BMIQ.** Teschendorff, Marabita, Lechner, Bartlett, Tegner, Gomez-Cabrero, Beck. "A beta-mixture
quantile normalization method for correcting probe design bias in Illumina Infinium 450 k DNA
methylation data." Bioinformatics 29(2):189-196, 2013.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC3546795/ (opened: yes)
- What: per-sample (intra-array) method that maps the type II probe beta distribution onto the
  type I distribution with a three-state beta mixture. Works on beta values.
- For us: one of the few methods that can run on deposited beta matrices, sample by sample, with
  no test-cohort statistics. It needs the probe design type (Illumina manifest: a small public
  annotation file, not part of our current matrix).

**RUVm.** Maksimovic, Gagnon-Bartsch, Speed, Oshlack. "Removing unwanted variation in a
differential methylation analysis of Illumina HumanMethylation450 array data." Nucleic Acids
Research 43(16):e106, 2015. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4652745 (opened: yes)
- What: two stages. Stage 1: RUV-inverse with the 613 Illumina negative control probes. Stage 2:
  the CpGs least associated with the factor of interest become "empirical control probes" and
  RUV-inverse is run again.
- Scope: it adjusts a DIFFERENTIAL METHYLATION analysis. The paper does not present a corrected
  data matrix for prediction or clustering.
- For us: the Illumina negative controls are not in a beta matrix. The stage-2 idea (controls
  chosen from the data as probes unrelated to the factor of interest) IS available to us: probes
  with no within-cohort age association can serve as internal references.

**GMQN.** Xiong, Li, Ma, Li, Bao. "GMQN: A Reference-Based Method for Correcting Batch Effects and
Probe Bias in HumanMethylation BeadChip." Frontiers in Genetics 12:810985, 2022.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8777061 (opened: yes)
- What: maps each array's Infinium I signal distribution to a fixed reference (a two-state
  Gaussian mixture fitted on GSE105018, 1,658 whole-blood samples), then BMIQ or SWAN for type II.
  Made for public data without control probes. Needs methylated / unmethylated SIGNAL
  intensities; beta values alone are not enough.
- Evaluation: replicate variance, case-control consistency, number of age-correlated sites. No
  epigenetic clock evaluation.

**Horvath 2013.** Horvath. "DNA methylation age of human tissues and cell types." Genome Biology
14:R115, 2013. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC4015143/ (opened: yes, main text)
- What: 82 data sets, 7,844 non-cancer samples; 39 data sets for training; test-set median error
  3.6 years, age correlation 0.96. The main text refers to Additional file 2 for normalization.
  (From memory and from McEwen et al. below: the clock software applies a modified BMIQ that maps
  every sample to a fixed "gold standard" profile. Not verified on the page read.)
- For us: the classic multi-tissue clock already used per-sample, reference-based normalization.

**McEwen et al. 2018.** McEwen, Jones, Lin, Edgar, Husquin, MacIsaac, et al. "Systematic evaluation
of DNA methylation age estimation with common preprocessing methods and the Infinium
MethylationEPIC BeadChip array." Clinical Epigenetics 10:123, 2018. (Full author list not checked.)
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6192219 (opened: yes)
- What: 172 monocyte samples run on both 450K and EPIC; raw, GenomeStudio, quantile and noob
  preprocessing; Horvath and Hannum clocks.
- Numbers: 450K vs EPIC DNAm age r = 0.91-0.96, median absolute difference 1.44-3.10 years.
  Between preprocessing methods the "age acceleration difference" differs by 0.68-5.55 years
  (median absolute difference), while the "age acceleration residual" differs by only 0.52-1.23
  years. Technical replicates (12 EPIC pairs): 2.17-3.14 years median difference.
- For us: the direct evidence for question (4). Preprocessing and platform mostly add a
  SYSTEMATIC OFFSET per data set (several years) and change the within-data-set ranking little.
  That is the cohort-level intercept error that our cohort-mean MAE punishes.

**Merzbacher et al. 2023.** Merzbacher, Ryan, Goldsborough, et al. "Integration of datasets for
individual prediction of DNA methylation-based biomarkers." Genome Biology 24:278, 2023.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10696831/ (opened: yes)
- What: two cohorts (n = 387 and n = 498, both about age 79, 450K), 16 normalization methods,
  each cohort normalized alone or jointly; BMI score and the Horvath clock.
- Finding: within-array methods (SWAN, noob, PBC, BMIQ) give identical individual predictions
  whether cohorts are processed separately or together (they process one sample at a time);
  between-array methods change individual predictions. Age correlations were 0.004-0.15 because
  the age range is narrow, so this study says little about clock accuracy.

**Welsh et al. 2023.** Welsh, Batalha, Li, Mpye, Souza-Pinto, Naslavsky, Parra. "A systematic
evaluation of normalization methods and probe replicability using Infinium EPIC methylation
data." Clinical Epigenetics 15:41, 2023. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10008016/
(opened: yes)
- What: 16 technical replicate pairs on EPIC. Median absolute beta difference: raw 0.01627, best
  (SeSAMe with masking) 0.00815. Share of probes with ICC > 0.50: 45.18% raw, 61.35% best.
  Quantile-based methods did worst on replicates. No clock evaluation.
- For us: many single probes are unreliable; replicate noise is a separate problem from the
  cohort offset.

**Higgins-Chen et al. 2022.** Higgins-Chen, Thrush, Wang, et al., Levine. "A computational
solution for bolstering reliability of epigenetic clocks: implications for clinical trials and
longitudinal tracking." Nature Aging 2:644-661, 2022.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9586209 (opened: yes)
- What: clocks trained on principal components of CpGs (PCA, then elastic net on the components).
  Replicate deviations: up to 9 years for six CpG clocks (medians 0.9-2.4 years); PC clocks agree
  within 1.5 years for most replicates (medians 0.3-0.8 years).
- Stated limit: "PC clocks remain vulnerable to batch effects that influence many CpGs
  systematically".
- For us: pooling many CpGs removes per-probe noise but NOT the cohort offset. A GNN that averages
  over neighbours buys the first benefit only; ElasticNet over 460 CpGs already has it.

**ComputAgeBench.** Kriukov, Efimov, Kuzmina, Dudkovskaia, Khrameeva, Dylov. "ComputAgeBench:
Epigenetic Aging Clocks Benchmark." bioRxiv 2024 (a KDD 2025 version is listed in search results).
URL: https://www.biorxiv.org/content/10.1101/2024.06.06.597715v2.full (opened: yes, first part)
- What: 66 benchmark data sets, plus 46 healthy-control data sets with 7,419 profiles for
  training; 27K, 450K and 850K arrays.
- Preprocessing: "we did not perform any post-processing, inter-dataset normalization, or batch
  effect correction". Values were only converted to the 0-1 beta scale.
- For us: our input matrix is "as deposited": each cohort carries its own lab pipeline. Raw
  intensities and control probes are not part of it.

**MAPLE (not opened).** "A robust computational framework for methylation age and disease-risk
prediction based on pairwise learning." Nature Computational Science 2025.
URL: https://www.nature.com/articles/s43588-025-00939-x (opened: NO; the page redirected to a
login). From search snippets only: pairwise comparison of methylation profiles to reduce batch
effects; a secondary summary quotes a mean MAE of 1.6 years. Unverified; do not cite numbers.

### A5. Mixed-effects deep models and multi-study learning

**LMMNN.** Simchoni, Rosset. "Using Random Effects to Account for High-Cardinality Categorical
Features and Repeated Measures in Deep Neural Networks." NeurIPS 2021.
URL: https://neurips.cc/virtual/2021/poster/28784 (opened: yes, abstract page)
Follow-up: Simchoni, Rosset. "Integrating Random Effects in Deep Neural Networks." arXiv 2022
(JMLR 2023, venue from memory). URL: https://ar5iv.labs.arxiv.org/html/2206.03314 (opened: yes)
- What: the network f(x) is the fixed part; the cluster effect is a random effect; training uses
  the linear-mixed-model negative log-likelihood. Regression setting.
- Seen clusters: prediction = f(x) + BLUP of the cluster effect (the cluster's mean residual,
  shrunk according to cluster size).
- UNSEEN clusters: for levels not seen in training the paper says "it is customary to use y's
  marginal distribution", i.e. predict with the fixed part only.
- Numbers (simulation, test MSE): single categorical feature LMMNN 1.24 vs one-hot 1.70 vs lme4
  3.22. These are for clusters seen in training.
- For us: the gain reported comes from the BLUP for known clusters. Under leave-study-out there
  is no BLUP. The only possible benefit is a different fixed-part estimate.

**MeNets.** Xiong, Kim, Singh. "Mixed Effects Neural Networks (MeNets) With Applications to Gaze
Estimation." CVPR 2019. URL: https://openaccess.thecvf.com/content_CVPR_2019/html/
Xiong_Mixed_Effects_Neural_Networks_MeNets_With_Applications_to_Gaze_Estimation_CVPR_2019_paper.html
(opened: NO, HTTP 403; details from search snippet only)
- What (snippet): person-specific random effects in a deep gaze regressor; data sets with tens of
  users and hundreds of repeated images per user. Handling of unseen persons: not verified.

**ARMED.** Nguyen, Treacher, Montillo. "Adversarially-Regularized Mixed Effects Deep Learning
(ARMED) Models Improve Interpretability, Performance, and Generalization on Clustered (non-iid)
Data." IEEE TPAMI 45(7):8081-8093, 2023. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10644386
(opened: yes)
- What: (1) fixed-effects network with an adversary that predicts the cluster (features become
  cluster-invariant); (2) Bayesian random-effects subnetwork; (3) a "Z-predictor" that infers,
  for a sample from an UNSEEN cluster, a soft mixture of seen clusters whose random effects are
  then applied.
- Numbers (unseen clusters, all CLASSIFICATION): MCI conversion, 34 held-out sites: AUROC 0.837
  vs 0.811 (LMMNN) vs 0.806 (conventional network). AD vs control from MRI, 51 held-out sites:
  0.645 vs 0.652 (domain-adversarial CNN, best) vs 0.603 (conventional). Cell images, 11 held-out
  batches: 0.789 vs 0.773.
- For us: the only mixed-effects paper found that reports unseen-cluster results. The gains are
  2-9% relative, classification only, and one of three tasks is won by plain domain-adversarial
  training. The adversarial part carries the label-shift risk discussed above.

**Multi-study ensembles.** Ramchandran, Patil, Parmigiani. "Tree-Weighting for Multi-Study Ensemble
Learners." Pacific Symposium on Biocomputing 25:451-462, 2020.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6980320 (opened: yes). It builds on Patil,
Parmigiani, "Training replicable predictors in multiple studies", PNAS 2018 (opened: NO).
- What: train one learner per study and combine them with stacking weights that reward
  cross-study performance, versus "merging" (pool all studies, one learner).
- Finding: weighted ensembles beat merging in their simulations; UNWEIGHTED ensembles were
  consistently worse than merging; the advantage shrinks as heterogeneity of the feature effects
  grows.
- For us: pooled ElasticNet is "merging". With about 140 rows per cohort and 180k CpGs, per-cohort
  learners would be very weak. Not a graph mechanism.

---------------------------------------------------------------------------------------------

## Part B. Answers to the questions

### B1. Which invariance / robust-risk methods have evidence for regression with dozens of domains?

Short answer: none has convincing empirical evidence of beating ERM in that setting.
- WILDS PovertyMap (regression, whole countries held out): ERM 0.45, CORAL 0.44, IRM 0.43,
  Group DRO 0.39 (worst urban/rural Pearson r). ARM-BN 0.49, inside the error bars.
- GOOD-ZINC (graph-level regression): best method differs per split; gain 2-5% of the MAE.
- Wild-Tab (tabular regression, 3 data sets, 10 methods): ERM is competitive throughout.
- DomainBed (classification): ERM is state of the art when tuned with the same rule.
- TableShift (tabular classification): robustness methods trade in-distribution accuracy for a
  smaller gap; the gap tracks label shift.
- Theory for regression exists for anchor regression and DRIG, in LINEAR models with additive
  shifts. This is the closest formal match to a per-cohort additive offset.
- C-Mixup reports about 6% average gains for regression, as an augmentation.

Two structural reasons why training-risk penalties are weak here:
1. Interpolation. With p much larger than n, per-cohort training residuals are near zero, so
   variance-of-risk (V-REx), worst-group (GroupDRO), gradient (IRM, Fishr) and mean-residual
   (anchor) penalties have nothing to act on (Sagawa et al. make this point for GroupDRO).
   The penalty must be computed on held-out-cohort predictions, or the model must be small.
2. Few effective environments. A cohort contributes ONE offset vector. With 35 cohorts there are
   35 observations of "what an offset looks like" in a space of thousands of CpGs.

### B2. Graph OOD methods

- EERM is for node-level tasks with a single observed environment and creates environments by
  editing structure. DIR, GIL and CIGA search for an invariant SUBGRAPH and were evaluated on
  graph classification. All four assume that the shift is in the structure or in which
  substructure appears.
- Our shift is different: one fixed topology, shift in node features (a cohort offset on almost
  every node). None of these methods models that.
- GOOD: "Most OOD algorithms have comparable performances with ERM". Only one regression data set
  (GOOD-ZINC), with small and inconsistent gains.
- Conclusion: there is no published graph-OOD method whose mechanism matches our problem. The
  general risk penalties (V-REx, GroupDRO) are the ones that most often tie or slightly beat ERM
  in GOOD, and they are not graph-specific.

### B3. Test-time / transductive adaptation

- What exists: batch-norm statistics from the test domain (Schneider; Nado), TENT (entropy; needs
  class probabilities), ARM (meta-learned adaptation; the context variant is a set function of
  the test batch), SSA (regression; subspace feature alignment), reference-batch ComBat.
- What they assume: the test batch comes from one domain (true for a cohort) and its LABEL
  distribution resembles training. The second assumption fails for us: one cohort can be
  newborns, another people aged 60-90.
- The danger, concretely: centering a test cohort removes (cohort mean age - training mean age)
  times the age slope from every age CpG. For a cohort 30 years away from the training mean this
  is a 30-year error before any model is applied. Zhao et al. give the formal trade-off;
  TableShift shows the gap tracks label shift; Nygaard and Zindler show the mirror problem in
  genomics (adjusting with the label as a covariate injects label information).
- The only safe form: estimate the cohort's technical offset from features that do NOT carry
  age (reference / control probes), and apply the correction to the age CpGs through a mapping
  learned on training cohorts. This is the RUV / functional-normalization logic.
- Regression evidence for learned adaptation is null so far (ARM on PovertyMap: 0.49 vs 0.45,
  not significant).
- Protocol note: any method that uses the unlabeled test cohort is TRANSDUCTIVE. It must be
  declared, and ElasticNet must be given the same information (for example ElasticNet on inputs
  corrected by the same offset estimate), otherwise the comparison is not like for like.

### B4. Batch-effect handling for methylation arrays

- Methods that need raw IDAT / control probes: noob, functional normalization, RUVm stage 1,
  GMQN (signal intensities). Not available for a beta matrix "as deposited" (ComputAgeBench
  states that no inter-data-set normalization was done). Using them needs new downloads.
- Methods that run on beta values per sample: BMIQ (needs probe type), per-sample quantile
  normalization to a fixed training reference. These are inductive: no test-cohort statistics.
- Methods that need the cohort: ComBat (also reference-batch and mean-only variants). They carry
  the label-shift danger above, and with age as a covariate they leak labels.
- Effect on clocks: McEwen et al. found that platform and preprocessing leave the correlation
  with age almost unchanged but add a systematic offset (0.68-5.55 years median difference
  between methods for the raw age difference; 0.52-1.23 years for the within-data-set residual).
  Higgins-Chen et al. state that PC clocks reduce replicate noise yet stay vulnerable to batch
  effects that move many CpGs together.
- Not found: a peer-reviewed head-to-head study of normalization methods measured by clock error
  on held-out cohorts. This gap should be stated if the report makes a claim about it.
- Functional normalization uses m = 2 control-probe components: technical variation is low rank.
  This matters for the graph question: a low-rank offset is captured by a few global factors,
  which an MLP or ElasticNet can use without any edge.

### B5. Mixed-effects and within-cluster estimators

- LMMNN: gains come from the BLUP for clusters seen in training. For unseen clusters the paper
  uses the fixed part only.
- ARMED: 2-9% relative gains on unseen clusters, classification only; it needs an adversary and
  a classifier that maps a new sample to a mixture of seen clusters.
- Within-cluster (fixed-effects) estimator: it equals anchor regression at gamma = 0. It removes
  between-cohort information from the fit. Anchor-regression theory says robustness to larger
  anchor shifts comes from gamma > 1, the opposite direction. The within estimator gives a slope
  that is not confounded by cohort offsets, but an unseen cohort still arrives with its own
  unknown intercept, and the estimator throws away the between-cohort age contrast (which is
  most of the age variance when cohorts have narrow age ranges).
- Conclusion: a random study intercept in the loss changes the weighting of the fit; it gives no
  mechanism to predict the intercept of a new cohort. Expected benefit for unseen cohorts: small.

### B6. Per-method summary for our setting

Evidence scale: "none", "weak" (some positive results, not in our regime), "moderate".

| Method | Needs | Evidence for us | Build into message passing |
|---|---|---|---|
| IRM | invariant causal part; many envs | none (WILDS regr. 0.43 vs 0.45) | penalty on readout |
| V-REx | train shifts span test shifts | weak (GOOD: 7/34 wins) | variance of cohort risks |
| GroupDRO | strong regularization | weak (GOOD 8/34; WILDS regr. worse) | cohort weights |
| CORAL / DANN | same label dist. per domain | none; label-shift risk | align hidden node states |
| Fishr | per-domain gradient stats | none for regression | penalty on readout grads |
| Anchor / DRIG | linear, additive shifts | weak-moderate (theory, linear) | cohort-mean residual |
| C-Mixup | label-similar mixing is valid | weak (reported regr. gains) | mix node features |
| EERM/DIR/GIL/CIGA | shift in structure/subgraph | none (wrong shift type) | not applicable |
| BN adapt / ARM | test label dist. like train | none (regr. null); risk | cohort virtual node |
| TENT | class probabilities | not applicable | not applicable |
| SSA | feature subspace alignment | weak (new; images/tabular) | align readout inputs |
| ComBat (ref.) | cohort samples; no label shift | risk; helps EN equally | preprocessing only |
| BMIQ / qnorm | per sample; probe type (BMIQ) | weak (one exploratory run) | input encoding |
| Control probes | age-free reference features | weak-moderate (RUV logic) | control -> CpG edges |
| LMMNN / ARMED | cluster effect is random | weak (classification only) | random-intercept loss |

How each could be built into message passing (details):
- Per-study centering inside message passing: subtract the cohort mean of each hidden node state
  (domain-specific normalization). Removes age signal when the cohort's age distribution
  differs. Only safe on nodes chosen to be age-free.
- Invariance penalty on per-cohort mean residuals (anchor form): add
  lambda * sum over cohorts of (mean signed residual)^2. Must be computed on predictions for
  cohorts held out from the fit of the main weights, or it is empty under interpolation.
- Cohort virtual node (ARM-CML form): one extra node per cohort that averages a learned
  embedding of every sample in the cohort and sends it back to every node. It must be fed only
  age-free inputs; otherwise it encodes the cohort's mean age, which helps on training cohorts
  (it learns "this cohort is old") in a way that is exactly the label-shift shortcut.
- Messages from label-invariant reference probes: a bipartite set of edges from control CpGs
  (no within-cohort age slope, large between-cohort variance) to the predictive CpGs; the
  message is a learned correction, initialised at zero.

---------------------------------------------------------------------------------------------

## Part C. Idea candidates (honest ratings)

Rating target: "a GNN that beats ElasticNet under leave-study-out, where the graph is shown to
matter". All four ideas are rated LOW for that target. Idea 1 is the strongest of the four.

One general point first. Any correction that can be applied as preprocessing (quantile
normalization, BMIQ, a reference-probe offset) also helps ElasticNet. A GNN can only gain ON
ElasticNet if the correction (a) is learned jointly with the predictor and is nonlinear, or
(b) uses structure that a linear model on the same inputs cannot use. And the graph only
"matters" if a neighbour-specific correction beats a global low-rank one. Functional
normalization needing only two control components suggests that the global correction is
already most of what there is.

### Cheap diagnostics to run BEFORE any of the ideas (development units only, never test)

D1. Oracle intercept ceiling. For each inner development cohort, subtract that cohort's mean
    ElasticNet residual (uses the cohort's labels, so this is a ceiling, not a method). The drop
    in cohort-mean MAE is the most that ANY offset-correction method can gain. If the drop is
    below about 0.2 years, stop: study-offset methods cannot close the gap.
D2. Is the ElasticNet cohort bias predictable without labels? Across the cross-fitted cohorts
    (about 35 points per fold), regress the cohort's mean ElasticNet residual on a few
    control-probe offset components, with leave-cohort-out validation. If out-of-cohort R^2 is
    about zero, no transductive method will work, with or without a graph.
D3. Rank of the offset. Take the matrix (cohort x CpG) of cohort means of age-adjusted CpG values
    on training cohorts. If 2-5 components explain most of it, a global factor model is enough
    and neighbour-specific messages have nothing to add.

### Idea 1. Reference-probe offset propagation (RUV-style messages), with a cohort-level variant

Design.
- Per fold, on training rows only, choose K control CpGs outside the ElasticNet support S:
  (a) within-cohort age slope near zero (fit with cohort means removed, so the screen is not
  driven by cohort mean age), (b) high share of between-cohort variance, (c) matched to the
  CpGs in S by mean beta level and, if the manifest is added, by probe design type.
- Build bipartite edges control -> S from the correlation of age-adjusted, within-cohort-centered
  values (training rows), top-k per S node.
- Message: m_i = sum_j w_ij (x_j - mu_j); corrected input x_i' = x_i - g_i(x_i, m_i), where g_i
  is a small learned function initialised at zero. Then the existing best head (MLP on S with a
  linear skip). At initialisation the model IS the same-input MLP.
- Variant T (transductive): replace (x_j - mu_j) for each sample by its mean over all samples of
  the same cohort (a cohort virtual node that sees only control probes). Uses unlabeled test
  cohort features.
Mechanism versus ElasticNet. ElasticNet can already subtract a linear combination of other
probes. It cannot (i) make the correction depend on the level of x_i (offsets on the beta scale
are compressed near 0 and 1, and type II probes are distorted nonlinearly, as BMIQ models),
or (ii) pool the offset estimate over a cohort.
Controls. Rewired control -> S edges with the same degrees; random probes instead of age-free
probes; no edges; the same-input MLP that receives the top components of the control offsets as
extra inputs (global correction, no graph); ElasticNet trained on inputs corrected by the same
offset estimate (needed for variant T).
Chance: LOW. It would work only if all three hold: D1 shows a large ceiling, D2 shows the bias
is predictable from age-free probes, and D3 shows the offset is NOT low rank (so neighbour-
specific messages beat global factors). The published evidence (functional normalization with
two components) points against the third condition. Outside-S principal components were already
tried without success, which is a nearby negative result.

### Idea 2. Cohort-bias penalty in anchor form, computed on held-out-cohort predictions

Design. Keep the ElasticNet prediction as an offset, cross-fitted leave-cohort-out so that each
training row's offset comes from a model that did not see its cohort. Train the GNN residual
head with loss = Huber + lambda * sum over cohorts in the batch of (mean signed residual)^2,
batches balanced over cohorts. lambda chosen by inner leave-study-out.
Mechanism versus ElasticNet. Targets the cohort intercept error directly (the quantity that
cohort-mean MAE punishes), which a pooled squared-error fit does not single out.
Controls. Same head without the penalty; MLP head with the penalty (to show whether edges
matter); rewired graph; lambda = 0.
Chance: LOW. The cohort-level target has about 35 observations per fold; the closely related
"ElasticNet + cross-fitted residual GCN" chose "no correction" in 13 of 15 fits. The penalty
does not involve the graph, so even a gain would not show that the graph matters.

### Idea 3. Rank / quantile node encoding with a learnable neighbour shift

Design. Node feature = within-sample quantile of the CpG against a fixed training reference
distribution (per probe type if the manifest is added). Normalization layer after each message
passing step: h_i <- h_i - alpha_i * mean of neighbours, alpha_i learned, initialised at zero
(GraphNorm-style learnable shift, but over graph neighbours instead of the whole graph).
Mechanism versus ElasticNet. Ranks are invariant to any monotone per-sample distortion; the
learnable shift lets the model remove the shared offset on some nodes and keep it on others
(our diagnostic showed fixed subtraction destroys age signal).
Controls. ElasticNet and MLP on the same quantile inputs (essential: the encoding helps them
too); rewired neighbours; alpha fixed at 0; alpha fixed at 1.
Chance: LOW for the stated target; MEDIUM for "all models improve a little". The exploratory
3.42 -> 3.11 gain was for ElasticNet itself, so the gap to ElasticNet is not expected to close.
The linear form of the learnable shift is inside ElasticNet's hypothesis class.

### Idea 4. Random study intercept in the loss (mixed-effects GNN)

Design. Train the GNN with the linear-mixed-model negative log-likelihood with one random
intercept per cohort (LMMNN form); predict unseen cohorts with the fixed part only.
Mechanism versus ElasticNet. Changes the weighting between within-cohort and between-cohort
information in the fit.
Controls. Same GNN with squared error; MLP with the same loss; rewired graph.
Chance: LOW. Published gains come from the BLUP for seen clusters; for unseen clusters there is
no intercept estimate. Removing between-cohort information also discards much of the age
contrast when cohorts have narrow age ranges.

### Leakage and fairness checklist for all ideas

- Control-probe screens, reference distributions, edges and ElasticNet offsets: fit on the
  training rows of the fold only; ElasticNet offsets for training rows must be cross-fitted.
- Never use age as a covariate in any batch correction of the training matrix.
- Transductive variants: declare them, define the adaptation unit as the cohort (two studies
  that form one cohort must not be split), report results for small cohorts separately, and
  give ElasticNet the same corrected inputs.
- A cohort virtual node must not receive age-related nodes, or it learns the cohort's mean age.
- Select hyperparameters by inner leave-study-out only; test cohorts are never used for choices.
