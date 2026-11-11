# When do deep or graph models beat ElasticNet for DNA-methylation age prediction?

Literature notes, written 2026-11-10. Reading only: no experiments, no code, no data.

How to read these notes:

- "Opened" means the paper page (PMC, arXiv, bioRxiv, GitHub) was fetched in this session.
- Pages were read through a fetch tool that summarises text. Numbers that sit only in figures
  or supplementary tables could not be read. Those gaps are marked "not verified".
- MAE = mean absolute error, MedAE = median absolute error, both in years. Papers mix the two.
  Every number below is given with its metric, data and split.
- "Within-data-set split" = samples of the same study are in both training and test.
  "Held-out study" = the whole study is unseen. Only the second matches our LSO setting.

---

## Part 1. Sources

### 1.1 AltumAge (de Lima Camillo, Lapierre, Singh; npj Aging 8:4, 2022) - opened

URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9158789/

What they did
- 142 public data sets (the preprint says 143), many human tissues, Illumina 27k and 450k.
- 20,318 CpGs shared by 27k, 450k and EPIC. BMIQ normalisation, then a robust scaler.
- Main split is WITHIN data set: 60% train+validation (n = 8,050), 40% test (n = 5,455).
- Network: 5 hidden layers x 32 units, SeLU, batch norm, Gaussian dropout 0.1, L2 0.0034,
  Adam, 300 epochs, then adversarial regularisation. Grid search over depth, width, etc.
- ElasticNet baseline: glmnet, alpha 0.5, 10-fold lambda, Horvath age transform.

Key numbers (within-data-set test set, MAE / MSE)
- AltumAge, 20,318 CpGs: 2.153 / 29.486
- AltumAge on the 903 ElasticNet-selected CpGs: 2.302 / 30.455
- AltumAge on Horvath's 353 CpGs: 2.425 / 32.732
- ElasticNet (903 CpGs selected): 2.621 / 39.198
- Linear regression on Horvath's 353 CpGs, retrained: 3.011 / 46.867
- Horvath 2013 as published: 3.530 / 71.031

Leave-one-data-set-out (142 models; values as reported in the paper's Table 2 and text;
the fetch did not say whether they are means or medians over data sets)
- AltumAge: MAE 3.194, MSE 63.022
- ElasticNet: MAE 3.204, MSE 67.317 (Wilcoxon p = 0.04 for MAE, p = 0.0018 for MSE)
- Average of the two predictions: MAE 2.934, MSE 58.986 (stated in the text only)

What the authors say made the network competitive
- More CpGs: error falls from 353 to 903 to 20,318 inputs.
- Interactions between CpGs that a linear model cannot use.
- Noise robustness: on 36 technical replicate pairs (GSE55763) the median absolute difference
  between replicates was 1.537 years for AltumAge and 1.719 years for ElasticNet.

What it means for us
- With held-out data sets the network and ElasticNet are almost tied on MAE (3.194 vs 3.204).
  The clear gap (2.15 vs 2.62) exists only when the test samples share studies with training.
- The network on the ElasticNet support beat ElasticNet (2.30 vs 2.62) in the within-data-set
  split. This is the same pattern as our teammate's "MLP on S" diagnostic.
- The plain average of the two gave about 8% lower MAE than either model alone
  (2.934 vs 3.194). This is the best published number for a blend gain under held-out data
  sets. It was obtained when both models were equally good and the data were pan-tissue.
- From the two MSEs and the MSE of the average, the implied correlation between the errors
  of the two models is about 0.81 (my own calculation, see Part 2.3).

### 1.2 Zhang et al., Genome Medicine 11:54, 2019 - opened

"Improved precision of epigenetic clock estimates across tissues and its implication for
biological ageing". URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6708158

What they did
- 14 cohorts, 13,661 samples (13,402 blood, 259 saliva), ages 2 to 104.
- 65 training sets (13 sizes x 5 repeats) built from 1 to 13 whole cohorts. The cohorts that
  were left out are the test sets, so this is a held-out-cohort design.
- ElasticNet and BLUP (ridge-like, all probes). 319,607 probes, or 128,405 after pruning.

Key numbers
- Error falls and correlation rises as training size grows, for both methods.
- Best ElasticNet RMSE on held-out cohorts: 2.04 years (lower than Hannum and Horvath there).
- ElasticNet beats BLUP at small training size; the gap shrinks as the sample grows.
- The largest ElasticNet model keeps 514 probes (training n = 13,566 in the Discussion; the
  Methods give 12,710 and 10,411 for the two Lothian test cohorts).
- The full probe set always beat the pruned set.
- Per-size RMSE values are only in Figure 1 and Figure S2: not verified here.

What it means for us
- Accuracy under held-out cohorts is mainly a function of training sample size and age range.
  The authors name "different batch effects between the training and test dataset" as one
  reason for the remaining error.
- A dense linear model (BLUP) does not beat a sparse one at 5,000 to 13,000 blood samples.
  This is evidence against "use all CpGs with a dense or smooth model" at our sample size.

### 1.3 Bernabeu et al., Genome Medicine 15:12, 2023 - opened

"Refining epigenetic prediction of chronological and biological age".
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9976489

What they did
- 24,674 people: Generation Scotland (18,413) plus 6,261 from ten external cohorts.
- Leave-one-cohort-out over the ten external cohorts.
- EWAS on age gives 99,832 linear and 137,915 quadratic CpG-age associations.
- Pre-select the top 10,000 linear CpGs and top 300 quadratic (CpG squared) terms, then
  ElasticNet (alpha 0.5). Final age model: 2,330 features = 2,274 linear + 56 quadratic.
- A second model on log(age) (1,931 linear + 55 quadratic) replaces the prediction when the
  first model predicts 20 years or younger. Only 2.4% of training samples are 20 or younger.

Key numbers
- Leave-one-cohort-out, pooled: median absolute error 2.3 years.
- Pre-selection effect: all features r 0.93, RMSE 5.25, MAE 3.43; with pre-selection
  r 0.96, RMSE 3.92, MAE 2.32.
- External test GSE55763 (n = 2,711): r 0.96, RMSE 3.04, MedAE 1.74. On the same data:
  Zhang clock 3.8, Hannum 3.53, Horvath 8.11.
- Per-cohort error ranges from about 1.9 to 4.3 years (worst: a saliva cohort).
- The size of the gain from quadratic terms alone and from log(age) alone is in Table S7 and
  supplementary figures: not verified here. The text says only that accounting for
  non-linear relationships "improved" prediction.

What it means for us
- The useful nonlinearity found at n = 24,674 is small and simple: 56 squared terms out of
  2,330 features, plus a log transform for the young. No interactions between CpGs.
- The large gain came from feature pre-selection before ElasticNet (MAE 3.43 to 2.32), not
  from nonlinearity. Our ElasticNet baseline could still improve this way, which would raise
  the bar for the GNN.

### 1.4 DeepMAge (Galkin et al., Aging and Disease 12(5):1252-1262, 2021) - opened

URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8279523

What they did
- Blood only. Training: 4,930 samples from 17 GEO studies. Verification: 1,293 samples from
  15 other studies (independent studies, 27k and 450k arrays).
- 24,538 shared CpGs reduced to 1,000 by gradient-based feature ranking.
- Feed-forward network, 4 hidden layers x 512, ELU, dropout 0.3, L2 0.001, MAE loss.
- Within-study normalisation with the lumi R package.

Key numbers
- DeepMAge: MedAE 2.24 (cross-validation), 2.77 (verification); MAE 3.21 and 3.80.
- An ElasticNet the authors refit ("de novo elastic net"): MedAE 3.23 on verification.
- Horvath 353-CpG clock as reproduced by the authors: MedAE 3.51 on verification.
- Weights and code are not stated as public; the authors report a patent application.

What it means for us
- This is the closest published precedent to our setting: blood only, about 5,000 training
  samples, held-out studies. The network is reported about 14% better in MedAE than the
  refit ElasticNet (2.77 vs 3.23).
- I could not verify how strong that ElasticNet was (which CpG set, which transform).
- The model is a plain MLP on 1,000 CpGs. Nothing in it is graph-based.

### 1.5 MethylNet (Levy et al., BMC Bioinformatics 21:108, 2020) - opened

URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC7076991

- One blood study (GSE87571), 70/20/10 split inside that study, 300k CpGs, VAE pre-training
  then fine-tuning. Test n = 144: R2 0.96, MAE 3.0 years.
- The text says results are "comparably accurate" to Hannum and Horvath. No ElasticNet
  trained on the same data is reported in the text.
- For us: single-study evidence only. It says nothing about held-out studies.

### 1.6 CpGPT (de Lima Camillo et al., bioRxiv 2024.10.24.619766) - opened

URLs: https://www.biorxiv.org/content/10.1101/2024.10.24.619766v1.full
      https://github.com/lcamillo/CpGPT

- Transformer foundation model. Inputs: DNA-language-model sequence embedding of each CpG,
  beta value, genomic position. Pre-trained on more than 100,000 samples from more than
  1,500 GEO data sets.
- Age claim in the preprint: second place in the Biomarkers of Aging Challenge for
  chronological age (see 1.8: MAE 2.55 years on 500 unseen blood samples, a fine-tuned model
  with 337 CpGs and about 1.6 million parameters).
- The preprint text I could read gives no ElasticNet comparison and no held-out-study table
  for age. I found no independent benchmark of CpGPT against ElasticNet.
- Weights: public on Hugging Face (README): CpGPT-2M (about 2.5M parameters, 30 MB) and
  CpGPT-100M (1.1 GB). MIT licence with one restriction: no use in public competitions with
  money prizes. Fine-tuning needs a GPU: 8 GB or more for the small model, 24 GB or more
  for the large one. Fine-tuned weights (including an age model, "age_cot") were listed as
  being updated / to be released.
- Arrays: 27k, 450k, EPIC, EPICv2, MSA. The model takes any CpG through its sequence
  embedding, so a 180k-CpG matrix is usable in principle. The context length per sample is
  not stated on the pages I opened.
- Leakage warning for us: the pre-training corpus is public GEO. Our held-out cohorts are
  public GEO studies, so their beta values were very likely seen in pre-training, and a
  released age model was probably trained on their labels.

### 1.7 MethylGPT (Ying et al., bioRxiv 2024.10.30.621013) - opened (v1 on PMC, abstract v2)

URLs: https://pmc.ncbi.nlm.nih.gov/articles/PMC11580859
      https://github.com/albert-ying/MethylGPT

- Transformer pre-trained on 154,063 profiles (226,555 before QC) from 5,281 data sets,
  49,156 CpGs.
- Age experiment: 11,453 samples, mostly whole blood (47.2%) and brain (34.5%). Split:
  5,461 train, 1,366 validation, 4,626 test. The text does not say that the split is by
  study.
- MethylGPT MedAE 4.45 years (validation set). The text says it outperforms ElasticNet, an
  MLP (AltumAge) and Horvath; the baseline numbers are only in Figure 4e: not verified.
- Stable with up to 70% missing CpGs, as reported.
- Weights: the v1 text says "upon publication"; the GitHub README now links weights (three
  sizes: 3M, 7M, 15M parameters; Google Drive; Apache-2.0). Input is a fixed CpG vocabulary
  (probe ID file). How many of those 49,156 CpGs are in our 180k set is unknown.
- For us: no evidence here of a win over ElasticNet on held-out studies. Same GEO leakage
  warning as CpGPT.

### 1.8 Biomarkers of Aging Challenge (Ying et al., bioRxiv 2024.10.29.620782) - opened

"An Open Competition for Biomarkers of Aging".
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11565782

- Test data: 500 blood samples, ages 18 to 99, EPIC v2, one biobank that no team had seen.
  This is a true held-out-study test. Phase I: 37 teams, 551 submissions.
- Results (MAE, years): first place 2.45; second place (CpGPT) 2.55; third place 2.46.
  Best published clock (Horvath) about 4.8; others about 5 to 8.5.
- First place: an ensemble of small feed-forward networks, each with a linear skip layer,
  three hidden layers of 64 units, 8,000 CpGs, 19 data sets with more than 8,000 samples.
  Each base model was trained with one data set held out; the final prediction is the
  unweighted mean of all base models.
- Third place: a deep residual network on 136,111 CpGs, 13,446 samples from 33 GEO data
  sets, with a linear regression applied after training.
- The paper reports no ElasticNet trained on the same data, so it does not show that these
  networks beat ElasticNet. It shows that they generalise to an unseen cohort.
- For us: the winning recipe is very close to our setting (blood, about 8,000 samples, a
  linear skip) and its distinctive part is the "one data set held out per base model"
  ensemble. There is no graph in any of the top three.

### 1.9 ComputAgeBench (Kriukov et al., bioRxiv 2024.06.06.597715; KDD 2025) - opened

URL: https://www.biorxiv.org/content/10.1101/2024.06.06.597715v2.full

- 66 benchmark data sets (65 blood, 1 saliva), 19 conditions, plus 46 healthy data sets
  (7,419 profiles) meant for training new clocks. 13 published clocks were tested.
- For chronological age accuracy the two Horvath clocks led. Per-clock MedAE values are in
  a table I could not read: not verified.
- I could not confirm that any deep-learning clock was among the 13 clocks.

### 1.10 GraphAge (Ahmed, Shabab, Samee, Rahman; PNAS Nexus 4(6):pgaf177, 2025) - opened

URLs: https://pmc.ncbi.nlm.nih.gov/articles/PMC12203532/ and https://arxiv.org/abs/2408.00984

- 3,707 healthy blood samples (27k array). Test set: 756 samples = 20% taken from each
  data set, so the split is within data set.
- Graph: CpGs are nodes with beta value plus annotations (island status, distance to TSS,
  next base, position). Edges: co-methylation above a threshold (0.7), same chromosome,
  same gene. One PNA layer, then a fully connected layer.
- Test MAE / MSE: GraphAge 3.207 / 25.277; AltumAge 3.296 / 28.310; DeepMAge 3.54 / 34.30;
  Horvath 4.02 / 41.80.
- No ElasticNet trained on the same data. No rewired-graph or no-edge control. The only
  graph experiment is a threshold sweep (lower threshold reported as better; numbers in a
  figure).
- Compute: Kaggle free tier (P100, 30 h per week), 140 epochs.
- A correction notice (pgaf294) exists according to a search result; I did not open it.

### 1.11 Two 2026 follow-ups to GraphAge - opened (arXiv)

RelAge-GNN, "Learning Multi-Relational Graph Representations for DNA Methylation-Based
Biological Age Estimation" (Qing et al., arXiv:2605.07175, May 2026).
URL: https://arxiv.org/html/2605.07175v1
- Same 3,707 blood samples, 20% test split (not stated to be by study).
- Three graphs (co-methylation, same chromosome, same gene), one GNN branch each, gated.
- Their Table 2 (MAE / MSE): RelAge-GNN 3.43 / 29.46; GraphAge 3.42 / 29.93; AltumAge
  3.30 / 28.31; DeepMAge 3.57 / 31.14; Horvath 3.87 / 33.29.
- Their ablation: co-methylation graph alone MAE 3.35; without it 4.11.
- No ElasticNet, no rewired or no-edge control.

"Bridging Sequence and Graph Structure for Epigenetic Age Prediction" (Li et al.,
arXiv:2605.10541, May 2026). URL: https://arxiv.org/html/2605.10541
- Same 3,707 samples, 37 data sets, 20,318 CpGs, 20% of each data set as test (n = 756).
- PNA-GNN on a co-methylation graph, plus 8 hand-made DNA sequence statistics per CpG that
  gate the methylation signal before graph convolution.
- Their Table 2 (MAE): proposed model 3.149; same GNN without sequence features 3.845; with
  a CNN sequence encoder 3.271; DeepMAge 3.222; GraphAge 3.611; AltumAge 3.710.
- No ElasticNet, no MLP with the same inputs, no rewired or no-edge control.

What 1.10 and 1.11 mean for us
- All three graph clocks are tested with a within-data-set split, none reports an ElasticNet
  fit on the same data, and none tests a rewired graph or a graph without edges.
- So the published graph clocks do not answer our question (does the graph help under
  held-out studies, against ElasticNet). Our controls would be new evidence.
- In two of the three papers a plain MLP (DeepMAge or AltumAge) is within 0.1 years of the
  graph model or better.

### 1.12 Negative and positive evidence on prior-knowledge feature graphs in omics

Brouard, Mourad, Vialaneix, "Should we really use graph neural networks for transcriptomic
prediction?", Briefings in Bioinformatics 25(2):bbae027, 2024 - opened.
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10939369/
- Six data sets (969 to 156,461 samples). GNN (ChebNet, also GCN and GraphSAGE) against
  random forest, MLP, SVM and graph-penalised regression (glmgraph).
- Graphs: PPI, correlation, degree-preserving random, complete, empty.
- Stated conclusion: "GNN rarely provides a real improvement in prediction performance".
  On the breast cancer data, random or complete graphs gave comparable or better results
  than the PPI graph. On simulated data with a known true network the graph methods helped.
- GNNs had about 60 to 130 times more parameters than the MLP and some folds failed because
  of initialisation. This matches our seed-variance observation.

Bertin et al., "Analysis of Gene Interaction Graphs as Prior Knowledge for Machine Learning
Models", arXiv:1905.02295 - abstract opened. https://arxiv.org/abs/1905.02295
Hashir et al., "Is graph-based feature selection of genes better than random?", MLCB 2019,
arXiv:1910.09600 - abstract opened. https://arxiv.org/abs/1910.09600
- Both: dependencies between genes "can be captured almost as well at random"; the signal is
  spread over many genes.

Positive counter-example: "Biology-inspired graph neural network encodes reactome and
reveals biochemical reactions of disease", 2023 - opened. (First author Burkhart and journal
Patterns are from memory and the article's ScienceDirect ID; not checked on the page.)
URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10382942/
- Tissue classification, trained on 9,115 GTEx samples, tested on 370 held-out TCGA samples.
- Adjusted Rand index: real Reactome graph 0.7909; degree-preserving rewired graph 0.6568;
  ResNet18 control 0.7781.
- So a real-vs-rewired gap on a held-out data set has been shown once, with a curated
  mechanistic graph and a classification task. The gap to the non-graph control was small.

### 1.13 Tabular deep learning

Grinsztajn, Oyallon, Varoquaux, NeurIPS 2022, arXiv:2207.08815 - abstract opened.
https://arxiv.org/abs/2207.08815
- 45 data sets; trees stay ahead on medium-sized data (about 10,000 samples). Three stated
  needs for tabular networks: be robust to uninformative features, preserve the orientation
  of the data, learn irregular functions easily.
- For us: 180k CpGs, most uninformative, is the hard case for networks. Feature screening
  before the network is necessary, and then ElasticNet's own screening is the competitor.

Kadra, Lindauer, Hutter, Grabocka, "Well-tuned Simple Nets Excel on Tabular Datasets",
arXiv:2106.11189 (NeurIPS 2021) - abstract opened. https://arxiv.org/abs/2106.11189
- A plain MLP with a per-data-set search over 13 regularisers beats XGBoost on 40 data sets.
- For us: gains came from searching regularisation jointly, not from architecture.

Gorishniy et al., "Revisiting Deep Learning Models for Tabular Data", NeurIPS 2021,
arXiv:2106.11959 - abstract opened. https://arxiv.org/abs/2106.11959
- FT-Transformer and a ResNet-like baseline; "no universally superior solution".
Gorishniy et al., "TabR", arXiv:2307.14338 - abstract opened. https://arxiv.org/abs/2307.14338
- A feed-forward net with a kNN-like retrieval block; best average among deep tabular
  models on their benchmarks. (Our participant kNN retrieval graph is this idea; it did not
  help under LSO, where neighbours come from other studies.)
Gorishniy, Kotelnikov, Babenko, "TabM", ICLR 2025, arXiv:2410.24210 - abstract opened.
https://arxiv.org/abs/2410.24210
- An MLP that imitates an ensemble of MLPs with shared weights; the authors rank MLP
  ensembles above attention and retrieval models. Predictions are "weak individually, but
  powerful collectively".

TabPFN v2: Hollmann et al., Nature 637:319-326, 2025 - publisher and PubMed pages could not
be opened (login / cookie wall). Limits taken from Ye et al., "A Closer Look at TabPFN v2",
arXiv:2502.17361 - opened. https://arxiv.org/html/2502.17361v1
- Scope of TabPFN v2: no more than 10,000 samples, 500 features, 10 classes.
- On high-dimensional data TabPFN v2 did not beat logistic regression in that study
  (average rank 3.36 vs 2.27). A work-around: run it on several random feature subsets and
  average.
- For us: usable only on a small screened set (for example the 460-CpG support S). It could
  serve as one more non-graph blend member, not as a main model.

Stacking and blending
- Shwartz-Ziv and Armon, "Tabular Data: Deep Learning is Not All You Need", arXiv:2106.03253
  - abstract opened. An ensemble of deep models and XGBoost beats XGBoost alone.
- Erickson et al., "TabArena", NeurIPS 2025 D&B, arXiv:2506.16791 - abstract opened.
  Ensembles across model families advance the state of the art, but "some deep learning
  models are overrepresented in cross-model ensembles due to validation set overfitting".
- For us: the second point is exactly our "validation gains do not transfer" problem. Blend
  weights must be chosen on held-out studies (nested LSO) or fixed in advance.

### 1.14 Residual and boosting combinations of simple models and GNNs

Ivanov and Prokhorenkova, "Boost then Convolve" (BGNN), ICLR 2021, arXiv:2101.08543 -
abstract opened. https://arxiv.org/abs/2101.08543
- Trees handle the tabular node features, a GNN handles the graph; trees are fit to the
  GNN's gradient updates end to end. Setting: node prediction on a graph of samples.
Huang et al., "Combining Label Propagation and Simple Models Out-performs Graph Neural
Networks" (Correct and Smooth), arXiv:2010.13993 (ICLR 2021) - abstract opened.
https://arxiv.org/abs/2010.13993
- A graph-free base model, then propagation of training residuals to test nodes, then
  smoothing. Matches or beats GNNs with far fewer parameters (137 times fewer on
  OGB-Products).
Cheng et al., "Wide & Deep Learning for Recommender Systems", arXiv:1606.07792 - abstract
opened. https://arxiv.org/abs/1606.07792
- A linear "wide" part and a deep part trained jointly. From memory (not re-checked in this
  session): the paper trains the two parts with different optimisers (FTRL with L1 for the
  wide part), which is relevant to our Adam-versus-ElasticNet optimisation deficit.

What these mean for us
- BGNN and Correct and Smooth both need a graph over SAMPLES with labelled neighbours at
  test time. Under LSO a test cohort has no labelled samples, and its nearest labelled
  neighbours are in other studies with different offsets. Our feature graph (CpGs as nodes)
  is a different setting; the residual idea transfers, the label propagation does not.
- The shared lesson: let the strong simple model do the main fit and give the graph model
  only the residual. Our cross-fitted residual GCN already tested this (it chose "no
  correction" in 13 of 15 fits).

### 1.15 Domain shift between studies

Handl, Jalali, Scherer, Eggeling, Pfeifer, "Weighted elastic net for unsupervised domain
adaptation with application to age prediction from DNA methylation data" (wenda),
Bioinformatics 35(14):i154-i163, 2019 - opened. https://pmc.ncbi.nlm.nih.gov/articles/PMC6612879
- For each CpG, a model predicts it from all other CpGs (source data). In the unlabeled
  target data, CpGs whose observed values disagree with that prediction get a larger
  ElasticNet penalty.
- 1,866 training samples (19 tissues, mostly blood), 12,980 CpGs, 1,001 test samples.
- Cerebellum (not in training): standard ElasticNet MAE 18.75 +/- 7.18; wenda 6.07 +/- 0.10.
  On the full test set the methods were similar.
- For us: this is published evidence that the dependency structure between CpGs (what our
  graph encodes) can help under domain shift, as a per-feature reliability signal. The gain
  appeared for a strongly shifted tissue, not for same-tissue test data. It needs the
  unlabeled inputs of the target domain.

---

## Part 2. Answers

### 2.1 Under which conditions did a neural clock match or beat ElasticNet?

Sorted by how close the test design is to ours.

Held-out studies, ElasticNet fit on the same data
- AltumAge, leave-one-data-set-out, pan-tissue, 142 data sets, about 13,500 samples, 20,318
  CpGs, BMIQ: network 3.194 vs ElasticNet 3.204 (MAE). A tie. Average of both: 2.934.
- DeepMAge, blood, 4,930 training samples from 17 studies, 1,000 CpGs, tested on 15 other
  studies: network 2.77 vs refit ElasticNet 3.23 (MedAE). A win, strength of the ElasticNet
  not verified.

Held-out study, no ElasticNet fit on the same data
- Biomarkers of Aging Challenge, 500 unseen blood samples: networks at MAE 2.45 to 2.55,
  published clocks at 4.8 or worse. Winner: ensemble of small skip-networks, 8,000 CpGs,
  more than 8,000 samples, one data set held out per base model.

Within-data-set split only (does not transfer to LSO)
- AltumAge main result (2.15 vs 2.62), GraphAge and its two follow-ups, MethylNet, and, as
  far as the text shows, MethylGPT.

Conditions that appear together with the wins
1. Thousands of training samples from many studies (5,000 to 13,000 or more).
2. A much wider input than the ElasticNet support: 1,000 to 20,000 CpGs or more.
3. Strong regularisation and noise training (Gaussian dropout, adversarial steps, dropout
   0.3, L2), and small hidden layers (32 to 64 units) in two of the three cases.
4. Per-study or per-sample normalisation before the model (BMIQ; lumi within study).
5. Ensembling: the challenge winner is an ensemble over held-out data sets; AltumAge gains
   most when averaged with ElasticNet.
6. Heterogeneous targets: pan-tissue data and a wide age range, where a single linear map
   fits less well. In blood-only data the published evidence is thinner (DeepMAge, and the
   challenge without an ElasticNet control).
7. Pre-training on more than 100,000 samples (CpGPT) reached about the same error as the
   small ensemble in the challenge, not a lower one.

Conditions under which ElasticNet stays ahead or level
- Test cohorts from unseen studies (AltumAge tie).
- Larger blood samples with good feature pre-selection: Bernabeu et al. reach MedAE 2.3 in
  leave-one-cohort-out with a linear model plus 56 squared terms at n = 24,674; Zhang et al.
  reach RMSE 2.04 on held-out cohorts with ElasticNet at n of about 13,000.

No source I opened shows a GRAPH clock beating an ElasticNet fit on the same data, under any
split, and none tests a rewired graph.

### 2.2 Which of those conditions can be created with 7,418 blood samples and no new data?

Can be created
- Wider input for the network (condition 2): 2,000 is at the low end of what worked. 8,000
  to 20,000 screened CpGs is feasible for an MLP with a linear skip on one GPU. For a GNN
  with identity embeddings it is feasible in memory terms only with small hidden sizes.
- Small, heavily regularised networks with input noise (condition 3). Input noise is already
  planned.
- Per-sample normalisation (condition 4). Our one exploratory run (pooled MAE 3.42 to 3.11
  for ElasticNet) points the same way, but it helps ElasticNet too, so it raises the bar
  instead of closing the gap.
- Ensembling over held-out studies (condition 5): about 35 training studies per fold allow
  one base model per held-out study or per group of studies.
- Blending with ElasticNet (condition 5): already planned.
- Squared terms and a log(age) model for the young (Bernabeu): cheap, linear, and a fairer
  ElasticNet baseline. Our Horvath transform already covers part of this.

Cannot be created without new data or outside weights
- More samples (condition 1): we have about 4,900 fitting rows per fold, at the low end.
- Pan-tissue heterogeneity (condition 6): our data are blood only. The 13 cell-type labels
  are the only comparable source of heterogeneity.
- Large-scale pre-training (condition 7): needs CpGPT or MethylGPT weights (outside code and
  weights; leakage risk because their corpus is public GEO).

### 2.3 What is the realistic size of a blend gain?

Published
- AltumAge + ElasticNet, plain average, leave-one-data-set-out: MAE 2.934 vs 3.194 and 3.204,
  about 8% below the better single model. Both models were equally accurate there.

My own arithmetic (not from a paper), using the standard two-model blend formula
- The AltumAge MSEs (63.0, 67.3, average 59.0) imply an error correlation of about 0.81.
- If two models are equally accurate with error correlation 0.8, the best blend lowers RMSE
  by about 5%; with correlation 0.9, by about 2.5%.
- If the network is 16% worse than ElasticNet (our test numbers: MLP 4.577 vs 3.945
  cohort-mean MAE, used here as a rough stand-in for the RMSE ratio) and the correlation is
  0.8, the best weight on the network is about 0.15 and the RMSE gain is about 0.5%. That is
  about 0.02 years, inside seed noise.
- If the network is 2% better than ElasticNet (our development "MLP on S": 3.60 vs 3.69)
  and the correlation is 0.8 to 0.9, the best blend gains about 4 to 6% over ElasticNet,
  that is 0.15 to 0.25 years on a 3.7 to 3.9 scale.
- The weight has to be estimated on held-out studies. With 15 development units the weight
  is noisy, and TabArena reports that deep models get too much weight because of validation
  overfitting. A fixed 50/50 or 70/30 weight chosen before looking is safer.

Realistic expectation: 0 to 0.1 years if the network member stays clearly worse than
ElasticNet; 0.1 to 0.3 years (3 to 8%) if the network member first reaches parity. The
blend gain says nothing about the graph unless the GNN blend beats the MLP blend, and two
networks trained on the same inputs usually have highly correlated errors.

### 2.4 Summary judgment

- A neural model that matches or slightly beats ElasticNet under LSO is plausible with a
  wide screened input, a linear skip, heavy regularisation, study-held-out ensembling and
  an ElasticNet blend. Published support: AltumAge (tie, then 8% with averaging), DeepMAge,
  the challenge winner.
- A GNN where the graph is shown to matter has no published support in this task. The three
  graph clocks never test it. The omics literature mostly finds that random graphs do as
  well, with one counter-example that used a curated mechanistic graph.
- The one published mechanism in which CpG dependency structure helps under domain shift is
  wenda: use the structure to judge which CpGs are reliable in the new domain. It helped for
  a strongly shifted tissue, not for same-tissue data.

---

## Part 3. Idea candidates

Chance = chance of "a GNN that beats ElasticNet under LSO, where the graph is shown to
matter" (real graph better than rewired, no-edge and same-input MLP controls).

### Idea 1. Study-held-out ensemble of small skip-networks on a wide input, with graph arms

Chance: LOW for the graph claim (the MLP arm alone has a medium chance to match ElasticNet).

Design
- Screen 8,000 CpGs per fold on training rows (not 2,000, not S only).
- Base learner: linear skip + 3 hidden layers of 64 units, input noise, Horvath target.
- Train one base learner per held-out training study (or per group of 3 to 4 studies), with
  early stopping on that held-out study. Final prediction = unweighted mean.
- Arms with identical recipe: MLP trunk; GCN trunk on the real graph; GCN on a
  degree-preserving rewired graph; GCN with no edges. Then each arm blended with ElasticNet
  at a fixed weight.
Mechanism vs ElasticNet: variance reduction across base learners, early stopping aimed at
unseen-study error, and a wider input than the ElasticNet support.
Why LOW for the graph: every published success of this recipe is an MLP. Averaging many
base learners also averages away small topology effects.
What would have to be true: message passing at 8,000 nodes must add something that 64-unit
dense layers on the same nodes do not, and it must survive averaging.
Sources: Biomarkers of Aging Challenge winner; AltumAge; TabM.

### Idea 2. Neighbourhood-consistency reliability gates (wenda idea as a graph layer)

Chance: LOW.

Design
- For each selected CpG, predict its value from its graph neighbours (fit on training
  studies). Per sample, compute the residual (observed minus predicted).
- Feed the absolute residual as a second node feature that gates the node's contribution to
  the readout, so a CpG that disagrees with its neighbourhood in this sample counts less.
  Values are not replaced (replacement = denoising, already tried).
- Controls: rewired graph; residuals from a dense ridge predictor (no graph); same-input MLP
  that receives the residual features; no gate.
Mechanism vs ElasticNet: ElasticNet has fixed weights. This changes the effective weights
per sample when a probe is off in an unseen study.
Why LOW: wenda's gain was for an unseen tissue, not for same-tissue cohorts. Our diagnostic
shows dense ridge reconstructs probes better than graph neighbourhoods, so the dense-ridge
control would probably match or beat the graph version. Most study offset is shared across
neighbours, so residuals may not flag it.
What would have to be true: study-specific errors must be probe-specific (not shared with
co-methylated neighbours), and local neighbourhoods must detect them as well as dense ridge.

### Idea 3. Age-null neighbours as a per-sample offset estimate (RUV-style high-pass layer)

Chance: LOW.

Design
- Build a second edge set: for each selected CpG, neighbours outside S that co-vary with it
  after age is regressed out within study, and that have near-zero age association.
- One fixed message-passing step estimates the CpG's technical offset from those neighbours;
  a learned scalar gate per node subtracts a fraction of it. Then the usual model.
- Controls: rewired age-null graph; random age-null probes matched on probe type and mean
  beta; the same corrected features given to ElasticNet and to the MLP.
Mechanism vs ElasticNet: removes the between-study offset that our diagnostics show is 65
to 73% of neighbour-mean variance, without removing age signal (the failure of the earlier
"subtract neighbour mean" test, where neighbours carried age).
Why LOW: subtracting random neighbours was nearly neutral in our diagnostic, so a global
offset is not the main error. If the correction works, ElasticNet on the corrected features
will benefit as well, and then the graph matters but the GNN does not beat ElasticNet.
What would have to be true: offsets must be local to co-methylation neighbourhoods, age-null
neighbours must exist for most clock CpGs, and the gain must be larger for the network than
for ElasticNet.
Difference from the planned "age-adjusted graph": neighbours are restricted to age-null
probes and are used only to subtract an offset, not to pass age signal.

### Idea 4. Pre-trained methylation foundation model as an extra member (outside weights)

Chance: LOW for the graph claim. Needs external code and weights (CpGPT, MIT licence).

Design
- Fine-tune CpGPT-2M (about 2.5M parameters, 8 GB class GPU) for age on the training studies
  of each fold, or extract its sample embeddings and add them to the blend.
- Optional graph use: build CpG-CpG edges from the model's locus (sequence) embeddings and
  compare with co-methylation and rewired edges.
Mechanism vs ElasticNet: representation learned from more than 100,000 samples; the model
handles different arrays through sequence embeddings.
Why LOW: in the one held-out test with numbers, the fine-tuned CpGPT (MAE 2.55) was level
with a small MLP ensemble (2.45), and no ElasticNet comparison is published. The graph is
not part of the mechanism.
Leakage: the pre-training corpus is public GEO and very likely contains our held-out
cohorts' beta values; released fine-tuned age weights were probably trained on their ages.
Only the base weights could be used, and even then the result must be reported as
"pre-trained on unlabeled data that may include the test cohorts".

### Notes that are not new candidates

- Fair-baseline items from the literature: EWAS-style pre-selection before ElasticNet and a
  few squared terms (Bernabeu et al.). They would make ElasticNet stronger.
- The planned ElasticNet-anchored family and the GNN-vs-MLP blend comparison are well
  supported by the sources (Wide and Deep, Correct and Smooth, AltumAge averaging). Expected
  gain: see 2.3.
- The most defensible report outcome supported by this literature: published graph clocks
  have never been tested with held-out studies, an ElasticNet control or a rewired graph;
  our project runs exactly those controls.
