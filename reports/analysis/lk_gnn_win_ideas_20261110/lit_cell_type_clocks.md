# Literature notes: cell-type-specific clocks and cell-composition methods

Session date: 2026-11-10. Literature only (no experiments, no data downloads).
"Opened" = the paper or its PMC / Bioconductor / GitHub page was fetched in this session.
Numbers are quoted with their scale and setting. Items marked "my reasoning" or "my
arithmetic" are not claims made by the cited authors.

Short summary

- Blood clocks get part of their chronological-age accuracy from the age-related shift from
  naive to memory / effector lymphocytes. Tong et al. (Aging 2024) put this share at about
  39% of R2 in whole blood (11 validation cohorts). Removing composition LOWERS
  chronological-age accuracy. No source reports that it raises it.
- No source that I opened tests whether composition modelling reduces between-study offsets
  or improves leave-study-out accuracy for chronological age.
- The 6-fraction panel that the team already tried has no naive / memory split. That split is
  the age-informative part (Tong 2024: 84% / 16% without the split, 61% / 39% with it).
- A 12-cell-type reference under GPL-2 exists (EpiDISH cent12CT.m / cent12CT450k.m, 600
  CpGs). The Dartmouth package FlowSorted.BloodExtended.EPIC needs a signed licence.
- My judgment: every graph design in this topic has a LOW chance of beating ElasticNet under
  leave-study-out with a graph that is shown to matter. The cheap diagnostics below are worth
  more than a full model.

---------------------------------------------------------------------------------------------

## 1. Sources

### 1.1 Buckley et al. 2023 (cell-type-specific transcriptomic clocks)

- Citation: Buckley MT, Sun ED, George BM, Liu L, Schaum N, Xu L, Reyes JM, Goodell MA,
  Weissman IL, Wyss-Coray T, Rando TA, Brunet A. Cell-type-specific aging clocks to quantify
  aging and rejuvenation in neurogenic regions of the brain. Nature Aging 3(1):121-137.
  Online 19 Dec 2022, issue January 2023. doi:10.1038/s43587-022-00335-4. PMID 37118510.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10154228/ (opened)
- What they did: single-cell RNA-seq (NOT DNA methylation) of the mouse subventricular zone.
  28 male mice, 26 ages from 3.3 to 29 months, 21,458 cells, 11 cell types; clocks for the 6
  abundant types. Cells are pooled before regression. "BootstrapCell": sum 15 random cells of
  one type from one mouse, repeat 100 times, then lasso. Also EnsembleCell (elastic net),
  Pseudobulk, and SingleCell (worst).
- Key numbers (cross-cohort validation, chronological clocks): R = 0.71-0.92 and error
  1.6-5.4 months across cell types; oligodendrocytes R = 0.91, error 1.6 months; microglia
  R = 0.92, error 2.1 months.
- Transfer: error "substantially increases when testing on alternate cell types".
- What it means for us: support for one clock per cell type when the samples ARE single cell
  types, and for pooling before regression. It is mouse brain RNA, so no number transfers to
  blood methylation. Our training set has sorted blood cell types (13 labels): a pooled model
  may fit those cohorts less well than whole blood. That can be checked on development folds.

### 1.2 Tomusiak et al. 2024 (IntrinClock)

- Citation: Tomusiak A, Floro A, Tiwari R, Riley R, Matsui H, Andrews N, Kasler HG, Verdin E.
  Development of an epigenetic clock resistant to changes in immune cell composition.
  Communications Biology 7:934 (2 Aug 2024). doi:10.1038/s42003-024-06609-4. PMID 39095531.
  The 2023 bioRxiv preprint had "novel epigenetic clock" in the title. Journal and year in
  the task list are correct.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11297166 (opened)
- What they did: 14,601 samples from 71 data sets (450K / EPIC, GEO and GTEx, mostly blood);
  75/25 random split (9,104 training and 2,994 held-out samples after filtering). CpG filter:
  present in >= 90% of samples and on EPICv2; REMOVE CpGs correlated with naive CD8+ status
  (|R| > 0.3 in their own sorted CD8+ subset data); keep CpGs correlated with age (R > 0.3).
  55,896 CpGs go into an elastic net (alpha 0.5, Horvath age transform) -> 410 CpGs; a second
  elastic net on those gives the final 381 CpGs.
- Removes: methylation signal of CD8+ T-cell differentiation. Keeps: age-correlated CpGs that
  do not track differentiation.
- Key numbers: held-out set, all tissues: R about 0.972, MAE about 3.83 years; blood MAE
  about 3.25 years; saliva about 3.21 years. This is a random sample split, not a
  leave-study-out split. Existing clocks place naive CD8+ T cells 15-20 years younger than
  effector memory cells of the same donor; IntrinClock shows no difference across CD8+
  subsets (p = 0.31) and none across 10 immune cell types.
- Not reported: an ablation with the differentiation CpGs kept in, so the accuracy cost of
  the filter is unknown. No leave-study-out result.
- Data and code: GSE252045 (their sorted cells); Zenodo 10.5281/zenodo.10426597.
- What it means for us: a clock with good accuracy can be built without the differentiation
  CpGs when about 9,000 training samples are available. It does not show that the filter
  improves accuracy or cross-study robustness.

### 1.3 Houseman et al. 2012 (reference-based deconvolution)

- Citation: Houseman EA, Accomando WP, Koestler DC, Christensen BC, Marsit CJ, Nelson HH,
  Wiencke JK, Kelsey KT. DNA methylation arrays as surrogate measures of cell mixture
  distribution. BMC Bioinformatics 13:86 (2012). doi:10.1186/1471-2105-13-86.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC3532182/ (opened)
- What they did: project a blood sample's methylation onto reference profiles of sorted
  leukocytes; for single samples add non-negativity constraints (quadratic programming).
  Reference: 46 sorted samples (B, granulocytes, monocytes, NK, T subsets), 27K array, 100
  selected CpGs.
- Key numbers: mixture experiments within 10%, often under 5%; median RMSE 8.2% (12 samples).
- What it means for us: without the constraints the estimate is a LINEAR map of the marker
  CpGs. A linear model that sees the marker CpGs can already form the fractions (my
  reasoning). This fits the team's result that adding 6 fractions did not help.

### 1.4 EpiDISH: Teschendorff et al. 2017

- Citation: Teschendorff AE, Breeze CE, Zheng SC, Beck S. A comparison of reference-based
  algorithms for correcting cell-type heterogeneity in Epigenome-Wide Association Studies.
  BMC Bioinformatics 18:105 (2017). doi:10.1186/s12859-017-1511-5.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC5307731 (opened)
- What they did: compare robust partial correlations (RPC), CIBERSORT (support vector
  regression), constrained projection (Houseman) and plain linear regression. Blood
  reference: 333 CpGs x 7 cell types (B, CD4T, CD8T, NK, monocytes, neutrophils,
  eosinophils) from the Reinius 450K sorted-cell data (6 samples per type), filtered to
  DNase hypersensitive sites. This is the object centDHSbloodDMC.m.
- Key numbers: RMSE about 4% against flow cytometry in 689 whole-blood samples, about 2.6%
  in reconstructed mixtures.
- What it means for us: gives 7 fractions without any naive / memory split.

### 1.5 HEpiDISH: Zheng et al. 2018 (Epigenomics)

- Citation: Zheng SC, Webster AP, Dong D, Feber A, Graham DG, Sullivan R, Jevons S, Lovat LB,
  Beck S, Widschwendter M, Teschendorff AE. A novel cell-type deconvolution algorithm reveals
  substantial contamination by immune cells in saliva, buccal and cervix. Epigenomics
  10:925-940 (2018). doi:10.2217/epi-2018-0037.
- URL: https://www.tandfonline.com/doi/full/10.2217/epi-2018-0037 (NOT opened: publisher and
  repository returned 403; details below come from search snippets and the EpiDISH manual).
- What they did: a reference for epithelial cells, fibroblasts and total immune cells
  (centEpiFibIC.m, 716 CpGs x 3) and a two-step hierarchical estimate of immune subtypes
  (centBloodSub.m, 188 CpGs x 7).
- What it means for us: only relevant for saliva / buccal samples. Our training data is blood.

### 1.6 CellDMC: Zheng et al. 2018 (Nature Methods)

- Citation: Zheng SC, Breeze CE, Beck S, Teschendorff AE. Identification of differentially
  methylated cell types in epigenome-wide association studies. Nature Methods
  15(12):1059-1066 (2018). doi:10.1038/s41592-018-0213-x.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6277016 (opened)
- Model, per CpG c: x_c = sum_k mu_ck f_k + sum_k beta_ck (f_k * y) + error, with f_k the
  estimated fraction of cell type k and y the phenotype (for example age). A significant
  beta_ck marks a cell-type-specific change.
- Key numbers: power above 0.75 with 100 cases and 100 controls needs a methylation change
  of about 0.2 or more; sensitivity from about 0.5 (low signal) to over 0.95 (high signal).
- What it means for us: this is the "fraction x CpG interaction slope" model the team already
  tried, used the other way round (methylation as outcome). It needs large per-cell-type
  effects. Age effects inside one cell type are much smaller than 0.2 for most CpGs, so weak
  power on about 4,900 rows is expected (my reasoning).

### 1.7 Salas et al. 2022 (12 leukocyte subtypes, EPIC IDOL-Ext)

- Citation: Salas LA, Zhang Z, Koestler DC, Butler RA, Hansen HM, Molinaro AM, Wiencke JK,
  Kelsey KT, Christensen BC. Enhanced cell deconvolution of peripheral blood using DNA
  methylation for high-resolution immune profiling. Nature Communications 13:761 (2022).
  doi:10.1038/s41467-021-27864-7.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8828780/ (opened)
- What they did: 56 sorted EPIC samples of 12 types (neutrophils, eosinophils, basophils,
  monocytes, naive and memory B, naive and memory CD4 T, Treg, naive and memory CD8 T, NK);
  GEO GSE167998. IDOL selects 1,200 CpGs (EPIC library) or 1,500 CpGs (450K legacy library).
- Key numbers: flow cytometry check (5 samples): maximum RMSE 2.15%; artificial mixtures:
  highest error for memory CD4 T (RMSE 3.64); under 1% variation between 450K and EPIC use.
- Licence: the package FlowSorted.BloodExtended.EPIC is on GitHub under a Dartmouth research
  licence for non-commercial entities; a US provisional patent application is stated.
- What it means for us: the naive / memory split exists as a reference. See section 2(d) for
  the licence, and 1.11 for a GPL-2 reference built from the same public data.

### 1.8 Tong et al. 2024 (cell-type-specific epigenetic clocks)

- Citation: Tong H, Guo X, Jacques M, Luo Q, Eynon N, Teschendorff AE. Cell-type specific
  epigenetic clocks to quantify biological age at cell-type resolution. Aging (Albany NY)
  16(22):13452-13504 (29 Dec 2024). doi:10.18632/aging.206184. PMID 39760516.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11723652/ (opened)
- What they did (blood): train elastic-net clocks on 3,739 whole-blood samples (two cohorts,
  EPIC and 450K) on standardized residuals after adjusting for (i) sex and cohort only, (ii)
  also 9 fractions (naive and memory merged), (iii) also all 12 fractions. Apply to 11
  independent whole-blood cohorts. Intrinsic share = R2(adjusted) / R2(unadjusted).
- Key numbers (R2 ratio, mean over 11 cohorts): 12 fractions: about 61% intrinsic, 39%
  extrinsic. Without the naive / memory split: about 84% and 16%. Brain: 88% and 12%. "The
  unadjusted clock achieved substantially higher R2 values than the two adjusted clocks."
  Discussion (the authors' estimate, not a measurement): clocks with R2 of 0.8 or more would
  likely show R2 of about 0.5 if rederived with adjustment for 12 fractions. Blood R2 values
  per cohort are only in their Figure 1B; I could not read them.
- What they did (cell-type clocks): CellDMC finds CpGs that change with age in one cell type;
  an elastic net is trained on those CpGs, on residuals ("intrinsic") or on unadjusted data
  ("semi-intrinsic"). Liver: hepatocyte clock median absolute error 4.9 years in primary
  hepatocyte cultures, versus about 10 (Horvath) and about 20 (liver clock).
- Removes: composition. Keeps: within-cell-type age change.
- What it means for us: the strongest published evidence in this list, and it points one
  way: composition, mainly the naive / memory shift, is useful signal for chronological age.
  A design that removes it should lose accuracy. A cell-type-matched clock helps when the
  test samples are one cell type.

### 1.9 Tong et al. 2024 (stochastic component of clocks)

- Citation: Tong H, Dwaraka VB, Chen Q, Luo Q, Lasky-Su JA, Smith R, Teschendorff AE.
  Quantifying the stochastic component of epigenetic aging. Nature Aging 4(6):886-901 (2024).
  doi:10.1038/s43587-024-00600-8. PMID 38724732.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11186785/ (opened)
- What they did: simulate random methylation gain / loss at the CpGs of a clock, with effect
  sizes taken from sorted monocytes (MESA, n = 1,202); train elastic nets on the simulated
  data (StocH, StocZ, StocP); compare R2 with the original clock per cohort.
- Key numbers (R2 ratio): Horvath 0.75 +/- 0.10 in nine sorted-cell data sets and 0.66 +/-
  0.11 in 15 whole-blood cohorts; Zhang about 0.90; PhenoAge about 0.63. MESA monocytes:
  StocH R = 0.64, MAE 6.96 years; Horvath R = 0.74, MAE 5.76 years.
- What it means for us: a large share of chronological-age signal behaves like independent
  per-CpG drift. Such signal has no neighbourhood structure, and a sparse linear model sums
  it well. This fits the team's finding that neighbours are redundant given the support S
  (my reasoning).

### 1.10 Luo et al. 2023 (12-cell-type reference in EpiDISH; 23,053 samples)

- Citation: Luo Q, Dwaraka VB, Chen Q, Tong H, Zhu T, Seale K, Raffaele JM, Zheng SC,
  Mendez TL, Chen Y, Carreras N, Begum S, Mendez K, Voisin S, Eynon N, Lasky-Su JA, Smith R,
  Teschendorff AE. A meta-analysis of immune-cell fractions at high resolution reveals novel
  associations with common phenotypes and health outcomes. Genome Medicine 15:59 (2023).
  doi:10.1186/s13073-023-01211-5.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10388560 (opened)
- What they did: build a 600-CpG x 12-cell-type reference (50 CpGs per type) from the Salas
  sorted EPIC data, in an EPIC and a 450K version (cent12CT.m, cent12CT450k.m). Apply to
  23,053 whole-blood samples from 22 cohorts.
- Key numbers: mixtures: R about 0.99, RMSE < 0.05 for most types (CD8 T: RMSE 0.09). Flow
  cytometry: R > 0.84 (6 samples), R > 0.7 and RMSE < 0.1 (144 samples). Naive CD8 T falls
  with age in all 21 studies (Stouffer Z = -53); naive CD4 T falls in 17 of 21 (Z = -25);
  memory CD4 T and CD8 T rise (Z = 14 and 9). Effect sizes are small: at most a few
  percentage points over 50 years. The naive CD8 decline is steepest at ages 25-40.
- What it means for us: the direction of the composition - age relation is the same in every
  cohort, which is the kind of signal that survives a leave-study-out split. But the change
  (a few percentage points) is about the size of the estimation error (RMSE up to 0.09), so
  the 12 fractions alone are a weak, noisy age feature (my reasoning).

### 1.11 Jonkman et al. 2022

- Citation: Jonkman TH, Dekkers KF, Slieker RC, et al. (BIOS Consortium), Heijmans BT.
  Functional genomics analysis identifies T and NK cell activation as a driver of epigenetic
  clock progression. Genome Biology 23:24 (2022). doi:10.1186/s13059-021-02585-8.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8759260 (opened)
- What they did: 3,132 whole-blood donors (450K and RNA-seq) and sorted-cell data; clocks:
  Hannum, Horvath multi-tissue, Horvath skin-and-blood, Zhang.
- Key numbers: within a donor, CD8+ effector cells are predicted 19-42 years older than
  naive cells by all four clocks; memory CD4+ 7-23 years older than naive (three clocks);
  adaptive NK 14-32 years older than canonical NK (three clocks). Unadjusted accuracy in
  whole blood: r > 0.90; MAE 4.5 years (Hannum, Horvath), 3.1 (skin-and-blood), 2.7 (Zhang).
- Not tested: clock accuracy after adjusting for composition. The authors state that they
  could not determine which percentage of predictive ability comes from T and NK cells.
- What it means for us: the published clocks, including the elastic-net Zhang clock, already
  read the naive / activated ratio from ordinary CpGs.

### 1.12 Zhang Z et al. 2024 (immune composition and age acceleration)

- Citation: Zhang Z, Reynolds SR, Stolrow HG, Chen J-Q, Christensen BC, Salas LA. Deciphering
  the role of immune cell composition in epigenetic age acceleration: Insights from cell-type
  deconvolution applied to human blood epigenetic clocks. Aging Cell 23(3):e14071 (2024);
  Epub 25 Dec 2023. doi:10.1111/acel.14071. (The task list said "Zhang et al. 2023".)
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10928575/ (opened)
- What they did: 10,147 blood samples from GEO and ArrayExpress (450K / EPIC), 12 fractions
  from FlowSorted.BloodExtended.EPIC, six clocks. They adjust the age-acceleration residual
  for 11 cell types ("IEAA"). This is an adjustment of existing clocks, not a new clock.
- Key numbers (partial R2 of age acceleration explained by composition): EpiTOC2 0.65;
  PhenoAge 0.336; Hannum 0.25; DunedinPACE 0.24; Horvath 0.13; Zhang 0.13.
- Not tested: correlation with age or MAE before and after adjustment; no held-out-cohort
  analysis.
- What it means for us: for the most accurate chronological clock in their set (Zhang, an
  elastic net), 12 fractions explain about 13% of the variance of the error. As a rough upper
  bound, removing 13% of error variance lowers RMSE by about 7% (1 - sqrt(0.87); my
  arithmetic, in-sample, pooled over many data sets). On a cohort-mean MAE of 3.9 years that
  is at most about 0.3 years, and the real gain under leave-study-out would be smaller.

### 1.13 Zhang Q et al. 2019 (training size and composition)

- Citation: Zhang Q, Vallerga CL, Walker RM, et al. Improved precision of epigenetic clock
  estimates across tissues and its implication for biological ageing. Genome Medicine 11:54
  (2019). doi:10.1186/s13073-019-0667-1.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC6708158 (opened)
- What they did: elastic net and BLUP on 335 to about 13,000 samples from 14 cohorts; test
  sets are whole cohorts left out of training (close to our leave-study-out protocol).
- Key numbers: best elastic net RMSE 2.04 years. CpGs associated with the age-acceleration
  residual are enriched in cell-heterogeneity probes for Hannum (odds ratio 3.85) and Horvath
  (2.53), and not for the largest-sample elastic net (0.78, P = 0.33).
- What it means for us: with held-out cohorts, the reported gain came from more training
  samples. The error of a large-sample elastic net is less tied to cell composition, which
  leaves less for a composition-aware model to correct.

### 1.14 Bergstedt et al. 2022 (measured composition, 884 adults)

- Citation: Bergstedt J, Ait Kaci Azzou S, Tsuo K, et al. The immune factors driving DNA
  methylation variation in human blood. Nature Communications 13:5895 (2022).
  doi:10.1038/s41467-022-33511-6.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9537159/ (opened)
- Key numbers (one cohort, flow-cytometry proportions of 16 cell types, 644,517 CpGs): age
  total effect at 97,219 CpGs (15.1%); direct effect after adjusting for the 16 proportions
  at 35,701 CpGs (5.5%); composition-mediated effect at 7,090 CpGs. Among 134,305 CpGs with
  more than 25% of variance explained, composition is the strongest predictor for 74.7%.
- What it means for us: composition is the main source of between-person methylation
  variance, and many age-associated CpGs depend on it. The dominant shared component of
  co-methylation modules is therefore likely to be composition (my reasoning). That fits the
  team's result that subtracting neighbour means removed age signal.

### 1.15 Guo and Teschendorff 2025 (letter on cell-type heterogeneity)

- Citation: Guo X, Teschendorff AE. Epigenetic clocks and inflammaging: pitfalls caused by
  ignoring cell-type heterogeneity. GeroScience 47(3):2707-2719 (2025).
  doi:10.1007/s11357-025-01677-8.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12181471/ (opened)
- Content: a letter about an inflammation clock; reports that its score follows the
  neutrophil-to-lymphocyte ratio in each of 15 whole-blood cohorts. No number on
  chronological-age accuracy.
- What it means for us: the neutrophil / lymphocyte axis is a large composition axis that is
  not mainly about age. It is a candidate "nuisance" axis (idea C below).

### 1.16 Rahmani et al. 2019 (Tensor Composition Analysis)

- Citation: Rahmani E, Schweiger R, Rhead B, Criswell LA, Barcellos LF, Eskin E, Rosset S,
  Sankararaman S, Halperin E. Cell-type-specific resolution epigenetics without the need for
  cell sorting or single-cell biology. Nature Communications 10:3417 (2019).
  doi:10.1038/s41467-019-11052-9.
- URL: https://www.nature.com/articles/s41467-019-11052-9 (NOT opened; search results only)
- Content (from search snippets): estimates per-sample, per-cell-type methylation from bulk
  data and fractions. R package TCA; the search result reports GPL-3 (not verified).
- What it means for us: the natural "decomposition layer". The per-cell-type estimates are
  functions of the bulk value and the fractions only, so they add no new information (my
  reasoning).

### 1.17 Software pages

- EpiDISH, Bioconductor 3.23, version 2.28.0, licence GPL-2 (opened):
  https://bioconductor.org/packages/release/bioc/html/EpiDISH.html
  Manual with the reference objects (opened): https://bioc.r-universe.dev/EpiDISH/doc/manual.html
- FlowSorted.Blood.EPIC, Bioconductor, version 2.16.0, licence GPL-3 (opened):
  https://bioconductor.org/packages/release/data/experiment/html/FlowSorted.Blood.EPIC.html
- FlowSorted.BloodExtended.EPIC, GitHub, version 0.99.0, "License: file LICENSE" (opened:
  repository page, DESCRIPTION and LICENSE):
  https://github.com/immunomethylomics/FlowSorted.BloodExtended.EPIC

---------------------------------------------------------------------------------------------

## 2. Answers to the questions

### (a) Can cell-type structure be encoded as a graph or GNN design?

Yes, in four ways. The limits of each matter more than the encoding.

1. Bipartite CpG - cell-type graph. K cell-type nodes (K = 7 or 12). Edge weight between CpG
   c and cell type k = reference methylation mu_ck (or its deviation from the row mean). One
   message-passing step from CpG nodes to cell-type nodes with fixed weights equal to the
   pseudo-inverse of the reference is exactly the unconstrained Houseman projection. So
   "deconvolution as a layer" is easy to build, and it is LINEAR in the inputs.
2. Cell-type nodes as virtual nodes. Same graph, learned messages, several rounds. The
   cell-type node state (a learned fraction-like quantity) is sent back to the CpG nodes and
   modulates them. This is a parameter-shared version of the CellDMC interaction model.
3. Per-cell-type sub-clocks. Each cell-type node carries its own readout over its CpG
   neighbours; the prediction is a fraction-weighted sum of the sub-clocks.
4. A decomposition layer (Tensor Composition Analysis style) that turns one node feature
   into K per-cell-type features. Each per-cell-type value is a function of the bulk value
   and the fractions, so this is again a product feature f_k * x_c.

Limits:
- With one scalar per CpG, every one of these is a function of (x, f), and f is close to a
  linear function of x. Designs 1 and 4 add no information. Designs 2 and 3 are structured,
  low-parameter forms of the "fraction x CpG" interaction that was already tried.
- Reference matrices cover only 333 to 1,200 marker CpGs. For edges to all 2,000 screened
  CpGs, cell-type means must come from full sorted-cell methylomes: public GEO data (Reinius
  450K; GSE110554; GSE167998 - small, but a new download), or the sorted-cell rows that are
  already in the training set (no download, but cell type is then confounded with study).
- Marker CpGs are chosen for cell-type contrast, not for age. The label-based screen may
  keep few of them, so they would have to be added to the node set.

### (b) What would be genuinely new relative to what was tried?

Tried: 6 additive fractions; fraction x CpG interaction slopes with 6 fractions. New options:

1. The naive / memory split (12 cell types). The 6-fraction panel has no such split, and
   Tong 2024 attributes most of the composition share to it (16% -> 39% of R2 when the split
   is used). So the earlier null result did not test the age-informative axis. Caveat:
   ElasticNet on 180,335 CpGs can already read this axis (Jonkman 2022), so the 12 fractions
   may again add nothing to ElasticNet. They could matter more for a 2,000-CpG model.
2. Structure as a constraint, not as extra features. Tie the interaction for (CpG c, cell
   type k) to the reference value mu_ck, so the model has a handful of shared parameters
   where the tried version had 6 x 460 free slopes. This changes variance, not information.
3. An external topology. Edges from reference profiles are estimated outside the training
   cohorts, so they carry no training-cohort offset (65-73% of the variance of co-methylation
   neighbour means is such an offset in the team's diagnostics). No source tested this.
4. Composition as a nuisance direction for some axes only. Whole blood, PBMC and sorted
   cells differ mostly in the granulocyte share, which is a study property, not age. Training
   with random shifts along that axis only (keeping the naive / memory axis) is different
   from both "add fractions" and "remove composition". It is not graph-specific.
5. Sample-type-matched sub-clocks. Buckley 2023 and Tong 2024 (hepatocytes) report that a
   clock matched to the cell type has lower error on that cell type. With 13 cell-type
   labels in training, a composition-gated mixture of a few clocks is new relative to
   per-CpG slopes. It is also not graph-specific.

Not new: any decomposition layer or per-cell-type methylation estimate (a function of x and f
only); any design that removes composition (the literature and the team's neighbour-mean
subtraction both say this loses age signal).

### (c) Evidence that this structure reduces between-study offsets or improves LSO accuracy

I found no direct evidence. No opened source tests a composition-aware model against a
composition-blind one on held-out cohorts for chronological age.

Indirect evidence, mostly against a large gain:
- Tong 2024 (Aging): on 11 independent whole-blood cohorts, clocks trained on
  composition-adjusted data had substantially lower R2 than the unadjusted clock.
- Zhang Q 2019: with whole cohorts held out, accuracy improved with training size (RMSE down
  to 2.04 years), and the large-sample predictor's errors were no longer enriched for
  cell-heterogeneity probes.
- Zhang Z 2024: composition explains 13% of age-acceleration variance for the Horvath and
  Zhang clocks (in-sample, pooled). That bounds the possible gain at roughly 7% of RMSE.
- Tomusiak 2024: good accuracy without differentiation CpGs (MAE about 3.83 years) on a
  random split; no ablation and no held-out-cohort test.

Indirect evidence for some cross-study stability:
- Luo 2023: the sign of the naive T-cell decline with age is the same in 21 of 21 (CD8) and
  17 of 21 (CD4) cohorts.
- Salas 2022: under 1% variation in fraction estimates between 450K and EPIC use. Fractions
  average about 50 high-contrast CpGs per cell type, so probe-specific offsets partly cancel
  (my reasoning; global offsets such as dye bias do not cancel).

Open question that the team can answer with training rows only: how much of the
between-study offset lies in the span of the cell-type reference profiles? If the share is
small, composition structure cannot fix the offsets. If it is large, mostly on the granulocyte
axis, idea C has a target.

### (d) Public reference matrices and licences

| Object / package | Content | Source data | Licence |
|---|---|---|---|
| EpiDISH centDHSbloodDMC.m | 333 CpGs x 7 types | Reinius 450K sorted cells | GPL-2 |
| EpiDISH centBloodSub.m | 188 CpGs x 7 types | subset of the above | GPL-2 |
| EpiDISH cent12CT.m | 600 CpGs x 12 types, EPIC | Salas 2022 sorted cells | GPL-2 |
| EpiDISH cent12CT450k.m | 600 CpGs x 12 types, 450K | Salas 2022 sorted cells | GPL-2 |
| EpiDISH centUniLIFE.m | 1,906 CpGs x 19 types | cord blood + Salas 2022 | GPL-2 |
| FlowSorted.Blood.EPIC | sorted EPIC samples, 6 types | GSE110554 | GPL-3 |
| FlowSorted.BloodExtended.EPIC | 56 sorted EPIC, 12 types | GSE167998 | Dartmouth, signed |

Notes:
- EpiDISH is a Bioconductor package (R). The matrices are tiny; they can be exported to CSV.
  This is external code and data, but not a large download. GPL-2 terms apply to copies.
- FlowSorted.Blood.EPIC (GPL-3) holds raw sorted-cell data for 6 types (no naive / memory
  split) and the IDOL library for them. I did not verify the IDOL library size here.
- FlowSorted.BloodExtended.EPIC: the LICENSE file is the "Dartmouth Non-Exclusive Research Use
  Source Code License". Summary of what I read: rights only for non-commercial entities, for
  internal academic research; the licence must be signed by an authorized representative and
  sent to the Dartmouth technology transfer office; no redistribution or sublicensing;
  derivative works must be licensed back and delivered to Dartmouth; uses that would force
  open-source release are barred. For a course project with a public repository, the EpiDISH
  12-cell-type matrices are the practical choice. This is a reading of the text, not legal
  advice.
- CpG coverage: the 600 (or 333) reference CpGs must be intersected with the 180,335 common
  CpGs (450K / EPIC / EPICv2). The overlap is unknown until checked. Use cent12CT450k.m for
  mixed-platform data.
- Leakage check: confirm that none of the reference GEO series (Reinius sorted cells,
  GSE110554, GSE167998) is one of the benchmark's training or test studies.

---------------------------------------------------------------------------------------------

## 3. Idea candidates

Target for the rating: "a GNN that beats ElasticNet under leave-study-out, where the graph is
shown to matter". All four are rated LOW. Two cheap diagnostics should come first; they use
training rows only and decide whether any of the ideas is worth a run.

Diagnostic D1 (offset in the reference span). Estimate 12 fractions per sample with
cent12CT450k.m. Per fold, on training rows: what share of the between-study variance of the
selected CpGs is explained by the study means of the fractions? And what share of the
ElasticNet out-of-fold residual is explained by the fractions (compare with the 13% reported
by Zhang Z 2024)?

Diagnostic D2 (cheap linear control). ElasticNet with the 12 fractions added as unpenalized
columns, on inner development units. If this does not move, a GNN that feeds on the same
fractions has little to find.

### Idea A. Bipartite CpG - cell-type GNN with reference-tied interactions (LOW)

- Design: nodes = screened CpGs + the reference marker CpGs + 12 cell-type nodes. Edges CpG -
  cell type weighted by the reference (cent12CT450k.m for markers; for other CpGs, cell-type
  means from sorted-cell rows of the training studies, fit per fold). Round 1: CpG -> cell
  type (initialised at the deconvolution projection). Round 2: cell type -> CpG, where the
  message is a small shared function of (cell-type state, mu_ck) that scales the CpG
  embedding. Readout: node-specific linear readout plus the linear skip, plus a direct
  readout from the 12 cell-type nodes.
- Mechanism against ElasticNet: a nonlinear composition x methylation interaction with very
  few parameters, tied by the reference, where ElasticNet has none.
- Different from what was tried: 12 types with the naive / memory split; shared parameters
  where the tried version had free slopes per CpG.
- Controls: (1) reference rows permuted across CpGs with the same degree (rewired bipartite
  graph); (2) no bipartite edges; (3) MLP on the same CpGs + 12 fractions; (4) ElasticNet +
  12 fractions (D2).
- What must be true: age effects must differ between cell types at many selected CpGs, by
  more than the noise of the fraction estimates, and the same way in unseen cohorts. The
  tried interaction model found no such gain with 6 fractions; Tong 2024 (stochastic) suggests
  most clock signal is shared drift. So the likely outcome is "equal to the MLP control".

### Idea B. Reference-profile similarity graph as an external topology (LOW)

- Design: for each screened CpG, a 12-vector of cell-type means (from sorted-cell data).
  Connect CpGs whose vectors are similar (cosine on row-centred profiles, at most 10
  partners). Use this graph in the current GCN / GraphSAGE and in the graph-Laplacian
  ElasticNet.
- Mechanism: the topology is estimated outside the training cohorts, so it cannot encode
  their offsets; pooling over CpGs with the same cell-type profile gives a denoised
  composition coordinate.
- Different from what was tried: co-methylation, supervised and STRING edges were tried;
  an offset-free cell-type topology was not.
- Controls: degree-preserving rewiring; co-methylation graph; no edges; Laplacian ElasticNet
  with the same graph (the linear control that shows whether a GNN is needed).
- What must be true: averaging over cell-type-similar CpGs must add something ElasticNet
  cannot build from its own weights. The team's diagnostics (neighbours redundant given S;
  Laplacian ElasticNet 3.942 vs 3.945) suggest it does not. Needs full sorted-cell
  methylomes: the sorted rows in the training set, or a small GEO download.

### Idea C. Composition-shift augmentation on nuisance axes only (LOW for the GNN target)

- Design: during training add x' = x + M * delta, where the columns of M are reference
  contrasts (granulocyte versus lymphocyte, monocyte share, and so on) and delta is random.
  The naive / memory contrasts are NOT perturbed. Labels stay the same. Apply the same
  augmentation to the GNN, the MLP and (as sample replication) to a linear model.
- Mechanism: whole blood, PBMC and sorted cells differ mainly in myeloid share, a study
  property. Making the model insensitive to it attacks a structured part of the between-
  study offset while keeping the age-informative axis.
- Different from what was tried: not a feature and not a removal; a targeted invariance.
- Controls: random directions with the same norm in place of M; augmentation along ALL
  composition axes (should hurt if the naive / memory axis matters); no augmentation.
- What must be true: D1 must show that a sizeable share of the between-study offset lies on
  the myeloid axes. Even then the gain is available to any model, so it would not show that
  a graph matters. Rated LOW for the stated target; LOW to MEDIUM as a general robustness
  step for neural models, if D1 is positive.

### Idea D. Composition-gated sub-clocks (mixture of a few clocks) (LOW)

- Design: K = 3 or 4 expert readouts over the same CpG embeddings (or K linear clocks). A
  gate g(f) computed from the 12 estimated fractions mixes them: prediction = sum_k g_k(f) *
  clock_k(x). In GNN form the experts sit on cell-type virtual nodes. Initialise all experts
  at the ElasticNet weights so the starting point equals ElasticNet.
- Mechanism: sample types (whole blood, PBMC, sorted T cells, monocytes) may need different
  intercepts and slopes. Buckley 2023 and Tong 2024 report lower error for matched clocks.
  Cohort-mean MAE weights small sorted-cell cohorts as much as large whole-blood cohorts.
- Different from what was tried: a few experts gated by sample type, not per-CpG slopes; uses
  the 12-type fractions.
- Controls: gate fed with shuffled fractions; a single expert; ElasticNet with a per-sample-
  type intercept; the same mixture without graph layers.
- What must be true: on development folds, ElasticNet's error must be clearly higher in
  non-whole-blood cohorts, and the held-out fold must contain sample types seen in training.
  With few sorted-cell cohorts per type, each expert sees one or two studies, so it may learn
  study offsets and fail on a new study. The graph plays no necessary role.

Overall judgment: the literature says composition is signal that a sparse linear model
already uses, and that removing it costs accuracy. The most useful outputs of this topic for
the report are (1) the D1 / D2 diagnostics, (2) a clean statement of why the earlier
6-fraction tests missed the naive / memory axis, and (3) one reference-anchored graph run
(Idea A or B) with its rewired and no-edge controls as a principled negative or positive
result.
