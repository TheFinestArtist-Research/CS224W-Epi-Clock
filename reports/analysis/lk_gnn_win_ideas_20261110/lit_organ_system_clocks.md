# Organ- and system-specific aging clocks: what their structure offers a graph model

Literature notes, 2026-11-10. Reading only; no experiments were run.
"Opened" means I fetched the paper, its PMC full text, or its abstract record in this session.
Numbers are quoted with their data and setting. Where a number sits only in a figure or a
supplement that I could not read, I say so.

## Short answer

- Every sub-clock design I read is a two-stage LINEAR stack: features -> group scores -> final
  score. None uses message passing. As a graph, each is a bipartite "feature -> group" graph with
  a group-level readout, which is a pooling design, not a neighbour-smoothing design.
- None of the sources shows that group structure lowers chronological-age error across studies
  compared with one ElasticNet trained on the same data. The gains they report are reliability
  between technical replicates (PC clocks), disease and mortality association (Systems Age, organ
  proteomic clocks, DamAge) and interpretability (modules, pathways).
- The one mechanism that ElasticNet cannot copy is input-dependent robust aggregation: many
  sub-clocks vote, and a median or a learned gate ignores the sub-clocks that a batch offset has
  moved. It only works if study offsets hit some groups and not others. That is unmeasured for our
  data, and a cheap diagnostic can test it before any model is trained.
- My honest rating for all candidates below is "low" for "a GNN beats ElasticNet under
  leave-study-out AND the graph is shown to matter".

## Sources

### 1. Oh et al. 2023, organ aging from the plasma proteome (opened: PMC full text)

- Citation: Oh HS-H, Rutledge J, Nachun D, Palovics R, ..., Wyss-Coray T. Organ aging signatures
  in the plasma proteome track health and disease. Nature 2023;624(7990):164-172.
  doi:10.1038/s41586-023-06802-1. PMID 38057571, PMCID PMC10700136.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10700136/
- Units: organ-enriched plasma proteins. A gene is organ-enriched if its GTEx bulk RNA expression
  is at least 4 times higher in one organ than in any other. 893 of 4,979 SomaScan proteins met
  the rule (856 of 4,778 after quality control).
- Sub-clocks: 11 organ models (adipose, artery, brain, heart, immune, intestine, kidney, liver,
  lung, muscle, pancreas) on mutually exclusive protein sets, plus an "organismal" model (3,907
  organ-nonspecific proteins) and a "conventional" model (all 4,778 proteins).
- Training: bagged LASSO (500 bootstrap models, mean prediction), sex as a covariate, target =
  chronological age. Trained on 1,398 cognitively unimpaired people of one cohort (Knight-ADRC),
  tested on four other cohorts (Covance, LonGenity, SAMS, Stanford-ADRC); 5,676 people in total.
- Combination: the organ models are NOT combined into one age estimate. Each gives an "age gap":
  predicted age minus a lowess fit of predicted age on true age, fit SEPARATELY PER COHORT, then
  z-scored. So cohort offsets are removed with the test cohort's own ages.
- Chronological-age accuracy: the text says all 11 organ models and the organismal model
  "significantly estimated age in all five cohorts". Pearson r and MAE are only in figures
  (Supplementary Fig. 3b, Extended Data Fig. 8a); I could not read the values.
- Other numbers: mean pairwise correlation between organ age gaps 0.29 (3,774 healthy people);
  organismal and conventional age gaps correlate 0.98. Heart model 10 proteins, adipose model 5.
- Main claims are about health: 20-50% higher mortality risk per accelerated organ; heart agers
  had 250% higher heart-failure risk (abstract).
- Public: protein lists and coefficients in the supplementary tables; Python package "organage"
  (https://github.com/hamiltonoh/organage). Proteomic data are on request.
- For us: the grouping rule (tissue-enriched expression) has no direct CpG counterpart in a
  blood-only methylation set. The paper handles cohort differences with per-cohort centering of
  the gap, which leave-study-out prediction of age in years does not allow. It is evidence about
  disease association, not about chronological-age MAE.

### 2. Sehgal et al. 2025, Systems Age (opened: PMC full text of the journal version)

- Citation: Sehgal R, Markov Y, Qin C, Meer M, Hadley C, Shadyab AH, Casanova R, Manson JE,
  Bhatti P, Moore AZ, Crimmins EM, Hagg S, Assimes TL, Whitsel EA, Higgins-Chen AT, Levine M.
  Systems Age: a single blood methylation test to quantify aging heterogeneity across 11
  physiological systems. Nat Aging 2025;5(9):1880-1896. doi:10.1038/s43587-025-00958-3.
  PMID 40954326, PMCID PMC13222069. Preprint: bioRxiv 2023, doi:10.1101/2023.07.13.548904.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC13222069/
- The task-list citation (authors, journal, year) is correct.
- Units: methylation principal components, not CpG lists. PCA on 125,175 CpGs (450K and EPIC
  overlap) in HRS gives 4,017 PCs. A "system" is a hand-made group of clinical biomarkers,
  functional measures and disease histories (Supplementary Table 1 maps biomarkers to systems).
- Pipeline: (1) PCA of the biomarkers inside each system; (2) elastic net (alpha 0.5) predicts
  each biomarker PC from methylation PCs, trained in HRS (n = 3,593); (3) the methylation
  surrogates are computed in FHS and a Cox elastic net on MORTALITY gives one score per system;
  (4) the 11 system scores plus a methylation age-prediction score go through PCA and another
  Cox elastic net to give Systems Age; (5) scores are rescaled to the mean and SD of age in
  3,935 FHS participants, so "years" is a rescaling, not a fitted age.
- 11 systems: Heart, Lung, Kidney, Liver, Brain, Immune, Inflammatory, Blood, Musculoskeletal,
  Hormone, Metabolic.
- Target: mortality and system biomarkers, not chronological age.
- Chronological age: raw system scores correlate 0.34 to 0.8 with age in healthy BLSA
  participants (Extended Data Fig. 9). No error in years is given in the text.
- System scores are correlated with each other (Heart-Lung r = 0.759; Inflammation-
  Musculoskeletal r = 0.716).
- Validation is on disease and mortality (WHI about 5,129 people, BLSA 765, SATSA 535, ADNI
  1,696 samples): for example Heart with coronary heart disease z = 8.29; the best system score
  beat the comparison clocks for 10 of 14 outcomes.
- Reliability was tested on GSE55763 duplicates; ICC values are in Extended Data Fig. 1 only.
- Public: code in the R package methylCIPHER (https://github.com/HigginsChenLab/methylCIPHER,
  function calcSystemsAge, 125,175 probes). There is no per-system CpG list, because every
  system score is a dense function of all 125,175 CpGs through the PCs.
- For us: the systems cannot be rebuilt from our data (no clinical biomarkers). The released
  scores could be computed as extra features, but they are trained on mortality, need the
  external loadings, and need 125,175 CpGs (our matrix has 180,335 common CpGs; the overlap is
  unchecked).

### 3. Higgins-Chen et al. 2022, PC clocks (opened: PMC full text, first 100k characters)

- Citation: Higgins-Chen AT, Thrush KL, Wang Y, ..., Levine ME. A computational solution for
  bolstering reliability of epigenetic clocks: implications for clinical trials and longitudinal
  tracking. Nat Aging 2022;2(7):644-661. doi:10.1038/s43587-022-00248-2. PMCID PMC9586209.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9586209/
- Units: principal components of 78,464 CpGs (centered, not scaled), one PCA per clock's
  training data. Elastic net (alpha 0.5) on the PCs.
- Target: for PCHorvath1, PCHorvath2, PCHannum, PCDNAmTL and PCGrimAge the model predicts the
  ORIGINAL clock's output, not age itself; PCPhenoAge is trained on phenotypic age.
- What improves: agreement between technical replicates. In 36 blood duplicate pairs (GSE55763)
  the six original clocks had median deviations of 0.9-2.4 years and maxima of 4.5-8.6 years;
  PC clocks had medians of 0.3-0.8 years, ICC > 0.99 for epigenetic age.
- Chronological age: with 50 PCs, PCHorvath1 reached r = 0.9 with age in FHS test data
  (n = 3,935). I found no head-to-head MAE for PC clock versus CpG clock in the text I read.
- Batch effects, in the authors' words (paraphrased): PC clocks remain vulnerable when a batch
  effect moves many CpGs at once; a linear batch correction worked well for PC clocks but not
  for CpG clocks in a nested blood design; intercepts can differ between datasets.
- Public: code and PC loadings at https://github.com/MorganLevineLab/PC-Clocks (large RData
  files on a university file share; the repository points to methylCIPHER as its successor).
- For us: this is the clearest evidence that pooling many CpGs removes PROBE noise. It is not
  evidence about between-study offsets, and the paper says the offset problem remains. The
  teammate's result (65-73% of neighbour-mean variance is a study offset) says our error is of
  the second kind.

### 4. Ying et al. 2024, CausAge / DamAge / AdaptAge (opened: PMC full text)

- Citation: Ying K, Liu H, Tarkhov AE, Sadler MC, Lu AT, Moqri M, Horvath S, Kutalik Z, Shen X,
  Gladyshev VN. Causality-enriched epigenetic age uncouples damage and adaptation. Nat Aging
  2024;4(2):231-246. doi:10.1038/s43587-023-00557-0. PMCID PMC11070280.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11070280/
- Units: CpG sets chosen by epigenome-wide Mendelian randomization (420,509 CpGs, meQTLs from
  GoDMC). Causal CpGs are split by direction into damaging and protective sets.
- Training: elastic net on chronological age in whole-blood data of 2,664 people, with a
  feature-specific penalty that favours CpGs with a higher causality score (tuning value tau).
  The page I read gives 586 CpGs for CausAge, 1,090 for DamAge and 1,000 for AdaptAge; I did not
  check these against the supplement.
- Chronological age: tau = 0.3 was chosen as the largest value that keeps validation MAE under
  5 years. Test MAE and r are in Fig. 5b only. So accuracy is traded for causal enrichment.
- The three clocks are not combined. The claims are about mortality (DamAge) and longevity
  (AdaptAge), checked in FHS and the Normative Aging Study (4,651 people).
- Public: algorithms in the Supplementary Information; also in the biolearn Python package and
  ClockBase.
- For us: a feature-group design made for interpretation, at a stated cost in age accuracy.

### 5. Levine et al. 2022, clock CpG modules (opened: bioRxiv abstract page and full text v2)

- Citation: Levine ME, Higgins-Chen A, Thrush K, Minteer C, Niimi P. Clock Work: Deconstructing
  the Epigenetic Clock Signals in Aging, Disease, and Reprogramming. bioRxiv 2022.02.13.480245
  (v2, 23 March 2022). doi:10.1101/2022.02.13.480245. I found no journal version.
- URL: https://www.biorxiv.org/content/10.1101/2022.02.13.480245v2
- Units: 5,717 CpGs pooled from published clocks, clustered into 12 modules; 938 CpGs (about
  16%) stay unassigned. Module sizes run from 242 to 705 CpGs.
- Method: "consensus spectral clustering". Signed biweight midcorrelation in each of seven
  datasets (blood, liver, brain, skin, adipose, reprogrammed fibroblasts, cultured astrocytes)
  -> nearest-neighbour affinity -> the 0.25 quantile across datasets as a meta-affinity ->
  spectral clustering. An edge must hold in most datasets to count.
- Sub-clocks are not retrained: a module score is the published clock's weights restricted to
  the module's CpGs. The module scores sum back to the full clock.
- Chronological age: module versions of the pan-tissue clock correlate with age from r = 0.016
  to r = 0.76 depending on the module and tissue. Single modules are far weaker than the clock.
- Claims are about reprogramming, mortality and tumours, not age accuracy.
- Public: a footnote says supplementary tables were added in v2; I could not confirm that the
  module membership list is downloadable.
- For us: the consensus-across-datasets rule is a usable recipe for study-robust edges (keep an
  edge only if it holds within most training studies). It needs no external data.

### 6. Horvath et al. 2012, consensus co-methylation aging module (opened: abstract record)

- Citation: Horvath S, Zhang Y, Langfelder P, Kahn RS, Boks MP, van Eijk K, van den Berg LH,
  Ophoff RA. Aging effects on DNA methylation modules in human brain and blood tissue. Genome
  Biol 2012;13(10):R97. doi:10.1186/gb-2012-13-10-r97. PMCID PMC4053733.
- URL: https://europepmc.org/article/MED/23034122
- WGCNA on 2,442 arrays found an age-related co-methylation module that was also present in
  independent datasets and in several tissues.
- For us: evidence that module STRUCTURE is preserved across studies. It does not show that
  using the module improves age prediction.

### 7. Li et al. 2025, PathwayAge (opened: abstract record and PMC full text)

- Citation: Li P, Zhu J, Wang S, Zhuang H, Zhang S, Huang Z, Cai F, Song Z, Liu Y, Liu W,
  Freidel S, Wang S, Schwarz E, Chen J. Decoding disease-specific ageing mechanisms through
  pathway-level epigenetic clock: insights from multi-cohort validation. EBioMedicine
  2025;118:105829. doi:10.1016/j.ebiom.2025.105829. PMCID PMC12272452.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12272452/
- Units: GO (2,779) or KEGG (300) pathways. CpGs within 20 kb of a gene are assigned to it;
  pathways need 10-200 genes and at least 5 CpGs; 238,721 CpGs kept.
- Two stages: one model per pathway predicts chronological age, and its out-of-sample
  predictions become pathway features; a second model predicts age from the pathway features.
  Ridge was best at both stages among lasso, ridge, SVR and gradient boosting.
- Data: blood; training on 5 studies (4,516 healthy controls); other studies held out entirely.
- Chronological age: cross-validation MAE 2.350 years (Rho 0.977, GO model); 15 independent
  blood cohorts MAE 2.113-6.837 years (Rho 0.677-0.979).
- The comparison is with published clocks (Horvath, Hannum, PhenoAge, GrimAge v2, AltumAge,
  Zhang, DunedinPACE, DamAge, AdaptAge). I found no single elastic net trained on the same data,
  and no random-pathway control for age accuracy (random pathways were used only in the
  disease-pathway permutation test).
- Public: https://github.com/BioTransAI/pathwayAge
- For us: the closest published design to "CpG -> module -> age" for blood and chronological age
  with whole cohorts held out. It does not isolate the value of the grouping.

### 8. Prosz et al. 2024, XAI-AGE (opened: PMC full text)

- Citation: Prosz A, Pipek O, Borcsok J, Palla G, Szallasi Z, Spisak S, Csabai I. Biologically
  informed deep learning for explainable epigenetic clocks. Sci Rep 2024;14:1306.
  doi:10.1038/s41598-023-50495-5. PMCID PMC10789766.
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10789766/
- Units: CpG -> gene -> 3,007 Reactome pathways -> higher pathway levels, as a sparse network in
  the style of P-NET; the prediction is the mean of the outputs of all layers.
- Data: 6,547 samples, 54 cohorts, several tissues; 75% / 25% split (not stated to be by cohort).
- Chronological age: test MAE 2.83 years versus 3.0 for an elastic net (n = 1,619, r = 0.97 for
  both). A fully connected network did better than both in cross-validation, with over 200
  times more parameters. No randomly wired control is reported.
- Public: inference code at https://github.com/Paureel/XAI-AGE
- For us: a hierarchy readout can match an elastic net on a mixed split; the paper's own dense
  network suggests the gain is not specific to the pathway wiring.

### 9. Organ proteomic clocks after 2023 (opened: abstract records only)

- Oh HS, Le Guen Y, Rappoport N, ..., Wyss-Coray T. Plasma proteomics links brain and immune
  system aging with healthspan and longevity. Nat Med 2025;31(8):2703-2711.
  doi:10.1038/s41591-025-03798-1. 11 organ ages from 2,916 Olink proteins in 44,498 UK Biobank
  participants. Results are hazard ratios (for example mortality HR 8.3 with 8 or more aged
  organs; HR 0.44 with a youthful brain and immune system).
- Goeminne LJE, Vladimirova A, Eames A, Tyshkovskiy A, Argentieri MA, Ying K, Moqri M,
  Gladyshev VN. Plasma protein-based organ-specific aging and mortality models unveil diseases
  as accelerated aging of organismal systems. Cell Metab 2025;37(1):205-222.e6.
  doi:10.1016/j.cmet.2024.10.005. Elastic net organ models on over 50,000 people (UK Biobank and
  others), trained on chronological age, mortality and longitudinal data.
- Both are about disease and mortality association. Neither abstract reports a gain in
  chronological-age accuracy from the organ grouping.

### 10. Minor items

- Lee H et al. EnsembleAge Clock. Innov Aging 2025;9(Suppl 2):igaf122.4316 (abstract only,
  opened). An ensemble of published clocks; median absolute error 4.04 years in whole blood
  (GTEx). The abstract states the aim of robustness to training data and assay but shows no
  cross-platform test.
- Ochana B-L et al. Time is encoded by methylation changes at clustered CpG sites. bioRxiv 2024,
  later Cell Reports 2025;44(7):115958 (abstract record opened). Deep sequencing of two loci,
  over 300 blood samples, median error 1.46-1.7 years on held-out samples. Uses read-level
  patterns of adjacent CpGs, which arrays do not provide.
- Li Y et al. Bridging Sequence and Graph Structure for Epigenetic Age Prediction.
  arXiv:2605.10541 (abstract opened). Sequence features gate each CpG before graph convolution
  on a co-methylation graph; test MAE 3.149 years on 3,707 blood samples; the split is not
  described in the abstract.

## Answers to the questions

### Units, training, target, accuracy, public groups (summary table)

| Source | Unit | Target | Chron. age accuracy reported | Groups public? |
|---|---|---|---|---|
| Oh 2023 | organ-enriched proteins | chron. age | figures only | yes (proteins) |
| Sehgal 2025 | methylation PCs per system | mortality | r 0.34-0.8 (BLSA) | no CpG lists |
| Higgins-Chen 2022 | PCs of 78,464 CpGs | old clock output | r 0.9 (50 PCs, FHS) | loadings, yes |
| Ying 2024 | MR-causal CpG sets | chron. age | MAE < 5 y by design | yes (supplement) |
| Levine 2022 | 12 clock-CpG modules | none (reuse) | r 0.016-0.76 by module | unconfirmed |
| Li 2025 | GO / KEGG pathways | chron. age | MAE 2.11-6.84 y, 15 cohorts | yes (code) |
| Prosz 2024 | Reactome hierarchy | chron. age | MAE 2.83 vs EN 3.0 | yes (code) |

### Can this structure become a graph or GNN design for blood-only chronological age?

Yes as a design, with limits.

- Hierarchical pooling (CpG -> module -> readout) is the natural form. Modules can come from
  (a) co-methylation clustering on training studies with a consensus rule (no external data),
  (b) gene and pathway annotation (small public annotation files), or (c) public PC loadings
  (large external files).
- "System" or "organ" levels do not transfer. Systems Age defines systems by clinical
  biomarkers that we do not have; organ proteomic clocks use tissue-enriched expression, which
  has no counterpart among blood CpGs. The nearest blood counterpart is cell-type-specific
  CpGs, and the team's cell-fraction experiments already found no gain there.
- A heterogeneous graph (CpG, module, pathway node types) is possible but in every source the
  useful computation is "pool inside a group, then combine groups". A same-input MLP with a
  group-sparse first layer can do the same, so the control that tests the graph is a RANDOM
  group assignment with matched group sizes, the pooling counterpart of the rewired graph.
- Robust aggregation of sub-clocks (median, trimmed mean, learned gate) is the one piece that a
  single linear model cannot express. None of the sources uses it for chronological age; Oh
  2023 averages bootstrap models, and the others use a linear second stage.

### Is there evidence that module / sub-clock structure improves cross-study accuracy?

Not that I could find.

- PC clocks: better replicate agreement; the authors say batch effects that move many CpGs
  still move PC clocks.
- PathwayAge: good accuracy on unseen cohorts, but no same-data elastic net and no
  random-pathway control for accuracy.
- XAI-AGE: slightly lower MAE than an elastic net on a mixed split; a dense network did better.
- Systems Age, organ proteomic clocks, DamAge / AdaptAge: disease, mortality, interpretation.
- Levine 2022, Horvath 2012: module structure is stable across datasets; nothing on error.

Three points from the team's own diagnostics also argue against an easy gain:
- Module means concentrate the study offset (65-73% of neighbour-mean variance), so pooling
  removes probe noise but keeps the error that leave-study-out measures.
- Given the ElasticNet support, neighbours add less residual age signal than random probes.
- The shared component also carries age, so subtracting it loses signal (3.71 -> 5.66).

## Idea candidates

All chances are for "a GNN that beats ElasticNet under leave-study-out, where the graph is shown
to matter". Each needs a cheap diagnostic first.

### Idea 1. Sub-clock committee with robust aggregation (chance: low)

- Design: split CpGs into K modules (consensus co-methylation clusters fit on training studies,
  K about 20-60). Fit one ridge or ElasticNet sub-clock per module on Horvath-transformed age.
  Get out-of-study predictions by inner leave-study-out. Aggregate by median, trimmed mean or a
  non-negative stacker. GNN form: fixed-assignment pooling network with one age head per module
  and the same aggregators.
- Mechanism: a median over K votes is unaffected by an offset that moves fewer than half of the
  modules. ElasticNet passes every offset through one weighted sum.
- Must be true: study offsets are concentrated in some modules, and most modules alone predict
  age reasonably well. Levine 2022 found single-module correlations from 0.016 to 0.76, so
  many modules will be weak voters.
- Diagnostic first (CPU, about an hour): on development units, compute each module's residual
  shift per held-out study. If the shifts share one direction across modules, stop.
- Controls: random modules with matched sizes; random-subspace ElasticNet ensemble with the
  same K (bagging alone may give the same robustness); plain mean; single ElasticNet; MLP on
  the same inputs.
- Why low: a random-subspace ensemble probably gets the same benefit, so even a gain would not
  show that the real modules matter.

### Idea 2. Consistency-gated aggregation over a module graph (chance: low)

- Design: nodes = modules (K about 50-200), node features = the module's cross-fitted sub-clock
  prediction, its within-module spread and its mean beta. Edges = modules whose sub-clock
  residuals move together across training studies. A small GNN outputs one weight per module;
  the prediction is the weighted mean of sub-clock predictions plus the ElasticNet offset.
- Mechanism: a learned, sample-specific version of the median. The gate can see that a block of
  related modules disagrees with the rest and down-weight the block. That is nonlinear and
  input-dependent, which ElasticNet is not.
- Must be true: offsets in unseen studies resemble the offsets between training studies (about
  35 training studies per fold is a small sample of "offset types"), and stage-2 training
  uses cross-fitted stage-1 predictions.
- Controls: MLP on the K sub-clock predictions (no edges); edges rewired with degrees kept;
  random modules; median aggregation from Idea 1.
- Why low: few studies to learn offset patterns from; validation gains have not transferred to
  held-out cohorts so far; the MLP control may match it.

### Idea 3. Annotation hierarchy pooling, CpG -> gene -> pathway (chance: low)

- Design: P-NET / XAI-AGE style sparse hierarchy or PathwayAge-style two-stage ridge, with the
  ElasticNet prediction as an offset. Needs the Illumina manifest (gene per CpG) and GO, KEGG or
  Reactome gene sets: small public annotation files, no new methylation data.
- Mechanism: pathway scores average many CpGs with the same sign of age effect, so a pathway
  score is less noisy than a CpG; the grouping uses no labels, so it adds no leakage.
- Evidence: XAI-AGE 2.83 vs 3.0 years on a mixed split; PathwayAge 2.11-6.84 years on unseen
  cohorts, without a same-data elastic net.
- Controls: gene sets with CpG memberships shuffled (sizes kept); dense network with the same
  parameter count; ElasticNet on the same CpG universe.
- Why low: annotation groups have no reason to line up with batch structure; the team's STRING
  edges already gave no gain; XAI-AGE's dense network did better than the pathway network.

### Idea 4. External-knowledge module layer from public loadings (chance: low)

- Design: use the public PC-clock loadings (78,464 CpGs) or the Systems Age pipeline (125,175
  CpGs) as a fixed "CpG -> component" layer, then learn the readout. Unlike the internal
  principal components already tried, these directions were estimated on other, larger cohorts.
- Mechanism: brings in information that 4,900 fitting rows cannot estimate (stable shared
  directions), which reduces probe noise.
- Needs: external downloads (large files), a check of CpG overlap with our 180,335, and a
  leakage audit, because the loadings were fit on GEO datasets that may include our test
  cohorts (GSE55763 is used in both papers for reliability).
- Controls: internal PCs with the same number of components; random orthogonal projections;
  ElasticNet on the projected features.
- Why low: the layer is a fixed linear projection, so it is not a graph effect and ElasticNet on
  the same features would share any gain; the PC-clock authors report that batch effects
  remain; our error is mainly study offset, not probe noise.

### What I would not pursue

- Rebuilding organ or system scores from our data: no biomarkers, and the targets are mortality.
- Module-mean subtraction as normalization: already shown to remove age signal.

## Leakage notes for any module design

- Fit clusters, sub-clocks and stackers on training studies only, per fold.
- Stage-2 inputs must be out-of-study predictions (inner leave-study-out), otherwise stage 2
  never sees an offset during training.
- Public module lists and loadings were derived from public datasets; check each against the
  test cohorts before use.
- Per-cohort centering (as in Oh 2023) uses the test cohort's ages and is not available to us.
