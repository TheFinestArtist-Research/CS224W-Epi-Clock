## Statistical details behind the article

Exact statistics and methodological details accompanying the article. Figure numbers refer to the article. These are the original reported results, not new experiments.

### Development evaluation

The original experiments reserve whole cohorts for testing. Our later comparisons reuse development data. Each of 15 rounds—three split seeds times five folds—sets aside its original test group, called the outer-test fold. The remaining data form six cohort groups: four for fitting, one for validation and one for scoring. These rounds produce no new outer-test predictions. ElasticNet selects the sites used by the follow-up neural models within this process.

### Original graph-control test

**Original test details.** We used ten fitting seeds, five held-out folds, all 44 ComputAgeBench cohorts, 2,000 CpGs, two GCN layers and 32 hidden channels. The 90% intervals for control-minus-real error, giving each cohort equal weight, were [−0.146, 0.229] years for rewiring, [−0.039, 0.259] for random edges and [−0.180, 0.121] for empty edges. Neither predeclared rule for favoring the real graph or a control was met.

Giving each person equal weight instead, GCN and this run's 2,000-CpG ElasticNet gave **4.416 ± 0.349 versus 3.353 ± 0.120** years (mean ± SD across ten seeds). GCN checkpoints used validation age MAE; ElasticNet's penalty used validation mean-squared error.

### Published-clock decision rule

For three published clocks, we used a different collection: **37 studies and 3,707 samples**, with five held-out folds and one run per version. A difference counted only if a study-equal 95% interval excluded zero **and** the person-weighted error gap exceeded 0.35 years in the same direction.

These comparisons were not adjusted for their number; “no clear difference” does not establish equivalence.

### Tuning and blends (Figure 5)

**Figure 5. Tuning keeps the plain-network comparison ahead.** Across 15 development evaluations, mean ± SD of the three five-fold seed averages: MLP **3.549 ± 0.695**, real GCN **3.753 ± 0.612**, ElasticNet **3.759 ± 0.813** years. Linear searches had a different budget; the historical MLP used one repetition. Additional blend results, not shown here: validation-weight linear–MLP/linear–GCN errors **3.497/3.625**; fixed 50/50 errors **3.527/3.611**. The fixed graph blend's real-minus-rewired gap was **−0.001** years, not evidence of equivalence.

### Separate fitting/validation rotations

We also averaged predictions from five fitting/validation allocations, keeping scoring groups fixed. The plain network again had lower mean error; graph-control differences went both ways. These rotations changed fitting and selection, so their difference from Figure 5 cannot be attributed to averaging alone.

**Separate rotation results:** MLP **3.234 ± 0.708**, real GCN **3.419 ± 0.878**, ElasticNet **3.475 ± 0.929** years in cohort-mean MAE. These used one fixed neural configuration and repetition and are not plotted in Figure 5.

### Matched reference-feature and penalty settings

We tested adding measurements from other CpGs chosen for weak age correlation in the fitting data, called reference features. We also tested a penalty discouraging study-related differences in learned signals after allowing for age. Baselines received matching measurements; the plain network used the same penalty. Real groups did not consistently have lower mean errors than scrambled groups. The plain network had lower mean error in all four settings.

**Figure 6. Biological groups and matched controls.** Without reference features or the cohort penalty, cohort-mean age MAE was **3.730 ± 0.562** years for real modules and **3.525 ± 0.687** for MLP. Values are means ± SD of the three five-fold seed averages across 15 development evaluations. The ElasticNet comparison has no added cohort penalty; it retains its own L1/L2 penalties and is reused across penalty settings. The added penalty does not establish causal adjustment.

### Missing-value evaluation

Every method fed its filled-in measurements through the same frozen plain-network clock. Clock selection used complete data; filling-method settings used masked validation data. Methods restored observed values and clipped filled values to 0–1. We measured resulting **age error**, not reconstruction accuracy. In course terms, filling each CpG is node-level prediction; one age per person is graph-level prediction.

### Missing-value results (Figure 8)

**Figure 8. All 14 filling methods and the complete-data reference.** Cohort-mean MAE across all 15 development evaluations: real diffusion **10.995 ± 3.197**, mask-aware real GNN **9.670 ± 1.901**, panel Ridge **5.495 ± 0.967**, dense Ledoit–Wolf **5.508 ± 0.950**, mask-aware MLP **7.887 ± 0.821**, mean filling **16.122 ± 1.384** years. The complete-data reference is unavailable on a sparse panel. We make no findings here from other masks or reconstruction error.

### Native 27K results (Figure 10)

**Figure 10. All 13 methods for filling missing values on native 27K data.** Study-equal MAE: real diffusion **8.964 ± 1.858**, mask-GNN **8.265 ± 0.909**, mask-MLP **7.106 ± 0.424**, panel Ridge **7.487 ± 1.439**, dense Ledoit–Wolf **7.507 ± 1.437** years. Dots and bars show three fitting seeds and their SD.

### Benchmark clocks (Figure 1)

We combined platform results by sample count within studies, then weighted studies equally.

**Figure 1. Standalone clocks on the benchmark.** On 2,830 healthy-control samples from 40 studies, exact mean age errors in years were: linear model (ElasticNet) **5.786 ± 0.304**, plain neural network (MLP) **5.865 ± 0.204**, and real-graph clock (GCN) **6.339 ± 0.139**. These are means ± SD across three fitting seeds, using study-equal MAE. The benchmark had been inspected earlier, so this evaluation remains exploratory.

### Validation-selected blends

Validation-selected weights assigned everything to the MLP or real GCN in all three final fits: these “blends” reproduce their neural component's predictions exactly. Fixed 50/50 blends remain different comparisons. All weights were fixed or selected before benchmark scoring.

### Fixed 50/50 blends (Figure 9)

**Figure 9. Fixed blends, with every graph control retained.** Study-equal age MAE across three fitting seeds was **5.724 ± 0.184** years for ElasticNet–MLP and **5.944 ± 0.097** for ElasticNet–real-GCN. Separately, the paired linear–MLP blend minus ElasticNet difference was **−0.062 ± 0.183** years. Each ± value is the SD across the three fitting seeds; the paired difference's SD describes the seed-level differences, not either model's errors in isolation.

### Subgroup results

Here, every person within a subgroup has equal weight, and we average three fitting seeds. These overlapping groups are not independent tests of an age or platform effect. Across ElasticNet, MLP and real GCN, mean errors were **3.77–6.02 years on 450K/EPIC**, versus **about 13.5–13.8 on mean-filled 27K**. The platform groups contain different people.

**Subgroup details.** GCN minus MLP was **−0.01 years** under age 20 (41 people), **+0.22 at 20–40**, **+0.43 at 40–60** and **+0.72 at 60+**; it was **+0.03** on GPL8490/27K (103 people). GCN minus rewired ranged from **−0.26 to +0.77 years**. For final-fit ElasticNet, mean ± SD ranged from **4.79 ± 0.53 to 6.66 ± 0.58** years across four age bands and **3.77 ± 0.34 to 13.79 ± 0.34** across five platforms. These subgroup-pooled errors differ from the headline study-equal metric; the SDs are not SDs of paired model gaps.

### Explanation provenance and limitations

**Explaining predictions.** Earlier analyses compared ages, platforms and tissues, and ranked CpGs with Integrated Gradients: an input's contribution relative to a reference input. All 15 relational-GCN attempts with GNNExplainer, another explanation tool, failed. We reuse saved explanations, not regenerated checkpoints or rankings. Attribution is not causation, and testing against genes used to build a graph would not be independent validation. These historical checks and the separate age-acceleration analysis—whether predicted age is unusually high or low for a person's chronological age—address different questions from the final benchmark.

Across all **540 GenAge and CellAge tests on those saved rankings**, we found no significant excess of aging-related genes among top-attributed genes after joint Benjamini–Hochberg correction (**all q = 1.0**). This does not show that aging biology is absent.
