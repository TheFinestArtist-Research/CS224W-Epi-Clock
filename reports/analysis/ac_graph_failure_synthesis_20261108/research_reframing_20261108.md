# Reframing: recovering missing clock probes

Research recommendation following the user's request; not a frozen experiment plan or a claim that graphs will win. The E15 full launch was held before any E15 outcome inspection. Its smoke completed and passed independent correctness audit; its accuracy was not interpreted. No missing-probe experiment has been launched.

## Recommended question

**Can a sparse CpG graph recover missing clock measurements in unseen studies, and does that recovery preserve age-prediction accuracy?**

Completed results justify deprioritizing a broad search for another small complete-input age-MAE gain. They do not establish an information ceiling. Correlated probes can be redundant when both are observed and useful when one disappears. A dense imputer also has access to those neighbors: the graph hypothesis is that restricting reconstruction to local relationships reduces estimation error or transfers better across studies.

[E13](../ac_frozen_input_denoise_20261108/README.md) smoothed anchors that remained observed; its PCA backup used the query anchor itself. It did not test missing-anchor recovery. [E14's plan](../ac_sample_retrieval_20261108/PLAN.md) explicitly excluded missing-probe robustness. The completed [experiment ledger](README.md) contains no documented masked-probe or actual assay-panel comparison.

| Other possible question | Assessment |
| --- | --- |
| Fewer age labels | Plausible, but label scarcity needs a practical rationale. All age-informed screening, EN support and representation fitting must respect the smaller label budget. |
| Transfer between studies | Already central to the evaluation. A new question needs a specified new adaptation setting or shift. |
| Biological interpretation | Valuable if explanations are faithful, stable and independently validated. Enrichment against graph-construction annotations is circular. |

## Published context

[GRAPE, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/dc36f18a9a0a776671d4879cae69b551-Abstract.html), uses observation–feature graphs for missing-data recovery and downstream prediction. Its tabular benchmarks motivate the task, without establishing bulk-methylation performance or our study-exclusion regime. Its use of query datasets also requires care when defining an individual-prediction deployment boundary.

[GraphCpG, Bioinformatics 2023](https://pubmed.ncbi.nlm.nih.gov/37647650/), supplies a methylation-specific graph example in sparse single-cell data, a different setting from bulk arrays.

Strong nongraph alternatives matter: [methyLImp](https://pubmed.ncbi.nlm.nih.gov/30796811/) uses linear regression and evaluates consequences for methylation-age estimation; [MOREL, Bioinformatics Advances 2026](https://pubmed.ncbi.nlm.nih.gov/41782682/), addresses systematic array missingness with multi-output regression and neural methods. Missing-probe recovery itself is not a new contribution. No author code or new dataset was downloaded or executed.

## A useful comparison

First specify the deployment problem: a known reduced panel permits refitting an age model on available probes; unexpected probe loss makes a frozen clock plus reusable reconstruction operationally meaningful. Do not exclude available-panel refits merely to favor the graph.

Fix omitted columns, missingness levels and averaging weights before outcomes. Apply a panel omission across held-study participants. Do not select targets for favorable graph connectivity. The proposed first study uses random whole-column loss only. Independent coordinate checks found that E13's real outside-to-support edges were 91.86% inter-chromosomal when pooled, or 91.64% averaged equally across units. Thus the relevant locality is correlation locality; genomic proximity and co-regulation are not established. These historical statistics do not describe the new target-conditional graph. Co-masked outside-S probes must also disappear from available inputs. Removing only clock anchors while preserving every outside neighbor would test a narrower backup setting. Synthetic column omissions establish that limited robustness claim; actual assay transfer needs verified platform masks and appropriate measurements. Absence from the Zhang reliability table has not been established as probe QC failure and is not used as a failure mask.

Compare identical available-probe information using fitting participants only:

- Sparse graph-local regularized reconstruction, initially simple enough to avoid a new neural optimizer confound.
- Dense multi-output ridge and conditional low-rank reconstruction.
- Lasso or ElasticNet reconstruction over all available probes, to distinguish graph locality from data-driven sparsity. Give it the same validation information and report its realized support sizes.
- A mask-aware neural reconstruction/predictor if claiming a GNN advantage.
- Mean filling as a floor, and available-panel EN/MLP refits where operationally permitted.
- Rewires matched on source usage and target degree after the imposed column mask; retain isolated targets. Natural per-query missingness may leave different observed-source counts, which must be reported.

No hidden query value or co-masked value may enter imputation. PCA may learn loadings on complete fitting rows, but query coordinates must use observed entries only. Validation/scoring cohorts and any distinct-mask generalization claim need explicit boundaries. All comparators receive the same allowed reference information.

Name the primary outcome before fitting. Reconstruction error on originally observed withheld values can establish a probe-recovery result. **An improved-clock claim additionally requires better age accuracy against strong alternatives under the fixed missingness distribution.** Report cohort and sample weighting separately and include the clean-input condition.

Average reconstruction-error rankings do not mathematically order downstream age error: probes have different influence and errors covary. A two-stage resource gate is a practical rule, not proof that downstream improvement is impossible. Likewise, fewer inputs or lower compute at comparable accuracy is a separate efficiency claim requiring a predeclared tolerance, not a replacement success criterion after an accuracy loss.

## Existing-data feasibility

The [existing matrix](/home/anna_intercellular_ai/DBDS/Data/README.md:96) has 7,418 samples and 180,335 common CpGs, preserving NaNs. Source review of [construction](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/src/build_common_cpgs.py:59) supports identifying finite observed entries before imputation. Pre-existing NaNs have no reconstruction truth and must not become targets.

Saved rows and screen column identities identify each unit's full 2,000-probe block. Existing inputs can support full-panel-to-missing-anchor recovery without downloads, Data rebuilds, new screening or original-backbone training. Historical [preparation](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/src/baseline_elasticnet.py:171) can be replayed, but exact continuity must be checked against saved full-matrix hashes and lossless S caches: original fill/center/scale parameters were not exported. Alternatively, a new fitting-only normalization must be declared explicitly for the new task.

E14's S-only caches contain already-imputed/scaled values. A cache-only prototype measures prepared-entry recovery, not observed-beta imputation. S was age-selected, so an imputer whose loss uses no ages still belongs to an age-informed pipeline.

The strict common-probe intersection suppresses much natural assay mismatch. Existing annotation resources do not establish an EPICv2 transfer benchmark. Synthetic omission of observed common-panel values is feasible; real assay transfer is not yet established. These repeatedly inspected participants also remain development evidence after a task change.

Review inputs: root's completed-report and primary-literature review; read-only assessments by `retrieval_design_review` and `recent_diagnostics`; Claude's messages `d298b664-8dfb-510c-98be-955def8661d4` and `c29a2633-5620-5c1f-be31-6bc52fa16097`, with root's corrections `f072b254-a077-5653-ac37-930241da66a3`. Source/documentation and file metadata were inspected; no matrix scan or reconstruction fit was performed for this recommendation.
