# Recovering missing clock probes across studies

Status: the frozen one-unit smoke stopped on an ElasticNet convergence warning. The original E16 recipe is incomplete; it has no completed accuracy comparison and the full run was not launched. Generated checks and metadata preflight passed, but did not establish convergence on real fitting data. No project-data reconstruction performance has been interpreted.

The new question is whether a probe's correlated neighbors help recover its measurement when that probe is missing in a held-out study. Correlation that is redundant for complete-input age prediction can provide a backup under probe loss. Dense regression and ElasticNet can use the same backup information, so the comparison tests whether restricting reconstruction to a sparse neighborhood is useful.

The primary method is correlation-screened ridge regression: up to 16 fitting-derived neighbors predict each withheld clock probe. This is a test of graph locality, with no neural-network superiority claim. Its endpoint is squared error in methylation beta units, not age error in years. A recovery improvement would require a separate downstream clock comparison before any claim of better age prediction.

## Fixed comparison

[The frozen plan](PLAN.md) uses all 15 inherited study units, three seeds and five folds. In each unit, predetermined masks remove 10% of the 2,000 screened columns, including any co-masked backup probes. All 2,037 masked support-target/panel tasks are retained. Only originally observed values supply reconstruction truth; fitting, validation and scoring studies remain separate.

The six comparators are two graphs with preserved source usage and target degrees, dense ridge, all-input ElasticNet, conditional PCA and fitting means. They receive the same fitting-reference information and permitted query observations. Each method selects its setting on validation studies. All settings are fixed before scoring predictions begin.

Primary error gives equal weight to cohorts within each target, targets within each panel, the two scoring panels and the 15 units. Thus panels with different target counts still receive equal weight. Advancement requires at least 2% lower overall error than every comparator, improvement in all three seed means and at least 12 of 15 paired units for every comparator. These are prospective practical thresholds, not independent significance tests.

## Execution and review

Root owns launching and final signoff. Separate internal agents authored the numerical helper, runner and independent auditor. Claude and Argon both agreed to exact draft SHA `4cf3b3627ff825cb26ad5d61de829155c3356de32be7ec273622b9e2f3b3781e`; the final plan SHA is `d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043`. [Agreement record](provenance/peer_agreements.json).

The execution cap is 90 minutes on four CPU threads, including generated checks, smoke, retries and audit, and no later than the existing session deadline. The [engineering contract](ENGINEERING.md) specifies output evidence and independent replay. The auditor checks original selected data blocks, graph construction, numerical optimality, predictions, validation choices and error aggregation.

## Interpretation boundaries

This is synthetic whole-column loss on common-panel probes and repeatedly inspected development participants. It does not establish natural QC recovery, actual assay transfer, co-regulation, an independent confirmation result, or a GNN advantage. Failing the fixed screen closes this particular reconstruction proposal; incomplete execution is not a negative accuracy result. No favorable subset or replacement metric changes the fixed decision.

The [reframing rationale](../ac_graph_failure_synthesis_20261108/research_reframing_20261108.md) connects this question to the completed age-prediction experiments and published imputation work. E15's full age-retrieval experiment remains held; its completed smoke was audited for correctness without interpreting its accuracy.
