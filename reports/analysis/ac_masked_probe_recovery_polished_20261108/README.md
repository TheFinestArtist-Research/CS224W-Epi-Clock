# Can a CpG graph recover missing clock probes across studies?

**Status: the revised smoke is incomplete after 303.53 seconds. It stopped during panel-0 fitting when another ElasticNet candidate exhausted 50 blocks without certification. No validation/scoring predictions or reconstruction-accuracy conclusion are available.**

The completed age-prediction experiments motivate a different question: when a clock probe is missing, can its correlation neighborhood reconstruct that measurement better than strong alternatives? A correlated measurement can be redundant with an observed anchor and useful when that anchor disappears. That rationale does not guarantee a graph advantage over methods using the same available measurements.

This study tests graph-local ridge reconstruction against two degree-matched rewires, dense ridge, all-probe ElasticNet, conditional PCA and fitting means. It omits 10% of the 2,000 screened columns, including all co-masked potential neighbors, and evaluates every omitted probe in the inherited clock support. It uses all 15 inherited development units, three masks per unit and 2,037 target-panel tasks. The primary is cohort-balanced squared error on originally observed beta values. All methods receive the same permissible query information.

The [fixed plan](PLAN.md) incorporates the original scientific comparison without changing its masks, targets, methods, grids, weighting or advancement thresholds. Advancement requires at least 2% lower aggregate error than every control, improvement in every seed mean, and at least 12 of 15 paired unit wins against each control. These are practical screening rules, not independent statistical significance tests.

The [original E16 smoke](../ac_masked_probe_recovery_20261108/README.md) stopped during fitting because its ElasticNet solver did not reach the required numerical precision. It remains incomplete and supplies no reconstruction result. The prospective numerical amendment preserves the objective and thresholds while using bounded coordinate-descent blocks and a checked fixed-support solve. A fitting-only check of the previously failing target passed all four penalty settings from zero initialization; that demonstrates one-case numerical feasibility, not accuracy or full-run feasibility.

The revised helper, runner and independent auditor have passed generated-data checks, including the complete serialized pipeline, withheld-input boundaries, rejected solver steps and independent replay. These checks did not establish convergence on every real fitting problem. The full comparison has not launched; the new fitting failure needs diagnosis. All attempts and audits share the original 5,400-second execution budget.

This is a graph-local regression study, not evidence of GNN superiority. Synthetic random column loss does not establish real assay transfer. The reused development participants do not become independent confirmation because the endpoint changed. Better probe recovery would justify a separately specified age-robustness comparison; it would not itself establish improved age prediction.

Details: [scientific amendment](PLAN.md), [artifact and audit contract](ENGINEERING.md), and [execution ledger](/home/anna_intercellular_ai/DBDS/agent_exchange/codex-argon/execution_e16_20261108.json).
