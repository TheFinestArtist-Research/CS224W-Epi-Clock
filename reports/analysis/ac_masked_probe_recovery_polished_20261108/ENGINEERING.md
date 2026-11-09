# E16 numerical revision: artifact and execution contract

Implements [PLAN.md](PLAN.md), SHA256 `b69d91ccea9f230d367198d13b34a41d477c362b7126cd0bb414bb255f4d0c18`. Inherit the entire [original engineering contract](../ac_masked_probe_recovery_20261108/ENGINEERING.md), SHA256 `3c2d2751521bdfb078fc51e361dbda76a3e95d8584cceabc61442c4fc0149801`, except the new source identities and added ElasticNet evidence below. Original E16 files and its incomplete run remain unchanged.

## Sources and configuration

The separate runner is `src/masked_probe_polished_context_ac.py`; helper is `src/masked_probe_polished_ac.py`. The source map binds both, `src/config.py`, and the original `src/masked_probe_ac.py`, which must still have SHA256 `b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed`. Do not mutate original module globals to switch recipes. The revised runner retains the original runner's preparation, mask, selection, prediction, weighting and completion code.

Config/describe use the revised `plan_sha256` and separately record `original_plan_sha256=d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043`, `original_runner_sha256=3b76a97915b0d575d8a4cdfef6aaa3152f654619a97d5d93a2e4f5c6faafa690`, the original helper hash, and `original_e16_complete=false`. The completion marker also binds the original plan. The dependency digest includes both helpers and config. Original parent E14 and selected-input metadata pins remain identical; source-only preflight still extracts no beta values.

## Numerical interface and added replay arrays

The reference/panel/pure-prediction API and every original final model array remain compatible. The new low-level `fit_en_alpha(Xc,yc,gram,alpha,initial_coefficient)` returns accepted coefficients, their independent full certificate and stage evidence. Its actual production implementation is used for root's bounded fitting-only feasibility diagnostic.

Per-panel NPZ adds `panel__enet__solver_route`, `accepted_cd_index`, `accepted_polish_index`, `stage_count`, `total_iterations`, and `last_sklearn_gap` within the same `panel__enet__` namespace. Final certificate gap belongs to the accepted vector; its iteration entry is actual cumulative CD sweeps. Last sklearn gap remains a separate solver report.

Ragged actual-attempt arrays use `panel__enet__stage__cd_...` and `panel__enet__stage__polish_...`. They bind target/candidate/block identities, parent-stage links, every CD output coefficient, pre-call coefficient hashes, stage iterations and warnings, direct CD/trial certificates, strict-sign and objective checks, and accepted-stage linkage. Pure numerical arrays, Unicode hashes and explicit masks are preserved by the runner's existing NPZ serializer. No unused 50-stage coefficient blocks are allocated. Exact key/shape/dtype/hash inventories are saved in `discovery.jsonl` and bound by each panel artifact hash.

The independent auditor derives every expected CD input from zero, the preceding accepted alpha, or preceding CD output; verifies its hash; checks full stage/final certificates; verifies each finite polish solve and its support/sign/objective conditions; and confirms rejection cannot change the next recorded input. These checks do not independently rerun sklearn's internal coordinate sweeps or warning generation; those values stay labeled solver reports. They do independently check the coefficients, recurrence and final mathematical certificates.

## Unchanged execution, outputs and weighting

All original files and paths inside each new run are retained: one raw original block per role/unit; reference and three panel model archives; complete validation paths; selected scoring archives; coverage/metric tables; source/input/parent binding; structural progress/failure records; frozen selection barrier; manifest; and completion marker written last. Only the new run/source namespace and additive numeric trace/config fields differ. No original partial result is promoted to this run.

All 15 units' choices remain fixed before the first scoring prediction. Full counts remain 45 panels, 2,037 target-panel tasks, 525 validation candidate rows, 105 selections, 105 scoring method-unit rows and 8,949,640 selected scoring prediction values. Primary weighting, means-first ties and all six advancement contrasts are unchanged. Sample-weighted diagnostics still pool within panel then average panels and units equally, not globally. Standardized diagnostics remain undefined for degenerate fitting targets without excluding their primary beta errors.

Generated serialization tests use only new temporary data and synthetic parent evidence. They retain a complete generated main artifact set for independent audit. Initial helper/runner/auditor suites are each bounded to 60 seconds unless root prospectively increases a bound. Report actual elapsed time, including failures. All original/revised checks, diagnostics, smoke, retries, execution and audit share the existing 5,400-second ledger and absolute deadline; root is the sole real-data launcher. Large result archives are never committed.
