# Numerical amendment to E16 probe recovery

**Numerical specification frozen; source and execution gates remain.** Prepared 2026-11-09 UTC. Incorporate the entire [original frozen E16 plan](../ac_masked_probe_recovery_20261108/PLAN.md), SHA256 `d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043`, except its ElasticNet solver implementation and the additional numerical evidence described here. All scientific sections remain unchanged: all 15 units, 45 masks and 2,037 target-panel tasks; original observations and normalization; seven procedures and objectives; fixed grids/rank; clipping; target/cohort/panel/unit weighting; global validation-selection barrier; complete-scope requirement; and every advancement threshold. There is no new age-model fit, target/mask choice, tolerance relaxation or performance-based scope decision.

The original E16 smoke remains **incomplete**. A fitting-stage ElasticNet call exhausted 50,000 sweeps with a dual gap above its threshold, before validation or scoring predictions. No scoring accuracy was produced or used. Preserve the original sources, run and failure evidence; a successful revised run would be a separately named comparison, not a retrospective completion of E16.

## Fitting-only motivation

The [one-case fixed-support diagnostic](../ac_masked_probe_recovery_20261108/active_support_diagnostic_1/fixed_support_summary.json), SHA256 `1ce4729b0170e2c6d95440872e5cea2feffe043aa8027b73edeea6573af6d118`, used only the captured fitting problem. Its original normalized gap was `2.4359931020062565e-7` against upper bound `1.0100999999999997e-8`. One fixed-support Cholesky solve preserved all 599 active signs and inactive zeros, produced gap `1.2910926339393058e-14` and KKT error `1.429412144204889e-15`, and decreased the same objective by `2.555178291174798e-13`. The solve took 0.00405 seconds; the diagnostic took 2.70388 seconds. No query cache or outcome was read. This supports testing a numerical correction, not claims about predictive benefit, general convergence or total runtime.

## Replacement ElasticNet algorithm

Keep the original centered observed-target fitting rows, objective, rho=.5, alpha_max and descending fractions `[.9,.5,.1,.01]`. The first nonanalytic alpha starts from zero; the next alpha starts from the previous **accepted** coefficient vector. Constant/small-target and alpha_max=0 mean routes remain unchanged.

For each target/alpha, allow **at most 50 sklearn cyclic CD calls**, each with `fit_intercept=False`, `warm_start=True`, `tol=1e-8`, and `max_iter=1000`. Save actual iterations and require their sum <=50,000. Early-returning calls still consume one of the 50 slots. The 1,000-sweep block is a prospective engineering choice, not a choice made from validation/scoring results.

After every call, snapshot its CD coefficients and recompute the full original objective, dual gap, KKT and intercept certificates from direct Xc,yc residuals. Accept immediately if all final conditions below pass. Otherwise attempt exactly one fixed-support/current-sign Cholesky polish for a nonempty active set. With `A={j:b_CD[j]!=0}` and `s=sign(b_CD[A])`, solve

`(Xc_A.T@Xc_A/n + alpha*(1-rho)*I) b_trial[A] = Xc_A.T@yc/n - alpha*rho*s`,

and set all inactive coefficients to exact zero. Accept only if every active sign is strictly preserved (`s*b_trial[A]>0`), inactive zeros remain unchanged, all original full certificates pass, and

`P(b_trial) <= P(b_CD) + 1e-12*max(1,abs(P(b_CD)))`.

Both objectives use their own direct full-X residuals. No support pruning/addition, sign correction, repeated polish or penalty change is permitted. An empty support is checked as the zero vector; if uncertified, skip the solve and continue CD. Finite sign/objective/certificate failures discard the trial without mutating the last CD coefficients or model state. The next block starts from that last CD vector. An accepted vector terminates the candidate and seeds the next alpha.

Factorization errors, nonfinite arithmetic and warnings other than a block's sklearn `ConvergenceWarning` are fatal. Record each `ConvergenceWarning` as intermediate solver evidence; it neither establishes nor overrides final convergence. Absence of a warning is not a certificate. Failure to accept within the bounded loop stops the run as incomplete; no target is dropped and no alternate alpha is selected to rescue it.

## Unchanged full acceptance thresholds

For the final candidate define `ell=alpha*rho`, `eta=alpha*(1-rho)`, `r=yc-Xc@b`, and `P=r.T@r/(2*n)+ell*sum(abs(b))+eta*(b.T@b)/2`. Independently calculate the normalized augmented-Lasso dual with `d=Xc.T@r/n-eta*b`, `c=min(1,ell/max(abs(d)))` (c=1 for zero denominator), and

`D=c*(yc.T@r)/n - c*c*(r.T@r+n*eta*(b.T@b))/(2*n)`.

Retain the signed value `gap=P-D`, without clipping negative roundoff. Require finite arithmetic, `-1e-12 <= gap <= 1.01e-8*mean(yc*yc)+1e-12`, and absolute intercept gradient <=1e-10. With `g=Xc.T@(Xc@b-yc)/n+eta*b`, require full KKT infinity norm <=1e-6: active coordinates use `abs(g+ell*sign(b))`; exact zeros use `max(abs(g)-ell,0)`. Recover the unpenalized intercept with the original centering. These are the original objective and thresholds; the final direct certificate must never be replaced by the last sklearn-reported gap for a different vector. Ridge and PCA arithmetic are unchanged.

## Evidence, review and execution gates

Use separate revised helper/runner/auditor files and output directories. Bind all transitive scientific code, including the unchanged original helper SHA256 `b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed`, the new helper, runner and config. Do not modify original E16 files. Keep the original lossless input and independent selected-cell source checks, all masks/model states/paths, the global all-selections-before-scoring barrier, and marker-last completion protocol.

Save final accepted coefficients/intercepts, acceptance route and block, actual cumulative CD sweeps, and the final direct certificate separately from sklearn's last gap/iterations. Save every actual CD output coefficient vector, its pre-call coefficient hash, and per-block iterations, reported gap/warnings and direct objective/gap/KKT/intercept. The expected input vector is derivable from zero, the preceding accepted alpha, or the previous CD output after a rejected polish. Save every finite polish trial with its parent CD-stage index, support/sign and certificate checks, objective delta/allowance and decision. Use ragged actual-attempt records, not 50 padded coefficient slots; numeric NPZ only, with large results excluded from commits. This permits independent stage-certificate, accepted-polish and continuation checks without refitting CD. Internal sklearn sweep/warning reports remain identified as solver reports.

Before any new comparison: exact agreement on this amendment; independent mathematics/implementation review; source/environment/input freeze; generated tests of all acceptance/rejection/empty/fatal routes, exact warm starts and iteration limits; and independent artifact replay. Preserve all original leakage, graph, weighting, scope and completion tests. Initially bound each helper, runner and auditor generated suite to **60 seconds**, unless root prospectively raises its bound within the shared ledger. Subagents perform no real-data fits.

After freeze and generated checks, root may run one bounded fitting-only feasibility diagnostic of the **captured target's complete fixed four-alpha path from zero using the actual revised production helper**. Root fixes its wall bound before launch. It may assess certificates, iterations, runtime and memory only; it does not inspect query data or accuracy. A revised seed0/fold0 smoke must then exercise the unchanged complete revised recipe as a correctness/resource gate. No performance result chooses the solver or scope.

The **same cumulative 5,400-second cap** includes original E16 and all revisions: generated checks, diagnostics, smoke, retries, full execution and independent audits. Root's ledger snapshot is **197.140818 seconds consumed as of 2026-11-09 03:26 UTC**; this is not a fresh allocation. Keep four CPU/BLAS threads, float64, existing libraries, root as sole launcher, audit reserve and the absolute **2026-11-09 08:58:46 UTC** deadline. Earlier model-only projections and one fast polish do not guarantee revised full runtime. Numerical/resource exhaustion leaves this comparison incomplete. Further numerical changes require separate prospective agreement; the original scientific scope and failure record remain intact.

## Freeze record

Root and the independent mathematical reviewer accepted the exact draft SHA256 `d3cb6bb569b4d0e974f4e25a8e55b78856036c16259f22a97444888ce6a9fead`. Argon explicitly agreed to that hash in message `a47cb5a9-2c5f-587f-a69d-3ef114e1a464`. Only the title/status and this record differ from the accepted draft. Source, generated verification and fitting-only feasibility remain required before comparison execution. Original E16 remains incomplete.
