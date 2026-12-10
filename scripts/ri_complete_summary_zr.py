"""Summarize fully completed internal-development model families with paired references."""
import argparse,json,math,statistics,os
from pathlib import Path


def atomic_text(text,path):
    """Publish a complete report without exposing a partially written table."""
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(text,encoding='utf-8')
    os.replace(tmp,path)


def summarize(run):
    """Require all 15 fixed units per method and report descriptive three-seed means."""
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest['units']!=15:
        raise RuntimeError('Summary requires the registered 3-seed by 5-unit design')
    files=['cpu_results.json','ri15_results.json','neural_results.json','graph_results.json',
           'ri21_results.json','ri01_results.json','ri18b_results.json','ri07b_results.json','ri16_results.json','ri01b_results.json','ri16b_results.json','ri09d_results.json','ri18d_results.json','ri21b_results.json','ri11d_results.json','ri07c_results.json','ri04d_results.json','ri05e_results.json','ri01c_results.json','ri18f_results.json']
    grouped={}
    nscore={}
    for u in range(15):
        unit=run/f's{u//5}_f{u%5}'
        audit=json.loads((unit/'integrity_audit.json').read_text())
        nscore[u]=audit['rows']['sc']
        for filename in files:
            if not (unit/filename).exists():
                continue
            for row in json.loads((unit/filename).read_text()):
                values=grouped.setdefault(row['model'],{})
                if u in values:
                    raise RuntimeError('Duplicate method/unit result')
                if not all(math.isfinite(row['score'][key]) for key in ['cohort_mae','pooled_mae']):
                    raise RuntimeError('Nonfinite result')
                values[u]=row
    baseline=grouped['enet']
    if len(baseline)!=15:
        raise RuntimeError('Original EN reference is incomplete')
    summaries=[]
    fallbacks=[]
    for model,values in grouped.items():
        if len(values)!=15:
            continue
        by_seed=[]
        for seed in range(3):
            indices=list(range(seed*5,seed*5+5))
            by_seed.append(dict(seed=seed,
                cohort_mae=statistics.mean(values[u]['score']['cohort_mae'] for u in indices),
                observation_pooled_mae=sum(nscore[u]*values[u]['score']['pooled_mae'] for u in indices)/sum(nscore[u] for u in indices),
                delta_cohort_vs_original_enet=statistics.mean(values[u]['score']['cohort_mae']-baseline[u]['score']['cohort_mae'] for u in indices)))
        row=dict(model=model,n_units=15,seed_values=by_seed,
            cohort_mae_mean=statistics.mean(v['cohort_mae'] for v in by_seed),
            cohort_mae_seed_sd=statistics.stdev(v['cohort_mae'] for v in by_seed),
            observation_pooled_mae_mean=statistics.mean(v['observation_pooled_mae'] for v in by_seed),
            observation_pooled_mae_seed_sd=statistics.stdev(v['observation_pooled_mae'] for v in by_seed),
            delta_cohort_vs_original_enet=statistics.mean(v['delta_cohort_vs_original_enet'] for v in by_seed),
            units_lower_cohort_error_than_original_enet=sum(values[u]['score']['cohort_mae']<baseline[u]['score']['cohort_mae']-1e-6 for u in range(15)))
        if all('converged' in values[u] for u in range(15)):
            row['converged_units']=sum(bool(values[u]['converged']) for u in range(15))
        summaries.append(row)
        if model.endswith('_validation_blend'):
            violations=[u for u in range(15) if values[u]['val']['cohort_mae']>baseline[u]['val']['cohort_mae']+1e-6]
            if violations:
                raise RuntimeError(f'Validation zero-weight fallback violated: {model}, units {violations}')
            fallbacks.append(dict(model=model,validation_nonworsening_units=15,
                scoring_worse_than_original_enet_units=sum(values[u]['score']['cohort_mae']>baseline[u]['score']['cohort_mae']+1e-6 for u in range(15)),
                nonzero_neural_weight_units=sum(values[u]['weight']>0 for u in range(15))))
    summaries.sort(key=lambda row:row['cohort_mae_mean'])
    result=dict(scope='ComputAgeBench exploratory internal cohort-disjoint development scoring; no new outer-test or benchmark predictions',
                means='Mean of five unit-cohort MAEs per split seed; mean and sample SD across seeds 0,1,2',
                completed=summaries,incomplete={m:len(v) for m,v in grouped.items() if len(v)!=15},
                validation_fallback_checks=fallbacks,
                preparation_selection_boundary='Fit-row screen/transforms and EN coefficient paths; validation-MSE alpha and resulting support; repeated inner-validation selection; fixed scoring excluded')
    atomic_text(json.dumps(result,indent=2),run/'complete_family_summary.json')
    lines=['# Complete internal-development model families','',result['scope']+'.', '',
      'Each included row has all 15 fixed units (3 split seeds x 5 units). Configuration, epoch and blend selection used validation only. Unfinished families are excluded from this comparison.', '',
      '| Model | Unit-cohort MAE, mean +/- split-seed SD (years) | Observation-pooled MAE (years) | Unit-cohort difference vs original EN |',
      '|---|---:|---:|---:|']
    for row in summaries:
        lines.append(f"| {row['model']} | {row['cohort_mae_mean']:.4f} +/- {row['cohort_mae_seed_sd']:.4f} | {row['observation_pooled_mae_mean']:.4f} | {row['delta_cohort_vs_original_enet']:+.4f} |")
    lines+=['','Unit-cohort MAE averages five unit-specific cohort means within each split seed and then summarizes three seeds. Observation-pooled MAE pools scoring observations within a seed by scoring-row count, then averages the three seed estimates. Samples/cohorts can recur across development units; those repeated observations are retained. These descriptive values do not establish independent outer-LSO performance, significance, equivalence or graph benefit.', '',
      'Original EN uses top-2000 fitting-row mean-imputed screening; its coefficient path is fitted on fitting rows and alpha is selected by inner-validation transformed-age MSE. Random inner parts generate training crossfit predictions, not alpha selection by random CV. Support models inherit the nonzero coefficients at that validation-selected alpha, so the support depends on validation labels; the same validation is reused for neural checkpoint/LR/mixture selection. Fixed scoring cohorts remain excluded from these choices. Transform/isolation audits condition on the selected support. RI-21 pooled2000 uses pairwise-complete screening and cached float32 fitting targets; it is not necessarily the same panel as the original EN. The all-unit panel audit found 1993-2000 common CpGs. Pooled-panel comparisons include screening and learner changes. New extended/weighted EN results are separate references with a larger search budget.', '',
      'Legacy RI03 graph rows cover a one-layer width-16 GCN and real/rewired/ER/empty controls. RI04D instead uses a one-layer width-16 signed relation-mean residual model, node identity4, rank4 readout and a raw-input linear skip on the exact RI21 union2000 panel. Its signed/unsigned/sign-shuffled/degree-rewired/empty/MLP arms select their own validation epochs and learning rates with equal fit budgets. The MLP has130130 parameters versus18961 for the graph model; this is not a capacity-matched architecture comparison. RI05E and RI06E retain these paired inputs, architectures, seeds and choices but use raw-year Huber delta3; RI06E additionally uses inverse-square-root fitting-cohort-size weights normalized to fitting mean1. Evaluation weights are unchanged. These late exploratory comparisons do not cover all graph architectures. RI-19 is a pairwise-loss ablation, not a complete MAPLE reproduction. Histogram boosting is a proxy, distinct from actual LightGBM. RI-18B has a separate registration and unequal parameter counts.']
    lines+=['','RI-07B is a post-hoc development ensemble extension. All 15 parent prediction exports existed at its registration; earlier partial component outcomes and the CPU summary had been inspected. Mixture rules were recorded before their combination metrics were read. ri07b_registration_audit.json records that timing. It is not a prospective or independent confirmation study.']
    lines+=['', 'RI01/RI06 retain the registered 5000-iteration, tol=1e-4 fits, including capped candidates. ri01_replay_audits.json reports selected-candidate caps for completed units; completion does not assert convergence. RI01B separately refines the fixed selected configuration at tol=1e-6 for at most twenty 5000-iteration blocks, with no fresh validation search. Its result rows explicitly record convergence; a capped result is not claimed converged. RI01C carries the52 converged RI01B parents unchanged and separately continues the8 capped fixed configurations for up to80 additional5000-iteration blocks. It retains the same tolerance and no new validation search; it is not a converged reranking of the original grid. All15 units and any remaining caps stay in the report.', '', 'RI16 validation fields are means of separate out-of-fit rotation validation metrics, not validation of the final five-rotation ensemble. Scoring group 1 is excluded from every rotation fitting set.']
    lines+=['', 'RI09-D/RI10-D use a fresh fit-only-support MLP parent with fixed100 epochs and strict cohort-crossfit residuals; this is not the earlier validation-selected-support RI02 parent. Real GNN and MLP corrections select their own validation epochs/gates, and graph controls inherit real epochs/gate. The parent stays frozen. RI11-D/RI12-D similarly freeze fresh two-stage fixed-alpha linear parents; they refit on the fit-only selected support, distinct from original full-screen EN. Their parent fits do not select penalty or iteration count using validation labels. A zero correction gate reproduces its own parent exactly.', '', 'RI18-D changes official PLE member loss from MSE to Huber delta1 in normalized transformed-age units, with paired inputs/bins/architecture/LR grid/seeds. Standard Huber also changes the near-zero gradient scale relative to MSE; this compares loss recipes, not a gradient-scale-controlled robustness mechanism. RI16-B and RI18-D validation summaries average separate own-rotation validations, not final-ensemble validation. Five-rotation ensembles use greater fitting-cohort coverage than a single rotation; gains combine coverage and diversity. RI18F compares raw-year Huber delta3 and raw-year MAE on the same official PLE-TabM rotation caches/bins/seeds and two-LR budget. Individual-member losses differ in units and gradient scaling; this is a recipe comparison. Predictions retain transformed-member/replica/rotation means for paired interpretation. Secondary fixed-half blends use an unchanged5rotation HuberMLP parent chosen after earlier outcomes; no whole-ensemble validation or weight search is available. Their null validation fields are intentional, and a tested zero-weight endpoint preserves that frozen parent exactly without guaranteeing scoring nonworsening for a nonzero blend.', '', 'RI21-B compares PLE TabM with plain RI21 TabM on the exact three existing2000-CpG panels, fixed LR.001 and seeds62000+rep. Parameter counts differ. All these extensions are late exploratory internal-development studies. Complete table coverage and independent replay evidence are separate: see per-family replay audits; no significance or external generalization is inferred from small descriptive differences.']
    lines+=['', 'RI07-C fixes equal weights before computing its new mixture metrics, but all completed component outcomes were already known and component choice is adaptive. It averages transformed predictions from five-rotation Huber MLP and PLE MSE/Huber parents; no weight search is performed and all three registered mixtures are retained. Whole-ensemble validation is unavailable, so validation fields are null, not surrogate validation scores. This is post-hoc development evidence and requires independent external confirmation.']
    numerical=[v for v in summaries if 'converged_units' in v]
    if numerical:
        lines+=['', '## Solver convergence coverage', '', '| Refined method | Converged units |', '|---|---:|']
        for v in numerical:
            lines.append(f"| {v['model']} | {v['converged_units']}/15 |")
        lines+=['', 'All 15 units are included regardless of convergence; capped refinements are not silently excluded. This is fixed-configuration refinement, not a converged reranking of the original hyperparameter grid.']
    if fallbacks:
        lines+=['','## Validation fallback checks','',
          'Every validation-selected blend includes neural weight 0. All listed blends were nonworse than the original EN on validation in all 15 units. The development scoring set can still be worse; selecting a weight on validation does not guarantee a nonnegative improvement on a different cohort sample.', '',
          '| Blend | Validation nonworse units | Scoring worse units | Nonzero neural weight units |','|---|---:|---:|---:|']
        for row in fallbacks:
            lines.append(f"| {row['model']} | 15/15 | {row['scoring_worse_than_original_enet_units']}/15 | {row['nonzero_neural_weight_units']}/15 |")
    atomic_text('\n'.join(lines)+'\n',run/'complete_family_summary.md')
    print(json.dumps(dict(complete_models=len(summaries),incomplete_models=len(result['incomplete']),
                         fallback_checks=fallbacks),indent=2),flush=True)


def main():
    """Generate a report without modifying or selecting any model checkpoint."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    summarize(Path(args.run))


if __name__=='__main__':
    main()
