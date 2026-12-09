"""Summarize only fully completed CPU model families across all fixed development units."""
import argparse,json,csv,math,statistics
from pathlib import Path


def main():
    """Report descriptive seed means with explicit repeated-scoring-observation scope."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    original=json.loads((run/'manifest.json').read_text())
    if original['units']!=15:
        raise RuntimeError('This descriptive summary requires the registered 3-by-5 design')
    replays=json.loads((run/'ri15_replay_audits.json').read_text())
    if len(replays)!=15:
        raise RuntimeError('All 15 LightGBM units must pass replay before summarizing')
    records=[]
    for u in range(15):
        unit=run/f's{u//5}_f{u%5}'
        audit=json.loads((unit/'integrity_audit.json').read_text())
        n=audit['rows']['sc']
        for filename in ['cpu_results.json','ri15_results.json']:
            rows=json.loads((unit/filename).read_text())
            for row in rows:
                assert all(math.isfinite(row['score'][m]) for m in ['cohort_mae','pooled_mae'])
                records.append(dict(unit=unit.name,seed=u//5,model=row['model'],n_score=n,
                    cohort_mae=row['score']['cohort_mae'],sample_mae=row['score']['pooled_mae']))
    models=sorted(set(row['model'] for row in records))
    if len(models)!=5:
        raise RuntimeError('Expected exactly the five registered completed CPU references')
    summaries=[]
    baseline={s:statistics.mean(r['cohort_mae'] for r in records if r['seed']==s and r['model']=='enet') for s in range(3)}
    for model in models:
        subset=[r for r in records if r['model']==model]
        if len(subset)!=15:
            raise RuntimeError('Incomplete model family')
        seed_cohort=[]
        seed_sample=[]
        for seed in range(3):
            rows=[r for r in subset if r['seed']==seed]
            assert len(rows)==5
            seed_cohort.append(statistics.mean(r['cohort_mae'] for r in rows))
            seed_sample.append(sum(r['n_score']*r['sample_mae'] for r in rows)/sum(r['n_score'] for r in rows))
        differences=[seed_cohort[s]-baseline[s] for s in range(3)]
        summaries.append(dict(model=model,unit_cohort_mae_mean=statistics.mean(seed_cohort),
            unit_cohort_mae_seed_sd=statistics.stdev(seed_cohort),
            observation_pooled_mae_mean=statistics.mean(seed_sample),
            observation_pooled_mae_seed_sd=statistics.stdev(seed_sample),
            delta_cohort_mae_vs_original_enet=statistics.mean(differences),
            seed_cohort_mae=seed_cohort,seed_observation_pooled_mae=seed_sample))
    (run/'cpu_complete_summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    lines=['# Completed CPU development experiments','',
      'Exploratory internal cohort-disjoint development scoring on ComputAgeBench, using 15 fixed units (3 split seeds x 5 outer-fold exclusions). Outer-test rows were not scored. Models use validation-only configuration selection.', '',
      '| Model | Unit-cohort MAE, mean +/- split-seed SD (years) | Observation-pooled MAE, mean +/- split-seed SD (years) | Unit-cohort difference vs original EN |',
      '|---|---:|---:|---:|']
    for row in sorted(summaries,key=lambda r:r['unit_cohort_mae_mean']):
        lines.append(f"| {row['model']} | {row['unit_cohort_mae_mean']:.4f} +/- {row['unit_cohort_mae_seed_sd']:.4f} | {row['observation_pooled_mae_mean']:.4f} +/- {row['observation_pooled_mae_seed_sd']:.4f} | {row['delta_cohort_mae_vs_original_enet']:+.4f} |")
    lines+=['','Unit-cohort MAE first averages the five unit-specific cohort-mean MAEs within each split seed, then reports the mean and sample SD over the three seeds. It is not a new outer-LSO cohort-level estimate.', '',
      'Observation-pooled MAE weights each unit sample MAE by its scoring-row count within a seed, then summarizes the three seed estimates. A sample/cohort can recur in multiple internal scoring units; those repeated scoring observations are retained. These are descriptive results, without independent-unit confidence intervals, significance, equivalence or graph-effect claims.', '',
      'The original EN is the integrated team preparation reference (fit-row top-2000 screen/EN coefficient path, alpha selected on inner-validation transformed-age MSE), not the new RI-01 extended search. Random training parts provide crossfit predictions rather than alpha-CV selection. Ridge uses the resulting validation-selected EN support and grouped fitting CV. The support inherits validation-label dependence; the independent scoring cohorts remain excluded from all choices. Histogram boosting is an exploratory proxy, not LightGBM. Actual RI-15 uses four configurations per panel and three model repetitions. All 15 actual LightGBM units passed model-text, validation-selection and prediction replay. The separate RI01/RI06 and neural families are outside this first-CPU-round table; see complete_family_summary.md for their completed-family coverage.']
    lines+=['','Feature-panel qualification: the pooled2000 arm uses RI-21 pooled pairwise-complete correlation screening, with cached float32 transformed fitting targets. The original EN preparation uses fitting-mean-imputed correlation screening and float64 transformed targets. The two 2000-CpG panels need not be identical. The pooled2000 versus original-EN comparison therefore includes both screening and learner changes. The support arm uses the exact original EN nonzero support; that feature-matched comparison is unaffected. panel_definition_audit.json quantifies the panel overlap using fitting data only.']
    (run/'cpu_complete_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    main()
