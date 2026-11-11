"""Extend cached final-fit GCN attributions with a fixed, exploratory gene-set sweep.

Read-only inputs; no training or integrated-gradient recomputation. New zr-tagged outputs only.
"""
from __future__ import annotations
import argparse
from itertools import combinations
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

MODELS = ('gcn', 'gcn_rewired', 'gcn_empty')
SEEDS = (0, 1, 2)
TOPS = (25, 50, 100, 200, 500)


def bh(values):
    """Benjamini-Hochberg adjusted p-values in original order."""
    p = np.asarray(values, dtype=float)
    if not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid p-values')
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def gene_rank(scores, genes_of):
    """Map CpG scores to max-per-gene scores, with deterministic alphabetical ties."""
    best = {}
    for cpg, value in scores.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError('Invalid importance')
        for gene in genes_of[cpg]:
            best[gene] = max(best.get(gene, 0.), float(value))
    return sorted(best, key=lambda gene: (-best[gene], gene)), best


def enrich(ranked, scores, universe, genes, top):
    """One-sided top-N enrichment conditional on the explicitly supplied gene universe."""
    if len(ranked) != len(set(ranked)) or set(ranked) != universe or not universe:
        raise ValueError('Ranking must cover the universe exactly once')
    chosen = set(ranked[:top]); targets = universe & genes
    hits = chosen & targets
    expected = len(chosen) * len(targets) / len(universe)
    return dict(universe=len(universe), set_in_universe=len(targets), top_requested=top,
                top_effective=len(chosen), hits=len(hits), expected=expected,
                fold_enrichment=len(hits)/expected if expected else np.nan,
                p=float(hypergeom.sf(len(hits)-1, len(universe), len(targets), len(chosen))),
                boundary_score=scores[ranked[min(top,len(ranked))-1]],
                hit_genes=';'.join(sorted(hits)))


def jaccard(a, b):
    """Intersection-over-union of two nonempty selected-gene sets."""
    return len(a & b) / len(a | b) if a | b else 1.


def targets(root, tag):
    """Validate a zr tag and refuse any existing destination before computation."""
    import re
    if not re.fullmatch(r'_zr_[a-z0-9_]+', tag):
        raise ValueError('Use an output tag such as _zr_enrichment')
    out = root/'results'/('explain'+tag)
    figs = [root/'figures'/('fig_enrichment'+tag+suffix) for suffix in ('.png','.svg')]
    if out.exists() or any(p.exists() for p in figs):
        raise FileExistsError('Refusing existing output directory or figure')
    return out, figs


def sha(path):
    """Hash a fixed input file without loading it as executable data."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Validate cached attributions, calculate the complete fixed sweep and save new artifacts."""
    from config import RESULTS_DIR, PROCESSED_DIR, EXTERNAL_DIR
    from gene_graph import aging_gene_sets
    from train_gnn import load_bundle
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_style import apply_style

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-tag', default='_zr_enrichment')
    args = parser.parse_args()
    root = RESULTS_DIR.parent
    out, figures = targets(root, args.out_tag)
    fixed = [RESULTS_DIR/'explain'/p for p in ('cpg_importance.csv.gz','gene_importance.csv.gz','gene_enrichment.csv')]
    before = {str(p.relative_to(root)): sha(p) for p in fixed}
    required = [PROCESSED_DIR/'cpg_gene_map.parquet', EXTERNAL_DIR/'genage/human_genes.zip', EXTERNAL_DIR/'cellage/cellAge.zip']
    if not all(p.is_file() for p in required):
        raise FileNotFoundError('Required existing annotation/gene-set input missing; no rebuild is allowed')
    ann = pd.read_parquet(required[0])['genes']
    gene_sets = aging_gene_sets()
    df = pd.read_csv(fixed[0]); df = df[df.model.isin(MODELS)].copy()
    if df.duplicated(['model','seed','cpg']).any() or not np.isfinite(df.importance).all() or (df.importance < 0).any():
        raise ValueError('Invalid cached attribution records')
    if set(df.seed) != set(SEEDS) or set(df.model) != set(MODELS):
        raise ValueError('Incomplete cached model/seed coverage')
    checkpoints = {}
    for seed in SEEDS:
        path = RESULTS_DIR/f'gnn_final/models_s{seed}.pt'
        bundle = load_bundle(path)
        checkpoints[str(path.relative_to(root))] = sha(path)
        if any(model not in bundle['models'] for model in MODELS):
            raise ValueError('Missing model in bundle')
        for model in MODELS:
            if set(df.loc[(df.seed==seed)&(df.model==model),'cpg']) != set(bundle['cpgs']):
                raise ValueError('Selected CpGs differ from bundle')
    genes_of = {c: sorted({g.strip() for g in str(ann.get(c, '')).split(';') if g.strip() and g not in ('nan','NA')}) for c in df.cpg.unique()}
    ranks, enrichments, gene_rows = {}, [], []
    for model in MODELS:
        subset = df[df.model==model]
        scopes = {f'seed_{s}': subset[subset.seed==s].set_index('cpg').importance for s in SEEDS}
        scopes['aggregate'] = subset.groupby('cpg').importance.sum()/len(SEEDS)
        for scope, scores in scopes.items():
            ranked, best = gene_rank(scores.to_dict(), genes_of)
            universe = set(ranked)
            ranks[model, scope] = ranked
            gene_rows.extend(dict(model=model, scope=scope, gene=g, rank=i+1, importance=best[g]) for i,g in enumerate(ranked))
            for top in TOPS:
                for name, genes in gene_sets.items():
                    enrichments.append(dict(model=model, scope=scope, gene_set=name, **enrich(ranked,best,universe,genes,top)))
    enrichment = pd.DataFrame(enrichments)
    if len(enrichment) != 120:
        raise ValueError('Expected the full 120-test family')
    enrichment['q_bh_all_120'] = bh(enrichment.p)
    stability = []
    for model in MODELS:
        for s,t in combinations(SEEDS,2):
            for top in TOPS:
                a=set(ranks[model,f'seed_{s}'][:top]); b=set(ranks[model,f'seed_{t}'][:top])
                stability.append(dict(model=model,seed_a=s,seed_b=t,top=top,intersection=len(a&b),union=len(a|b),jaccard=jaccard(a,b)))
    between = []
    for scope in ('seed_0','seed_1','seed_2','aggregate'):
        for a,b in combinations(MODELS,2):
            for top in TOPS:
                left=set(ranks[a,scope][:top]); right=set(ranks[b,scope][:top])
                between.append(dict(scope=scope,model_a=a,model_b=b,top=top,intersection=len(left&right),union=len(left|right),jaccard=jaccard(left,right)))
    # Independently recorded old top-100 results are a cache-aggregation consistency check.
    old=pd.read_csv(fixed[2]); cache_checks=[]
    for _,r in enrichment[(enrichment.scope=='aggregate')&(enrichment.top_requested==100)].iterrows():
        prior=old[(old.model==r.model)&(old['set']==r.gene_set)].iloc[0]
        for col,new in [('universe','universe'),('set_in_universe','set_in_universe'),('top','top_effective'),('hits','hits'),('expected','expected'),('p','p')]:
            if not np.isclose(float(prior[col]),float(r[new]),atol=1e-12,rtol=1e-10):
                raise ValueError('Cached top-100 aggregate does not reproduce original')
        if set(str(prior.hit_genes).split(';'))-{'nan'} != set(r.hit_genes.split(';'))-{''}:
            raise ValueError('Cached top-100 hit genes differ')
        cache_checks.append(dict(model=r.model,gene_set=r.gene_set,passed=True))
    stability=pd.DataFrame(stability)
    summary = enrichment[enrichment.scope!='aggregate'].groupby(['model','gene_set','top_requested']).agg(fold_mean=('fold_enrichment','mean'),fold_sd=('fold_enrichment','std'),hits_mean=('hits','mean'),hits_sd=('hits','std')).reset_index()
    apply_style()
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    colors={'gcn':'#0072B2','gcn_rewired':'#D55E00','gcn_empty':'#009E73'}
    for ax, name in zip(axes[:2],('genage','cellage')):
        for model in MODELS:
            g=enrichment[(enrichment.scope=='aggregate')&(enrichment.gene_set==name)&(enrichment.model==model)]
            ax.plot(g.top_requested,g.fold_enrichment,'o-',label=model,color=colors[model])
        ax.axhline(1,color='gray',linestyle=':'); ax.set_title(name.title()); ax.set_xlabel('Top N genes'); ax.set_ylabel('Observed / expected hits')
    for model in MODELS:
        g=stability[stability.model==model].groupby('top').jaccard.agg(['mean','min','max'])
        axes[2].plot(g.index,g['mean'],'o-',color=colors[model],label=model)
        axes[2].fill_between(g.index,g['min'],g['max'],alpha=.12,color=colors[model])
    axes[2].set(title='Across-seed ranking stability',xlabel='Top N genes',ylabel='Mean pairwise Jaccard',ylim=(0,1))
    axes[0].legend(fontsize=8)
    fig.suptitle('Saved final-fit GCN attributions; seeds 0-2; exploratory analysis',fontsize=11)
    out.mkdir()
    enrichment.to_csv(out/'enrichment_zr.csv',index=False, lineterminator='\n')
    summary.to_csv(out/'seed_summary_zr.csv',index=False, lineterminator='\n')
    pd.DataFrame(gene_rows).to_csv(out/'gene_rankings_zr.csv.gz',index=False, lineterminator='\n')
    stability.to_csv(out/'seed_overlap_zr.csv',index=False, lineterminator='\n')
    pd.DataFrame(between).to_csv(out/'arm_overlap_zr.csv',index=False, lineterminator='\n')
    for path in figures:
        fig.savefig(path,dpi=180)
    plt.close(fig)
    # SVG backends can emit trailing whitespace; normalize only this new artifact.
    svg=figures[1]; svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8', newline='\n').splitlines())+'\n',encoding='utf-8', newline='\n')
    after={str(p.relative_to(root)):sha(p) for p in fixed}
    assert before==after,'Original explanations changed'
    manifest=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),models=MODELS,seeds=SEEDS,top_n=TOPS,bh_family=120,source_hashes=before,checkpoint_hashes=checkpoints,data_hashes={str(p.relative_to(PROCESSED_DIR.parent)):sha(p) for p in required},script_sha256=sha(Path(__file__)),top100_cache_checks=cache_checks,original_outputs_unchanged=True,scope='Cached final-fit attribution extension, not LSO performance; current checkpoint CpG sets match but original attribution command and checkpoint identity are unverified.',command=f'py -3.11 -B src/explain_enrichment_zr.py --out-tag {args.out_tag}')
    (out/'manifest_zr.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8', newline='\n')
    print(f'Completed {len(enrichment)} enrichment rows, {len(stability)} seed-overlap rows, {len(between)} arm-overlap rows. Original explanations unchanged.')
    print(enrichment[enrichment.scope=='aggregate'][['model','gene_set','top_requested','hits','fold_enrichment','p','q_bh_all_120']].to_string(index=False, lineterminator='\n'))


if __name__=='__main__':
    main()
