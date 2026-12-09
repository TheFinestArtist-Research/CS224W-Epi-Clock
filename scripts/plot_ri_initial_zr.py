"""Render completed initial-clock results with split-seed points, not inferential CIs."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    """Create shareable local scientific figures with explicit development-scoring scope."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    source=run/'complete_family_summary.json'
    summary=json.loads(source.read_text())
    rows={r['model']:r for r in summary['completed']}
    models=[('enet','Original EN'),('RI02','MLP'),('RI05','Huber MLP'),('RI18','TabM'),
            ('RI07B_fixed_nn_half','MLP + TabM\nfixed 50/50'),('RI07B_fixed3','EN + MLP + TabM\nfixed thirds'),
            ('RI15_LightGBM_support','LightGBM\nsupport')]
    if any(name not in rows for name,_ in models):
        raise RuntimeError('All plotted model families must have complete 15-unit results')
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    x=np.arange(len(models))
    colors=['#277DA1','#F8961E','#43AA8B']
    for ax,key,title in zip(axes,['cohort_mae','observation_pooled_mae'],
                           ['Mean unit-cohort MAE','Observation-pooled MAE']):
        values=np.asarray([[r[key] for r in rows[name]['seed_values']] for name,_ in models])
        for seed in range(3):
            ax.scatter(x+(seed-1)*.13,values[:,seed],s=28,color=colors[seed],alpha=.85,
                       label=f'Split seed {seed}',zorder=3)
        means=values.mean(1)
        deviations=values.std(1,ddof=1)
        ax.errorbar(x,means,yerr=deviations,fmt='D',markersize=4,color='#222222',
                    ecolor='#777777',capsize=4,lw=1.2,zorder=2,label='Mean +/- SD')
        for xpos,mean in zip(x,means):
            ax.annotate(f'{mean:.3f}',(xpos,mean),xytext=(0,8),textcoords='offset points',
                        ha='center',fontsize=8,color='#111111')
        ax.set_xticks(x,[label for _,label in models],rotation=28,ha='right',fontsize=8)
        ax.set_title(title,fontsize=11)
        ax.set_ylabel('Absolute error (years)')
        ax.grid(axis='y',alpha=.2)
        ax.margins(y=.15)
        ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=4,fontsize=8,frameon=False)
    fig.suptitle('Internal development scoring: 3 split seeds x 5 units',fontsize=13)
    fig.text(.5,.02,'Dots: split-seed estimates. Diamonds/error bars: mean +/- split-seed SD. Repeated scoring observations retained.\nNo new outer-test or benchmark inference. Fixed mixtures are a post-hoc development extension.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.12,1,.86))
    description='Internal development scoring only; source SHA256 '+hashlib.sha256(source.read_bytes()).hexdigest()
    fig.savefig(run/'initial_clock_comparison.png',dpi=180,metadata={'Description':description})
    fig.savefig(run/'initial_clock_comparison.svg',metadata={'Description':description})
    plt.close(fig)
    print('Rendered initial_clock_comparison.png and .svg',flush=True)


if __name__=='__main__':
    main()
