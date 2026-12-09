"""Prepare frozen development inputs ahead of training so CPU workers need not wait."""
import sys,os,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner


def main():
    """Publish fitting-only caches once, in reverse order, with no model/grid changes."""
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    args=p.parse_args()
    run=Path(args.run)
    log=run/'preparation'
    log.mkdir(exist_ok=True)
    manifest=json.loads((run/'manifest.json').read_text())
    folder=Path(os.environ['CS224W_DATA'])/'processed'
    X=np.load(folder/'train_common_betas.npy',mmap_mode='r')
    cpgs=(folder/'train_common_cpgs.txt').read_text().split()
    samples=pd.read_csv(folder/'train_common_samples.tsv',sep='\t',index_col=0)
    folds=pd.read_csv(runner.ROOT/'results/splits/outer_folds.csv',index_col=0).loc[samples.index]
    cohorts,donors=runner.study_groups(samples),runner.donor_ids(samples)
    assert X.shape==(len(samples),len(cpgs))
    np.testing.assert_array_equal(folds['cohort'].to_numpy(),cohorts)
    torch.set_num_threads(2)
    for unit in reversed(range(manifest['units'])):
        if (run/'STOP').exists():
            return
        seed,fold=divmod(unit,5)
        runner.prepare_cache(X,cpgs,samples,cohorts,donors,folds,seed,fold,run/f's{seed}_f{fold}',log)
    runner.event(log,status='all_inputs_prepared')


if __name__=='__main__':
    main()
