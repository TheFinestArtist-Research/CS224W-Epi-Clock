"""Synthetic checks for zr enrichment statistics, ranking and collision protection."""
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from explain_enrichment_zr import bh,enrich,gene_rank,jaccard,targets


def test_hypergeometric_against_enumeration():
    """Check the upper tail independently by counting combinations."""
    ranking=list('abcdefghij'); universe=set(ranking); scores={g:10-i for i,g in enumerate(ranking)}
    result=enrich(ranking,scores,universe,set('abcd'),3)
    expected=sum(math.comb(4,k)*math.comb(6,3-k) for k in range(3,4))/math.comb(10,3)
    assert result['hits']==3 and result['p']==pytest.approx(expected)
    assert result['expected']==pytest.approx(1.2)
    assert result['fold_enrichment']==pytest.approx(2.5)


def test_bh_known_values_and_order():
    """Check monotonic adjustment and restoration of input order."""
    assert np.allclose(bh([.04,.001,.03,.2]),[.0533333333333333,.004,.0533333333333333,.2])


def test_gene_max_and_ties():
    """Keep max-per-gene mapping and deterministic tied order."""
    ranked,scores=gene_rank({'c1':2,'c2':1,'c3':2},{'c1':['B','A'],'c2':['A'],'c3':['C']})
    assert ranked==['A','B','C'] and scores=={'A':2.,'B':2.,'C':2.}


def test_zero_fill_aggregation_precedes_gene_max():
    """Different seed-specific CpGs must not be averaged after gene aggregation."""
    # Each CpG appears in one of three seeds; missing CpGs contribute zero.
    _,scores=gene_rank({'c1':9/3,'c2':6/3},{'c1':['A'],'c2':['A']})
    assert scores['A']==3


def test_universe_and_top_clipping():
    """Clip the selected set while retaining the explicit universe and background set."""
    r=enrich(['A','B'],{'A':2.,'B':1.},{'A','B'},{'A','OUTSIDE'},100)
    assert (r['top_effective'],r['set_in_universe'],r['p'])==(2,1,1.)
    with pytest.raises(ValueError):
        enrich(['A'],{'A':1.},{'A','B'},{'A'},1)


def test_invalid_importance_and_probabilities():
    """Reject invalid attribution values and p-values instead of silently ranking them."""
    for value in [float('nan'),float('inf'),-1.]:
        with pytest.raises(ValueError):
            gene_rank({'c':value},{'c':['A']})
    for values in [[float('nan')],[-.1],[1.1],[]]:
        with pytest.raises(ValueError):
            bh(values)


def test_overlap():
    """Check nonidentical top-gene overlap independently."""
    assert jaccard({'A','B'},{'B','C'})==pytest.approx(1/3)
    assert jaccard(set(),set())==1


def test_tag_and_collision_guards(tmp_path):
    """Refuse missing initials, unsafe paths, existing result folders and figures."""
    for tag in ['', '_ac_enrichment','_zr_../escape']:
        with pytest.raises(ValueError):
            targets(tmp_path,tag)
    out,figs=targets(tmp_path,'_zr_test')
    out.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        targets(tmp_path,'_zr_test')
    _,figs=targets(tmp_path,'_zr_other')
    figs[0].parent.mkdir(parents=True)
    figs[0].touch()
    with pytest.raises(FileExistsError):
        targets(tmp_path,'_zr_other')
