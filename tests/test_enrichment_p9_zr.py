"""Synthetic checks for the P9 GenAge / CellAge enrichment (no data needed)."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enrichment_p9_zr import TOPS, control_pairs, enrichment_table


def toy():
    """600 CpGs on 600 genes; the real graph ranks the 50 'aging' genes first, the control last."""
    cpgs = [f"cg{i:04d}" for i in range(600)]
    ann = pd.Series({c: f"G{i}" for i, c in enumerate(cpgs)})
    aging = {f"G{i}" for i in range(50)}
    rows = []
    for seed in (0, 1):
        for model, score in (("gat", 600.0 - np.arange(600)), ("gat_rewired", np.arange(600.0))):
            rows.append(pd.DataFrame({"seed": seed, "model": model, "cpg": cpgs, "score": score}))
    return pd.concat(rows, ignore_index=True), ann, {"genage": aging}


def test_hits_and_p_match_a_direct_count():
    """Top-25 of the real arm are all aging genes; p equals the hypergeometric tail."""
    scores, ann, sets = toy()
    enr = enrichment_table(scores, ann, sets)
    r = enr[(enr.model == "gat") & (enr.seed == 0) & (enr.top_requested == 25)].iloc[0]
    assert r.hits == 25 and r.universe == 600 and r.set_in_universe == 50
    assert r.p == pytest.approx(hypergeom.sf(24, 600, 50, 25))
    assert len(enr) == 2 * 2 * len(TOPS) and (enr.q_bh_all >= enr.p - 1e-15).all()


def test_control_pairs_sign():
    """Real minus control is positive when the real arm finds more aging genes, in every seed."""
    scores, ann, sets = toy()
    pairs = control_pairs(enrichment_table(scores, ann, sets)).set_index("top_requested")
    assert pairs.loc[25, "real_model"] == "gat" and pairs.loc[25, "control"] == "gat_rewired"
    assert pairs.loc[25, "d_hits_mean"] == 25 and pairs.loc[25, "seeds_real_more_hits"] == 2


def test_models_of_one_seed_must_share_genes():
    """A model scored on other CpGs than its seed-mates is an error."""
    scores, ann, sets = toy()
    scores = scores[~((scores.model == "gat_rewired") & (scores.cpg == "cg0000"))]
    with pytest.raises(ValueError):
        enrichment_table(scores, ann, sets)
