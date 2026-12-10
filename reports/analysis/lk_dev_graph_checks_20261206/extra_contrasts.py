"""Paired contrasts quoted in log/2026-12-04_lk_dev_graph_checks.md that the two analyze scripts
do not print: item 1 real/rewired pairs, item 4 repair contrasts, item 6 paired medians and
collapsed fits, item 7 node counts. Dev validation MAE in years (pooled unless marked).
Usage (from this folder): python extra_contrasts.py > extra_contrasts_out.txt
"""
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).parent


def piv(files, m="pooled"):
    d = pd.concat([pd.read_csv(H / f) for f in files])
    return d.pivot_table(index=["seed", "fold"], columns="arm", values=m)


def pair(P, a, b):
    d = P[a] - P[b]
    return (f"{a + ' - ' + b:36s} mean {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}  "
            f"median {d.median():+.3f}  first better {int((d < 0).sum())}/{len(d)}")


print("== item 1: path products (pathprod/full.csv), pooled")
P = piv(["pathprod/full.csv"])
for a in ("enet", "path_real_root_r", "path_rewired_root_r"):
    print(a, f"{P[a].mean():.3f}")
for fam in ("path", "nbr"):
    for p in ("root", "root_r", "sq", "sq_r"):
        print(pair(P, f"{fam}_real_{p}", f"{fam}_rewired_{p}"))
for a in ("path_real_root_r", "path_rewired_root_r"):
    print(pair(P, a, "enet"))

print("\n== item 3: more CpGs vs the best graph arm, pooled")
Q = piv(["pathprod/more_cpgs.csv", "pathprod/full.csv"])
print(pair(Q, "enet_k16000", "path_rewired_root_r"))

print("\n== item 4: repair (pathprod/repair.csv), pooled")
P = piv(["pathprod/repair.csv"])
for a, b in [("rep_real_k2.5", "enet"), ("rep_real_k2.5", "rep_rew_k2.5"),
             ("rep_real_k2.5", "rep_self_k2.5"), ("rep_dense_k2.5", "enet"),
             ("rep_real_k2.5", "rep_dense_k2.5")]:
    print(pair(P, a, b))

print("\n== item 6: other-data graphs (vn/vn.csv + vn/nm.csv), pooled")
P = piv(["vn/vn.csv", "vn/nm.csv"])
for a, b in [("gcn_real", "gcn_none"), ("gcn_real", "gcn_rew"), ("gcn_nm", "gcn_none"),
             ("gcn_nm", "gcn_nm_rew"), ("gcn_all", "gcn_real"), ("gcn_gene", "gcn_none"),
             ("gcn_region", "gcn_none"), ("gcn_seqknn", "gcn_none"), ("gcn_e2g", "gcn_none")]:
    print(pair(P, a, b))
print("unit MAE above 11 years:")
s = P.stack()
print(s[s > 11].round(2).to_string())

print("\n== item 7: merged nodes per unit (vn/mg.csv)")
m = pd.read_csv(H / "vn/mg.csv")
n = m[m.arm == "enet_merged"].set_index(["seed", "fold"])["n_nodes"]
print(f"min {n.min()}, max {n.max()}, mean {n.mean():.1f}")
