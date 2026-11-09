"""Filtered outside-S vs within-S scalar-gated bipartite MLP on ElasticNet support (exploratory, inner rows).

Designed jointly in the Codex-Argon exchange (messages C001-C003, A001-A002).
No outer-test row is loaded. All 15 inner units (fold seeds 0, 1, 2 x outer folds 0-4) match
``src/enet_support_ac.py`` and ``src/gnn_support_ac.py``:
  - group 0 of outer-training cohorts: validation rows (alpha, early-stopping epoch)
  - group 1 of outer-training cohorts: scoring rows (held-out inner cohorts)
  - groups 2-5 of outer-training cohorts: fitting rows (screen k=2,000 CpGs, impute/scale,
    build P1 co-methylation graph |r| >= 0.45, max_degree = 10, fit in-run ElasticNet)

From the full 2,000-CpG P1 graph on the fitting rows (not rebuilt on subsets), edges incident to
an anchor i in S (the |S| CpGs with non-zero ElasticNet weights) are partitioned into:
  - out:     directed edges (j -> i) with i in S and j not in S (excluded probes S^c -> S)
  - out_rew: bipartite degree-preserving rewiring of ``out`` within S^c x S (every anchor i in S
             keeps its exact outside-S degree d_i^out and every excluded probe j in S^c keeps its
             exact usage count d_j^use; no duplicate edges)
  - in:      directed edges (j -> i) with i in S and j in S (within-S neighbors only)

For a neighbor set N_G(i), the precomputed contrast for anchor i in S is:
  Delta_i(x) = (1 / |N_G(i)|) * sum_{j in N_G(i)} (x_j - x_i)   if |N_G(i)| > 0, else 0.
The gated input into MLPClock(|S|) (both its hidden layers and its linear skip) is:
  x_tilde_i = x_i + tanh(alpha_i) * Delta_i(x),   alpha_i = 0 at initialization.

Arms (9 total per unit):
  1. enet                   2,000-CpG ElasticNet reference
  2. mlp_S                  Cold-start MLPClock(|S|) baseline
  3. gate_out_S             Cold-start gated MLP, outside-S P1 neighbors (S^c -> S)
  4. gate_out_rewired_S     Cold-start gated MLP, bipartite-rewired outside-S neighbors
  5. gate_in_S              Cold-start gated MLP, within-S P1 neighbors (S -> S)
  6. mlp_S_warm             Warm-start continuation of the selected cold mlp_S checkpoint (no gate)
  7. gate_out_S_warm        Warm-start from the selected cold mlp_S checkpoint + outside-S gate
  8. gate_out_rewired_S_warm Warm-start from the selected cold mlp_S checkpoint + rewired outside-S gate
  9. gate_in_S_warm         Warm-start from the selected cold mlp_S checkpoint + within-S gate

Run self-checks only::

    python src/bipartite_gates_ac.py --self-check-only

Run all 15 inner units::

    python src/bipartite_gates_ac.py --seeds 0 1 2 --out-tag _ac_argon_codex_e1_20261108
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from baseline_elasticnet import prepare_design
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from enet_support_ac import cohort_mean_mae, git_commit, subset_prep
from gnn_models import MLPClock
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_nn, fit_one, model_seed, prepare_fold

ARMS = (
    "enet",
    "mlp_S",
    "gate_out_S",
    "gate_out_rewired_S",
    "gate_in_S",
    "mlp_S_warm",
    "gate_out_S_warm",
    "gate_out_rewired_S_warm",
    "gate_in_S_warm",
)
REFERENCES = (
    "mlp_S",
    "gate_out_rewired_S",
    "gate_in_S",
    "mlp_S_warm",
    "gate_out_rewired_S_warm",
    "gate_in_S_warm",
)
WARM_SEED_OFFSET = 500_000


def partition_anchor_edges(edge_index: torch.Tensor, n_total: int, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Filter the full 2,000-CpG symmetric edge_index into directed (src, dst) pairs ending in S.

    Returns:
        edges_out: int64 array of shape [E_out, 2] with pairs (u, v) where u not in S and v in S.
        edges_in:  int64 array of shape [E_in, 2] with pairs (u, v) where u in S and v in S (u != v).
    """
    s_set = np.zeros(n_total, dtype=bool)
    s_set[S] = True
    if edge_index is None or edge_index.numel() == 0:
        empty = np.zeros((0, 2), dtype=np.int64)
        return empty, empty
    ei = edge_index.detach().cpu().numpy().astype(np.int64)
    src, dst = ei[0], ei[1]
    keep_dst = s_set[dst] & (src != dst)
    src, dst = src[keep_dst], dst[keep_dst]
    # Deduplicate directed pairs and sort canonically for deterministic behavior.
    pairs = np.unique(np.stack([src, dst], axis=1), axis=0)
    in_mask = s_set[pairs[:, 0]]
    return pairs[~in_mask], pairs[in_mask]


def rewire_bipartite_outside(
    edges_out: np.ndarray,
    n_total: int,
    S: np.ndarray,
    seed: int,
    swaps_per_edge: int = 10,
) -> tuple[np.ndarray, dict]:
    """Degree-preserving bipartite rewiring of directed edges (u in S^c, v in S).

    Every excluded probe u in S^c retains its exact outgoing usage count and every anchor v in S
    retains its exact incoming outside-S degree. Duplicate edges are rejected.
    """
    m = len(edges_out)
    s_set = set(int(x) for x in S)
    if m < 2:
        return edges_out.copy(), {
            "out_edges": m,
            "swaps_tried": 0,
            "swaps_accepted": 0,
            "real_edge_overlap_frac": 1.0 if m > 0 else 0.0,
        }

    cur = edges_out.copy()
    real_set = set(map(tuple, cur.tolist()))
    edge_set = set(real_set)
    rng = np.random.default_rng(seed)
    n_tries = swaps_per_edge * m
    accepted = 0
    for _ in range(n_tries):
        i, j = rng.integers(0, m, size=2)
        if i == j:
            continue
        u1, v1 = int(cur[i, 0]), int(cur[i, 1])
        u2, v2 = int(cur[j, 0]), int(cur[j, 1])
        if u1 == u2 or v1 == v2:
            continue
        if (u1, v2) in edge_set or (u2, v1) in edge_set:
            continue
        edge_set.remove((u1, v1))
        edge_set.remove((u2, v2))
        edge_set.add((u1, v2))
        edge_set.add((u2, v1))
        cur[i, 1] = v2
        cur[j, 1] = v1
        accepted += 1

    # Canonical sort and strict invariant verification.
    cur = cur[np.lexsort((cur[:, 1], cur[:, 0]))]
    assert len(cur) == m and len(set(map(tuple, cur.tolist()))) == m, "rewiring changed edge count or added duplicates"
    assert not any(int(u) in s_set for u in cur[:, 0]), "rewired source leaked into S"
    assert all(int(v) in s_set for v in cur[:, 1]), "rewired target left S"
    src_deg_orig = np.bincount(edges_out[:, 0], minlength=n_total)
    src_deg_new = np.bincount(cur[:, 0], minlength=n_total)
    dst_deg_orig = np.bincount(edges_out[:, 1], minlength=n_total)
    dst_deg_new = np.bincount(cur[:, 1], minlength=n_total)
    assert np.array_equal(src_deg_orig, src_deg_new), "source usage degrees changed in bipartite rewiring"
    assert np.array_equal(dst_deg_orig, dst_deg_new), "anchor outside-S degrees changed in bipartite rewiring"

    overlap = len(real_set & set(map(tuple, cur.tolist()))) / float(m)
    return cur, {
        "out_edges": int(m),
        "swaps_tried": int(n_tries),
        "swaps_accepted": int(accepted),
        "real_edge_overlap_frac": round(float(overlap), 4),
    }


def build_contrast_matrix(edges: np.ndarray, n_total: int, S: np.ndarray, device, dtype=torch.float32) -> tuple[torch.Tensor, np.ndarray]:
    """Build dense [n_total, |S|] contrast matrix W_G such that (A @ W_G)[:, k] = Delta_k(A).

    For anchor k with global index s_k = S[k] and incoming neighbors N(s_k) = {u : (u, s_k) in edges}:
      - if d_k = |N(s_k)| > 0: W_G[u, k] = +1 / d_k for u in N(s_k) and W_G[s_k, k] = -1.0
        (if s_k itself ever appeared in N(s_k), the two terms would sum; here N(s_k) has no self-loops).
      - if d_k == 0: column k of W_G is all zeros, so (A @ W_G)[:, k] == 0 identically.
    """
    n_s = len(S)
    W = np.zeros((n_total, n_s), dtype=np.float64)
    g2l = {int(g): k for k, g in enumerate(S)}
    deg = np.zeros(n_s, dtype=np.int64)
    if len(edges) > 0:
        for u, v in edges:
            k = g2l[int(v)]
            deg[k] += 1
        for u, v in edges:
            k = g2l[int(v)]
            W[int(u), k] += 1.0 / deg[k]
        for k, g in enumerate(S):
            if deg[k] > 0:
                W[int(g), k] -= 1.0
    return torch.as_tensor(W, dtype=dtype, device=device), deg


class GatedMLPClock(nn.Module):
    """MLPClock(|S|) preceded by a per-anchor scalar gate x_tilde = x_S + tanh(alpha) * Delta.

    Input ``z`` has shape ``[B, 2 * |S|]`` where ``z[:, :|S|] = x_S`` and ``z[:, |S|:] = Delta``.
    ``MLPClock`` is constructed first so under ``torch.manual_seed(mseed)`` its initial weights match
    an standalone ``MLPClock(|S|)`` bit-for-bit, and ``alpha`` is created afterwards at zero.
    """

    def __init__(self, n_s: int, hidden: tuple[int, int] = (256, 64), dropout: float = 0.2):
        super().__init__()
        self.n_s = n_s
        self.mlp = MLPClock(n_s, hidden=hidden, dropout=dropout)
        self.alpha = nn.Parameter(torch.zeros(n_s))

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor | None = None,
                edge_type: torch.Tensor | None = None) -> torch.Tensor:
        x_s = z[:, :self.n_s]
        delta = z[:, self.n_s:]
        x_tilde = x_s + torch.tanh(self.alpha) * delta
        return self.mlp(x_tilde)


def gate_stats(model: GatedMLPClock, deg: np.ndarray) -> dict:
    """Summary of learned tanh(alpha) values across anchors with at least one neighbor."""
    g = torch.tanh(model.alpha.detach()).cpu().numpy()
    active = deg > 0
    ga = g[active] if active.any() else g
    return {
        "gate_mean": round(float(ga.mean()), 5),
        "gate_sd": round(float(ga.std()), 5),
        "gate_abs_mean": round(float(np.abs(ga).mean()), 5),
        "gate_frac_pos": round(float((ga > 0).mean()), 4),
        "n_active_anchors": int(active.sum()),
        "isolated_frac": round(float((~active).mean()), 4),
        "mean_degree": round(float(deg.mean()), 3),
    }


def self_check() -> dict:
    """Verify the 4 required invariants from C003 before any data run."""
    # 1. Exact zero-gate forward parity and shared-parameter gradients with matched dropout masks.
    n_tot, s_idx = 12, np.array([1, 3, 5, 8, 10], dtype=np.int64)
    n_s = len(s_idx)
    rng = np.random.default_rng(42)
    A = torch.tensor(rng.standard_normal((16, n_tot)), dtype=torch.float32)
    y = torch.tensor(rng.standard_normal(16), dtype=torch.float32)
    edges = np.array([[0, 1], [2, 1], [4, 3], [7, 5], [9, 5], [11, 5]], dtype=np.int64)  # node 8 & 10 isolated
    W, deg = build_contrast_matrix(edges, n_tot, s_idx, device="cpu")
    X_s = A[:, s_idx]
    Delta = A @ W
    Z = torch.cat([X_s, Delta], dim=1)

    torch.manual_seed(777)
    base = MLPClock(n_s, dropout=0.2)
    torch.manual_seed(777)
    gated = GatedMLPClock(n_s, dropout=0.2)

    for (k1, p1), (k2, p2) in zip(base.named_parameters(), gated.mlp.named_parameters()):
        assert k1 == k2 and torch.equal(p1, p2), f"initial parameter mismatch on {k1}"

    base.train()
    gated.train()
    torch.manual_seed(999)
    out_base = base(X_s)
    torch.manual_seed(999)
    out_gated = gated(Z)
    assert torch.equal(out_base, out_gated), "zero-gate forward output differs from MLPClock"

    loss_base = nn.functional.mse_loss(out_base, y)
    loss_gated = nn.functional.mse_loss(out_gated, y)
    loss_base.backward()
    loss_gated.backward()
    for (k1, p1), (k2, p2) in zip(base.named_parameters(), gated.mlp.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-7, rtol=0), f"step-0 gradient mismatch on {k1}"

    # 2. Nonzero gate gradients at step 0 on active anchors, and exact zero gradient on isolated anchors.
    assert gated.alpha.grad is not None, "gate gradient is None"
    active_mask = deg > 0
    assert (gated.alpha.grad[active_mask].abs() > 1e-5).all(), "active anchor gate gradient was zero at step 0"
    assert (gated.alpha.grad[~active_mask] == 0.0).all(), "isolated anchor had non-zero gate gradient"

    # 3. Arbitrary-gate identity for isolated nodes (anchors 8 and 10 at indices 3 and 4).
    gated.eval()
    with torch.no_grad():
        ref_eval = gated(Z).clone()
        gated.alpha[3] = 2.5
        gated.alpha[4] = -3.1
        iso_eval = gated(Z).clone()
    assert torch.equal(ref_eval, iso_eval), "changing gate on isolated anchor changed model output"

    # 4. Partition-preserving bipartite rewiring invariants.
    synth_s = np.arange(0, 20, dtype=np.int64)
    synth_sc = np.arange(20, 100, dtype=np.int64)
    synth_edges = []
    for v in synth_s[:17]:
        us = rng.choice(synth_sc, size=int(rng.integers(1, 8)), replace=False)
        for u in us:
            synth_edges.append((int(u), int(v)))
    synth_edges = np.array(sorted(synth_edges), dtype=np.int64)
    rew_edges, rinfo = rewire_bipartite_outside(synth_edges, 100, synth_s, seed=12345)
    assert rinfo["swaps_accepted"] > 0 and rinfo["real_edge_overlap_frac"] < 0.5, f"weak rewiring: {rinfo}"

    # Also test partition_anchor_edges on a symmetric graph combining outside and within edges.
    ei_sym = torch.tensor(
        [[0, 25, 1, 2, 25, 1], [25, 0, 2, 1, 1, 25]], dtype=torch.long
    )
    e_out, e_in = partition_anchor_edges(ei_sym, 100, synth_s)
    assert e_out.tolist() == [[25, 0], [25, 1]], f"unexpected e_out: {e_out}"
    assert e_in.tolist() == [[1, 2], [2, 1]], f"unexpected e_in: {e_in}"

    res = {
        "zero_gate_forward_exact_match": True,
        "step0_mlp_grad_max_abs_diff": float(
            max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(base.parameters(), gated.mlp.parameters()))
        ),
        "step0_active_gate_grad_min_abs": float(gated.alpha.grad[active_mask].abs().min().item()),
        "isolated_anchor_invariance_exact": True,
        "synthetic_bipartite_rewire": rinfo,
    }
    print("self-check ok:", json.dumps(res), flush=True)
    return res


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, arms):
    """Run all requested arms on one inner unit (seed, fold)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == 1], tr_all[hold >= 2]
    assert len(set(cohorts[sc]) & set(cohorts[fit])) == 0, "a scoring cohort is in the fitting rows"
    assert len(set(cohorts[va]) & set(cohorts[fit])) == 0, "a validation cohort is in the fitting rows"
    assert len(set(cohorts[va]) & set(cohorts[sc])) == 0, "a validation cohort is in the scoring rows"

    dev = args.device
    targets = {
        "sc": lambda cols, fill, c, s, tf=None: prepare_design(X, sc, cols, fill, c, s, device=dev)[0].float()
    }
    prep = prepare_fold(X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args)
    S = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    if len(S) < 2:
        raise RuntimeError(f"seed {seed} fold {fold}: ElasticNet kept {len(S)} CpGs")
    n_s = len(S)
    n_tot = prep.A_tr.shape[1]

    # Partition the full fitting-row P1 graph into outside-S->S and within-S->S directed edges.
    comethyl_ei = prep.graphs(0)["comethyl"][0]
    edges_out, edges_in = partition_anchor_edges(comethyl_ei, n_tot, S)
    rew_seed = 40_000 + 1_000 * seed + fold
    edges_out_rew, rew_info = rewire_bipartite_outside(edges_out, n_tot, S, seed=rew_seed)

    W_out, deg_out = build_contrast_matrix(edges_out, n_tot, S, device=dev, dtype=prep.A_tr.dtype)
    W_out_rew, deg_out_rew = build_contrast_matrix(edges_out_rew, n_tot, S, device=dev, dtype=prep.A_tr.dtype)
    W_in, deg_in = build_contrast_matrix(edges_in, n_tot, S, device=dev, dtype=prep.A_tr.dtype)

    s_t = torch.as_tensor(S, dtype=torch.long, device=dev)
    X_tr_s, X_va_s, X_sc_s = prep.A_tr[:, s_t], prep.A_va[:, s_t], prep.A_t["sc"][:, s_t]

    def make_inputs(W_mat):
        return (
            torch.cat([X_tr_s, prep.A_tr @ W_mat], dim=1),
            torch.cat([X_va_s, prep.A_va @ W_mat], dim=1),
            torch.cat([X_sc_s, prep.A_t["sc"] @ W_mat], dim=1),
        )

    inputs_by_kind = {
        "out": (make_inputs(W_out), deg_out),
        "out_rew": (make_inputs(W_out_rew), deg_out_rew),
        "in": (make_inputs(W_in), deg_in),
    }

    mseed = model_seed("mlp", seed, fold)
    off_tr = np.full(len(prep.y_tr), prep.y_mean)
    off_va = np.full(len(prep.y_va), prep.y_mean)
    off_sc = np.full(len(sc), prep.y_mean)
    no_graph = (None, None)

    preds, infos = {}, []
    cold_mlp_state = None

    # 1. ElasticNet on all 2,000 screened CpGs
    if "enet" in arms:
        t1 = time.time()
        p, info = fit_one(prep, "enet", args)
        check_finite("enet", p, seed, fold)
        preds["enet"] = p["sc"]
        infos.append({
            "seed": seed, "fold": fold, "arm": "enet", "fit_s": round(time.time() - t1, 2),
            "mseed": -1, "n_S": n_s, **rew_info, "in_edges": int(len(edges_in)),
        })

    # 2. Cold-start mlp_S (also captures the selected checkpoint for the warm-start arms)
    t1 = time.time()
    torch.manual_seed(mseed)
    mlp_cold = MLPClock(n_s, dropout=args.dropout).to(dev)
    pred_fn, info_mlp = fit_nn(
        mlp_cold, no_graph, X_tr_s, prep.y_tr, X_va_s, prep.age_va,
        off_tr, off_va, prep.y_sd, args, seed=mseed,
    )
    cold_mlp_state = copy.deepcopy(mlp_cold.state_dict())
    if "mlp_S" in arms:
        p_sc = horvath_inverse(pred_fn(X_sc_s, off_sc), ADULT_AGE)
        check_finite("mlp_S", {"sc": p_sc}, seed, fold)
        preds["mlp_S"] = p_sc
        infos.append({
            "seed": seed, "fold": fold, "arm": "mlp_S", "fit_s": round(time.time() - t1, 2),
            "mseed": int(mseed), "n_S": n_s, **rew_info, "in_edges": int(len(edges_in)),
            **info_mlp,
        })

    # 3. Cold-start gated arms
    cold_gate_map = {
        "gate_out_S": "out",
        "gate_out_rewired_S": "out_rew",
        "gate_in_S": "in",
    }
    for arm_name, kind in cold_gate_map.items():
        if arm_name not in arms:
            continue
        t1 = time.time()
        (Z_tr, Z_va, Z_sc), deg = inputs_by_kind[kind]
        torch.manual_seed(mseed)
        model = GatedMLPClock(n_s, dropout=args.dropout).to(dev)
        pred_fn, info_g = fit_nn(
            model, no_graph, Z_tr, prep.y_tr, Z_va, prep.age_va,
            off_tr, off_va, prep.y_sd, args, seed=mseed,
        )
        p_sc = horvath_inverse(pred_fn(Z_sc, off_sc), ADULT_AGE)
        check_finite(arm_name, {"sc": p_sc}, seed, fold)
        preds[arm_name] = p_sc
        infos.append({
            "seed": seed, "fold": fold, "arm": arm_name, "fit_s": round(time.time() - t1, 2),
            "mseed": int(mseed), "n_S": n_s, **rew_info, "in_edges": int(len(edges_in)),
            **info_g, **gate_stats(model, deg),
        })

    # 4. Warm-start continuation baseline (mlp_S_warm)
    warm_seed = mseed + WARM_SEED_OFFSET
    if "mlp_S_warm" in arms:
        t1 = time.time()
        torch.manual_seed(mseed)
        mlp_warm = MLPClock(n_s, dropout=args.dropout).to(dev)
        mlp_warm.load_state_dict(copy.deepcopy(cold_mlp_state))
        pred_fn, info_w = fit_nn(
            mlp_warm, no_graph, X_tr_s, prep.y_tr, X_va_s, prep.age_va,
            off_tr, off_va, prep.y_sd, args, seed=warm_seed,
        )
        p_sc = horvath_inverse(pred_fn(X_sc_s, off_sc), ADULT_AGE)
        check_finite("mlp_S_warm", {"sc": p_sc}, seed, fold)
        preds["mlp_S_warm"] = p_sc
        infos.append({
            "seed": seed, "fold": fold, "arm": "mlp_S_warm", "fit_s": round(time.time() - t1, 2),
            "mseed": int(warm_seed), "n_S": n_s, **rew_info, "in_edges": int(len(edges_in)),
            **info_w,
        })

    # 5. Warm-start gated arms (all start from cold_mlp_state with alpha = 0 and reset AdamW)
    warm_gate_map = {
        "gate_out_S_warm": "out",
        "gate_out_rewired_S_warm": "out_rew",
        "gate_in_S_warm": "in",
    }
    for arm_name, kind in warm_gate_map.items():
        if arm_name not in arms:
            continue
        t1 = time.time()
        (Z_tr, Z_va, Z_sc), deg = inputs_by_kind[kind]
        torch.manual_seed(mseed)
        model = GatedMLPClock(n_s, dropout=args.dropout).to(dev)
        model.mlp.load_state_dict(copy.deepcopy(cold_mlp_state))
        nn.init.zeros_(model.alpha)
        pred_fn, info_gw = fit_nn(
            model, no_graph, Z_tr, prep.y_tr, Z_va, prep.age_va,
            off_tr, off_va, prep.y_sd, args, seed=warm_seed,
        )
        p_sc = horvath_inverse(pred_fn(Z_sc, off_sc), ADULT_AGE)
        check_finite(arm_name, {"sc": p_sc}, seed, fold)
        preds[arm_name] = p_sc
        infos.append({
            "seed": seed, "fold": fold, "arm": arm_name, "fit_s": round(time.time() - t1, 2),
            "mseed": int(warm_seed), "n_S": n_s, **rew_info, "in_edges": int(len(edges_in)),
            **info_gw, **gate_stats(model, deg),
        })

    rows = []
    for info in infos:
        err = preds[info["arm"]] - age[sc]
        info.update(
            n_fit=int(len(fit)),
            n_val=int(len(va)),
            n_score=int(len(sc)),
            n_score_cohorts=int(len(set(cohorts[sc]))),
            score_mae=float(np.mean(np.abs(err))),
            score_mae_cohort=cohort_mean_mae(err, cohorts[sc]),
        )
        rows.append(
            pd.DataFrame({
                "SampleID": samples.index[sc],
                "cohort": cohorts[sc],
                "seed": seed,
                "fold": fold,
                "arm": info["arm"],
                "age": age[sc],
                "pred": preds[info["arm"]],
            })
        )
    return pd.concat(rows, ignore_index=True), infos


def summarize(units: pd.DataFrame, arms: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and SD over units per arm, and per-unit paired differences (arm - reference)."""
    summ = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().assign(n_units=units.groupby("arm", sort=False).size().to_numpy())
    wide = units.pivot_table(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    paired = []
    for ref in (r for r in REFERENCES if r in arms):
        for arm in (a for a in arms if a != ref):
            for scale in ("score_mae", "score_mae_cohort"):
                d = (wide[(scale, arm)] - wide[(scale, ref)]).dropna()
                paired.append({
                    "arm": arm,
                    "reference": ref,
                    "scale": scale,
                    "n_units": int(len(d)),
                    "mean_diff": float(d.mean()),
                    "sd_diff": float(d.std()),
                    "units_arm_better": int((d < 0).sum()),
                })
    return summ, pd.DataFrame(paired).round(4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--self-check-only", action="store_true")
    opts = ap.parse_args()

    checks = self_check()
    if opts.self_check_only:
        return
    if not opts.out_tag:
        raise SystemExit("--out-tag is required unless --self-check-only is set")

    out = RESULTS_DIR / f"bipartite_gates{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)

    args = build_parser().parse_args([
        "--models", "enet", "mlp", "gcn", "--k", str(opts.k), "--device", str(opts.device),
    ])

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"

    all_pred, all_info = [], []
    for seed in opts.seeds:
        for fold in opts.folds:
            t1 = time.time()
            p, infos = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts.arms)
            all_pred.append(p)
            all_info += infos
            pd.DataFrame(all_info).to_csv(out / "units.csv", index=False)
            line = ", ".join(f"{i['arm']} {i['score_mae_cohort']:.2f}" for i in infos)
            print(
                f"seed {seed} fold {fold}: |S|={infos[0]['n_S']}, out_edges={infos[0]['out_edges']}, "
                f"in_edges={infos[0]['in_edges']}; {line} ({time.time() - t1:.0f}s)",
                flush=True,
            )

    pred_df = pd.concat(all_pred, ignore_index=True)
    assert np.isfinite(pred_df["pred"]).all(), "non-finite predictions in pred_df"
    pred_df.to_csv(out / "predictions.csv.gz", index=False)
    units = pd.DataFrame(all_info)
    summ, paired = summarize(units, opts.arms)
    summ.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)

    script_bytes = pathlib.Path(__file__).read_bytes()
    cfg = {
        **vars(opts),
        "device": str(opts.device),
        "command": " ".join([sys.executable, *sys.argv]),
        "commit": git_commit(),
        "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
        "torch": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and str(opts.device).startswith("cuda") else None,
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else None,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "design_dtype": "float32",
        "warm_seed_offset": WARM_SEED_OFFSET,
        "self_check": checks,
        "runtime_min": round((time.time() - t0) / 60, 2),
        "rows": "scoring rows = cohort group 1 of the outer-training rows; outer-test rows never loaded",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(summ.to_string(index=False))
    print(paired[paired.scale == "score_mae_cohort"].to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
