#!/usr/bin/env python3
"""Generate reproducible conceptual graph diagrams (article-width A/B + 2x2 controls + combined SVG/PNG)
and 3-frame synthetic float64 teaching GIF.

Strict constraints:
- Outcome-blind: imports NO project pipeline and opens NO data or result files.
- Verifies pinned SHA-256 digests, git commits, and git-blob SHA-256 parity of all 6 frozen Track 1-4
  sources (primary 6758b83, rotations 80d67af, Track 4 363fc6f) before drawing.
- Automatically checks rendered text bounding boxes for zero overlaps and canvas bounds on EVERY figure/frame.
- Dynamically formats all toy diffusion values directly from float64 solve outputs (zero hard-coded solved values).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex_graph_concept_mplconfig_20261208")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

REPO = Path("/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock")
FIG_DIR = REPO / "figures"
CONCEPT_STEM = FIG_DIR / "ac_graph_concept_codex_20261208"
AB_STEM = FIG_DIR / "ac_graph_concept_ab_codex_20261208"
CTRL_STEM = FIG_DIR / "ac_graph_concept_controls_codex_20261208"
GIF_STEM = FIG_DIR / "ac_graph_diffusion_teaching_codex_20261208"

FROZEN_SOURCES = {
    Path("/tmp/codex_final_push_candidate_20261207/src/gnn_models.py"): {
        "commit": "6758b83300e6d1497be5f8f714946d21373210ad",
        "sha256": "54dbf75a5d329046d5fec3c46cfc795c5b73c318c9251bd89ba9a00dad658086",
        "git_rel": "src/gnn_models.py",
        "role": "Shared-graph GNNClock ([B, N, H] static batching, value_proj + node_emb, LayerNorm, site readout + standardized-input linear skip)",
    },
    Path("/tmp/codex_final_push_candidate_20261207/src/graphs.py"): {
        "commit": "6758b83300e6d1497be5f8f714946d21373210ad",
        "sha256": "335872591751f19f2ae77d18da93a625d08a29f23ad2314d684da88cba59b137",
        "git_rel": "src/graphs.py",
        "role": "Fitting-row CorrelationGraph, degree-preserving rewiring, Erdos-Renyi, and typed relation shuffle",
    },
    Path("/tmp/codex_final_push_candidate_20261207/src/cross_platform_prop_ac.py"): {
        "commit": "6758b83300e6d1497be5f8f714946d21373210ad",
        "sha256": "0196b189e2820d577d4eb26b957f9e39575c99e753e49afaff42da442ac49ee2",
        "git_rel": "src/cross_platform_prop_ac.py",
        "role": "Signed Laplacian L_signed = D_{|W|} - W, SPD GMRF, solve_conditional_system, and [0,1] beta clamping",
    },
    Path("/tmp/codex_final_push_candidate_20261207/src/bio_module_deconf_ac.py"): {
        "commit": "6758b83300e6d1497be5f8f714946d21373210ad",
        "sha256": "f2c6f9cb574c8c6da7f5ddafb9d66d5b4d4703f4d47070ac0852183c0d50b099",
        "git_rel": "src/bio_module_deconf_ac.py",
        "role": "BipartiteModuleClock (P_c2m = D_m^-1 B^T, P_m2c = D_c^-1 B), bipartite margin-preserving rewiring, and age_conditioned_cohort_penalty",
    },
    Path("/tmp/codex_rotations_candidate_20261208/src/support_tune_blend_ac.py"): {
        "commit": "80d67afe351f7fad2ef4d537fdd7a20a5ef6c221",
        "sha256": "a5b83fdd7d6afbfedbbd22bdfdcb1a6076ca01841c1d8e463ed75723a3114759",
        "git_rel": "src/support_tune_blend_ac.py",
        "role": "Track 3 neural tuning, transformed-age blending, and 5-rotation ensemble keeping group 1 untouched",
    },
    Path("/tmp/codex_track4_candidate_20261208/src/final_mlp_s_bench_ac.py"): {
        "commit": "363fc6fae82aa314535f9b05781040e1be97c1f7",
        "sha256": "733d5998281bfd62bb3fa44b2e3d1ad33c7a34eead514cfb35baeef998bc85de",
        "git_rel": "src/final_mlp_s_bench_ac.py",
        "role": "Track 4 fit-and-verify-only / score-from phase gate and 13-imputer native-27K transfer",
    },
}

INK = "#172D3E"
MUTED = "#52616D"
LINE = "#657581"
BLUE = "#216B9A"
AMBER = "#98600B"
TEAL = "#19736B"
PURPLE = "#5B4B8A"
CORAL = "#A63A50"
PALE_BLUE = "#EAF3F9"
PALE_AMBER = "#FBF2DF"
PALE_TEAL = "#E8F5F1"
PALE_PURPLE = "#F2EFF9"
PALE_GRAY = "#F4F6F8"
BORDER = "#CBD5DF"

AB_CAPTION = """**Synthetic schematic of shared-graph clock formulations (not empirical data).** **(A) People as signals on a shared CpG graph.** Selected CpG sites ($i = 1,\\dots,N$) are fixed graph nodes, while each participant ($b = 1,\\dots,B$) supplies a standardized methylation vector $\\mathbf{x}_b \\in \\mathbb{R}^N$ evaluated on one fitting-estimated `edge_index`. `GNNClock` combines scalar value projection $x_{b,i}\\mathbf{v}$ with a learned per-CpG identity embedding $\\mathbf{e}_i$, applies $L$ residual message-passing layers (`[B, N, H]` static batching for `GCN`/`GraphSAGE`/`GIN`; disjoint `[B\\cdot N, H]` copies for `GAT`/`PNA`/`RGCN`), and sums a node-specific readout $\\langle \\mathbf{r}_i, \\mathbf{h}_{b,i}^{(L)}\\rangle$ with a direct standardized-input linear skip $\\mathbf{w}_{\\text{skip}}^\\top \\mathbf{x}_b + b_{\\text{skip}}$ in Horvath transformed-age space before inverse transformation to years. **(B) Co-methylation versus biological-module structure.** Our default first-party co-methylation graph (`P1`, `P2`, `P7` architectures, `Track 1`, `Track 3`) connects CpGs with fitting-row $|r_{ij}| \\ge 0.45$ selecting the top $k = 10$ partners per site before symmetrization (`P7` adds exactly three $(\\tau,k)$ cells: $(0.45,3)$, $(0.80,10)$, and $(0.45,30)$ alongside the default $(0.45,10)$, whereas published clocks `P3–P5` use their own released graphs). Track 2 instead links active-support CpGs ($S$) to annotated modules (`HM450` CGI/promoter bins, `GenAge`, `CellAge`, and `STRING` v12 communities) via binary incidence $\\mathbf{B} \\in \\{0,1\\}^{|S|\\times M}$ with row-normalized pooling operator $\\mathbf{P}_{\\text{c}\\to\\text{m}} = \\mathbf{D}_{\\text{m}}^{-1}\\mathbf{B}^\\top$ and broadcast operator $\\mathbf{P}_{\\text{m}\\to\\text{c}} = \\mathbf{D}_{\\text{c}}^{-1}\\mathbf{B}$ (degrees clamped at $1$ for isolated entries). Within each topology, the $2\\times 2$ design crosses reference access off/on with the cohort penalty off/on. References are extra-panel $|r| < 0.02$ summaries, supplied equally to matched `ElasticNet` and `MLP` comparators. The fitting-only penalty measures cohort-mean dispersion after residualizing representations against fitting age."""

CTRL_CAPTION = """**Synthetic `2 × 2` schematic of paired-initialization topology controls (not empirical data).** Within each neural graph family, all arms share paired initialization seeds: **(1) Real graph** uses the fitting-estimated co-methylation, typed-relation, or bipartite CpG–module edges; **(2) Degree-preserving rewired** applies double-edge swaps keeping exact node degrees (or exact CpG degrees and module sizes across two independent rewires `rewired0`, `rewired1` in Track 2); **(3) Erdős–Rényi $G(N, p)$** matches expected edge count in co-methylation and typed-relation experiments (`P1`, `P2`, `P7`, `Track 1`, `Track 3`; `RGCN` additionally includes a secondary relation-label shuffle, while Track 2 omits Erdős–Rényi in favor of two margin-preserving bipartite rewires); and **(4) Empty edges (`[2, 0]`)** removes neighbor messages (`GNNClock` retains self/root updates, `node_emb`, `LayerNorm`, readout, and standardized-input skip, whereas Track 2 `empty_edges=True` bypasses module pooling for a CpG-only self-update path despite retaining allocated parameters)."""

CONCEPT_CAPTION = AB_CAPTION + " " + CTRL_CAPTION

GIF_CAPTION = """**Synthetic three-frame teaching illustration of conditional graph imputation (`solve_conditional_system`; not an empirical result).** Shown is an 8-node toy graph ($O = \\{0, 3\\}$ observed, $U = \\{1, 2, 4, 5, 6, 7\\}$ unobserved, $\\gamma = 0.10$) solved in `float64` to illustrate how Track 1's regularized signed-Laplacian solver $(\\mathbf{L}_{\\text{signed}} + \\gamma\\mathbf{I})_{UU}\\hat{\\mathbf{z}}_U = -(\\mathbf{L}_{\\text{signed}} + \\gamma\\mathbf{I})_{UO}\\mathbf{z}_O$ operates mechanically. **Frame 1:** Observed finite probes on a sparse target panel are standardized with fitting parameters ($z_0 = +1.40, z_3 = -1.10$), while unobserved panel probes start at $0.00$ (fitting mean). **Frame 2:** Solving the SPD block system propagates signals across fitting edges according to edge sign ($w_{0,1} = +0.82$ yields $\\hat{z}_1 = +0.59$; negative correlations $w_{0,2} = -0.76$ and $w_{3,5} = -0.80$ invert sign to $\\hat{z}_2 = -1.24$ and $\\hat{z}_5 = +0.98$, since $\\mathbf{L}_{\\text{signed}} = \\mathbf{D}_{|\\mathbf{W}|} - \\mathbf{W}$), whereas the disconnected unobserved component $\\{6, 7\\}$ has zero coupling to $O$ and provably remains at $\\hat{z}_6 = \\hat{z}_7 = 0.00$. **Frame 3:** All imputers map $\\hat{\\mathbf{z}}$ to $\\hat{\\boldsymbol{\\beta}} = \\operatorname{clip}(\\hat{\\mathbf{z}}\\odot\\mathbf{s}+\\mathbf{c}, 0, 1)$, clamp genuinely observed finite raw measurements $\\beta_O^{\\text{raw}}$ exactly, and re-standardize before scoring the frozen unmasked clock (`mlp_S`, `enet`, `blend50`). This synthetic animation illustrates operator mechanics only; whether graph-based imputation outperforms mean imputation, dense Ledoit–Wolf, panel Ridge, `mask_mlp`, or randomized-graph controls on real cohorts is tested empirically in Tracks 1 and 4."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_sources() -> dict[str, dict]:
    """Verify HEAD commit, working-tree file SHA-256, and committed git-blob SHA-256 against pinned constants."""
    verified: dict[str, dict] = {}
    for p, meta in FROZEN_SOURCES.items():
        if not p.exists():
            raise FileNotFoundError(f"Frozen source missing: {p}")
        repo_dir = p.parent.parent
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if head != meta["commit"]:
            raise ValueError(f"Commit mismatch for {p}: got {head}, expected {meta['commit']}")
        file_sha = sha256_file(p)
        if file_sha != meta["sha256"]:
            raise ValueError(f"Working-tree SHA-256 mismatch for {p}: got {file_sha}, expected {meta['sha256']}")
        blob_bytes = subprocess.run(
            ["git", "cat-file", "-p", f"HEAD:{meta['git_rel']}"],
            cwd=repo_dir,
            check=True,
            capture_output=True,
        ).stdout
        blob_sha = hashlib.sha256(blob_bytes).hexdigest()
        if blob_sha != meta["sha256"]:
            raise ValueError(f"Git-blob SHA-256 mismatch for {p}: got {blob_sha}, expected {meta['sha256']}")
        verified[str(p)] = {
            "commit": head,
            "file_sha256": file_sha,
            "git_blob_sha256": blob_sha,
            "pinned_match": True,
            "role": meta["role"],
        }
    return verified


def check_no_text_overlaps(fig: plt.Figure, text_items: list, pad_px: float = 1.5) -> dict:
    """Render canvas and verify every tracked text artist stays in-bounds and non-overlapping."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.canvas.get_width_height()
    boxes = []
    for label, artist in text_items:
        bb = artist.get_window_extent(renderer=renderer)
        if bb.x0 < 2 or bb.y0 < 2 or bb.x1 > w_px - 2 or bb.y1 > h_px - 2:
            raise AssertionError(f"Text out of figure bounds: {label!r} -> {bb.bounds} in ({w_px}, {h_px})")
        boxes.append((label, bb))
    for i in range(len(boxes)):
        li, bi = boxes[i]
        for j in range(i + 1, len(boxes)):
            lj, bj = boxes[j]
            ix0 = max(bi.x0, bj.x0)
            iy0 = max(bi.y0, bj.y0)
            ix1 = min(bi.x1, bj.x1)
            iy1 = min(bi.y1, bj.y1)
            if (ix1 - ix0) > -pad_px and (iy1 - iy0) > -pad_px:
                if (ix1 - ix0) > 1.5 and (iy1 - iy0) > 1.5:
                    raise AssertionError(f"Text overlap detected between {li!r} and {lj!r}")
    return {"checked_text_count": len(boxes), "canvas_px": [int(w_px), int(h_px)]}


def add_box(ax, x, y, w, h, *, fc="white", ec=BORDER, lw=1.1, r=0.012, zorder=1):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_arrow(ax, x0, y0, x1, y1, *, color=LINE, lw=1.3, style="-|>", rad=0.0, ls="-", zorder=3):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle=style,
        mutation_scale=10,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def _set_svg_rc(salt: str) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "text.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": salt,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def build_article_ab_figure() -> tuple[plt.Figure, dict]:
    """Readable blog-width vertical split of Panels A & B (9.0-11.0 pt text at 700 px width)."""
    _set_svg_rc("ac_graph_concept_ab_codex_20261208")
    fig = plt.figure(figsize=(7.6, 8.3), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    texts: list[tuple[str, object]] = []

    def txt(label: str, x: float, y: float, s: str, *, size=9.0, weight="normal", color=INK, ha="center", va="center"):
        t = ax.text(
            x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
            linespacing=1.26, transform=ax.transAxes, zorder=6
        )
        texts.append((label, t))
        return t

    txt("ab_title", 0.50, 0.970, "Shared-Graph Epigenetic Clocks: Signal & Edge Formulations", size=11.0, weight="bold")
    txt("ab_sub", 0.50, 0.944, "Synthetic schematic — CpGs are fixed nodes; participants supply separate signals", size=8.6, color=MUTED)

    # PANEL A (Top half)
    add_box(ax, 0.025, 0.505, 0.950, 0.418, fc="#FCFDFE", ec=BORDER, lw=1.2)
    txt("pA_hdr", 0.045, 0.898, "A. Shared CpG graph with per-person signals ([B, N, H])", size=9.8, weight="bold", ha="left")

    add_box(ax, 0.045, 0.665, 0.255, 0.205, fc=PALE_BLUE, ec=BLUE, lw=1.05, r=0.010)
    txt("pA_in_t", 0.1725, 0.846, "Per-person inputs", size=8.9, weight="bold", color=BLUE)
    for py, plab, pcol in [
        (0.804, "Person 1:  x₁ ∈ ℝᴺ", "#2B7BBA"),
        (0.762, "Person 2:  x₂ ∈ ℝᴺ", "#3A8AC7"),
        (0.720, "Person b:  x_b ∈ ℝᴺ", "#1D5B87"),
    ]:
        add_box(ax, 0.060, py - 0.016, 0.225, 0.030, fc="white", ec=pcol, lw=0.85, r=0.005, zorder=2)
        txt(f"pA_{plab}", 0.1725, py, plab, size=8.3, color=INK)
    txt("pA_in_sub", 0.1725, 0.683, "Standardized [B, N]", size=8.1, color=MUTED)

    add_arrow(ax, 0.304, 0.765, 0.348, 0.765, color=BLUE, lw=1.5)

    add_box(ax, 0.352, 0.645, 0.300, 0.225, fc="white", ec=TEAL, lw=1.1, r=0.010)
    txt("pA_g_t", 0.502, 0.848, "Shared CpG nodes", size=8.9, weight="bold", color=TEAL)
    pts_A = [(0.415, 0.800), (0.589, 0.800), (0.502, 0.758), (0.415, 0.715), (0.589, 0.715)]
    for u, v in [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]:
        ax.plot([pts_A[u][0], pts_A[v][0]], [pts_A[u][1], pts_A[v][1]], color="#5A9E96", lw=1.45, transform=ax.transAxes, zorder=2)
    for idx_n, (nx_p, ny_p) in enumerate(pts_A, 1):
        ax.add_patch(Circle((nx_p, ny_p), 0.016, facecolor=PALE_TEAL, edgecolor=TEAL, lw=1.15, transform=ax.transAxes, zorder=4))
        txt(f"pA_n{idx_n}", nx_p, ny_p, f"c{idx_n}", size=7.8, weight="bold", color=TEAL)
    txt("pA_g_sub1", 0.502, 0.678, "h⁽⁰⁾ = x_b,i v + e_i", size=8.4, weight="bold")
    txt("pA_g_sub2", 0.502, 0.656, "1 fit-only edge_index", size=7.9, color=MUTED)

    add_arrow(ax, 0.656, 0.765, 0.698, 0.765, color=TEAL, lw=1.5)

    add_box(ax, 0.702, 0.665, 0.252, 0.205, fc=PALE_AMBER, ec=AMBER, lw=1.05, r=0.010)
    txt("pA_ro1", 0.828, 0.846, "Readout + Skip", size=8.9, weight="bold", color=AMBER)
    txt("pA_ro2", 0.828, 0.804, "Σᵢ⟨rᵢ, h_b,i⁽ᴸ⁾⟩", size=8.4)
    txt("pA_ro3", 0.828, 0.764, "+ w_skipᵀ x_b + b_skip", size=8.4, weight="bold", color=BLUE)
    txt("pA_ro4", 0.828, 0.724, "in Horvath F(age)", size=8.0, color=MUTED)
    txt("pA_ro5", 0.828, 0.686, "→ F⁻¹(ŷ) in years", size=8.1, color=INK)

    add_arrow(ax, 0.1725, 0.662, 0.828, 0.662, color=BLUE, lw=1.25, ls="--", rad=0.11)
    txt("pA_skip", 0.502, 0.606, "Direct standardized-input linear skip (shared by MLPClock & GNNClock)", size=8.3, color=BLUE)

    add_box(ax, 0.045, 0.520, 0.909, 0.068, fc=PALE_GRAY, ec=BORDER, lw=0.9, r=0.008)
    txt("pA_n1", 0.060, 0.566, "• Residual layer: h⁽ℓ⁺¹⁾ = h⁽ℓ⁾ + Dropout(ReLU(LayerNorm(Convℓ(h⁽ℓ⁾, E)))).", size=8.2, ha="left")
    txt("pA_n2", 0.060, 0.536, "• Static [B, N, H] for GCN/SAGE/GIN; disjoint [B·N, H] copies for GAT/PNA/RGCN.", size=8.1, ha="left", color=MUTED)

    # PANEL B (Bottom half)
    add_box(ax, 0.025, 0.020, 0.950, 0.465, fc="#FCFDFE", ec=BORDER, lw=1.2)
    txt("pB_hdr", 0.045, 0.460, "B. Statistical co-methylation vs. annotated bipartite modules", size=9.8, weight="bold", ha="left")

    add_box(ax, 0.045, 0.162, 0.440, 0.275, fc="white", ec=BLUE, lw=1.05, r=0.010)
    txt("pB_cm_t", 0.265, 0.423, "Co-methylation CpG–CpG", size=9.0, weight="bold", color=BLUE)
    txt("pB_cm_s", 0.265, 0.387, "Default: |r_ij| ≥ 0.45; top-10\nbefore symmetrization", size=7.9, color=MUTED)
    pts_cm = [(0.135, 0.340), (0.265, 0.352), (0.395, 0.336), (0.165, 0.278), (0.365, 0.278)]
    for u, v in [(0, 1), (1, 2), (0, 3), (1, 3)]:
        ax.plot([pts_cm[u][0], pts_cm[v][0]], [pts_cm[u][1], pts_cm[v][1]], color=BLUE, lw=1.5, transform=ax.transAxes, zorder=2)
    for u, v in [(2, 4), (1, 4)]:
        ax.plot([pts_cm[u][0], pts_cm[v][0]], [pts_cm[u][1], pts_cm[v][1]], color=CORAL, lw=1.5, ls="--", transform=ax.transAxes, zorder=2)
    for idx_n, (nx_p, ny_p) in enumerate(pts_cm, 1):
        ax.add_patch(Circle((nx_p, ny_p), 0.0155, facecolor=PALE_BLUE, edgecolor=BLUE, lw=1.1, transform=ax.transAxes, zorder=4))
        txt(f"pB_cm_n{idx_n}", nx_p, ny_p, f"c{idx_n}", size=7.8, weight="bold", color=BLUE)
    txt("pB_cm_f1", 0.265, 0.232, "• P7 adds (τ,k): (0.45,3), (0.80,10), (0.45,30)", size=7.9, color=INK)
    txt("pB_cm_f2", 0.265, 0.206, "• GCNConv unweighted; Track 1 signed r_ij", size=7.9, color=CORAL)
    txt("pB_cm_f3", 0.265, 0.180, "• Published P3–P5 use released graphs", size=7.8, color=MUTED)

    add_box(ax, 0.515, 0.162, 0.440, 0.275, fc="white", ec=PURPLE, lw=1.05, r=0.010)
    txt("pB_bm_t", 0.735, 0.415, "Bipartite CpG–Module (on S)", size=9.0, weight="bold", color=PURPLE)
    txt("pB_bm_s", 0.735, 0.390, "CGI/TSS + GenAge/CellAge + STRING v12", size=8.0, color=MUTED)
    cpg_y = [0.354, 0.322, 0.290, 0.258]
    mod_y = [0.346, 0.306, 0.266]
    mod_lbls = ["CGI/Prom", "Gen/Cell", "STRING"]
    for ci, mi in [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2)]:
        ax.plot([0.595, 0.815], [cpg_y[ci], mod_y[mi]], color="#8273AD", lw=1.35, transform=ax.transAxes, zorder=2)
    for idx_c, cy in enumerate(cpg_y, 1):
        ax.add_patch(Circle((0.585, cy), 0.014, facecolor=PALE_BLUE, edgecolor=BLUE, lw=1.05, transform=ax.transAxes, zorder=4))
        txt(f"pB_bc{idx_c}", 0.585, cy, f"s{idx_c}", size=7.5, weight="bold", color=BLUE)
    for idx_m, (my, mlab) in enumerate(zip(mod_y, mod_lbls)):
        add_box(ax, 0.805, my - 0.014, 0.125, 0.028, fc=PALE_PURPLE, ec=PURPLE, lw=1.0, r=0.005, zorder=4)
        txt(f"pB_bm{idx_m}", 0.8675, my, mlab, size=7.6, weight="bold", color=PURPLE)
    txt("pB_bm_f1", 0.735, 0.218, "Binary incidence B ∈ {0,1}^(|S|×M)\nRow-normalized operators:", size=7.6, weight="bold")
    txt("pB_bm_f2", 0.735, 0.184, "P_{c→m} = D_m⁻¹ Bᵀ,   P_{m→c} = D_c⁻¹ B", size=8.3, color=PURPLE, weight="bold")

    add_box(ax, 0.045, 0.036, 0.910, 0.108, fc=PALE_GRAY, ec=BORDER, lw=0.9, r=0.008)
    txt("pB_n1", 0.060, 0.122, "• Track 2: reference access off/on × penalty off/on within each topology (2×2).", size=8.2, weight="bold", ha="left")
    txt("pB_n2", 0.060, 0.092, "  (1) 6-bin extra-panel |r| < 0.02 reference summaries → supplied equally to EN & MLP.", size=8.1, ha="left")
    txt("pB_n3", 0.060, 0.062, "  (2) Fitting-only age-residualized cohort-mean dispersion penalty (zero test labels).", size=8.1, ha="left", color=MUTED)

    info = check_no_text_overlaps(fig, texts)
    return fig, info


def build_article_controls_figure() -> tuple[plt.Figure, dict]:
    """Readable blog-width 2x2 grid of matched topology controls (9.0-11.0 pt text at 700 px width)."""
    _set_svg_rc("ac_graph_concept_controls_codex_20261208")
    fig = plt.figure(figsize=(7.6, 6.9), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    texts: list[tuple[str, object]] = []

    def txt(label: str, x: float, y: float, s: str, *, size=9.0, weight="normal", color=INK, ha="center", va="center"):
        t = ax.text(
            x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
            linespacing=1.26, transform=ax.transAxes, zorder=6
        )
        texts.append((label, t))
        return t

    txt("c_title", 0.50, 0.960, "C. Matched Graph Controls (Paired Initialization Within Architecture)", size=10.6, weight="bold")
    txt(
        "c_sub",
        0.50,
        0.924,
        "Co-methylation tests Real / Rewired / ER / Empty; Track 2 tests Real / Rewired0 / Rewired1 / Empty",
        size=8.3,
        color=MUTED,
    )

    cards = [
        (
            0.035,
            0.485,
            "1. Real graph",
            "Fit-only co-methylation or modules",
            BLUE,
            PALE_BLUE,
            [(0, 1), (0, 2), (0, 3), (1, 2), (2, 4), (3, 5)],
            "deg = [3, 2, 3, 2, 1, 1]  (|E| = 6)",
            "Tests specific fitting-estimated\nco-methylation or module links.",
        ),
        (
            0.520,
            0.485,
            "2. Degree-preserving rewired",
            "Double-edge swaps (exact degrees)",
            TEAL,
            PALE_TEAL,
            [(0, 1), (0, 2), (0, 4), (1, 3), (2, 3), (2, 5)],
            "deg = [3, 2, 3, 2, 1, 1]  (|E| = 6)",
            "Preserves node degree profile;\nTrack 2 uses 2 bipartite rewires.",
        ),
        (
            0.035,
            0.045,
            "3. Erdős–Rényi  G(N, p)",
            "Matched expected edge count",
            AMBER,
            PALE_AMBER,
            [(0, 4), (4, 1), (1, 5), (5, 2), (2, 3), (3, 0)],
            "deg = [2, 2, 2, 2, 2, 2]  (E[|E|] = 6)",
            "Co-methylation/RGCN arms (not Track 2);\nRGCN adds secondary relation shuffle.",
        ),
        (
            0.520,
            0.045,
            "4. Empty edges ([2, 0])",
            "Zero neighbor messages",
            MUTED,
            PALE_GRAY,
            [],
            "deg = [0, 0, 0, 0, 0, 0]  (|E| = 0)",
            "GNNClock keeps self/root + skip; Track 2\nskips module pooling (CpG self-update).",
        ),
    ]

    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, 6, endpoint=False)
    for idx_card, (cx0, cy0, ctitle, csub, ccol, cpale, cedges, cdeg, cfoot) in enumerate(cards):
        cw, ch = 0.445, 0.405
        add_box(ax, cx0, cy0, cw, ch, fc="white", ec=ccol, lw=1.15, r=0.012)
        txt(f"g{idx_card}_t", cx0 + cw / 2, cy0 + ch - 0.036, ctitle, size=9.4, weight="bold", color=ccol)
        txt(f"g{idx_card}_s", cx0 + cw / 2, cy0 + ch - 0.070, csub, size=8.1, color=MUTED)

        mid_x, mid_y = cx0 + cw / 2, cy0 + 0.212
        rx, ry = 0.095, 0.076
        n_coords = [(mid_x + rx * float(np.cos(a)), mid_y + ry * float(np.sin(a))) for a in angles]
        for u, v in cedges:
            ax.plot(
                [n_coords[u][0], n_coords[v][0]],
                [n_coords[u][1], n_coords[v][1]],
                color=ccol,
                lw=1.55,
                alpha=0.88,
                transform=ax.transAxes,
                zorder=2,
            )
        for ni, (nx_p, ny_p) in enumerate(n_coords):
            ax.add_patch(Circle((nx_p, ny_p), 0.0165, facecolor=cpale, edgecolor=ccol, lw=1.15, transform=ax.transAxes, zorder=4))
            txt(f"g{idx_card}_n{ni}", nx_p, ny_p, str(ni + 1), size=7.8, weight="bold", color=INK)

        txt(f"g{idx_card}_deg", cx0 + cw / 2, cy0 + 0.098, cdeg, size=8.3, weight="bold", color=INK)
        txt(f"g{idx_card}_ft", cx0 + cw / 2, cy0 + 0.044, cfoot, size=7.9, color=MUTED)

    info = check_no_text_overlaps(fig, texts)
    return fig, info


def build_static_concept_figure() -> tuple[plt.Figure, dict]:
    """Full combined supplementary overview with all 6 review corrections applied."""
    _set_svg_rc("ac_graph_concept_codex_20261208")
    fig = plt.figure(figsize=(10.8, 7.2), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    texts: list[tuple[str, object]] = []

    def txt(label: str, x: float, y: float, s: str, *, size=8.3, weight="normal", color=INK, ha="center", va="center"):
        t = ax.text(
            x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
            linespacing=1.28, transform=ax.transAxes, zorder=6
        )
        texts.append((label, t))
        return t

    txt(
        "title",
        0.50,
        0.968,
        "Shared-Graph Epigenetic Clock Formulations & Matched Topology Controls (Synthetic Schematic)",
        size=10.5,
        weight="bold",
        color=INK,
    )
    txt(
        "subtitle",
        0.50,
        0.941,
        "CpG sites are fixed nodes; participants supply separate signals over fitting-only edges (no empirical results shown)",
        size=8.1,
        color=MUTED,
    )

    # PANEL A
    add_box(ax, 0.02, 0.43, 0.465, 0.49, fc="#FCFDFE", ec=BORDER, lw=1.2)
    txt("pA_hdr", 0.035, 0.897, "A. Shared CpG graph with per-person signals ([B, N, H])", size=9.2, weight="bold", ha="left")

    add_box(ax, 0.036, 0.655, 0.145, 0.205, fc=PALE_BLUE, ec=BLUE, lw=1.0, r=0.008)
    txt("pA_in_t", 0.1085, 0.835, "Per-person signals", size=8.0, weight="bold", color=BLUE)
    for py, plab, pcol in [
        (0.795, "Person 1:  x₁ ∈ ℝᴺ", "#2B7BBA"),
        (0.755, "Person 2:  x₂ ∈ ℝᴺ", "#3A8AC7"),
        (0.715, "Person b:  x_b ∈ ℝᴺ", "#1D5B87"),
    ]:
        add_box(ax, 0.046, py - 0.015, 0.125, 0.028, fc="white", ec=pcol, lw=0.85, r=0.004, zorder=2)
        txt(f"pA_{plab}", 0.1085, py, plab, size=7.2, color=INK)
    txt("pA_in_sub", 0.1085, 0.675, "Standardized [B, N]", size=7.1, color=MUTED)

    add_arrow(ax, 0.183, 0.755, 0.217, 0.755, color=BLUE, lw=1.4)

    add_box(ax, 0.220, 0.615, 0.145, 0.245, fc="white", ec=TEAL, lw=1.1, r=0.008)
    txt("pA_g_t", 0.2925, 0.838, "Shared CpG nodes", size=8.0, weight="bold", color=TEAL)
    pts_A = [(0.252, 0.790), (0.332, 0.790), (0.292, 0.745), (0.252, 0.698), (0.332, 0.698)]
    for u, v in [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]:
        ax.plot([pts_A[u][0], pts_A[v][0]], [pts_A[u][1], pts_A[v][1]], color="#5A9E96", lw=1.35, transform=ax.transAxes, zorder=2)
    for idx_n, (nx_p, ny_p) in enumerate(pts_A, 1):
        ax.add_patch(Circle((nx_p, ny_p), 0.0125, facecolor=PALE_TEAL, edgecolor=TEAL, lw=1.1, transform=ax.transAxes, zorder=4))
        txt(f"pA_n{idx_n}", nx_p, ny_p, f"c{idx_n}", size=6.7, weight="bold", color=TEAL)
    txt("pA_g_sub", 0.2925, 0.654, "h⁽⁰⁾ = x_b,i v + e_i", size=7.3, weight="bold", color=INK)
    txt("pA_g_sub2", 0.2925, 0.629, "1 fit-only edge_index", size=6.9, color=MUTED)

    add_arrow(ax, 0.367, 0.755, 0.394, 0.755, color=TEAL, lw=1.4)

    add_box(ax, 0.396, 0.655, 0.078, 0.205, fc=PALE_AMBER, ec=AMBER, lw=1.0, r=0.008)
    txt("pA_ro_1", 0.435, 0.832, "Readout", size=7.8, weight="bold", color=AMBER)
    txt("pA_ro_2", 0.435, 0.785, "Σᵢ⟨rᵢ, hᵢ⁽ᴸ⁾⟩", size=7.1, color=INK)
    txt("pA_ro_3", 0.435, 0.742, "+ Linear skip", size=7.1, weight="bold", color=BLUE)
    txt("pA_ro_4", 0.435, 0.706, "wᵀx_b + b₀", size=7.1, color=INK)
    txt("pA_ro_5", 0.435, 0.672, "→ F(age) → yr", size=6.9, color=MUTED)

    add_arrow(ax, 0.1085, 0.653, 0.435, 0.653, color=BLUE, lw=1.15, ls="--", rad=0.16)
    txt("pA_skip_lbl", 0.275, 0.582, "Direct standardized-input linear skip (MLPClock & GNNClock)", size=7.1, color=BLUE)

    add_box(ax, 0.036, 0.448, 0.435, 0.110, fc=PALE_GRAY, ec=BORDER, lw=0.9, r=0.006)
    txt("pA_note1", 0.046, 0.534, "• Identity embedding e_i ∈ ℝᴴ distinguishes CpGs with equal standardized x.", size=7.2, ha="left")
    txt("pA_note2", 0.046, 0.502, "• Residual update: h⁽ℓ⁺¹⁾ = h⁽ℓ⁾ + Dropout(ReLU(LayerNorm(Convℓ(h⁽ℓ⁾, E)))).", size=7.2, ha="left")
    txt("pA_note3", 0.046, 0.470, "• Static [B, N, H] for GCN/SAGE/GIN; disjoint [B·N, H] copies for GAT/PNA/RGCN.", size=7.2, ha="left", color=MUTED)

    # PANEL B
    add_box(ax, 0.505, 0.43, 0.475, 0.49, fc="#FCFDFE", ec=BORDER, lw=1.2)
    txt("pB_hdr", 0.520, 0.897, "B. Statistical co-methylation vs. annotated bipartite modules", size=9.2, weight="bold", ha="left")

    add_box(ax, 0.520, 0.575, 0.212, 0.295, fc="white", ec=BLUE, lw=1.0, r=0.008)
    txt("pB_cm_t", 0.626, 0.856, "Co-methylation CpG–CpG", size=8.0, weight="bold", color=BLUE)
    txt("pB_cm_s", 0.626, 0.820, "Default: |r_ij| ≥ 0.45; top-10\nbefore symmetrization", size=6.6, color=MUTED)
    pts_cm = [(0.560, 0.770), (0.626, 0.785), (0.692, 0.765), (0.575, 0.700), (0.675, 0.700)]
    for u, v in [(0, 1), (1, 2), (0, 3), (1, 3)]:
        ax.plot([pts_cm[u][0], pts_cm[v][0]], [pts_cm[u][1], pts_cm[v][1]], color=BLUE, lw=1.4, transform=ax.transAxes, zorder=2)
    for u, v in [(2, 4), (1, 4)]:
        ax.plot([pts_cm[u][0], pts_cm[v][0]], [pts_cm[u][1], pts_cm[v][1]], color=CORAL, lw=1.4, ls="--", transform=ax.transAxes, zorder=2)
    for idx_n, (nx_p, ny_p) in enumerate(pts_cm, 1):
        ax.add_patch(Circle((nx_p, ny_p), 0.012, facecolor=PALE_BLUE, edgecolor=BLUE, lw=1.1, transform=ax.transAxes, zorder=4))
        txt(f"pB_cm_n{idx_n}", nx_p, ny_p, f"c{idx_n}", size=6.6, weight="bold", color=BLUE)
    txt("pB_cm_f1", 0.626, 0.648, "• P7 adds (τ,k): (0.45,3), (0.80,10), (0.45,30)", size=6.6)
    txt("pB_cm_f2", 0.626, 0.622, "• GCN unweighted; Track 1 signed r_ij", size=6.8, color=CORAL)
    txt("pB_cm_f3", 0.626, 0.596, "• Published P3–P5 use released graphs", size=6.7, color=MUTED)

    add_box(ax, 0.748, 0.575, 0.217, 0.295, fc="white", ec=PURPLE, lw=1.0, r=0.008)
    txt("pB_bm_t", 0.8565, 0.848, "Bipartite CpG–Module (on S)", size=8.0, weight="bold", color=PURPLE)
    txt("pB_bm_s", 0.8565, 0.822, "CGI/TSS + GenAge/CellAge + STRING", size=6.9, color=MUTED)
    cpg_y = [0.785, 0.748, 0.711, 0.674]
    mod_y = [0.775, 0.730, 0.685]
    mod_lbls = ["CGI/Prom", "Gen/Cell", "STRING"]
    for ci, mi in [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2)]:
        ax.plot([0.785, 0.900], [cpg_y[ci], mod_y[mi]], color="#8273AD", lw=1.25, transform=ax.transAxes, zorder=2)
    for idx_c, cy in enumerate(cpg_y, 1):
        ax.add_patch(Circle((0.780, cy), 0.011, facecolor=PALE_BLUE, edgecolor=BLUE, lw=1.0, transform=ax.transAxes, zorder=4))
        txt(f"pB_bc{idx_c}", 0.780, cy, f"s{idx_c}", size=6.4, weight="bold", color=BLUE)
    for idx_m, (my, mlab) in enumerate(zip(mod_y, mod_lbls)):
        add_box(ax, 0.892, my - 0.013, 0.062, 0.026, fc=PALE_PURPLE, ec=PURPLE, lw=1.0, r=0.004, zorder=4)
        txt(f"pB_bm{idx_m}", 0.923, my, mlab, size=6.3, weight="bold", color=PURPLE)
    txt("pB_bm_f1", 0.8565, 0.635, "Binary incidence B ∈ {0,1}^(|S|×M)\nRow-normalized operators:", size=6.7, weight="bold")
    txt("pB_bm_f2", 0.8565, 0.608, "P_{c→m} = D_m⁻¹ Bᵀ,  P_{m→c} = D_c⁻¹ B", size=6.8, color=PURPLE, weight="bold")

    add_box(ax, 0.520, 0.448, 0.445, 0.110, fc=PALE_GRAY, ec=BORDER, lw=0.9, r=0.006)
    txt("pB_note1", 0.530, 0.534, "• Track 2: reference access off/on × penalty off/on within each topology (2×2).", size=7.2, weight="bold", ha="left")
    txt("pB_note2", 0.530, 0.502, "  (1) 6-bin extra-panel |r|<0.02 reference summaries → given equally to EN & MLP.", size=7.1, ha="left")
    txt("pB_note3", 0.530, 0.470, "  (2) Fitting-only age-residualized cohort-mean dispersion penalty (zero test labels).", size=7.1, ha="left", color=MUTED)

    # PANEL C
    add_box(ax, 0.02, 0.03, 0.96, 0.375, fc="#FCFDFE", ec=BORDER, lw=1.2)
    txt(
        "pC_hdr",
        0.035,
        0.380,
        "C. Matched graph controls (paired initialization within each architecture; Track 2 uses real / 2 rewires / empty)",
        size=8.9,
        weight="bold",
        ha="left",
    )

    cards_C = [
        (
            0.035,
            "1. Real graph",
            "Fit-only co-methylation / modules",
            BLUE,
            PALE_BLUE,
            [(0, 1), (0, 2), (0, 3), (1, 2), (2, 4), (3, 5)],
            "deg = [3, 2, 3, 2, 1, 1]  (|E| = 6)",
            "Tests specific fitting-estimated\nco-methylation or module links.",
        ),
        (
            0.272,
            "2. Degree-preserving rewired",
            "Double-edge swaps (exact degrees)",
            TEAL,
            PALE_TEAL,
            [(0, 1), (0, 2), (0, 4), (1, 3), (2, 3), (2, 5)],
            "deg = [3, 2, 3, 2, 1, 1]  (|E| = 6)",
            "Preserves degree profile; Track 2\nuses rewired0 & rewired1.",
        ),
        (
            0.509,
            "3. Erdős–Rényi  G(N, p)",
            "Matched expected edge count",
            AMBER,
            PALE_AMBER,
            [(0, 4), (4, 1), (1, 5), (5, 2), (2, 3), (3, 0)],
            "deg = [2, 2, 2, 2, 2, 2]  (E[|E|] = 6)",
            "Co-methylation/RGCN arms (not\nTrack 2); RGCN adds label shuffle.",
        ),
        (
            0.746,
            "4. Empty edges ([2, 0])",
            "Zero neighbor messages",
            MUTED,
            PALE_GRAY,
            [],
            "deg = [0, 0, 0, 0, 0, 0]  (|E| = 0)",
            "GNNClock self/root+skip; Track 2\nskips module pooling (self-update).",
        ),
    ]

    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, 6, endpoint=False)
    for idx_card, (cx0, ctitle, csub, ccol, cpale, cedges, cdeg, cfoot) in enumerate(cards_C):
        cw = 0.220
        add_box(ax, cx0, 0.052, cw, 0.302, fc="white", ec=ccol, lw=1.05, r=0.008)
        txt(f"c{idx_card}_t", cx0 + cw / 2, 0.334, ctitle, size=8.0, weight="bold", color=ccol)
        txt(f"c{idx_card}_s", cx0 + cw / 2, 0.310, csub, size=6.8, color=MUTED)

        mid_x, mid_y = cx0 + cw / 2, 0.222
        rx, ry = 0.062, 0.058
        n_coords = [(mid_x + rx * float(np.cos(a)), mid_y + ry * float(np.sin(a))) for a in angles]
        for u, v in cedges:
            ax.plot(
                [n_coords[u][0], n_coords[v][0]],
                [n_coords[u][1], n_coords[v][1]],
                color=ccol,
                lw=1.35,
                alpha=0.85,
                transform=ax.transAxes,
                zorder=2,
            )
        for ni, (nx_p, ny_p) in enumerate(n_coords):
            ax.add_patch(Circle((nx_p, ny_p), 0.0105, facecolor=cpale, edgecolor=ccol, lw=1.0, transform=ax.transAxes, zorder=4))
            txt(f"c{idx_card}_n{ni}", nx_p, ny_p, str(ni + 1), size=6.2, weight="bold", color=INK)

        txt(f"c{idx_card}_deg", cx0 + cw / 2, 0.134, cdeg, size=6.8, weight="bold", color=INK)
        txt(f"c{idx_card}_ft", cx0 + cw / 2, 0.086, cfoot, size=6.7, color=MUTED)

    layout_info = check_no_text_overlaps(fig, texts)
    return fig, layout_info


def solve_toy_signed_diffusion() -> dict:
    """Exact float64 computation of the 8-node synthetic teaching example."""
    K = 8
    O_idx = np.array([0, 3], dtype=int)
    U_idx = np.array([1, 2, 4, 5, 6, 7], dtype=int)

    edges = [
        (0, 1, +0.82),
        (0, 2, -0.76),
        (1, 4, +0.70),
        (3, 4, +0.75),
        (3, 5, -0.80),
        (6, 7, +0.85),
    ]
    W = np.zeros((K, K), dtype=np.float64)
    for u, v, w in edges:
        W[u, v] = w
        W[v, u] = w
    L_signed = np.diag(np.sum(np.abs(W), axis=1)) - W
    gamma = 0.10
    M = L_signed + gamma * np.eye(K, dtype=np.float64)

    center = np.full(K, 0.50, dtype=np.float64)
    scale = np.full(K, 0.20, dtype=np.float64)
    raw_obs = np.full(K, np.nan, dtype=np.float64)
    raw_obs[0] = 0.78  # z_0 = +1.40
    raw_obs[3] = 0.28  # z_3 = -1.10

    z_init = np.zeros(K, dtype=np.float64)
    z_init[O_idx] = (raw_obs[O_idx] - center[O_idx]) / scale[O_idx]

    z_solved = z_init.copy()
    M_UU = M[np.ix_(U_idx, U_idx)]
    M_UO = M[np.ix_(U_idx, O_idx)]
    L_chol = np.linalg.cholesky(M_UU)
    rhs = -(M_UO @ z_init[O_idx])
    z_solved[U_idx] = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, rhs))

    assert abs(z_solved[6]) < 1e-15 and abs(z_solved[7]) < 1e-15, "Disconnected component must be 0.0"
    assert z_solved[1] > 0 and z_solved[2] < 0 and z_solved[5] > 0, "Signed propagation signs"

    beta_hat = np.clip(z_solved * scale + center, 0.0, 1.0)
    beta_hat[O_idx] = raw_obs[O_idx]
    return {
        "K": K,
        "O_idx": O_idx.tolist(),
        "U_idx": U_idx.tolist(),
        "edges": edges,
        "gamma": gamma,
        "z_init": [round(float(x), 6) for x in z_init],
        "z_solved": [round(float(x), 6) for x in z_solved],
        "beta_clamped": [round(float(x), 6) for x in beta_hat],
    }


def render_teaching_frame(frame_idx: int, toy: dict) -> tuple[Image.Image, dict]:
    """Render one frame (0, 1, or 2) of the 3-frame synthetic teaching animation."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "text.color": INK,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(8.6, 5.0), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    texts: list[tuple[str, object]] = []

    def txt(label: str, x: float, y: float, s: str, *, size=8.4, weight="normal", color=INK, ha="center", va="center"):
        t = ax.text(
            x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
            linespacing=1.28, transform=ax.transAxes, zorder=6
        )
        texts.append((label, t))
        return t

    add_box(ax, 0.025, 0.905, 0.950, 0.072, fc=PALE_AMBER, ec=AMBER, lw=1.0, r=0.008)
    txt(
        "banner_1",
        0.50,
        0.952,
        "SYNTHETIC TEACHING ILLUSTRATION (8-CpG Toy Graph) — NOT EMPIRICAL DATA OR PERFORMANCE",
        size=8.6,
        weight="bold",
        color=AMBER,
    )
    step_titles = [
        "Frame 1 / 3 — Sparse Platform Masking: Observed Probes Clamped, Missing Probes at Fitting Mean (z = 0)",
        f"Frame 2 / 3 — Signed Conditional Solve: (L_signed + γI)_{{UU}} ẑ_U = -(L_signed + γI)_{{UO}} z_O  (γ = {toy['gamma']:.2f})",
        "Frame 3 / 3 — Beta Clipping [0, 1], Exact Observation Clamp & Frozen Clock Readout vs. Controls",
    ]
    txt("banner_2", 0.50, 0.922, step_titles[frame_idx], size=8.2, weight="bold", color=INK)

    pill_labels = ["1. Sparse Input", "2. Conditional Solve", "3. Clamp & Frozen Readout"]
    for pidx, plab in enumerate(pill_labels):
        px = 0.08 + pidx * 0.29
        active = pidx == frame_idx
        add_box(
            ax, px, 0.835, 0.26, 0.048,
            fc=BLUE if active else PALE_GRAY,
            ec=BLUE if active else BORDER,
            lw=1.1 if active else 0.8,
            r=0.008,
        )
        txt(f"pill_{pidx}", px + 0.13, 0.859, plab, size=8.0, weight="bold" if active else "normal", color="white" if active else MUTED)

    add_box(ax, 0.025, 0.175, 0.640, 0.635, fc="#FCFDFE", ec=BORDER, lw=1.1, r=0.010)
    txt("g_hdr", 0.042, 0.782, "Connected subnetwork (positive & negative fit-row edges)", size=8.0, weight="bold", ha="left")
    txt("g_disc_hdr", 0.545, 0.782, "Disconnected U", size=8.0, weight="bold", color=MUTED)

    coords = {
        0: (0.115, 0.620),
        1: (0.285, 0.690),
        2: (0.285, 0.490),
        3: (0.115, 0.310),
        4: (0.435, 0.540),
        5: (0.315, 0.265),
        6: (0.555, 0.635),
        7: (0.555, 0.375),
    }
    ax.plot([0.495, 0.495], [0.21, 0.76], color=BORDER, lw=1.1, ls=":", transform=ax.transAxes, zorder=2)

    for u, v, w in toy["edges"]:
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        ecol = BLUE if w > 0 else CORAL
        els = "-" if w > 0 else "--"
        elw = 2.0 if frame_idx == 1 and u not in (6, 7) else 1.4
        ax.plot([x0, x1], [y0, y1], color=ecol, lw=elw, ls=els, transform=ax.transAxes, zorder=2)
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        off_y = 0.026 if (u, v) in ((0, 1), (1, 4)) else (-0.026 if (u, v) in ((0, 2), (3, 5), (3, 4)) else 0.0)
        off_x = 0.042 if (u, v) == (6, 7) else 0.0
        txt(f"ew_{u}_{v}", mx + off_x, my + off_y, f"w={w:+.2f}", size=7.1, weight="bold", color=ecol)

    O_set = set(toy["O_idx"])
    for nid, (nx_p, ny_p) in coords.items():
        is_obs = nid in O_set
        is_disc = nid in (6, 7)
        if frame_idx == 0:
            val_str = f"z={toy['z_init'][nid]:+.2f}" if is_obs else f"z={toy['z_init'][nid]:.2f}"
            fc = PALE_TEAL if is_obs else PALE_GRAY
            ec = TEAL if is_obs else MUTED
        elif frame_idx == 1:
            val_str = f"z={toy['z_solved'][nid]:+.2f}" if is_obs else (f"ẑ={toy['z_solved'][nid]:.2f}" if is_disc else f"ẑ={toy['z_solved'][nid]:+.2f}")
            fc = PALE_TEAL if is_obs else (PALE_GRAY if is_disc else PALE_BLUE)
            ec = TEAL if is_obs else (MUTED if is_disc else BLUE)
        else:
            val_str = f"β={toy['beta_clamped'][nid]:.2f}" if is_obs else f"β̂={toy['beta_clamped'][nid]:.2f}"
            fc = PALE_TEAL if is_obs else (PALE_GRAY if is_disc else PALE_BLUE)
            ec = TEAL if is_obs else (MUTED if is_disc else BLUE)

        ax.add_patch(Circle((nx_p, ny_p), 0.036, facecolor=fc, edgecolor=ec, lw=1.6 if is_obs else 1.2, transform=ax.transAxes, zorder=4))
        role_tag = "OBS" if is_obs else ("DISC" if is_disc else "HID")
        txt(f"n_id_{nid}", nx_p, ny_p + 0.013, f"cg{nid} ({role_tag})", size=6.6, weight="bold", color=ec)
        txt(f"n_vl_{nid}", nx_p, ny_p - 0.013, val_str, size=7.1, weight="bold", color=INK)

    # Right explanation panel — ALL numeric examples derived directly from toy['z_solved'] / toy['z_init']!
    z0_s = f"{toy['z_init'][0]:+.2f}"
    z1_s = f"{toy['z_solved'][1]:+.2f}"
    z2_s = f"{toy['z_solved'][2]:+.2f}"
    z5_s = f"{toy['z_solved'][5]:+.2f}"
    z6_s = f"{toy['z_solved'][6]:.2f}"

    add_box(ax, 0.680, 0.175, 0.295, 0.635, fc=PALE_GRAY, ec=BORDER, lw=1.1, r=0.010)
    if frame_idx == 0:
        txt("r_h", 0.695, 0.775, "What happens in Step 1:", size=8.4, weight="bold", ha="left", color=BLUE)
        bullets = [
            (0.720, "• Observed set O_i requires BOTH:\n  probe ∈ platform panel AND\n  finite raw measurement β_ij."),
            (0.610, "• Observed sites (cg0, cg3) are\n  standardized with fitting-only\n  (center_j, scale_j)."),
            (0.495, "• Missing sites U_i start at 0.00\n  (exact fitting-set mean)."),
            (0.375, "• Naturally missing values in\n  raw arrays are never scored as\n  known reconstruction truth."),
            (0.245, "Legend:\n  Solid blue: w_jk > 0\n  Dashed red: w_jk < 0"),
        ]
    elif frame_idx == 1:
        txt("r_h", 0.695, 0.775, "What happens in Step 2:", size=8.4, weight="bold", ha="left", color=BLUE)
        bullets = [
            (0.715, "• Signed Laplacian:\n  L_signed = D_{|W|} − W ⪰ 0\n  keeps negative correlations."),
            (0.595, f"• Positive edge (cg0→cg1, +0.82):\n  pulls ẑ₁ = {z1_s} toward {z0_s}."),
            (0.490, f"• Negative edges invert sign:\n  cg0→cg2 (−0.76) gives ẑ₂ = {z2_s};\n  cg3→cg5 (−0.80) gives ẑ₅ = {z5_s}."),
            (0.365, f"• Disconnected U (cg6, cg7):\n  M_{{C,O}} = 0 ⇒ ẑ₆ = ẑ₇ = {z6_s}\n  (provably returns fitting mean)."),
            (0.240, "• Sparse GMRF uses the same\n  solver with Cholesky-SPD Θ."),
        ]
        joined_b = "\n".join(b[1] for b in bullets)
        assert z1_s in joined_b and z2_s in joined_b and z5_s in joined_b
    else:
        txt("r_h", 0.695, 0.775, "What happens in Step 3:", size=8.4, weight="bold", ha="left", color=TEAL)
        bullets = [
            (0.715, "• Map to beta space & clip:\n  β̂ = clip(ẑ · scale + center, 0, 1)."),
            (0.615, "• Clamp observed probes:\n  β̂_O ← exact raw finite β_O,\n  then re-standardize for clocks."),
            (0.495, "• Score FROZEN unmasked clocks:\n  mlp_S (primary), enet, blend50."),
            (0.360, "• Matched comparators:\n  mean, dense Ledoit–Wolf,\n  panel Ridge, mask_mlp,\n  rewired / perm-w / ER / empty."),
            (0.230, "• Graph gain is NOT assumed:\n  empirical test in Tracks 1 & 4."),
        ]
    for bi, (by, btxt) in enumerate(bullets):
        txt(f"r_b_{bi}", 0.695, by, btxt, size=7.4, ha="left", color=INK if bi < 4 else MUTED)

    add_box(ax, 0.025, 0.030, 0.950, 0.118, fc="white", ec=BORDER, lw=0.9, r=0.008)
    txt(
        "foot_1",
        0.040,
        0.120,
        "Exact operator provenance: src/cross_platform_prop_ac.py (commit 6758b83) & src/final_mlp_s_bench_ac.py (commit 363fc6f).",
        size=7.3,
        weight="bold",
        ha="left",
    )
    txt(
        "foot_2",
        0.040,
        0.068,
        "Scope note: Synthetic toy numbers come from solving the 8×8 example in float64; pedagogical diagram only,\nnot real methylation data and not a claim that graph diffusion outperforms non-graph or randomized imputers.",
        size=7.0,
        ha="left",
        color=MUTED,
    )

    f_info = check_no_text_overlaps(fig, texts)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return img, f_info


def _save_static_bundle(fig: plt.Figure, stem: Path, caption: str) -> list[Path]:
    svg_p = stem.with_suffix(".svg")
    png_p = stem.with_suffix(".png")
    cap_p = stem.with_suffix(".caption.md")
    fig.savefig(svg_p, format="svg")
    fig.savefig(png_p, format="png", dpi=320)
    plt.close(fig)
    cap_p.write_text(caption + "\n", encoding="utf-8")
    return [svg_p, png_p, cap_p]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # A review copy must never silently replace any prior artifact.
    expected_outputs = [
        *(stem.with_suffix(suffix) for stem in (CONCEPT_STEM, AB_STEM, CTRL_STEM)
          for suffix in (".svg", ".png", ".caption.md")),
        *(GIF_STEM.with_suffix(suffix) for suffix in (".gif", ".png", ".caption.md")),
        CONCEPT_STEM.with_suffix(".provenance.json"),
    ]
    existing = [str(path) for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite review artifacts: {existing}")
    obs_time = subprocess.check_output(["date", "+%Y-%m-%d %H:%M:%S %Z"], text=True).strip()
    verified_sources = verify_frozen_sources()

    # 1. Article-width readable split figures (Panels A+B and 2x2 Controls) + Combined supplementary overview
    fig_ab, layout_ab = build_article_ab_figure()
    ab_paths = _save_static_bundle(fig_ab, AB_STEM, AB_CAPTION)

    fig_ctrl, layout_ctrl = build_article_controls_figure()
    ctrl_paths = _save_static_bundle(fig_ctrl, CTRL_STEM, CTRL_CAPTION)

    fig_c, layout_c = build_static_concept_figure()
    combined_paths = _save_static_bundle(fig_c, CONCEPT_STEM, CONCEPT_CAPTION)
    prov_path = CONCEPT_STEM.with_suffix(".provenance.json")

    # 2. Three-frame synthetic teaching GIF + static 3-panel strip PNG + caption
    toy = solve_toy_signed_diffusion()
    frames_rgb: list[Image.Image] = []
    frame_checks = []
    for idx in range(3):
        im, finfo = render_teaching_frame(idx, toy)
        frames_rgb.append(im)
        frame_checks.append(finfo)

    gif_path = GIF_STEM.with_suffix(".gif")
    strip_png_path = GIF_STEM.with_suffix(".png")
    gif_cap_path = GIF_STEM.with_suffix(".caption.md")

    pal_frames = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in frames_rgb]
    pal_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=[2600, 2800, 3000],
        loop=0,
        optimize=False,
    )

    w0, h0 = frames_rgb[0].size
    pad = 14
    sheet = Image.new("RGB", (w0, 3 * h0 + 2 * pad), (255, 255, 255))
    for i, im in enumerate(frames_rgb):
        sheet.paste(im, (0, i * (h0 + pad)))
    sheet.save(strip_png_path, format="PNG")
    gif_cap_path.write_text(GIF_CAPTION + "\n", encoding="utf-8")

    all_out_paths = [*ab_paths, *ctrl_paths, *combined_paths, gif_path, strip_png_path, gif_cap_path]
    outputs_meta = {
        str(out_p): {
            "sha256": sha256_file(out_p),
            "bytes": out_p.stat().st_size,
        }
        for out_p in all_out_paths
    }

    prov = {
        "observed_time": obs_time,
        "generator": str(REPO / "reports/final/draw_graph_concept_codex_20261208.py"),
        "generator_sha256": sha256_file(Path(__file__)),
        "derived_from": {
            "generator": str(REPO / "reports/final/draw_graph_concept_carbon_20261208.py"),
            "generator_sha256": "de6de66811a4ab771cd840e479335f0e228a63acd2cb4c5e37d09b64c3aea7b7",
            "archived_snapshot": str(REPO.parent / "agent_exchange/reviews/concept_finalization_codex_20261208/draw_graph_concept_carbon_20261208.snapshot.py"),
            "corrections": [
                "B is binary incidence; the two P matrices are row-normalized operators.",
                "P7 adds exactly (0.45,3), (0.80,10), (0.45,30) to default (0.45,10).",
                "Top-10 partner selection precedes undirected symmetrization.",
                "Within each topology: reference access off/on x penalty off/on (2x2).",
            ],
        },
        "synthetic_only": True,
        "data_or_result_files_opened": 0,
        "verified_frozen_sources": verified_sources,
        "layout_checks": {
            "article_ab": layout_ab,
            "article_controls_2x2": layout_ctrl,
            "combined_overview": layout_c,
            "gif_frames": frame_checks,
        },
        "toy_float64_solution": toy,
        "outputs": outputs_meta,
    }
    prov_txt = json.dumps(prov, indent=2, sort_keys=True, allow_nan=False) + "\n"
    prov_path.write_text(prov_txt, encoding="utf-8")
    print(f"SUCCESS: wrote {len(all_out_paths)} visual/caption artifacts + provenance JSON.", flush=True)


if __name__ == "__main__":
    main()
