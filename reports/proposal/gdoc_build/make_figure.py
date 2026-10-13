"""Figure 1 of the proposal: evaluation protocols (a) and the GNNClock model (b).

Run with the project venv: python make_figure.py <out.png>
Colors follow Agent/src/plot_style.py (blue = training, orange = test).
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUE_LIGHT = "#cde2fb"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]
INK, INK_2, MUTED, AXIS = "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
BOX_FILL = "#f4f3ef"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7,
})

W, H = 5.5, 2.2                       # inches (NeurIPS text width is 5.5 in)
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 110)
ax.set_ylim(0, 44)
ax.axis("off")


def box(x, y, w, h, fill=BOX_FILL, edge=AXIS, lw=0.6, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fill, ec=edge, lw=lw, ls=ls, zorder=z))


def arrow(x0, y0, x1, y1, color=INK_2, ls="-", rad=0.0, lw=0.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6,
                                 color=color, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0, zorder=8))


# ---------------- (a) evaluation protocols ----------------
ax.text(1, 42.2, "(a) Two split protocols", fontsize=7.5, weight="semibold", color=INK, va="center")
rng = np.random.default_rng(3)
n_studies, n_rows = 6, 5
cell = 2.6
sizes = [5, 3, 4, 5, 2, 4]           # samples drawn per study


def study_grid(x0, y0, test_mask):
    for s in range(n_studies):
        for r in range(sizes[s]):
            c = ORANGE if test_mask[s][r] else BLUE_LIGHT
            ax.add_patch(Rectangle((x0 + s * (cell + 1.1), y0 + (n_rows - 1 - r) * cell * 0.95),
                                   cell, cell * 0.8, fc=c, ec="white", lw=0.4))


random_mask = [[rng.random() < 0.22 for _ in range(sizes[s])] for s in range(n_studies)]
for s in range(n_studies):                     # every study has at least one test sample
    if not any(random_mask[s]):
        random_mask[s][0] = True
lso_mask = [[s in (1, 4)] * sizes[s] for s in range(n_studies)]

ax.text(1, 38.2, "Random split (by donor)", fontsize=6.5, color=INK_2, va="center")
study_grid(1.5, 24.6, random_mask)
ax.text(1, 21.0, "Leave-study-out (LSO)", fontsize=6.5, color=INK_2, va="center")
study_grid(1.5, 7.4, lso_mask)
for s in range(n_studies):
    ax.text(1.5 + s * (cell + 1.1) + cell / 2, 5.6, f"S{s + 1}", fontsize=5.5, color=MUTED, ha="center",
            va="center")
ax.add_patch(Rectangle((1.5, 1.4), 2.2, 1.6, fc=BLUE_LIGHT, ec="none"))
ax.text(4.3, 2.2, "train", fontsize=5.8, color=INK_2, va="center")
ax.add_patch(Rectangle((10.5, 1.4), 2.2, 1.6, fc=ORANGE, ec="none"))
ax.text(13.3, 2.2, "test", fontsize=5.8, color=INK_2, va="center")
ax.text(17.5, 2.2, "S = study", fontsize=5.8, color=MUTED, va="center")

ax.plot([26.3, 26.3], [1, 43], color=AXIS, lw=0.5)

# ---------------- (b) GNNClock ----------------
ax.text(28.5, 42.2, "(b) GNNClock: one shared CpG graph, per-sample node values", fontsize=7.5,
        weight="semibold", color=INK, va="center")

# small CpG graph on two stacked cards (two samples, same edges, different node values)
pos = np.array([[0.0, 0.9], [1.0, 1.25], [2.0, 0.85], [0.45, 0.0], [1.45, 0.25], [2.35, -0.15],
                [0.95, -0.85], [1.95, -0.95]])
edges = [(0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 7), (6, 7)]


def draw_graph(cx, cy, scale, values, z=3, node_r=0.85):
    p = pos * scale + np.array([cx, cy])
    for i, j in edges:
        ax.plot(*zip(p[i], p[j]), color=MUTED, lw=0.6, zorder=z)
    for k, v in enumerate(values):
        ax.add_patch(plt.Circle(p[k], node_r, fc=BLUE_RAMP[v], ec="white", lw=0.5, zorder=z + 0.5))


vals_a = [5, 1, 3, 0, 4, 2, 5, 1]
vals_b = [2, 4, 0, 5, 1, 3, 2, 4]
cx0, cy0, cw, ch = 28.5, 16.0, 14.5, 17.5
box(cx0 + 1.8, cy0 + 1.8, cw, ch, fill="white", z=1)
box(cx0, cy0, cw, ch, fill="white", z=3)
draw_graph(cx0 + 2.3, cy0 + 9.0, 4.2, vals_a, z=4)
ax.text(cx0 + cw + 1.6, cy0 + ch + 2.9, "sample $s'$", fontsize=5.6, color=MUTED, ha="right", va="center")
ax.text(cx0 + 1.2, cy0 + 1.6, "sample $s$", fontsize=5.6, color=INK_2, ha="left", va="center", zorder=6)
ax.text(cx0 + cw / 2 + 0.9, 13.4, "node = CpG, color = beta", fontsize=5.6, color=INK_2,
        ha="center", va="center")

# beta value color key
for k, c in enumerate(BLUE_RAMP):
    ax.add_patch(Rectangle((cx0 + 2.0 + k * 1.5, 10.0), 1.5, 1.1, fc=c, ec="none"))
ax.text(cx0 + 1.6, 10.55, "0", fontsize=5.3, color=MUTED, ha="right", va="center")
ax.text(cx0 + 2.0 + 6 * 1.5 + 0.5, 10.55, "1", fontsize=5.3, color=MUTED, ha="left", va="center")

# pipeline boxes
by, bh = 21.5, 16.0
specs = [
    (47.0, 13.5, "Node input", [r"$h_i^{(0)} = x_i\,w + e_i$"], "value embedding +\nCpG embedding"),
    (62.5, 26.0, r"$L$ residual layers",
     [r"$H^{(\ell+1)} = H^{(\ell)}\; +$",
      r"$\mathrm{Drop}(\mathrm{ReLU}(\mathrm{LN}(\mathrm{Conv}(H^{(\ell)}\!, A))))$"],
     "Conv: GCN, GraphSAGE, GAT,\nGIN, RGCN, PNA (PyG)"),
    (91.0, 18.5, "Readout", [r"$\hat y = \sum_i \langle h_i^{(L)}, r_i\rangle$", r"$+\;\beta^\top x + b$"],
     "node-specific $r_i$; age\nvia Horvath's $F^{-1}$"),
]
for x, w, title, eqs, note in specs:
    box(x, by, w, bh)
    ax.text(x + w / 2, by + bh - 2.4, title, fontsize=6.6, weight="semibold", color=INK, ha="center",
            va="center")
    ys = [by + 9.0] if len(eqs) == 1 else [by + 10.2, by + 7.2]
    for y, eq in zip(ys, eqs):
        ax.text(x + w / 2, y, eq, fontsize=5.8, color=INK, ha="center", va="center")
    ax.text(x + w / 2, by + 3.0, note, fontsize=5.3, color=INK_2, ha="center", va="center", linespacing=1.15)

ymid = by + bh / 2
arrow(cx0 + cw + 1.8 + 0.3, ymid, 47.0, ymid)
arrow(60.5, ymid, 62.5, ymid)
arrow(88.5, ymid, 91.0, ymid)

# linear skip: input values straight to the readout
arrow(cx0 + cw + 0.3, 18.2, 100.0, by, color=BLUE, ls="--", lw=0.7)
ax.text(75.0, 17.3, r"linear skip $\beta^\top x$: the model contains a linear clock", fontsize=5.6,
        color=BLUE, ha="center", va="center")

# graph controls
box(47.5, 1.0, 61.5, 12.5, fill="white", edge=AXIS, ls="--")
ax.text(48.7, 11.3, "Graph controls: same model, only the edges change", fontsize=6.0,
        weight="semibold", color=INK, va="center")
ctrl = [("rewired", "same degrees"), ("Erdos-Renyi", "same expected edges"), ("no edges", "no message passing")]


def ctrl_graph(cx, cy, kind):
    p = pos * 2.4 + np.array([cx, cy])
    if kind == "rewired":
        es = [(0, 4), (1, 6), (2, 3), (1, 5), (0, 2), (3, 7), (4, 5), (6, 2), (1, 7), (0, 6), (3, 5), (4, 7)]
    elif kind == "Erdos-Renyi":
        es = [(0, 5), (1, 3), (2, 6), (4, 0), (7, 1), (3, 5), (2, 7), (6, 4), (0, 7), (1, 2), (5, 6)]
    else:
        es = []
    for i, j in es:
        ax.plot(*zip(p[i], p[j]), color=MUTED, lw=0.5)
    for k in range(len(pos)):
        ax.add_patch(plt.Circle(p[k], 0.5, fc=BLUE_RAMP[2], ec="white", lw=0.4, zorder=5))


for k, (name, note) in enumerate(ctrl):
    x0 = 49.0 + k * 19.5
    ctrl_graph(x0 + 0.8, 5.2, name)
    label = "Erdős–Rényi" if name == "Erdos-Renyi" else name
    ax.text(x0 + 7.6, 6.8, label, fontsize=6.0, color=INK, va="center")
    ax.text(x0 + 7.6, 4.1, note, fontsize=5.3, color=INK_2, va="center")


fig.savefig(sys.argv[1], dpi=300, facecolor="white")
print("saved", sys.argv[1])
