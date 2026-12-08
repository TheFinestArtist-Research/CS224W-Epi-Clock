"""Draw the outcome-blind overnight methods figure from pinned methods/source files.

This script imports no project pipeline and never opens data or result tables.
It writes fresh SVG/PNG figures, a caption, and provenance under an explicit stem.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex_methods_figure_mplconfig_20261208")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


REPO = Path("/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock")
DEFAULT_STEM = REPO / "figures/ac_overnight_methods_20261208"
SOURCES = {
    REPO / "reports/final/overnight_methods_ac_20261208.md": {
        "sha256": "efe819b6a2264c9ee42dfdd256026c7f94b437df5a3214f1d5be0c84c5598780",
        "role": "Finalized outcome-blind methods companion",
    },
    Path("/tmp/codex_final_push_candidate_20261207/src/final_push_common_ac.py"): {
        "sha256": "29640a7029be8b5c4041223ce15c230c233f8a9562951c51089211160cfae38a",
        "commit": "6758b83300e6d1497be5f8f714946d21373210ad",
        "role": "Primary inner cohort split and fitting-row preprocessing",
    },
    Path("/tmp/codex_track4_candidate_20261208/src/final_mlp_s_bench_ac.py"): {
        "sha256": "733d5998281bfd62bb3fa44b2e3d1ad33c7a34eead514cfb35baeef998bc85de",
        "commit": "363fc6fae82aa314535f9b05781040e1be97c1f7",
        "role": "Final cohort partitions and fit/save/reload/score phase separation",
    },
}
INK = "#172D3E"
MUTED = "#52616D"
LINE = "#657581"
FIT = "#216B9A"
VAL = "#98600B"
SCORE = "#19736B"
PALE_FIT = "#EAF3F9"
PALE_VAL = "#FBF2DF"
PALE_SCORE = "#E8F5F1"

CAPTION = """**Exploratory follow-up design.** (A) Each primary development unit excludes its outer fold of whole cohorts, keeping donor-sharing studies together. The remaining cohorts form six sample-balanced groups: groups 2–5 fit, group 0 validates, and group 1 scores. Screening, filling, scaling, ElasticNet coefficient estimation, graph estimation, and model fitting use fitting rows. Validation selects the ElasticNet penalty and thus support S, along with checkpoints, configurations, and applicable blend weights. Scoring predictions use frozen candidates; scoring outcomes do not drive the prescribed within-unit selection. These runners produce no new outer-test predictions. The 15 units (three fold seeds × five outer folds) reuse cohorts and provide exploratory descriptive comparisons, not independent replicates. The five-rotation extension is omitted from the drawing: it holds scoring group 1 fixed, rotates validation over {0,2,3,4,5}, and refits on the remaining four groups. (B) Track 4 makes three new whole-cohort partitions of the development data, with groups 1–5 fitting and group 0 validating. These group labels belong to the new partitions, not to panel A's scoring allocation. All clocks and the original 13 native-27K imputers are fitted, validation-selected, saved, and checked against independent pre-save prediction references before benchmark access. The score-from phase checks source/artifact hashes and saved prediction agreement, then performs inference without fitting or reselection. The external benchmark was previously inspected in P9, so this is exploratory transfer rather than newly sealed independent confirmation. No performance results or completion claims are depicted."""


def sha256(path: Path) -> str:
    """Return a file digest without importing or executing its contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources() -> dict:
    """Fail before drawing if the finalized methods or frozen source has changed."""
    checked = {}
    for path, expected in SOURCES.items():
        if sha256(path) != expected["sha256"]:
            raise ValueError(f"Pinned methods/source hash differs: {path}")
        if "commit" in expected:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path.parent.parent,
                                    check=True, capture_output=True, text=True).stdout.strip()
            if commit != expected["commit"]:
                raise ValueError(f"Frozen source commit differs: {path}")
        checked[str(path)] = dict(expected)
    return checked


def draw_figure():
    """Create two static vector panels and collect text bounds for layout checks."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "svg.fonttype": "none", "svg.hashsalt": "ac_overnight_methods_20261208",
        "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    fig = plt.figure(figsize=(7.5, 6.4), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    labels = []

    def text(x, y, value, *, size=9, weight="normal", color=INK, ha="center", va="center", bounds=None):
        """Add figure text and its intended containing rectangle, if any."""
        item = ax.text(x, y, value, fontsize=size, fontweight=weight, color=color,
                       ha=ha, va=va, linespacing=1.38, transform=ax.transAxes)
        labels.append((item, bounds))
        return item

    def box(x, y, width, height, *, face="white", edge=LINE, lw=0.9):
        """Draw a small-radius box using axes coordinates."""
        patch = FancyBboxPatch((x, y), width, height,
                              boxstyle="round,pad=0,rounding_size=0.009",
                              facecolor=face, edgecolor=edge, linewidth=lw,
                              transform=ax.transAxes)
        ax.add_patch(patch)
        return (x, y, x + width, y + height)

    def arrow(start, end):
        """Connect role inputs or process stages without crossing labels."""
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                    color=LINE, linewidth=1.05, shrinkA=1, shrinkB=1,
                                    transform=ax.transAxes))

    def action(x, y, title, body, *, height, accent, face="white"):
        """Draw a process card with separate title and body text."""
        bounds = box(x, y, 0.29, height, face=face, edge=accent)
        text(x + 0.145, y + height - 0.032, title, size=9.5, weight="bold", color=accent, bounds=bounds)
        text(x + 0.145, y + height / 2 - 0.019, body, size=8.9, bounds=bounds)

    text(0.035, 0.972, "A  Repeated inner development", size=12.2, weight="bold", ha="left", va="top")
    text(0.965, 0.968, "3 fold seeds × 5 outer folds", size=8.6, ha="right", va="top", color=MUTED)
    bounds = box(0.035, 0.865, 0.93, 0.061, face="#F0F2F4", edge="#A8B0B6")
    text(0.5, 0.896,
         "Outer fold excluded: whole studies / linked cohorts · no outer-test predictions",
         size=9.0, color=MUTED, bounds=bounds)
    text(0.5, 0.827, "Remaining cohorts → six groups with disjoint roles within each unit", size=9.4)

    columns = (0.035, 0.355, 0.675)
    roles = (("FIT", "Groups 2–5", FIT, PALE_FIT),
             ("VALIDATION", "Group 0", VAL, PALE_VAL),
             ("INNER SCORING", "Group 1", SCORE, PALE_SCORE))
    for x, (name, group, color, pale) in zip(columns, roles):
        bounds = box(x, 0.718, 0.29, 0.079, face=pale, edge=color)
        text(x + 0.145, 0.768, name, size=9.5, color=color, weight="bold", bounds=bounds)
        text(x + 0.145, 0.739, group, size=9.1, bounds=bounds)
        arrow((x + 0.145, 0.715), (x + 0.145, 0.682))
    action(columns[0], 0.516, "Estimate from fit rows",
           "CpG screen, fill, scale\nElasticNet coefficient path\nGraph edges; model weights", height=0.158, accent=FIT)
    action(columns[1], 0.516, "Choose on validation",
           "EN penalty → support S\nCheckpoints and settings\nBlend weights", height=0.158, accent=VAL)
    action(columns[2], 0.516, "Evaluate frozen models",
           "Frozen candidate predictions\nInner cohort error metrics\nNo fitting or selection", height=0.158, accent=SCORE)
    arrow((0.328, 0.595), (0.352, 0.595))
    arrow((0.648, 0.595), (0.672, 0.595))
    text(0.5, 0.480, "Same cohorts recur across units: exploratory, descriptive evidence.", size=9.5, weight="bold")
    text(0.5, 0.451, "Primary split shown; the five-rotation extension is omitted.", size=8.8, color=MUTED)
    ax.plot([0.035, 0.965], [0.415, 0.415], color="#C5CDD3", linewidth=0.8, transform=ax.transAxes)

    text(0.035, 0.387, "B  Exploratory external transfer", size=12.2, weight="bold", ha="left", va="top")
    text(0.965, 0.383, "Track 4 · 3 new cohort splits", size=8.6, ha="right", va="top", color=MUTED)
    action(columns[0], 0.163, "Final fit + validation",
           "New groups: fit 1–5, val 0\nFreeze all clocks and\n13 native-27K imputers", height=0.174, accent=FIT, face=PALE_FIT)
    action(columns[1], 0.163, "Save + reload gate",
           "Verify prediction roundtrips\nCheck source / artifact hashes\nBefore benchmark access", height=0.174, accent=VAL, face=PALE_VAL)
    action(columns[2], 0.163, "External benchmark",
           "Inference from saved artifacts\nNo fitting or reselection\nPrior P9 exposure", height=0.174, accent=SCORE, face=PALE_SCORE)
    arrow((0.328, 0.250), (0.352, 0.250))
    arrow((0.648, 0.250), (0.672, 0.250))
    text(0.5, 0.117, "The benchmark was previously inspected in P9; transfer remains exploratory.",
         size=9.0, weight="bold", color=VAL)
    text(0.5, 0.075, "Whole-cohort groups keep studies that share donors together.", size=8.6, color=MUTED)
    text(0.5, 0.037, "Design schematic · group sizes are not drawn to scale", size=8.1, color=MUTED)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overflow = []
    for label, intended in labels:
        rendered = label.get_window_extent(renderer).transformed(ax.transAxes.inverted())
        limits = intended or (0.015, 0.015, 0.985, 0.985)
        if rendered.x0 < limits[0] + 0.002 or rendered.y0 < limits[1] + 0.002 or \
                rendered.x1 > limits[2] - 0.002 or rendered.y1 > limits[3] - 0.002:
            overflow.append(label.get_text())
    if overflow:
        plt.close(fig)
        raise ValueError("Text outside intended bounds: " + repr(overflow))
    return fig, len(labels)


def main(argv=None) -> None:
    """Write only new figure/caption/provenance files after checking source pins."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-stem", type=Path, default=DEFAULT_STEM)
    args = parser.parse_args(argv)
    stem = args.out_stem.resolve()
    if not stem.parent.is_dir():
        raise ValueError("Output parent must already exist")
    targets = {kind: stem.with_suffix(suffix) for kind, suffix in
               (("svg", ".svg"), ("png", ".png"), ("caption", ".caption.md"), ("provenance", ".provenance.json"))}
    if any(path.exists() for path in targets.values()):
        raise FileExistsError("Choose a fresh output stem; existing files are never overwritten")
    provenance = {"sources": check_sources(), "script": str(Path(__file__).resolve()),
                  "script_sha256": sha256(Path(__file__).resolve()), "matplotlib": matplotlib.__version__,
                  "figure_inches": [7.5, 6.4], "png_dpi": 320,
                  "font": "DejaVu Sans", "svg_text": "editable text with font names retained",
                  "scope": "Outcome-blind methods schematic; no data/results/model artifacts accessed",
                  "source_check": "exact content hashes and frozen source checkout commits"}
    fig, count = draw_figure()
    try:
        with targets["svg"].open("xb") as output:
            fig.savefig(output, format="svg", metadata={"Title": "Exploratory follow-up methods", "Date": None})
        with targets["png"].open("xb") as output:
            fig.savefig(output, format="png", dpi=320, metadata={"Title": "Exploratory follow-up methods"})
    finally:
        plt.close(fig)
    caption = "# Overnight follow-up methods figure\n\n" + CAPTION + "\n\n"
    caption += f"[Vector SVG]({targets['svg']}) · [320-dpi PNG]({targets['png']})\n\n"
    caption += "Prepared privately from the finalized methods companion and frozen source only. "
    caption += "No scientific source, prior figure, data file, or result table was modified.\n\n"
    caption += "Source provenance:\n\n" + "\n".join(
        f"- [{path.name}]({path}): `{info['sha256']}`" + (f"; commit `{info['commit']}`" if "commit" in info else "")
        for path, info in SOURCES.items()) + "\n"
    with targets["caption"].open("x", encoding="utf-8") as output:
        output.write(caption)
    provenance["layout_check"] = {"text_elements": count, "all_within_figure_and_card_bounds": True}
    provenance["outputs"] = {name: {"path": str(path), "sha256": sha256(path)}
                             for name, path in targets.items() if name != "provenance"}
    with targets["provenance"].open("x", encoding="utf-8") as output:
        json.dump(provenance, output, indent=2)
        output.write("\n")
    print("Created SVG, PNG, caption, and provenance; text bounds passed.")


if __name__ == "__main__":
    main()
