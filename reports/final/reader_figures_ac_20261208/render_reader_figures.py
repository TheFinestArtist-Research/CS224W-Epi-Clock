#!/usr/bin/env python3
"""Relabel audited article figures without changing their plotted evidence.

Only existing first-party drawing functions and approved summary tables are
loaded. No model, training runner, per-person prediction, or third-party code is
executed. Changes are restricted to Matplotlib Text objects. The geometry of
every axis, line, collection, and patch is checked before and after relabeling.
The animation reuses the saved synthetic solution, without solving it again.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cs224w_reader_figures_mplconfig")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# Exact substitutions retain scientific scope and all previous-exposure caveats.
LABELS = {
    "Track 1 · primary 27K mask, frozen support-MLP clock":
        "Age prediction with missing measurements (27K mask)",
    "GPL8490 mask; unmasked row is a separately labeled reference, not an imputer.":
        "Frozen MLP clock; complete-data reference is not a missing-value method.",
    "Track 2 · modules with matched reference access":
        "Biological modules with matched comparison models",
    "Age-residualized cohort-mean penalty. Each unpenalized EN anchor is reused across penalty panels.":
        "Age-adjusted cohort penalty; ElasticNet has no cohort penalty and is reused across rows.",
    "EN anchor": "ElasticNet",
    "Track 3 · selected standalone clocks": "Age prediction after model tuning",
    "Selected standalone arms": "Models selected on validation studies",
    "Fold-mean inner cohort MAE (years)": "Age error, averaged across studies and folds (years)",
    "15 overlapping inner units · descriptive SD across 3 seed means · no inferential interval":
        "15 overlapping study splits · SD across 3 seed means; not a confidence interval",
    "Study-equal HC MAE": "Age prediction across 40 studies",
    "Standalone clocks": "Standalone clocks · each study weighted equally",
    "Fixed 50/50 ElasticNet blends": "Fixed 50/50 ElasticNet blends · each study weighted equally",
    "2,830 unique HC samples · 40 studies · 3 fit seeds":
        "2,830 healthy participants · 40 studies · 3 fit seeds",
    "Study-equal native-27K HC MAE": "Missing measurements on older 27K arrays",
    "Frozen support MLP": "Frozen MLP clock · each study weighted equally",
    "103 unique HC samples · 2 studies · 3 fit seeds":
        "103 healthy participants · 2 studies · 3 fit seeds",
    "MAE (years)": "Mean absolute age error (years)",
    "Exploratory evaluation; prior P9 benchmark exposure. Fixed method order; no ranking.":
        "Exploratory: benchmark inspected earlier. Fixed method order; no ranking.",
    "GCN real": "GCN: real edges",
    "GCN rewired": "GCN: rewired",
    "GCN ER": "GCN: random (ER)",
    "GCN empty": "GCN: empty edges",
    "ER GCN": "Random (ER) GCN",
    "Track 4 · 3 new cohort splits": "3 new study-group splits",
    "Inference from saved artifacts\nNo fitting or reselection\nPrior P9 exposure":
        "Predict with saved models\nNo fitting or reselection\nPreviously inspected data",
    "The benchmark was previously inspected in P9; transfer remains exploratory.":
        "This benchmark was inspected earlier; transfer remains exploratory.",
    "EN penalty → support S\nCheckpoints and settings\nBlend weights":
        "ElasticNet → selected CpGs\nCheckpoints and settings\nBlend weights",
    "Shared-Graph Epigenetic Clocks: Signal & Edge Formulations":
        "How Methylation Measurements Become a Graph Clock",
    "• P7 adds (τ,k): (0.45,3), (0.80,10), (0.45,30)":
        "• Extra (τ,k): (0.45,3), (0.80,10), (0.45,30)",
    "• GCNConv unweighted; Track 1 signed r_ij":
        "• GCN: unweighted; diffusion: signed r_ij",
    "• Published P3–P5 use released graphs":
        "• Published clocks use their released graphs",
    "• Track 2: reference access off/on × penalty off/on within each topology (2×2).":
        "• Modules: reference access off/on × penalty off/on for each topology (2×2).",
    "C. Matched Graph Controls (Paired Initialization Within Architecture)":
        "Graph Controls: Same Model, Different Connections",
    "Co-methylation tests Real / Rewired / ER / Empty; Track 2 tests Real / Rewired0 / Rewired1 / Empty":
        "Co-methylation: real / rewired / random / empty. Modules: real / two rewires / empty.",
    "Preserves node degree profile;\nTrack 2 uses 2 bipartite rewires.":
        "Preserves node degree profile;\nmodules use 2 bipartite rewires.",
    "Co-methylation/RGCN arms (not Track 2);\nRGCN adds secondary relation shuffle.":
        "Co-methylation/RGCN (not modules);\nRGCN also tests shuffled relation types.",
    "GNNClock keeps self/root + skip; Track 2\nskips module pooling (CpG self-update).":
        "GNNClock keeps self/root + skip;\nmodules use CpG self-updates.",
    "SYNTHETIC TEACHING ILLUSTRATION (8-CpG Toy Graph) — NOT EMPIRICAL DATA OR PERFORMANCE":
        "SYNTHETIC EXAMPLE (8-CpG Toy Graph) — NOT EMPIRICAL DATA OR PERFORMANCE",
    "• Score FROZEN unmasked clocks:\n  mlp_S (primary), enet, blend50.":
        "• Score FROZEN unmasked clocks:\n  MLP (primary), ElasticNet,\n  and their 50/50 blend.",
    "• Matched comparators:\n  mean, dense Ledoit–Wolf,\n  panel Ridge, mask_mlp,\n  rewired / perm-w / ER / empty.":
        "• Matched comparators:\n  mean, dense Ledoit–Wolf,\n  panel Ridge, masked-input MLP,\n  rewired / perm-w / ER / empty.",
    "• Graph gain is NOT assumed:\n  empirical test in Tracks 1 & 4.":
        "• Graph gain is NOT assumed:\n  assessed in real-data experiments.",
    "Exact operator provenance: src/cross_platform_prop_ac.py (commit 6758b83) & src/final_mlp_s_bench_ac.py (commit 363fc6f).":
        "Same conditional-imputation operator as the experiments; implementation references are in the figure provenance.",
}


def digest(path):
    """Hash one pinned file without changing it."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(relative):
    """Import a first-party drawing helper without invoking its main function."""
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def array(value):
    """Serialize a plotted numeric array exactly, including its dimensions."""
    value = np.asarray(value)
    return {"shape": list(value.shape), "values": value.tolist()}


def geometry(fig):
    """Record numerical plot content and layout independently of display text."""
    fig.canvas.draw()
    axes = []
    for ax in fig.axes:
        axes.append({
            "position": list(ax.get_position().bounds),
            "xlim": list(ax.get_xlim()), "ylim": list(ax.get_ylim()),
            "xticks": array(ax.get_xticks()), "yticks": array(ax.get_yticks()),
            "lines": [{"x": array(line.get_xdata()), "y": array(line.get_ydata()),
                       "color": line.get_color(), "linestyle": line.get_linestyle(),
                       "marker": line.get_marker()} for line in ax.lines],
            "collections": [{"offsets": array(c.get_offsets()),
                             "paths": [array(p.vertices) for p in c.get_paths()]}
                            for c in ax.collections],
            "patches": [{"path": array(p.get_path().vertices),
                         "transform": array(p.get_transform().get_matrix())}
                        for p in ax.patches],
        })
    raw = json.dumps({"size_inches": list(fig.get_size_inches()), "axes": axes},
                     sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def relabel(fig, overlap_checker=None):
    """Change only exact display strings and verify all non-text geometry."""
    before = geometry(fig)
    edits = []
    # Fixed tick formatters reset Text on each draw, so change their display map.
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            old_labels = [text.get_text() for text in axis.get_ticklabels()]
            if any(label in LABELS for label in old_labels):
                axis.set_ticklabels([LABELS.get(label, label) for label in old_labels])
                edits.extend({"old": label, "new": LABELS[label]}
                             for label in old_labels if label in LABELS)
    for text in fig.findobj(match=Text):
        old = text.get_text()
        if old in LABELS:
            text.set_text(LABELS[old])
            edits.append({"old": old, "new": LABELS[old]})
    assert before == geometry(fig), "Relabeling changed scientific plot geometry"
    labels = list(fig.texts)
    for legend in fig.legends:
        labels.extend(legend.get_texts())
    for ax in fig.axes:
        labels.extend([ax.title, ax._left_title, ax._right_title, *ax.texts])
        if ax.axison:
            for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
                labels.extend([axis.label, axis.offsetText])
                low, high = sorted(limits)
                for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                    if low <= tick.get_loc() <= high:
                        labels.extend([tick.label1, tick.label2])
    visible = [text for text in labels if text.get_visible() and text.get_text()]
    for text in visible:
        assert not re.search(r"\bTrack[s]?\s*\d|\bP[1-9]\b|P3–P5", text.get_text()), text.get_text()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for text in visible:
        # Hidden axes have unused tick labels which are not part of the image.
        if text.axes is not None and not text.axes.axison and text not in text.axes.texts:
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
            outside.append(text.get_text())
    assert not outside, f"Text outside canvas: {outside}"
    if overlap_checker:
        overlap_checker(fig, [(str(i), t) for i, t in enumerate(fig.axes[0].texts)])
    return {"geometry_sha256_before": before, "geometry_sha256_after": geometry(fig),
            "geometry_unchanged": True, "text_changes": edits,
            "all_visible_text": [t.get_text() for t in visible], "text_bounds_pass": True}


def save_static(fig, target, *, dpi, overlap_checker=None):
    """Save the derivative at the original canvas size, with no crop or reflow."""
    audit = relabel(fig, overlap_checker)
    fig.savefig(target, dpi=dpi)
    fig.savefig(target.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)
    return audit


def render(output):
    """Generate ten relabeled figures and copy the two untouched equations."""
    source = json.loads((HERE / "source_asset_manifest.json").read_text())
    pins = dict(source["source_pins"])
    pins.update({a["repository_path"]: a["sha256"] for a in source["assets"]})
    for name, expected in pins.items():
        assert digest(ROOT / name) == expected, f"Pinned input changed: {name}"
    output.mkdir(parents=True, exist_ok=True)
    audits, inputs = {}, dict(source["source_pins"])
    primary = load_module("reports/final/plot_primary_summaries_ac_20261208.py")
    # The original validator hashes this source but never executes it. Deliver
    # the exact bytes so a fresh clone does not need the author's workspace.
    primary.SUMMARIZER = HERE / "frozen_primary_summarizer.py"
    for track in (1, 2, 3):
        summary = ROOT / f"reports/final/track{track}_verified_ac_20261208/summary"
        validated = primary.validate_summary(summary, f"t{track}")
        inputs.update({str((summary / p).relative_to(ROOT)): value["sha256"]
                       for p, value in validated["input_evidence"].items()})
        for fig, record in primary.make_figures(validated, "cohort"):
            if "blends" in record["name"]:
                plt.close(fig)
                continue
            target = output / (record["name"] + ".png")
            audits[target.name] = save_static(fig, target, dpi=320)
            audits[target.name]["original_panel_record"] = record

    panel = load_module("reports/final/track4_publication_panels_ac_20261208/render_publication_panels.py")
    panel_meta = json.loads((ROOT / "reports/final/track4_publication_panels_ac_20261208/panel_provenance.json").read_text())
    report = ROOT / "reports/final/track4_verified_ac_20261208"
    report_receipt = panel.verify_source(report)
    inputs[str((report / "report_receipt.json").relative_to(ROOT))] = digest(report / "report_receipt.json")
    inputs.update({str((report / name).relative_to(ROOT)): expected
                   for name, expected in report_receipt["output_sha256"].items()})
    native = panel.read_summary(report / "native_summary.csv", ("imputer", "clock", "metric"),
                               {(i, c, m) for i in panel.IMPUTERS for c in panel.NATIVE_CLOCKS for m in panel.SCALES}, (103, 2))
    hc = panel.read_summary(report / "hc_summary.csv", ("model", "metric"),
                           {(a, m) for a in panel.MODELS for m in panel.SCALES}, (2830, 40))
    for name in ("hc_summary.csv", "native_summary.csv"):
        inputs[str((report / name).relative_to(ROOT))] = digest(report / name)
    desired = {"hc_study_equal_mae_standalone", "hc_study_equal_mae_fixed_blends", "native_study_equal_mae_mlp_S"}
    for record in panel_meta["panels"]:
        if record["name"] not in desired:
            continue
        is_native = record["endpoint"] == "native"
        rows = [native[(a, "mlp_S", "study_equal_mae")] if is_native else hc[(a, "study_equal_mae")]
                for a in record["row_order"]]
        title = "Study-equal native-27K HC MAE" if is_native else "Study-equal HC MAE"
        subtitle = "Frozen support MLP" if is_native else (
            "Standalone clocks" if record["group"] == "standalone" else "Fixed 50/50 ElasticNet blends")
        captured = []
        with tempfile.TemporaryDirectory(prefix="reader_figure_capture_") as temp:
            with patch.object(Figure, "savefig", lambda fig, *a, **k: captured.append(fig)), patch.object(plt, "close"):
                panel.draw_panel(Path(temp), record["name"], rows, record["labels"], title, subtitle,
                                 (record["n_hc_samples"], record["n_hc_studies"]), record["xlim"], is_native)
        assert captured and all(fig is captured[0] for fig in captured)
        target = output / (record["name"] + ".png")
        audits[target.name] = save_static(captured[0], target, dpi=300)
        audits[target.name]["original_panel_record"] = record

    methods = load_module("reports/final/draw_overnight_methods_ac_20261208.py")
    fig, _ = methods.draw_figure()
    audits["ac_overnight_methods_20261208.png"] = save_static(fig, output / "ac_overnight_methods_20261208.png", dpi=320)
    concept = load_module("reports/final/draw_graph_concept_codex_20261208.py")
    for name, build in (("ac_graph_concept_ab_codex_20261208.png", concept.build_article_ab_figure),
                        ("ac_graph_concept_controls_codex_20261208.png", concept.build_article_controls_figure)):
        fig, _ = build()
        audits[name] = save_static(fig, output / name, dpi=320, overlap_checker=concept.check_no_text_overlaps)

    saved = json.loads((HERE / "concept_source_provenance.json").read_text())
    frames, frame_audits = [], []
    original_save = Figure.savefig

    def save_animation_frame(fig, *args, **kwargs):
        """Relabel each original frame immediately before its in-memory save."""
        frame_audits.append(relabel(fig, concept.check_no_text_overlaps))
        return original_save(fig, *args, **kwargs)

    with patch.object(Figure, "savefig", save_animation_frame):
        for idx in range(3):
            frame, _ = concept.render_teaching_frame(idx, saved["toy_float64_solution"])
            frames.append(frame)
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in frames]
    gif_name = "ac_graph_diffusion_teaching_codex_20261208.gif"
    pal[0].save(output / gif_name, save_all=True, append_images=pal[1:],
                duration=[2600, 2800, 3000], loop=0, optimize=False)
    for idx, frame in enumerate(frames):
        frame.save(output / f"diffusion_frame_{idx + 1}.png")
    audits[gif_name] = {"frames": frame_audits, "saved_toy_solution_reused": True,
                        "durations_ms": [2600, 2800, 3000], "loop": 0}

    mapping = []
    for asset in source["assets"]:
        old = ROOT / asset["repository_path"]
        target = output / old.name
        if old.name not in audits:
            assert old.name.startswith("equation_")
            shutil.copyfile(old, target)
        expected_reader = source.get("expected_reader_asset_sha256", {}).get(old.name)
        if expected_reader:
            assert digest(target) == expected_reader, f"Reader asset changed: {old.name}"
        changed = digest(target) != digest(old)
        mapping.append({"original_path": asset["repository_path"], "original_sha256": asset["sha256"],
                        "reader_path": str(target.relative_to(ROOT)) if target.is_relative_to(ROOT) else str(target),
                        "reader_sha256": digest(target), "status": "text_only_derivative" if changed else "byte_identical",
                        "audit": audits.get(old.name, {"unchanged_equation": True})})
    for name, expected in pins.items():
        assert digest(ROOT / name) == expected, f"Original modified: {name}"
    receipt = {"schema_version": 1, "status": "complete", "generator_sha256": digest(__file__),
               "scope": "Display-text-only derivatives; all original assets and scientific sources unchanged",
               "source_sha256": inputs, "frozen_inputs": source["frozen_inputs"],
               "asset_count": len(mapping), "assets": mapping,
               "new_experiments": 0, "scientific_metrics_recomputed": False,
               "toy_solution_recomputed": False, "originals_unchanged": True}
    (output / "reader_figure_provenance.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "complete", "assets": len(mapping), "output": str(output)}))


def main():
    """Write reviewable reader derivatives to the requested output directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    render(args.output_dir.resolve())


if __name__ == "__main__":
    main()
