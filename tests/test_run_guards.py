"""Tests for the run guards of protocol_p1.md section 8 (2026-10-24): non-finite predictions, exit
codes for queue scripts, the analysis-side checks and the sweep summary's run checks."""

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analyze_controls  # noqa: E402
import summarize_sweep  # noqa: E402
import train_gnn  # noqa: E402


def test_check_finite():
    train_gnn.check_finite("gcn", {"te": np.array([30.0, 41.5])}, 0, 1)
    with pytest.raises(FloatingPointError, match="gcn: non-finite predictions on \\['te'\\]"):
        train_gnn.check_finite("gcn", {"te": np.array([30.0, np.nan])}, 0, 1)


def test_predict_nn_reports_eval_oom():
    class Boom(torch.nn.Module):
        def forward(self, x, *graph):
            raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(train_gnn.EvalOutOfMemoryError):
        train_gnn.predict_nn(Boom(), torch.zeros(4, 3), (None, None))


@pytest.mark.parametrize("error, code", [
    (FloatingPointError("nan"), train_gnn.EXIT_NON_FINITE),
    (nx.NetworkXAlgorithmError("Maximum number of swap attempts exceeded"), train_gnn.EXIT_REWIRING),
    (train_gnn.EvalOutOfMemoryError("oom"), train_gnn.EXIT_EVAL_OOM),
    (torch.OutOfMemoryError("oom"), train_gnn.EXIT_TRAIN_OOM),
])
def test_run_cli_exit_codes(monkeypatch, error, code):
    def fail():
        raise error

    monkeypatch.setattr(train_gnn, "main", fail)
    with pytest.raises(SystemExit) as e:
        train_gnn.run_cli()
    assert e.value.code == code


def test_run_cli_passes_other_errors_through(monkeypatch):
    monkeypatch.setattr(train_gnn, "main", lambda: (_ for _ in ()).throw(KeyError("x")))
    with pytest.raises(KeyError):
        train_gnn.run_cli()


def write_run(root: Path, run: str, threshold=0.45, cap=3, nan_pred=False, units=50) -> None:
    """A tiny fake run folder: config.json, folds.csv and predictions.csv.gz."""
    d = root / run
    d.mkdir(parents=True)
    models = list(summarize_sweep.MODELS)
    (d / "config.json").write_text(json.dumps({"threshold": threshold, "max_degree": cap, "seeds": list(range(10)),
                                               "protocols": ["lso"], "models": models}))
    rows = [{"protocol": "lso", "seed": s, "fold": f, "model": m, "test_mae": 4.0,
             "n_edges": 0.0 if m in ("enet", "gcn_empty") else 5000.0, "mean_degree": 5.0, "n_isolated": 3.0}
            for s in range(10) for f in range(5) for m in models][:units * len(models)]
    pd.DataFrame(rows).to_csv(d / "folds.csv", index=False)
    pred = pd.DataFrame({"SampleID": ["a", "b"], "protocol": "lso", "seed": 0, "fold": 0, "model": "gcn",
                         "pred": [30.0, np.nan if nan_pred else 31.0], "age": [29.0, 33.0], "DatasetID": "GSEx"})
    pred.to_csv(d / "predictions.csv.gz", index=False)


def test_analysis_refuses_non_finite_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(analyze_controls, "RESULTS_DIR", tmp_path)
    write_run(tmp_path, "gnn_pilot_x", nan_pred=True)
    with pytest.raises(ValueError, match="non-finite predictions"):
        analyze_controls.cohort_mae(["gnn_pilot_x"], False)
    folds = pd.read_csv(tmp_path / "gnn_pilot_x" / "folds.csv")
    folds.loc[3, "test_mae"] = np.nan
    folds.to_csv(tmp_path / "gnn_pilot_x" / "folds.csv", index=False)
    with pytest.raises(ValueError, match="non-finite test_mae"):
        analyze_controls.paired_table(["gnn_pilot_x"])


def cohort_csv(root: Path, tag: str, run: str) -> None:
    rows = [{"run": run, "subset": sub, "kind": "control" if ref != "enet" else "vs_enet", "model": "gcn",
             "reference": ref, "n_seeds": 10, "mean_diff": 0.05, "ci90_low": -0.1, "ci90_high": 0.2,
             "ci95_low": -0.15, "ci95_high": 0.25, "p_holm": 0.9 if ref != "enet" else np.nan,
             "equivalent": True}
            for sub in ("all", "without GSE147740") for ref in summarize_sweep.CONTROLS + ("enet",)]
    pd.DataFrame(rows).to_csv(root / f"paired_controls_cohort{tag}.csv", index=False)


def test_summarize_sweep_checks_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(summarize_sweep, "RESULTS_DIR", tmp_path)
    write_run(tmp_path, "gnn_pilot_c")
    cohort_csv(tmp_path, "_c", "gnn_pilot_c")
    cell = summarize_sweep.parse_cell("0.45:3:_c")
    rows = summarize_sweep.cell_rows(cell, False)
    assert {r["reading_all_cohorts"] for r in rows} == {"no useful graph effect"}
    assert len(rows) == 8                                    # 2 subsets x (3 controls + ElasticNet)
    with pytest.raises(ValueError, match="is not the cell"):
        summarize_sweep.cell_rows(summarize_sweep.parse_cell("0.45:30:_c:gnn_pilot_c"), False)
    tab = pd.read_csv(tmp_path / "paired_controls_cohort_c.csv")
    tab.loc[(tab.subset != "all") & (tab.reference == "gcn_er"), ["ci90_low", "equivalent"]] = [-0.4, False]
    tab.to_csv(tmp_path / "paired_controls_cohort_c.csv", index=False)
    rows = pd.DataFrame(summarize_sweep.cell_rows(cell, False))
    assert set(rows.reading_all_cohorts) == {"no useful graph effect"}     # the reading of all cohorts
    assert dict(zip(rows.subset, rows.reading_subset)) == {"all": "no useful graph effect",
                                                           "without GSE147740": "inconclusive"}
    rows["reference_cell"], rows["real_mean_degree"], rows["real_n_isolated"] = False, 5.0, 3.0
    summarize_sweep.make_figure(rows, tmp_path / "fig.png", 0.3, "_c")
    assert (tmp_path / "fig.png").stat().st_size > 0
    write_run(tmp_path, "gnn_pilot_short", units=49)
    cohort_csv(tmp_path, "_short", "gnn_pilot_short")
    with pytest.raises(ValueError, match="not all 50"):
        summarize_sweep.cell_rows(summarize_sweep.parse_cell("0.45:3:_short"), False)
