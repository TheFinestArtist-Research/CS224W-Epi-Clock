"""Validate zr plotting safeguards and source-grid assumptions without loading Data."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from plot_subsets_zr import ROOT, destinations, guard_outputs, read_inputs


@pytest.fixture
def zr_inputs(tmp_path):
    """Copy only the nine explicitly open input tables for adversarial validation."""
    for phase in ("p1", "p2", "p7"):
        folder = tmp_path / "results" / f"gnn_pilot_{phase}"
        folder.mkdir(parents=True)
        for dimension in ("age_group", "platform", "celltype"):
            name = f"metrics_by_{dimension}.csv"
            shutil.copyfile(ROOT / "results" / f"gnn_pilot_{phase}" / name, folder / name)
    return tmp_path


def test_zr_all_plotted_rows_have_one_source_key():
    """Every panel contains each model arm once per group, including its own baseline."""
    data, sources = read_inputs(ROOT)
    assert len(sources) == 9
    assert len(data) == 500
    assert not data.duplicated(["architecture", "dimension", "group", "arm"]).any()
    assert data.groupby(["architecture", "dimension", "group"]).size().eq(5).all()
    assert data.groupby("architecture").seeds.first().to_dict() == {
        "GCN": 10, "PNA": 3, "GAT": 3, "GIN": 3, "GraphSAGE": 3}


@pytest.mark.parametrize("problem", ["duplicate", "missing_arm", "nan", "negative", "infinity", "protocol"])
def test_zr_bad_table_stops_before_plotting(zr_inputs, problem):
    """Malformed, incomplete or non-LSO data must fail instead of silently dropping cells."""
    path = zr_inputs / "results/gnn_pilot_p1/metrics_by_age_group.csv"
    frame = pd.read_csv(path)
    if problem == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]])
    elif problem == "missing_arm":
        frame = frame[frame.model != "gcn_empty"]
    elif problem == "protocol":
        frame.loc[0, "protocol"] = "random"
    else:
        frame.loc[0, "mae"] = {"nan": float("nan"), "negative": -1, "infinity": float("inf")}[problem]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_inputs(zr_inputs)


def test_zr_cell_types_cannot_disappear_from_one_run(zr_inputs):
    """A complete arm grid still fails if one run silently loses a cell type."""
    path = zr_inputs / "results/gnn_pilot_p2/metrics_by_celltype.csv"
    frame = pd.read_csv(path)
    frame[frame.CellType != "PBMC"].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Group sets differ"):
        read_inputs(zr_inputs)


def test_zr_outputs_never_overwrite(tmp_path):
    """Any one existing target blocks the complete output batch."""
    paths = destinations(tmp_path / "zr_render")
    paths[-1].parent.mkdir(parents=True)
    paths[-1].write_text("existing zr caption", encoding="utf-8")
    with pytest.raises(FileExistsError):
        guard_outputs(paths)
    assert paths[-1].read_text(encoding="utf-8") == "existing zr caption"
    assert not paths[0].exists()


def test_zr_every_output_has_identifier(tmp_path):
    """Scripts, figures, audit and captions follow the user's naming requirement."""
    paths = destinations(tmp_path)
    assert len(paths) == 11
    assert all("zr" in str(path.relative_to(tmp_path)) for path in paths)
    guard_outputs(paths)
    with pytest.raises(ValueError):
        guard_outputs([Path("unlabeled") / "figure.png"])
