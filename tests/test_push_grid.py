"""Tests for src/push_grid.py, the config grids of the GNN push (S0 component C9).

CPU only, no data and no results: the grids are written to a temporary folder and read back.
Rules checked (S0 spec C9 with amendments 2, 6, 7, 10 and 15; protocol_p1.md section 8, F1a):

- the grid is deterministic and leaves the global random state alone;
- 24 configs per clock type: GNN = G1 16 + G3 8, MLP 16 + 8 mirrors, matched ElasticNet 24;
- every row is distinct, and every value is inside its range;
- primary families use only the P1 graph (|r| >= 0.45, at most 10 partners), its four arms and
  the allowed archs; the secondary families are sec_signed and sec_ageadj;
- an MLP row equals the GNN row it mirrors on every non-graph knob, with width = 4 x hidden and
  depth = layers;
- a row sets only the knobs that act on its model (enet+ rows draw res_lr, res_weight_decay and
  res_patience), and the cosine rule holds;
- the knob names are the spec's C0 names, and train_gnn parses every model name (``model_args``
  too, once the C0 scaffold has landed);
- the writer, the manifest, ``load_grid`` and their guards.
"""

import argparse
import copy
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import push_grid as pg  # noqa: E402
import train_gnn  # noqa: E402

# The new per-model keys of the spec's C0 table, typed out here so the test does not trust the
# module's own list.
SPEC_C0_KEYS = {"k", "huber", "cohort_weight", "cosine", "noise", "skip_l1", "skip_wd", "skip_init",
                "rank", "readout_hidden", "mlp_width", "mlp_depth", "lap_pe", "lgbm_leaves",
                "lgbm_lr", "lgbm_colsample"}
# Amendment 7: the non-graph knobs an MLP row shares with the GNN row it mirrors.
SHARED = {"k", "lr", "weight_decay", "dropout", "huber", "cohort_weight", "cosine", "noise",
          "skip_init", "skip_l1", "skip_wd", "batch", "epochs", "patience", "res_lr",
          "res_weight_decay", "res_patience"}
GRAPH_KNOBS = {"hidden", "layers", "rank", "readout_hidden", "lap_pe"}
NN_FAMILIES = ("G1", "G3", "mlp", "sec_signed", "sec_ageadj")
R = pg.NN_RANGES


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """A grid folder written once for the module."""
    out = tmp_path_factory.mktemp("grids")
    assert pg.write_grids(out) is True
    return out


@pytest.fixture(scope="module")
def frames(written):
    """Every family's grid, read back through ``load_grid``."""
    return {family: pg.load_grid(family, written, allow_provisional=True) for family in pg.FAMILIES}


def as_config(row) -> pg.Config:
    """Rebuild the Config of a grid row read from its CSV."""
    return pg.Config(row.family, row.arch, bool(row.residual), row.graph, row.settings,
                     float(row.threshold), int(row.max_degree), row.mirror_of)


class _Parsed(Exception):
    """Carries the parsed arguments out of ``main``."""


def train_gnn_defaults(monkeypatch) -> dict:
    """train_gnn's argparse defaults, taken from ``main`` as it parses (before and after C0)."""
    parse = argparse.ArgumentParser.parse_args

    def stop(self, args=None, namespace=None):
        """Parse the defaults (no arguments) and stop ``main`` there."""
        raise _Parsed(parse(self, [], namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop)
    monkeypatch.setattr(sys, "argv", ["train_gnn.py"])
    with pytest.raises(_Parsed) as e:
        train_gnn.main()
    return vars(e.value.args[0])


# ------------------------------------------------------------------------- determinism


def test_grid_is_deterministic_and_leaves_the_global_rng_alone():
    np_state, py_state = np.random.get_state(), random.getstate()
    first, second = pg.render(pg.build_grids()), pg.render(pg.build_grids())
    assert first == second
    after = np.random.get_state()
    assert after[0] == np_state[0] and np.array_equal(after[1], np_state[1])
    assert after[2:] == np_state[2:]
    assert random.getstate() == py_state


def test_a_fresh_process_writes_the_same_bytes(written, tmp_path):
    out = tmp_path / "again"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import push_grid; "
            "push_grid.main(['--out', sys.argv[2]])")
    env = {**os.environ, "PYTHONHASHSEED": "123", "CUDA_VISIBLE_DEVICES": ""}   # another set order
    r = subprocess.run([sys.executable, "-I", "-c", code, str(SRC), str(out)], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stderr
    for name in [f"{family}.csv" for family in pg.FAMILIES] + ["ranges.csv"]:
        assert (out / name).read_bytes() == (written / name).read_bytes(), name


# ---------------------------------------------------------------------- counts and rows


def test_24_configs_per_clock_type(frames):
    assert {f: len(df) for f, df in frames.items()} == {
        "G1": 16, "G3": 8, "mlp": 24, "enet": 24, "lgbm": 8, "sec_signed": 3, "sec_ageadj": 3}
    per_clock = pd.concat(frames.values()).groupby("clock").size().to_dict()
    assert per_clock["gnn"] == per_clock["mlp"] == per_clock["enet"] == 24
    assert set(frames["G1"].clock) == set(frames["G3"].clock) == {"gnn"}
    g3 = frames["G3"]
    assert g3.residual.sum() == 4
    assert sum(s["skip_init"] == 1 for s in g3.settings[~g3.residual]) == 4
    mlp = frames["mlp"]
    assert mlp.residual.sum() == 4 and sum(s.get("skip_init") == 1 for s in mlp.settings) == 4


def test_rows_are_distinct(frames):
    ids = pd.concat(frames.values()).config_id
    assert ids.is_unique
    assert all(re.fullmatch(r"[0-9a-f]{10}", i) for i in ids)
    for family, df in frames.items():
        assert df.model.is_unique, family
        assert len({json.dumps(s, sort_keys=True) for s in df.settings}) == len(df), family
    mlp = frames["mlp"]
    mlp_rows = {(r, json.dumps(s, sort_keys=True)) for r, s in zip(mlp.residual, mlp.settings)}
    assert len(mlp_rows) == 24


def test_arch_and_unconditional_knobs_are_balanced_in_g1(frames):
    g1 = frames["G1"]
    columns = {"arch": list(g1.arch),
               "readout": [(s["rank"], s["readout_hidden"]) for s in g1.settings]}
    for key in ("k", "hidden", "layers", "dropout", "batch", "huber", "cohort_weight", "cosine",
                "noise", "skip_l1", "skip_wd"):
        columns[key] = [s[key] for s in g1.settings]
    levels = {**{key: R[key].values for key in columns if key in R},
              "arch": pg.GNN_ARCHS, "readout": tuple(pg.READOUTS.values())}
    for key, values in columns.items():
        counts = [values.count(v) for v in levels[key]]
        assert min(counts) >= 1 and max(counts) - min(counts) <= 1, (key, counts)


# ---------------------------------------------------------------------------- ranges


def in_range(family: str, s: dict, key: str, value) -> bool:
    """Whether one knob value of a network row is allowed by the range table and its rules."""
    if key in ("rank", "readout_hidden"):
        return (s["rank"], s["readout_hidden"]) in pg.READOUTS.values()
    if key == "epochs":
        return value in R["epochs"].values if s["cosine"] == 1 else value == 150
    if key in ("patience", "res_patience"):
        return value == s["epochs"] if s["cosine"] == 1 else value in R[key].values
    if key == "skip_init":
        return value == 0 if family in ("G1", "sec_signed", "sec_ageadj") else value in (0, 1)
    if key == "mlp_width":
        return value in {pg.WIDTH_PER_HIDDEN * h for h in R["hidden"].values}
    if key == "mlp_depth":
        return value in R["layers"].values
    return value in R[key].values


def test_every_value_is_inside_its_range(frames):
    for family in NN_FAMILIES:
        for row in frames[family].itertuples():
            for key, value in row.settings.items():
                assert in_range(family, row.settings, key, value), (family, row.model, key)
    for row in frames["enet"].itertuples():
        assert all(v in pg.ENET_RANGES[key].values for key, v in row.settings.items()), row.model
    for row in frames["lgbm"].itertuples():
        assert all(v in pg.LGBM_RANGES[key].values for key, v in row.settings.items()), row.model
    assert {(s["k"], s["l1_ratio"]) for s in frames["enet"].settings} == {
        (k, l1) for k in pg.ENET_RANGES["k"].values for l1 in pg.ENET_RANGES["l1_ratio"].values}


def test_range_table_is_provisional_and_every_range_names_a_source(written):
    ranges = pd.read_csv(written / "ranges.csv")
    assert set(ranges.status) == {"PROVISIONAL" if pg.PROVISIONAL else "fixed at F1b"}
    assert ranges.source.str.len().min() > 0
    assert set(R) <= set(ranges[ranges.group == "networks"].knob)
    assert "PROVISIONAL" in pg.__doc__.split("\n\n")[1]
    for table in (R, pg.ENET_RANGES, pg.LGBM_RANGES):
        for key, r in table.items():
            assert r.source and len(set(r.values)) == len(r.values), key


# ------------------------------------------------------------------ graph rules (F1a)


def test_primary_families_use_only_the_p1_graph_and_allowed_archs(frames):
    allowed_arms = {"comethyl", "rewired", "er", "empty", "none"}
    for family in pg.PRIMARY_FAMILIES:
        df = frames[family]
        assert not family.startswith("sec_")
        assert (df.threshold == 0.45).all() and (df.max_degree == 10).all(), family
        assert set(df.graph) <= {"comethyl", "none"}, family
        assert set(" ".join(df.arms).split()) <= allowed_arms, family
        assert set(df.arch) <= {"gcn", "gin", "sage", "mlp", "enet", "menet", "lgbm"}, family
    assert set(frames["G1"].arms) == set(frames["G3"].arms) == {"comethyl rewired er empty"}


def test_secondary_families_repeat_the_first_g1_row_of_each_arch(frames):
    g1 = frames["G1"]
    first = {arch: g1[g1.arch == arch].iloc[0] for arch in ("gcn", "gin", "sage")}
    arms = {"sec_signed": "signed signed_rewired signed_er signed_empty signed_shuffled",
            "sec_ageadj": "ageadj ageadj_rewired ageadj_er ageadj_empty"}
    for family, graph in (("sec_signed", "signed"), ("sec_ageadj", "ageadj")):
        df = frames[family]
        assert list(df.arch) == ["gcn", "gin", "sage"]
        assert set(df.clock) == {"secondary"} and set(df.graph) == {graph}
        assert set(df.arms) == {arms[family]}
        assert (df.threshold == 0.45).all() and (df.max_degree == 10).all()
        for row in df.itertuples():
            source = first[row.arch]
            assert row.mirror_of == source.config_id and row.settings == source.settings
            assert row.model == source.model.replace("@", f"_{graph}@", 1)


# ------------------------------------------------------------ matched design (amendment 7)


def test_mlp_rows_mirror_the_gnn_rows_on_every_non_graph_knob(frames):
    gnn = pd.concat([frames["G1"], frames["G3"]])
    mlp = frames["mlp"]
    assert list(mlp.mirror_of) == list(gnn.config_id)       # G1 rows first, then G3, in order
    for m, g in zip(mlp.itertuples(), gnn.itertuples()):
        gs, ms = g.settings, m.settings
        assert set(gs) - GRAPH_KNOBS <= SHARED
        assert set(ms) == (set(gs) - GRAPH_KNOBS) | {"mlp_width", "mlp_depth"}, m.model
        assert all(ms[key] == gs[key] for key in set(gs) & SHARED), m.model
        assert ms["mlp_width"] == 4 * gs["hidden"] and ms["mlp_depth"] == gs["layers"]
        assert m.residual == g.residual
        assert m.model.startswith("enet+mlp@" if g.residual else "mlp@")
        assert m.k == g.k


def test_anchored_rows_and_only_knobs_that_act(frames):
    for row in frames["G1"].itertuples():
        assert not row.residual and row.settings["skip_init"] == 0
    for family in NN_FAMILIES:
        for row in frames[family].itertuples():
            keys = set(row.settings)
            if row.residual:
                assert {"res_lr", "res_weight_decay", "res_patience"} <= keys, row.model
                assert not keys & {"lr", "weight_decay", "patience", "skip_init"}, row.model
                assert row.model.startswith("enet+")
            else:
                assert {"lr", "weight_decay", "patience", "skip_init"} <= keys, row.model
                assert not keys & {"res_lr", "res_weight_decay", "res_patience"}, row.model
            if row.arch == "mlp":
                assert not keys & GRAPH_KNOBS and {"mlp_width", "mlp_depth"} <= keys
            else:
                assert GRAPH_KNOBS <= keys and not keys & {"mlp_width", "mlp_depth"}
    res = [s for s, r in zip(frames["G3"].settings, frames["G3"].residual) if r]
    for key in ("res_lr", "res_weight_decay"):                 # drawn, not left at the default
        assert len({s[key] for s in res}) > 1, key
    assert set().union(*map(set, frames["enet"].settings)) == {
        "k", "l1_ratio", "max_iter", "n_alphas"}
    assert set().union(*map(set, frames["lgbm"].settings)) == {
        "k", "lgbm_leaves", "lgbm_lr", "lgbm_colsample", "lgbm_rounds"}


def test_cosine_rows_run_their_schedule_to_the_end(frames):
    for family in NN_FAMILIES:
        for row in frames[family].itertuples():
            s = row.settings
            patience = s["res_patience" if row.residual else "patience"]
            if s["cosine"] == 1:
                assert patience == s["epochs"] and s["epochs"] in (40, 80, 150), row.model
            else:
                assert s["epochs"] == 150 and patience in (20, 40), row.model
    assert {s["cosine"] for s in frames["G1"].settings} == {0, 1}


# ------------------------------------------------------------- names and train_gnn


def test_parse_settings_refuses_a_fraction_of_an_integer_knob():
    """menet@k=1000.5 is refused, not read as k=1000 (the rule of train_gnn.model_args)."""
    assert pg.parse_settings("menet@k=1000.0,l1_ratio=0.5,max_iter=2000,n_alphas=40") == {
        "k": 1000, "l1_ratio": 0.5, "max_iter": 2000, "n_alphas": 40}
    for bad in ("menet@k=1000.5,l1_ratio=0.5,max_iter=2000,n_alphas=40", "gcn@k=500,epochs=80.5",
                "menet@k=1000,l1_ratio=0.5,max_iter=2000,n_alphas=nan"):
        with pytest.raises(ValueError, match="whole number"):
            pg.parse_settings(bad)


def test_model_names_round_trip_and_leave_out_defaults(frames):
    for family, df in frames.items():
        knob_columns = [c for c in df.columns if c in pg.KNOB_ORDER and c != "k"]
        for row in df.itertuples():
            resolved = pg.resolved_settings(row.model, row.arch, row.residual)
            assert resolved == row.settings, row.model
            given = pg.parse_settings(row.model)
            assert given["k"] == row.k == row.settings["k"]
            assert all(v != pg.DEFAULTS[key] for key, v in given.items()
                       if key != "k" and key in pg.DEFAULTS)
            for col in knob_columns:
                value = getattr(row, col)
                if col in row.settings:
                    assert value == row.settings[col], (row.model, col)
                else:
                    assert pd.isna(value), (row.model, col)
            assert pg.config_id(as_config(row)) == row.config_id
    cfg = pg.Config("G1", "gcn", False, "comethyl", {**pg.DEFAULTS, "k": 5000, "lr": 3e-4})
    cfg.settings = {key: cfg.settings[key] for key in pg.applicable_knobs("gcn", False)}
    assert pg.model_name(cfg) == "gcn@k=5000,lr=0.0003"
    assert pg.arm_models(cfg) == ["gcn@k=5000,lr=0.0003", "gcn_rewired@k=5000,lr=0.0003",
                                  "gcn_er@k=5000,lr=0.0003", "gcn_empty@k=5000,lr=0.0003"]
    other = copy.deepcopy(cfg)
    other.settings["dropout"] = 0.5
    assert pg.config_id(other) != pg.config_id(cfg)
    with pytest.raises(ValueError, match="do not act"):
        pg.resolved_settings("mlp@k=2000,hidden=64", "mlp", False)


def test_train_gnn_parses_every_arm_of_every_grid_model(frames):
    for family in ("G1", "G3", "mlp", "lgbm", "sec_signed", "sec_ageadj"):
        for row in frames[family].itertuples():
            arms = row.arms.split()
            names = pg.arm_models(as_config(row))
            assert len(names) == len(arms) and names[0] == row.model
            if not set(arms) - {"none"} <= set(train_gnn.GRAPHS):     # signed/ageadj land with C7
                assert family.startswith("sec_")
                continue
            for name, arm in zip(names, arms):
                residual, arch, graph = train_gnn.parse_model(name)
                assert (residual, arch) == (row.residual, row.arch), name
                assert graph == (None if arm == "none" else arm), name


def test_knob_names_are_the_spec_c0_names(frames, monkeypatch):
    assert set(pg.C0_NEW_KNOBS) == SPEC_C0_KEYS
    used = set().union(*(set(s) for df in frames.values() for s in df.settings))
    network_knobs = used - {"l1_ratio", "max_iter", "n_alphas"}          # matched_enet's own knobs
    assert network_knobs <= set(train_gnn.TUNABLE) | SPEC_C0_KEYS
    if SPEC_C0_KEYS <= set(train_gnn.TUNABLE):                           # after the C0 scaffold
        assert network_knobs <= set(train_gnn.TUNABLE)
    defaults = train_gnn_defaults(monkeypatch)
    for key, value in pg.DEFAULTS.items():
        if key in defaults:
            assert defaults[key] == value and type(defaults[key]) is type(value), key
    assert all(key in defaults for key in set(train_gnn.TUNABLE) & set(pg.DEFAULTS))


def test_model_args_accepts_every_grid_model_after_the_c0_scaffold(frames):
    if not hasattr(train_gnn, "build_parser"):
        pytest.skip("the C0 scaffold (build_parser, the new knobs) has not landed")
    args = train_gnn.build_parser().parse_args([])
    pending = []
    for family in ("G1", "G3", "mlp", "lgbm"):
        for row in frames[family].itertuples():
            try:
                out = train_gnn.model_args(row.model, args)
            except NotImplementedError as e:              # a knob whose component has not landed
                pending.append(str(e))
                continue
            for key, value in row.settings.items():
                assert getattr(out, key) == value, (row.model, key)
    assert all("lands with" in message for message in pending), pending


# ---------------------------------------------------------------- writer and reader


def test_writer_files_manifest_and_reader_guards(written, tmp_path, monkeypatch):
    names = {f"{family}.csv" for family in pg.FAMILIES} | {"ranges.csv"}
    assert {p.name for p in written.iterdir()} == names | {"manifest.json"}
    manifest = json.loads((written / "manifest.json").read_text())
    assert manifest["provisional"] is pg.PROVISIONAL and manifest["grid_seed"] == pg.GRID_SEED
    assert set(manifest["files"]) == names
    for name in names:
        data = (written / name).read_bytes()
        assert b"\r\n" not in data, name
        assert manifest["files"][name] == pg._sha256(data), name
    if pg.PROVISIONAL:
        with pytest.raises(RuntimeError, match="PROVISIONAL"):
            pg.load_grid("G1", written)
    assert pg.write_grids(written) is False                  # the same grid: nothing written

    copy_dir = tmp_path / "grids"
    shutil.copytree(written, copy_dir)
    g1 = copy_dir / "G1.csv"
    g1.write_bytes(g1.read_bytes().replace(b",0.45,", b",0.3,", 1))
    with pytest.raises(RuntimeError, match="changed after it was written"):
        pg.load_grid("G1", copy_dir, allow_provisional=True)
    with pytest.raises(KeyError):
        pg.load_grid("G2", copy_dir, allow_provisional=True)

    monkeypatch.setitem(pg.NN_RANGES, "dropout", pg.Range((0.0, 0.1), "all", "test"))
    with pytest.raises(SystemExit, match="different grid"):
        pg.write_grids(copy_dir)
    assert pg.write_grids(copy_dir, replace=True) is True
    assert pg.load_grid("G1", copy_dir, allow_provisional=True).settings.map(
        lambda s: s["dropout"] in (0.0, 0.1)).all()
    assert (copy_dir / "mlp.csv").read_bytes() != (written / "mlp.csv").read_bytes()


def test_reader_keeps_digit_only_ids_as_strings(tmp_path, monkeypatch):
    sha1_id = pg.config_id

    def digit_id(cfg):
        """A digit-only id with a leading zero: pandas would read it as an int without dtype."""
        return "0" + str(int(sha1_id(cfg), 16) % 10**9).zfill(9)

    monkeypatch.setattr(pg, "config_id", digit_id)
    grids = pg.build_grids()
    out = tmp_path / "g"
    pg.write_grids(out, grids)
    for family in ("enet", "mlp"):
        df = pg.load_grid(family, out, allow_provisional=True)
        assert df.config_id.map(type).eq(str).all() and df.mirror_of.map(type).eq(str).all()
        assert list(df.config_id) == [digit_id(c) for c in grids[family]]
        assert list(df.mirror_of) == [c.mirror_of for c in grids[family]]
    assert all(m.startswith("0") and m.isdigit() for m in df.mirror_of)


def test_check_grids_refuses_a_broken_grid(tmp_path):
    grids = pg.build_grids()

    def broken(change, match):
        """Apply ``change`` to a copy of the grids; check_grids must refuse it with ``match``."""
        g = copy.deepcopy(grids)
        change(g)
        with pytest.raises(ValueError, match=match):
            pg.check_grids(g)
        return g

    primary = "a primary family uses"
    broken(lambda g: setattr(g["G1"][0], "max_degree", 30), primary)   # cap 30 is never primary
    broken(lambda g: setattr(g["G3"][0], "threshold", 0.3), primary)
    broken(lambda g: setattr(g["mlp"][0], "max_degree", 30), primary)
    broken(lambda g: setattr(g["G1"][0], "graph", "signed"), "graph signed in a primary family")
    broken(lambda g: setattr(g["G1"][0], "arch", "gat"), "arch gat in a primary family")
    broken(lambda g: setattr(g["G1"][0], "graph", "prior"), "unknown graph 'prior'")
    broken(lambda g: g["G1"][0].settings.update(mlp_width=512), "knobs")   # does not act on a GNN
    broken(lambda g: g["mlp"][0].settings.update(lr=0.123), "not the mirror")
    broken(lambda g: g["enet"].pop(), "enet: 23 rows")
    broken(lambda g: g["G3"].append(copy.deepcopy(g["G3"][0])), "G3: 9 rows")
    broken(lambda g: setattr(g["sec_signed"][0], "graph", "comethyl"), "graph of SEC_GRAPHS")
    broken(lambda g: setattr(g["sec_ageadj"][0], "max_degree", 30), "graph of SEC_GRAPHS")
    broken(lambda g: setattr(g["sec_signed"][0], "arch", "mlp"), "arch mlp in a secondary")
    broken(lambda g: g["sec_ageadj"][1].settings.update(dropout=0.123), "not a copy of the G1 row")
    i = next(i for i, c in enumerate(grids["G1"]) if c.settings["cosine"] == 1)
    broken(lambda g: g["G1"][i].settings.update(patience=7), "cosine needs patience = epochs")
    broken(lambda g: g["G1"][i].settings.update(patience=60, epochs=60), "cosine epochs outside")
    j = next(i for i, c in enumerate(grids["G1"]) if c.settings["cosine"] == 0)
    broken(lambda g: g["G1"][j].settings.update(epochs=80), "epochs without cosine")
    pg.check_grids(grids)                                             # the original still passes

    bad = broken(lambda g: g["G1"][0].settings.update(mlp_width=512), "knobs")
    with pytest.raises(ValueError, match="knobs"):                  # the writer checks given grids
        pg.write_grids(tmp_path / "bad", bad)
    assert not (tmp_path / "bad").exists()


def test_cli_writes_once_and_reports_counts(tmp_path, capsys):
    out = tmp_path / "grids"
    pg.main(["--out", str(out)])
    first = capsys.readouterr().out
    assert "gnn 24, mlp 24, enet 24" in first and "written to" in first
    if pg.PROVISIONAL:
        assert first.startswith("PROVISIONAL")
    pg.main(["--out", str(out)])
    assert "unchanged in" in capsys.readouterr().out
