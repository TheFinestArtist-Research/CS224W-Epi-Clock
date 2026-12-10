"""Tests for src/push_shared.py: the list of ComputAgeBench training samples that the GNN push
leaves out of its inner fits (S0 spec component C1, plan decision 5).

The toy tests build small input files in a temporary folder. The last tests read the tracked
input files and the committed list (results/ files tracked in git, so they run in CI). No test
reads the ``pred`` column of the Kaggle predictions file: a spy on ``pd.read_csv`` checks that."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

import push_shared as ps

# sha256 of the committed results/dev_lk_push/shared_kaggle_cab_train.csv (413 samples).
COMMITTED_SHA256 = "a5311710fd53f7950f6c368b0a9b37af38455b93edad419b352ae09f88e5ed0b"

# Counts per study fixed by the S0 spec (and checked again here from the tracked files).
KAGGLE_COUNTS = {"GSE53740": 165, "GSE77445": 85, "GSE51388": 60, "GSE53128": 43, "GSE65638": 16}


def toy_outer() -> pd.DataFrame:
    """Toy outer folds: SampleID index, DatasetID, cohort, plus columns the script must not need."""
    rows = [("GSM1", "A", "A"), ("GSM2", "A", "A"), ("GSM3", "B", "B+C"), ("GSM4", "C", "B+C"),
            ("GSM5", "C", "B+C"), ("GSM6", "D", "D"), ("8359018119_R06C01", "E", "E")]
    df = pd.DataFrame(rows, columns=["SampleID", "DatasetID", "cohort"]).set_index("SampleID")
    return df.assign(donor=df.index, lso_s0=[0, 1, 2, 3, 4, 0, 1])


def toy_kaggle() -> pd.DataFrame:
    """Toy Kaggle rows: repeats, a sample in two datasets, non-GSM IDs, a missing ID, and pred."""
    rows = [("GSM1", "E-A"), ("GSM1", "E-A"), ("GSM1", "E-A"), ("GSM2", "E-A"),
            ("GSM3", "E-B2"), ("GSM3", "E-B"), ("GSM99", "E-Z"), ("090259", "E-X"),
            ("8359018119_R06C01", "E-E"), (None, "E-N")]
    df = pd.DataFrame(rows, columns=["sample", "dataset"])
    return df.assign(pred=range(len(df)))


def toy_groups() -> pd.DataFrame:
    """Toy donor groups: D1 links shared GSM3 to GSM4 (and to GSM77, not a training sample);
    D2 holds only shared samples; D3 holds no shared sample."""
    rows = [("GSM3", "B", "D1"), ("GSM4", "C", "D1"), ("GSM77", "Z", "D1"),
            ("GSM1", "A", "D2"), ("GSM2", "A", "D2"), ("GSM5", "C", "D3"), ("GSM6", "D", "D3")]
    return pd.DataFrame(rows, columns=["SampleID", "DatasetID", "donor_group"])


@pytest.fixture
def toy_files(tmp_path, monkeypatch):
    """Write the toy inputs to files and set the expected counts to the toy ones."""
    paths = {"kaggle": tmp_path / "in" / "predictions_cv.csv.gz", "folds": tmp_path / "in" / "outer_folds.csv",
             "donor_groups": tmp_path / "in" / "donor_groups.csv"}
    paths["kaggle"].parent.mkdir()
    toy_kaggle().to_csv(paths["kaggle"], index=False)
    toy_outer().to_csv(paths["folds"])
    toy_groups().to_csv(paths["donor_groups"], index=False)
    monkeypatch.setattr(ps, "EXPECTED_KAGGLE", {"A": 2, "B": 1})
    monkeypatch.setattr(ps, "EXPECTED_DONOR", {"C": 1})
    return paths


def argv_for(paths: dict, out: Path, *extra: str) -> list[str]:
    """Command-line arguments that point the script at the toy files and a toy output path."""
    return ["--kaggle", str(paths["kaggle"]), "--folds", str(paths["folds"]),
            "--donor-groups", str(paths["donor_groups"]), "--out", str(out), *extra]


def test_rows_without_a_gsm_id_are_ignored():
    """Non-GSM Kaggle IDs never match, even when the same ID is in the outer folds; nor does a
    missing ID or a GSM ID that is not a training sample."""
    shared = ps.build_shared(toy_kaggle(), toy_outer())
    assert list(shared["SampleID"]) == ["GSM1", "GSM2", "GSM3"]
    assert list(shared.columns) == ps.SHARED_COLUMNS


def test_repeated_kaggle_rows_count_once():
    """A sample listed three times counts once; a sample in two Kaggle datasets lists both."""
    shared = ps.build_shared(toy_kaggle(), toy_outer())
    assert len(shared) == 3 and shared["SampleID"].is_unique
    shared = shared.set_index("SampleID")
    assert shared.loc["GSM1", "kaggle_dataset"] == "E-A"
    assert shared.loc["GSM3", "kaggle_dataset"] == "E-B;E-B2"
    assert shared.loc["GSM3", "cohort"] == "B+C"


def test_study_counts():
    """Counts per study (DatasetID), sorted, for the direct and the expanded list."""
    direct = ps.build_list(toy_kaggle(), toy_outer(), toy_groups(), expand_donors=False)
    assert ps.study_counts(direct) == {"A": 2, "B": 1}
    full = ps.build_list(toy_kaggle(), toy_outer(), toy_groups(), expand_donors=True)
    assert ps.study_counts(full) == {"A": 2, "B": 1, "C": 1}


def test_donor_expansion_adds_only_training_samples_of_shared_donors():
    """GSM4 shares donor group D1 with the shared GSM3, so it is added. GSM77 (D1, not a training
    sample) is not, nor GSM5 and GSM6 (D3 holds no shared sample), and D2 adds nothing new."""
    full = ps.build_list(toy_kaggle(), toy_outer(), toy_groups(), expand_donors=True)
    assert list(full.columns) == ps.LIST_COLUMNS
    assert list(full["SampleID"]) == ["GSM1", "GSM2", "GSM3", "GSM4"]
    row = full.set_index("SampleID").loc["GSM4"]
    assert (row["via"], row["kaggle_dataset"], row["donor_group"], row["cohort"]) == ("donor", "", "D1", "B+C")
    assert list(full["via"]) == ["kaggle", "kaggle", "kaggle", "donor"]
    assert list(full["donor_group"]) == ["D2", "D2", "D1", "D1"]
    direct = ps.build_list(toy_kaggle(), toy_outer(), toy_groups(), expand_donors=False)
    assert list(direct["SampleID"]) == ["GSM1", "GSM2", "GSM3"] and set(direct["via"]) == {"kaggle"}
    partners = ps.donor_partners(ps.build_shared(toy_kaggle(), toy_outer()), toy_outer(), toy_groups())
    assert list(partners["SampleID"]) == ["GSM4"]


def test_a_sample_in_two_donor_groups_stops():
    """Donor groups must be a partition: a sample in two groups raises."""
    groups = pd.concat([toy_groups(), pd.DataFrame([("GSM4", "C", "D9")], columns=toy_groups().columns)])
    with pytest.raises(ValueError, match="more than one donor group"):
        ps.build_list(toy_kaggle(), toy_outer(), groups)


def test_check_counts_raises_on_other_counts(monkeypatch):
    """The expected counts per study are checked for the GSM matches and the donor rows."""
    monkeypatch.setattr(ps, "EXPECTED_KAGGLE", {"A": 2, "B": 1})
    monkeypatch.setattr(ps, "EXPECTED_DONOR", {"C": 1})
    full = ps.build_list(toy_kaggle(), toy_outer(), toy_groups(), expand_donors=True)
    direct = ps.build_list(toy_kaggle(), toy_outer(), toy_groups(), expand_donors=False)
    ps.check_counts(full, True)
    ps.check_counts(direct, False)
    with pytest.raises(ValueError, match="donor-expansion"):
        ps.check_counts(full, False)
    with pytest.raises(ValueError, match="donor-expansion"):
        ps.check_counts(direct, True)
    with pytest.raises(ValueError, match="GSM matches"):
        ps.check_counts(full.iloc[1:], True)


def test_cli_writes_the_list_and_manifest_and_keeps_an_existing_list(toy_files, tmp_path, capsys, monkeypatch):
    """The script writes the list with "\\n" line ends and a manifest that matches it; a rerun
    changes nothing; a different list at the same path stops the run and keeps the old one."""
    out = tmp_path / "out" / "shared.csv"
    ps.main(argv_for(toy_files, out))
    data = out.read_bytes()
    assert b"\r" not in data and data.endswith(b"\n")
    assert data.decode().splitlines()[0] == ",".join(ps.LIST_COLUMNS)
    manifest = json.loads(ps.manifest_path(out).read_text(encoding="utf-8"))
    assert manifest["list_sha256"] == hashlib.sha256(data).hexdigest()
    assert (manifest["n"], manifest["n_kaggle"], manifest["n_donor"], manifest["expand_donors"]) == (4, 3, 1, True)
    assert manifest["counts"] == {"A": 2, "B": 1, "C": 1}
    assert manifest["counts_kaggle"] == {"A": 2, "B": 1} and manifest["counts_donor"] == {"C": 1}
    assert manifest["script"]["sha256"] == ps.sha256_file(Path(ps.__file__))
    for item, key in zip(manifest["inputs"], ("kaggle", "folds", "donor_groups")):
        assert item["sha256"] == ps.sha256_file(toy_files[key])
    assert manifest["inputs"][0]["columns_read"] == ["sample", "dataset"]
    assert sorted(p.name for p in out.parent.iterdir()) == ["shared.csv", "shared.json"]   # no temp files
    assert ps.load_shared_ids(out) == {"GSM1", "GSM2", "GSM3", "GSM4"}
    assert "written" in capsys.readouterr().out

    before = (out.read_bytes(), ps.manifest_path(out).read_bytes())
    ps.main(argv_for(toy_files, out))
    assert "unchanged" in capsys.readouterr().out
    assert (out.read_bytes(), ps.manifest_path(out).read_bytes()) == before

    # GSM1 is no longer in the Kaggle data; it comes back as a donor partner of GSM2 (group D2).
    toy_kaggle().iloc[3:].to_csv(toy_files["kaggle"], index=False)
    monkeypatch.setattr(ps, "EXPECTED_KAGGLE", {"A": 1, "B": 1})     # so that only the old list stops it
    monkeypatch.setattr(ps, "EXPECTED_DONOR", {"A": 1, "C": 1})
    with pytest.raises(SystemExit, match="different list"):
        ps.main(argv_for(toy_files, out))
    assert (out.read_bytes(), ps.manifest_path(out).read_bytes()) == before


def test_cli_without_donor_expansion_and_a_missing_manifest(toy_files, tmp_path, capsys):
    """--no-expand-donors writes the GSM matches only. A missing manifest of an identical list is
    written again; a manifest without its list stops the run."""
    out = tmp_path / "direct.csv"
    ps.main(argv_for(toy_files, out, "--no-expand-donors"))
    assert ps.load_shared_ids(out) == {"GSM1", "GSM2", "GSM3"}
    manifest = ps.manifest_path(out).read_bytes()
    assert json.loads(manifest)["expand_donors"] is False
    ps.manifest_path(out).unlink()
    ps.main(argv_for(toy_files, out, "--no-expand-donors"))
    assert "manifest written" in capsys.readouterr().out
    assert ps.manifest_path(out).read_bytes() == manifest
    out.unlink()
    with pytest.raises(SystemExit, match="without its list"):
        ps.main(argv_for(toy_files, out, "--no-expand-donors"))


def test_cli_stops_on_unexpected_counts(toy_files, tmp_path, monkeypatch):
    """Other counts than the expected ones stop the run before anything is written."""
    monkeypatch.setattr(ps, "EXPECTED_KAGGLE", {"A": 2, "B": 2})
    out = tmp_path / "shared.csv"
    with pytest.raises(SystemExit, match="GSM matches"):
        ps.main(argv_for(toy_files, out))
    assert not out.exists() and not ps.manifest_path(out).exists()


def test_default_output_paths():
    """The expanded list is the default, and the list the push reads; --no-expand-donors writes a
    separate file."""
    args = ps.build_parser().parse_args([])
    assert args.expand_donors is True and ps.EXPAND_DONORS is True
    assert args.kaggle == ps.KAGGLE_PREDICTIONS and args.out is None
    assert ps.build_parser().parse_args(["--no-expand-donors"]).expand_donors is False
    assert ps.DEFAULT_LIST == ps.EXPANDED_LIST
    assert ps.EXPANDED_LIST.name == "shared_kaggle_cab_train.csv"
    assert ps.EXPANDED_LIST.parent == ps.DIRECT_LIST.parent == ps.RESULTS_DIR / "dev_lk_push"
    assert ps.manifest_path(ps.EXPANDED_LIST).name == "shared_kaggle_cab_train.json"


def test_cli_without_out_writes_the_list_of_its_mode(toy_files, tmp_path, monkeypatch):
    """Without --out, the expanded list goes to EXPANDED_LIST and the 369-only list to
    DIRECT_LIST (both pointed at a temporary folder here)."""
    monkeypatch.setattr(ps, "EXPANDED_LIST", tmp_path / "out" / "expanded.csv")
    monkeypatch.setattr(ps, "DIRECT_LIST", tmp_path / "out" / "direct.csv")
    inputs = argv_for(toy_files, tmp_path)[:-2]          # without "--out <path>"
    ps.main(inputs)
    assert ps.load_shared_ids(ps.EXPANDED_LIST) == {"GSM1", "GSM2", "GSM3", "GSM4"}
    assert not ps.DIRECT_LIST.exists()
    ps.main(inputs + ["--no-expand-donors"])
    assert ps.load_shared_ids(ps.DIRECT_LIST) == {"GSM1", "GSM2", "GSM3"}


def test_load_shared_ids_checks_the_manifest(toy_files, tmp_path):
    """A changed list, a missing manifest or a wrong count raises."""
    out = tmp_path / "shared.csv"
    ps.main(argv_for(toy_files, out))
    good = out.read_bytes()
    out.write_bytes(good.replace(b"GSM4", b"GSM5"))
    with pytest.raises(ValueError, match="sha256"):
        ps.load_shared_ids(out)
    out.write_bytes(good)
    manifest = json.loads(ps.manifest_path(out).read_text(encoding="utf-8"))
    ps.manifest_path(out).write_text(json.dumps({**manifest, "n": 5}), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest n"):
        ps.load_shared_ids(out)
    ps.manifest_path(out).unlink()
    with pytest.raises(FileNotFoundError):
        ps.load_shared_ids(out)


def spy_read_csv(monkeypatch) -> list[dict]:
    """Replace pd.read_csv with a spy that records each call's file, usecols and columns.

    A call on a Kaggle predictions file that does not name exactly sample and dataset fails before
    the file is read, so a broken reader never loads the pred column of the tracked file here.
    """
    calls = []
    real = pd.read_csv

    def spy(path, *args, **kwargs):
        if Path(path).name == "predictions_cv.csv.gz":
            assert args == () and kwargs.get("usecols") == ["sample", "dataset"], "pred could be read"
        frame = real(path, *args, **kwargs)
        calls.append({"name": Path(path).name, "args": args, "usecols": kwargs.get("usecols"),
                      "columns": list(frame.columns) + [frame.index.name]})
        return frame

    monkeypatch.setattr(pd, "read_csv", spy)
    return calls


def test_the_pred_column_is_never_read(toy_files, tmp_path, monkeypatch):
    """Every read of the Kaggle predictions file names only sample and dataset, and no frame the
    script reads has a pred column: on the toy files (through main) and on the tracked file."""
    calls = spy_read_csv(monkeypatch)
    ps.main(argv_for(toy_files, tmp_path / "shared.csv"))
    ps.read_kaggle_ids()                        # the tracked results/graphage_split file
    kaggle = [c for c in calls if c["name"] == "predictions_cv.csv.gz"]
    assert len(kaggle) == 2
    for call in kaggle:
        assert call["args"] == () and call["usecols"] == ["sample", "dataset"]
        assert call["columns"] == ["sample", "dataset", None]
    assert calls and all("pred" not in c["columns"] for c in calls)


def test_tracked_inputs_give_the_369_and_the_five_counts():
    """From the tracked files: 369 GSM matches with the spec's counts per study."""
    direct = ps.build_list(ps.read_kaggle_ids(), ps.read_outer(), ps.read_donor_groups(), expand_donors=False)
    assert len(direct) == 369
    assert ps.study_counts(direct) == dict(sorted(KAGGLE_COUNTS.items()))
    assert ps.EXPECTED_KAGGLE == KAGGLE_COUNTS
    ps.check_counts(direct, False)


def test_tracked_inputs_with_the_donor_expansion_give_413():
    """The expansion adds 44 GSE116378 samples, each in a donor group with a shared GSE77445
    sample, in the merged cohort GSE116378+GSE77445."""
    full = ps.build_list(ps.read_kaggle_ids(), ps.read_outer(), ps.read_donor_groups(), expand_donors=True)
    assert len(full) == 413 and full["SampleID"].is_unique
    assert ps.study_counts(full) == dict(sorted({**KAGGLE_COUNTS, "GSE116378": 44}.items()))
    donor = full[full["via"] == "donor"]
    assert len(donor) == 44 and set(donor["DatasetID"]) == {"GSE116378"}
    assert set(donor["cohort"]) == {"GSE116378+GSE77445"} and (donor["kaggle_dataset"] == "").all()
    linked = full[(full["via"] == "kaggle") & (full["DatasetID"] == "GSE77445")]
    assert set(donor["donor_group"]) <= set(linked["donor_group"])
    assert set(full["SampleID"]) <= set(ps.read_outer().index)
    ps.check_counts(full, True)


def test_committed_list_equals_a_fresh_build():
    """The committed list is byte-equal to a build from the tracked inputs, has the frozen
    sha256, and its manifest names the list and the current inputs' sha256."""
    data = ps.EXPANDED_LIST.read_bytes()
    assert hashlib.sha256(data).hexdigest() == COMMITTED_SHA256
    fresh = ps.build_list(ps.read_kaggle_ids(), ps.read_outer(), ps.read_donor_groups(), expand_donors=True)
    assert data == ps.list_bytes(fresh)
    manifest = json.loads(ps.manifest_path(ps.EXPANDED_LIST).read_text(encoding="utf-8"))
    assert manifest["list_sha256"] == COMMITTED_SHA256
    assert (manifest["n"], manifest["n_kaggle"], manifest["n_donor"], manifest["expand_donors"]) == (413, 369, 44, True)
    assert manifest["list"] == "results/dev_lk_push/shared_kaggle_cab_train.csv"
    tracked = {"results/graphage_split/predictions_cv.csv.gz", "results/splits/outer_folds.csv",
               "results/qc/donor_groups.csv"}
    assert {item["path"] for item in manifest["inputs"]} == tracked
    for item in manifest["inputs"]:
        assert item["sha256"] == ps.sha256_file(ps.AGENT_DIR / item["path"])
    ids = ps.load_shared_ids(ps.EXPANDED_LIST)
    assert len(ids) == 413
