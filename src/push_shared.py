"""List the ComputAgeBench training samples that the GNN push leaves out of its inner fits.

Some ComputAgeBench training samples are also in the Kaggle data of P3-P6 (and P8). Plan
decision 5 (``reports/plan/plan_gnn_push.md``; the F1a entry of ``reports/plan/protocol_p1.md``
section 8) leaves them out of fitting and scoring in every inner rotation of the push. The cohort
groups are formed before they are dropped (``push_rotations.py``), and the deployed models do not
change. This script writes their ID list to ``results/dev_lk_push/``, not to the frozen inputs.

How the list is made:

* A sample is shared when its GSM ID is both a Kaggle ``sample`` in
  ``results/graphage_split/predictions_cv.csv.gz`` and a ``SampleID`` of
  ``results/splits/outer_folds.csv``. Kaggle IDs that are not GSM IDs are ignored, and a sample
  listed many times in the Kaggle file counts once. That gives 369 samples from 5 studies.
* Donor expansion (on by default; open question Q2 of the S0 spec, recommended answer): also list
  every other ComputAgeBench training sample whose donor group (``results/qc/donor_groups.csv``)
  holds a shared sample. These are the same people. That adds 44 GSE116378 samples (the same
  donors as 44 shared GSE77445 samples), 413 in all. ``--no-expand-donors`` keeps the 369 only and
  writes ``shared_kaggle_cab_train_direct.csv`` instead. ``DEFAULT_LIST``, the list the push
  reads (C4 ``--shared-ids``, C8), follows ``EXPAND_DONORS``, so one constant switches both.

The Kaggle predictions file also holds the P6 test predictions (already seen). This script reads
only its ``sample`` and ``dataset`` columns and never the ``pred`` column.

Each list has a manifest next to it (same name, ``.json``): the list's sha256, the inputs' sha256,
the script's sha256, the counts and the command. ``load_shared_ids`` checks the list against it.
The script stops if a different list already exists at the output path; with the same list it
changes nothing.

Run from the repo root::

    python src/push_shared.py                       # 413: the 369 plus their donors' other samples
    python src/push_shared.py --no-expand-donors    # the 369 only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

from config import AGENT_DIR, RESULTS_DIR

SHARED_DIR = RESULTS_DIR / "dev_lk_push"
EXPANDED_LIST = SHARED_DIR / "shared_kaggle_cab_train.csv"         # with the donor expansion (413)
DIRECT_LIST = SHARED_DIR / "shared_kaggle_cab_train_direct.csv"    # GSM matches only (369)
EXPAND_DONORS = True   # Q2 of the S0 spec (recommended answer, pending Leonardo's OK)
DEFAULT_LIST = EXPANDED_LIST if EXPAND_DONORS else DIRECT_LIST    # the list the push reads

KAGGLE_PREDICTIONS = RESULTS_DIR / "graphage_split" / "predictions_cv.csv.gz"
KAGGLE_COLUMNS = ["sample", "dataset"]          # never "pred": it holds seen P6 test predictions
OUTER_FOLDS = RESULTS_DIR / "splits" / "outer_folds.csv"
OUTER_COLUMNS = ["SampleID", "DatasetID", "cohort"]
DONOR_GROUPS = RESULTS_DIR / "qc" / "donor_groups.csv"
DONOR_COLUMNS = ["SampleID", "donor_group"]

GSM_PATTERN = r"GSM\d+"
SHARED_COLUMNS = ["SampleID", "DatasetID", "cohort", "kaggle_dataset"]
LIST_COLUMNS = SHARED_COLUMNS + ["via", "donor_group"]   # via: "kaggle" (GSM match) or "donor"

# Counts per study (DatasetID) given in the S0 spec and checked again by its critique.
EXPECTED_KAGGLE = {"GSE53740": 165, "GSE77445": 85, "GSE51388": 60, "GSE53128": 43, "GSE65638": 16}
EXPECTED_DONOR = {"GSE116378": 44}   # added by the donor expansion


def sha256_file(path: Path) -> str:
    """Return the sha256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_path(list_path: Path) -> Path:
    """Return the manifest path of a list: the same name with ``.json``."""
    return Path(list_path).with_suffix(".json")


def repo_relative(path: Path) -> str:
    """Return a path relative to the repo root (POSIX style), or the absolute path outside it."""
    path = Path(path).resolve()
    try:
        return path.relative_to(AGENT_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def read_kaggle_ids(path: Path = KAGGLE_PREDICTIONS) -> pd.DataFrame:
    """Read only the ``sample`` and ``dataset`` columns of the Kaggle predictions file.

    ``usecols`` keeps the ``pred`` column (seen P6 test predictions) out of memory. IDs are read
    as text, so IDs with leading zeros stay as they are.
    """
    return pd.read_csv(path, usecols=KAGGLE_COLUMNS, dtype=str)


def read_outer(path: Path = OUTER_FOLDS) -> pd.DataFrame:
    """Read SampleID (as the index), DatasetID and cohort of the fixed outer folds."""
    return pd.read_csv(path, usecols=OUTER_COLUMNS, index_col="SampleID", dtype=str)


def read_donor_groups(path: Path = DONOR_GROUPS) -> pd.DataFrame:
    """Read SampleID and donor_group of the donor groups (samples that are the same person)."""
    return pd.read_csv(path, usecols=DONOR_COLUMNS, dtype=str)


def build_shared(kaggle: pd.DataFrame, outer: pd.DataFrame) -> pd.DataFrame:
    """Return the ComputAgeBench training samples whose GSM ID is also a Kaggle sample.

    ``kaggle`` has the columns ``sample`` and ``dataset``; ``outer`` is indexed by SampleID and has
    DatasetID and cohort (as ``read_outer`` gives). Kaggle rows whose sample is not a GSM ID are
    ignored, and repeated Kaggle rows count once. ``kaggle_dataset`` lists the Kaggle datasets of
    a sample (sorted, joined by ";"). The result has the columns SHARED_COLUMNS, sorted by SampleID.
    """
    if not outer.index.is_unique:
        raise ValueError("outer folds: SampleID is not unique")
    ids = kaggle["sample"].astype("string")
    gsm = kaggle.loc[ids.str.fullmatch(GSM_PATTERN).fillna(False).to_numpy(bool), ["sample", "dataset"]]
    gsm = gsm.assign(dataset=gsm["dataset"].fillna("")).astype(str).drop_duplicates()
    datasets = gsm.groupby("sample")["dataset"].agg(lambda d: ";".join(sorted(set(d))))
    found = datasets.index[datasets.index.isin(outer.index)]
    table = pd.DataFrame({"SampleID": found,
                          "DatasetID": outer.loc[found, "DatasetID"].to_numpy(),
                          "cohort": outer.loc[found, "cohort"].to_numpy(),
                          "kaggle_dataset": datasets.loc[found].to_numpy()})
    return table.sort_values("SampleID", kind="mergesort").reset_index(drop=True)[SHARED_COLUMNS]


def donor_group_of(groups: pd.DataFrame) -> pd.Series:
    """Return the donor group of each sample as a Series indexed by SampleID.

    ``groups`` has SampleID and donor_group (as ``read_donor_groups`` gives). Raises ValueError when
    a sample is in two donor groups.
    """
    group_of = groups[DONOR_COLUMNS].drop_duplicates().set_index("SampleID")["donor_group"]
    if not group_of.index.is_unique:
        raise ValueError("donor groups: a SampleID is in more than one donor group")
    return group_of


def donor_partners(shared: pd.DataFrame, outer: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Return the other training samples of the donor groups that hold a shared sample.

    ``groups`` has SampleID and donor_group. Only samples in ``outer`` (the ComputAgeBench training
    set) are returned, and none that is already in ``shared``. Columns: SampleID, DatasetID,
    cohort, donor_group; sorted by SampleID.
    """
    group_of = donor_group_of(groups)
    hit = set(group_of.reindex(shared["SampleID"]).dropna())
    members = group_of.index[group_of.isin(hit).to_numpy()]
    new = sorted((set(members) & set(outer.index)) - set(shared["SampleID"]))
    table = pd.DataFrame({"SampleID": new,
                          "DatasetID": outer.loc[new, "DatasetID"].to_numpy(),
                          "cohort": outer.loc[new, "cohort"].to_numpy(),
                          "donor_group": group_of.loc[new].to_numpy()})
    return table[["SampleID", "DatasetID", "cohort", "donor_group"]]


def build_list(kaggle: pd.DataFrame, outer: pd.DataFrame, groups: pd.DataFrame,
               expand_donors: bool = EXPAND_DONORS) -> pd.DataFrame:
    """Return the full list (LIST_COLUMNS, sorted by SampleID) that the script writes.

    The GSM matches of ``build_shared`` get ``via = "kaggle"``. With ``expand_donors`` the
    ``donor_partners`` follow with ``via = "donor"`` and an empty ``kaggle_dataset``. Every row
    carries its donor group, or an empty string when the sample is in none.
    """
    shared = build_shared(kaggle, outer).assign(via="kaggle")
    parts = [shared]
    if expand_donors:
        parts.append(donor_partners(shared, outer, groups).assign(kaggle_dataset="", via="donor"))
    table = pd.concat(parts, ignore_index=True)
    table["donor_group"] = donor_group_of(groups).reindex(table["SampleID"]).fillna("").to_numpy()
    table = table.sort_values("SampleID", kind="mergesort").reset_index(drop=True)
    if not table["SampleID"].is_unique:
        raise ValueError("the shared list has a repeated SampleID")
    return table[LIST_COLUMNS]


def study_counts(table: pd.DataFrame) -> dict[str, int]:
    """Return the number of rows per DatasetID, sorted by DatasetID (plain ints, for JSON)."""
    return {str(k): int(v) for k, v in table["DatasetID"].value_counts().sort_index().items()}


def check_counts(table: pd.DataFrame, expand_donors: bool) -> None:
    """Raise ValueError unless the list has the expected counts per study.

    The GSM matches must equal EXPECTED_KAGGLE (369 in all). The donor rows must equal
    EXPECTED_DONOR with the expansion (413 in all), and be absent without it.
    """
    got = study_counts(table[table["via"] == "kaggle"])
    if got != EXPECTED_KAGGLE:
        raise ValueError(f"GSM matches per study {got} differ from the expected {EXPECTED_KAGGLE}")
    donor = study_counts(table[table["via"] == "donor"])
    want = EXPECTED_DONOR if expand_donors else {}
    if donor != want:
        raise ValueError(f"donor-expansion rows per study {donor} differ from the expected {want}")


def list_bytes(table: pd.DataFrame) -> bytes:
    """Return the list as UTF-8 CSV bytes with "\\n" line ends on every OS."""
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def write_atomic(path: Path, data: bytes) -> None:
    """Write bytes to a temporary file next to ``path``, then move it into place."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def make_manifest(table: pd.DataFrame, data: bytes, out: Path, inputs: dict[str, Path],
                  expand_donors: bool, argv: list[str]) -> dict:
    """Return the manifest of a list: sha256s, counts, inputs, script and command."""
    by_via = table.groupby("via").size()
    kaggle_rows = table[table["via"] == "kaggle"]
    return {
        "what": "ComputAgeBench training samples left out of every inner fit and score of the GNN "
                "push (plan decision 5; S0 spec component C1)",
        "list": repo_relative(out),
        "list_sha256": hashlib.sha256(data).hexdigest(),
        "columns": LIST_COLUMNS,
        "n": int(len(table)),
        "n_kaggle": int(by_via.get("kaggle", 0)),
        "n_donor": int(by_via.get("donor", 0)),
        "expand_donors": bool(expand_donors),
        "counts": study_counts(table),
        "counts_kaggle": study_counts(kaggle_rows),
        "counts_donor": study_counts(table[table["via"] == "donor"]),
        "counts_cohort": {str(k): int(v) for k, v in table["cohort"].value_counts().sort_index().items()},
        "kaggle_datasets": {str(k): int(v) for k, v in
                            kaggle_rows["kaggle_dataset"].value_counts().sort_index().items()},
        "match": "Kaggle sample equal to a SampleID of the outer folds; only GSM IDs; each sample once",
        "donor_expansion": "other training samples of a donor group that holds a matched sample"
                           if expand_donors else "off",
        "inputs": [{"path": repo_relative(p), "sha256": sha256_file(p), "columns_read": cols}
                   for p, cols in ((inputs["kaggle"], KAGGLE_COLUMNS), (inputs["folds"], OUTER_COLUMNS),
                                   (inputs["donor_groups"], DONOR_COLUMNS))],
        "script": {"path": repo_relative(Path(__file__)), "sha256": sha256_file(Path(__file__))},
        "command": " ".join(["python", "src/push_shared.py", *argv]),
    }


def save_list(out: Path, data: bytes, manifest: dict) -> str:
    """Write the list and its manifest, unless they already exist; return what happened.

    * No list at ``out``: write the list, then the manifest ("written"). An old manifest without
      its list stops the run.
    * The same list (byte-equal): change nothing ("unchanged"), or write a missing manifest
      ("manifest written"). A manifest that names another sha256 stops the run.
    * A different list: stop. Remove the old list and manifest yourself if the change is wanted.
    """
    mpath = manifest_path(out)
    text = (json.dumps(manifest, indent=1) + "\n").encode("utf-8")
    if out.exists():
        if out.read_bytes() != data:
            raise SystemExit(f"{out} holds a different list; not changing it. If the change is wanted, "
                             f"remove {out.name} and {mpath.name} first")
        if not mpath.exists():
            write_atomic(mpath, text)
            return "manifest written"
        old = json.loads(mpath.read_text(encoding="utf-8"))
        if old.get("list_sha256") != manifest["list_sha256"]:
            raise SystemExit(f"{mpath} names another list sha256; not changing it")
        return "unchanged"
    if mpath.exists():
        raise SystemExit(f"{mpath} exists without its list; not changing it")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(out, data)
    write_atomic(mpath, text)
    return "written"


def load_shared_ids(path: Path) -> set[str]:
    """Return the SampleIDs of a shared list after checking it against its manifest.

    Raises FileNotFoundError when the list or its manifest is missing, and ValueError when the
    list's sha256 differs from the manifest's, an ID repeats, or the count differs from ``n``.
    """
    path = Path(path)
    mpath = manifest_path(path)
    if not mpath.exists():
        raise FileNotFoundError(f"{mpath} is missing; the shared list {path} cannot be checked")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    digest = sha256_file(path)
    if digest != manifest["list_sha256"]:
        raise ValueError(f"{path} has sha256 {digest[:12]}..., but its manifest names "
                         f"{manifest['list_sha256'][:12]}...; the list changed after it was written")
    ids = pd.read_csv(path, usecols=["SampleID"], dtype=str)["SampleID"]
    if not ids.is_unique or len(ids) != manifest["n"]:
        raise ValueError(f"{path}: {len(ids)} rows ({ids.nunique()} unique), manifest n = {manifest['n']}")
    return set(ids)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser (the defaults are the tracked input files)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaggle", type=Path, default=KAGGLE_PREDICTIONS,
                    help="Kaggle predictions file; only its sample and dataset columns are read")
    ap.add_argument("--folds", type=Path, default=OUTER_FOLDS, help="outer folds (SampleID, DatasetID, cohort)")
    ap.add_argument("--donor-groups", type=Path, default=DONOR_GROUPS, help="donor groups (SampleID, donor_group)")
    ap.add_argument("--expand-donors", action=argparse.BooleanOptionalAction, default=EXPAND_DONORS,
                    help="also list the other samples of the shared samples' donor groups (Q2; default on)")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"output list (default {repo_relative(EXPANDED_LIST)}, or "
                         f"{repo_relative(DIRECT_LIST)} with --no-expand-donors)")
    return ap


def main(argv: list[str] | None = None) -> None:
    """Build the shared list from the input files, check its counts, and save it with a manifest."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    out = args.out or (EXPANDED_LIST if args.expand_donors else DIRECT_LIST)
    table = build_list(read_kaggle_ids(args.kaggle), read_outer(args.folds), read_donor_groups(args.donor_groups),
                       expand_donors=args.expand_donors)
    try:
        check_counts(table, args.expand_donors)
    except ValueError as e:
        raise SystemExit(f"not writing {out}: {e}")
    data = list_bytes(table)
    inputs = {"kaggle": args.kaggle, "folds": args.folds, "donor_groups": args.donor_groups}
    manifest = make_manifest(table, data, out, inputs, args.expand_donors, argv)
    status = save_list(out, data, manifest)
    print(f"shared list: {len(table)} samples ({manifest['n_kaggle']} GSM matches, "
          f"{manifest['n_donor']} donor partners); per study {manifest['counts']}")
    print(f"{repo_relative(out)}: {status} (sha256 {manifest['list_sha256'][:12]}...)")


if __name__ == "__main__":
    main()
