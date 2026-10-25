"""Independently audit zr plot values and deterministic PNG rebuilds."""

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Compare exact source keys/values and pixels without importing the plotter."""
    source_tables = {}
    sources = []
    for phase in ("p1", "p2", "p7"):
        config = json.loads((ROOT / f"results/gnn_pilot_{phase}/config.json").read_text())
        assert config["protocols"] == ["lso"] and config["folds"] == [0, 1, 2, 3, 4]
        assert config["seeds"] == list(range(10 if phase == "p1" else 3))
        assert config["k"] == 2000 and config["threshold"] == 0.45 and config["max_degree"] == 10
        for dim, group in [("age_group", "age_group"), ("platform", "Platform"), ("celltype", "CellType")]:
            relative = f"results/gnn_pilot_{phase}/metrics_by_{dim}.csv"
            path = ROOT / relative
            with path.open(newline="", encoding="utf-8") as stream:
                source_tables[relative] = {
                    (row["model"], row["protocol"], row[group]): float(row["mae"])
                    for row in csv.DictReader(stream)}
            sources.append(path)
    audit = ROOT / "results/subsets_zr/plotted_values_zr.csv"
    with audit.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    maximum_error = 0.0
    for row in rows:
        key = (row["architecture"], row["dimension"], row["group"], row["arm"])
        assert key not in seen
        seen.add(key)
        original = source_tables[row["source"]][(row["model"], "lso", row["group"])]
        error = abs(float(row["mae"]) - original)
        assert error < 1e-12
        maximum_error = max(maximum_error, error)
    assert len(rows) == 500
    manifest = json.loads((ROOT / "results/subsets_zr/manifest_zr.json").read_text())
    for source in manifest["sources"]:
        assert hashlib.sha256((ROOT / source["path"]).read_bytes()).hexdigest() == source["sha256"]
    manifest_hashes = {s["path"]: s["sha256"] for s in manifest["sources"]}
    for phase in ("p1", "p2", "p7"):
        for dim in ("age_group", "platform", "celltype"):
            rel = f"results/gnn_pilot_{phase}/metrics_by_{dim}.csv"
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == manifest_hashes[rel]
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuilt-root", required=True, type=Path)
    args = parser.parse_args()
    for stem in ("fig_subsets_zr_age_group", "fig_subsets_zr_platform",
                 "fig_subsets_zr_celltype", "fig_pipeline_zr"):
        original = Image.open(ROOT / f"figures/{stem}.png").convert("RGB")
        rebuilt = Image.open(args.rebuilt_root / f"figures/{stem}.png").convert("RGB")
        assert original.size == rebuilt.size
        assert ImageChops.difference(original, rebuilt).getbbox() is None
    assert audit.read_bytes() == (args.rebuilt_root / "results/subsets_zr/plotted_values_zr.csv").read_bytes()
    report = {"source_tables": len(source_tables), "plotted_values_checked": len(rows),
              "maximum_absolute_MAE_difference": maximum_error,
              "source_hashes_unchanged": True, "run_configs_match_scope": True,
              "pixel_identical_rebuilt_pngs": 4, "rebuilt_audit_identical": True}
    (ROOT / "results/subsets_zr/verification_zr.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
