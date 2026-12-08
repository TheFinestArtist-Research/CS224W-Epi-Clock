"""Pilot and --final runs still compute what they computed at commit 035c38c (S0 amendment 12).

``tests/golden_c0.py`` runs the pilot and --final code paths on a synthetic toy world and
compares every output with the fixture in ``tests/fixtures/golden_c0/``, which was written from the
code at 035c38c before any S0 edit. On the machine that wrote it the comparison is bitwise; on
another machine (CI) it uses a tight tolerance (see ``golden_c0``).

New entries are allowed only where S0 adds them on purpose, each with a fixed value: arguments
that 035c38c did not have, at their defaults (config.json and the model bundles), and the GPU
peak columns of the info rows, which are 0.0 on the CPU.

Run from the repo root::

    python -m pytest tests/test_golden_c0.py -q
"""

import numpy as np
import pytest
import torch

import golden_c0

GOLD = golden_c0.load_fixture()


def allowed_new_entries() -> dict:
    """Entries the S0 code may add to the golden runs, with the value each must hold.

    Every argument that 035c38c did not have, at its parser default, and the GPU peak columns
    (0.0 on the CPU). At 035c38c itself this is just the GPU columns, which never appear there.
    """
    import train_gnn

    old = {k.rsplit("/", 1)[-1] for k in GOLD["values"] if k.startswith("main_pilot/config.json/")}
    defaults = vars(golden_c0.parse_args(train_gnn, []))
    return {**{k: v for k, v in defaults.items() if k not in old}, **dict.fromkeys(golden_c0.GPU_KEYS, 0.0)}


@pytest.mark.parametrize("run", golden_c0.RUNS)
def test_current_code_matches_the_golden_fixture(run, tmp_path):
    torch.manual_seed(12345)        # the outputs must not depend on the global RNG state
    np.random.seed(12345)
    arrays, values = golden_c0.compute(run, tmp_path)
    golden_c0.check_run(run, arrays, values, GOLD, extra=allowed_new_entries(), report=True)


def test_the_fixture_comes_from_035c38c_and_covers_every_run():
    assert GOLD["commit"] == "035c38c"
    for run in golden_c0.RUNS:
        assert any(k.startswith(run + "/") for k in GOLD["arrays"]), run
    assert all(t not in k.rsplit("/", 1)[-1] for k in list(GOLD["arrays"]) + list(GOLD["values"])
               for t in golden_c0.TIME_KEYS)
    size = sum(p.stat().st_size for p in golden_c0.FIXTURE.iterdir())
    assert size < 2_000_000                                          # small enough for git


def test_the_comparison_catches_a_one_bit_change_a_new_entry_and_a_missing_one():
    run = "main_final"
    arrays = {k: v.copy() for k, v in GOLD["arrays"].items() if k.startswith(run + "/")}
    values = {k: v for k, v in GOLD["values"].items() if k.startswith(run + "/")}
    exact = golden_c0.exact_here(GOLD)
    golden_c0.check_run(run, arrays, values, GOLD)                   # the fixture equals itself
    key = next(k for k, v in arrays.items() if v.dtype == np.float32 and v.size)
    bumped = dict(arrays)
    bumped[key] = arrays[key].copy()
    flat = bumped[key].reshape(-1)
    flat[0] = np.nextafter(flat[0], np.float32(np.inf))
    if exact:                                                        # one ulp counts only on the same machine
        with pytest.raises(AssertionError, match="array differs"):
            golden_c0.check_run(run, bumped, values, GOLD)
    bumped[key] = arrays[key] + 1.0
    with pytest.raises(AssertionError, match="array differs"):
        golden_c0.check_run(run, bumped, values, GOLD)
    with pytest.raises(AssertionError, match="new entry not allowed"):
        golden_c0.check_run(run, arrays, {**values, f"{run}/fits.csv/surprise": 1}, GOLD)
    with pytest.raises(AssertionError, match="new entry not allowed"):   # an allowed key with a wrong value
        golden_c0.check_run(run, arrays, {**values, f"{run}/config.json/reps": [1]}, GOLD, extra={"reps": [0]})
    golden_c0.check_run(run, arrays, {**values, f"{run}/config.json/reps": [0]}, GOLD, extra={"reps": [0]})
    first = next(iter(values))
    with pytest.raises(AssertionError, match="missing"):
        golden_c0.check_run(run, arrays, {k: v for k, v in values.items() if k != first}, GOLD)
