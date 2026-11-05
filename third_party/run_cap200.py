"""P10 cap-200 reruns: the four P4/P5 runs that reached the 100-epoch cap, rerun with cap 200.

The rules are in reports/plan/protocol_p1.md section 8: the F1a entry (item 7(a)) and "P10 run
rules" (2026-10-31). The runs (``CAP200_RUNS``): P4 (``run_relage.py``) fold 0 none and fold 1
real; P5 (``run_graphage_seq_lso.py``) fold 0 real and fold 4 none. Each is rerun from epoch 1 with
cap 200 and every other protocol setting unchanged (patience 20, Spartan order, blocked graph, the
P4 fit rule with the same stall window, the P5 stall rule and init check, the same seeds), under
the tag ``_cap200``.

The six hashed runner modules stay as they are (AGENTS.md, "Do not edit"; the P5 runner checks
their sha256 against init_reference.json before every protocol run). This script imports the
runner, changes the following in its own process only (``cap200_mode``), and then calls the
runner's ``main()``:

* the protocol cap: ``run_relage.LSO_MAX_EPOCHS`` 100 -> 200. Both runners' smoke test
  (``run_relage.is_smoke``) then takes ``--max-epochs 200`` as the protocol's: the outputs go to
  results/third_party/<run>/ with the tag (predictions_f<F>_<arm>_cap200.csv.gz, ...), the run
  needs CUDA, and every guard of a protocol run applies (init checks, fit rule, stall rules,
  rescore check, lock, no overwrite). The timing estimate is scaled to 200 epochs.
* possibly capped: ``run_relage.CAPPED_EPOCH`` 90 -> 190 (chosen epoch >= the cap - 10), in the
  summaries of both runners.
* the authors' loop: RelAge's runs 200 epochs (cell 190) and graphage-seq's 150 (NUM_EPOCHS,
  L1505). The cap stop fires in the train call of epoch cap + 1, so a loop of at most cap epochs
  ends before it: RelAge's would then run the code after its loop (a loss plot with the test
  curve, a results CSV) and end with no stop reason, and graphage-seq's would end at epoch 150.
  Here ``cross_validation_training`` gets ``num_epochs`` = cap + 1 (``loop_epochs``): the run
  trains up to epoch 200, and the call for epoch 201 stops it with "epoch cap 200" before any
  compute, as the call for epoch 101 does at cap 100. In both loops ``num_epochs`` only sets the
  epoch range (graphage-seq also prints it).
* scoring: a run with no stop reason (cap or patience) is not scored. The summary (or the stall
  record) gets ``cap200_rerun``: the rule, the cap, the authors' loop epochs (released and used),
  the possibly-capped threshold and this script's sha256.
* P5's lock: ``lock_holder_is_this_run`` looks for the runner's file name in the holder's command
  line. Here it also counts this script on the same fold and arm, so a live rerun's lock is never
  removed as stale.

Runs with no tag or another tag do not use this script and do not change. Run the cap-200 reruns
only through this script: the runners do not know the tag (``run_relage.py --tag _cap200`` alone
is a protocol run at cap 100, and a smoke run with ``--max-epochs 200``). For the same reason this
script will not continue a tagged run whose summary it did not write.

Arguments: the runner's key (``relage_lso`` or ``graphage_seq_lso``), then the runner's own
arguments. They must include ``--lso-fold``, ``--arm``, ``--tag _cap200`` and ``--max-epochs 200``
(any other combination is an argument error). The rest (``--resume``, ``--rescore``,
``--need-ram``, ...) goes to the runner unchanged; a smoke setting (``--max-steps``, ``--max-eval``,
another patience) makes a smoke run in the run folder. Exit codes are the runner's. A queue that
finds or stops these processes by command line must look for ``run_cap200.py <runner> --lso-fold F
--arm A``.

Run from the repo root, one run at a time, for example:
    C:/venvs/cs224w/Scripts/python.exe third_party/run_cap200.py relage_lso --lso-fold 0 --arm none \\
        --tag _cap200 --max-epochs 200
    C:/venvs/cs224w/Scripts/python.exe third_party/run_cap200.py graphage_seq_lso --lso-fold 4 --arm none \\
        --tag _cap200 --max-epochs 200 --resume
"""

from __future__ import annotations

import os

if __name__ == "__main__":   # as in the runners: before anything imports tqdm (it reads TQDM_*) or pyplot
    os.environ.setdefault("TQDM_MININTERVAL", "30")    # the progress bars only go to the console
    os.environ["MPLBACKEND"] = "Agg"

import argparse
import contextlib
import inspect
import json
import sys
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
import run_graphage as rg  # noqa: E402
import run_graphage_seq_lso as seq  # noqa: E402
import run_relage as rr  # noqa: E402

CAP200_TAG, CAP200_MAX_EPOCHS = "_cap200", 200
# The runs whose chosen epoch reached the 100-epoch cap (protocol section 8, F1a item 7(a)); only these
# (runner, fold, arm) take --tag _cap200.
CAP200_RUNS = {"relage_lso": {(0, "none"), (1, "real")}, "graphage_seq_lso": {(0, "real"), (4, "none")}}
CAPPED_MARGIN = 10            # possibly capped: chosen epoch >= the cap - 10 (90 at cap 100, 190 at cap 200)
RULE_REF = 'protocol_p1.md section 8, "P10 run rules" (2026-10-31)'
RUNNERS = {"relage_lso": rr, "graphage_seq_lso": seq}
SEQ_LOCK_HOLDER = seq.lock_holder_is_this_run      # P5's own check (cap200_mode extends it)


def cap200_error(runner: str, args) -> str | None:
    """Why this script refuses the run (``args``: lso_fold, arm, tag, max_epochs), or None."""
    if args.tag != CAP200_TAG:
        return (f"this script runs only the cap-200 reruns (--tag {CAP200_TAG}); run other tags with the "
                "runner itself")
    if args.max_epochs != CAP200_MAX_EPOCHS:
        return f"--tag {CAP200_TAG} needs --max-epochs {CAP200_MAX_EPOCHS}"
    if (args.lso_fold, args.arm) not in CAP200_RUNS[runner]:
        allowed = ", ".join(f"fold {f} {a}" for f, a in sorted(CAP200_RUNS[runner]))
        return (f"--tag {CAP200_TAG} is only for the {runner} runs that reached the {rg.LSO_MAX_EPOCHS}-epoch "
                f"cap ({allowed}; {RULE_REF})")
    return None


def loop_epochs(released: int, cap: int) -> int:
    """Epochs the authors' loop runs in a rerun: ``released``, or cap + 1 if the loop would end before
    the cap stop (the train call of epoch cap + 1)."""
    return cap + 1 if released <= cap else released


def run_past_the_cap(fn, cap: int, record: dict):
    """Wrap the authors' ``cross_validation_training``: its ``num_epochs`` becomes ``loop_epochs``.

    ``record`` gets the released and the used number of loop epochs.
    """
    sig = inspect.signature(fn)

    def cross_validation_training(*a, **k):
        bound = sig.bind(*a, **k)
        bound.apply_defaults()
        released = int(bound.arguments["num_epochs"])
        bound.arguments["num_epochs"] = used = loop_epochs(released, cap)
        record.update(released=released, used=used)
        print(f"[local] cap-200 rerun: the authors' loop gets {used} epochs instead of {released}; the cap stop "
              f"ends the run before epoch {cap + 1}")
        return fn(*bound.args, **bound.kwargs)
    return cross_validation_training


class Cap200Run:
    """What a cap-200 rerun adds to the runner's LSO run (mixed into P4's ``RelAgeLso`` and P5's ``SeqLso``)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.loop: dict = {}             # the authors' loop epochs, released and used

    def extend_loop(self):
        """After the runner's own patches of the training call (P4 cell 189, P5 before the final call)."""
        self.ns["cross_validation_training"] = run_past_the_cap(self.ns["cross_validation_training"],
                                                                self.args.max_epochs, self.loop)

    def record(self) -> dict:
        """The ``cap200_rerun`` entry of the summary and the stall record."""
        return {"rule": RULE_REF, "max_epochs": self.args.max_epochs, "authors_loop_epochs": dict(self.loop),
                "possibly_capped_from_epoch": rr.CAPPED_EPOCH, "script": Path(__file__).name,
                "script_sha256": seq.text_sha256(Path(__file__))}

    def final_eval(self, hooks, meta: dict) -> dict:
        if hooks.stop_reason is None:
            # the loop has cap + 1 epochs, so only the cap or the patience rule ends it; anything else was cut short
            raise RuntimeError("cap-200 rerun without a stop reason (cap or patience): not scored; "
                               "continue it with --resume")
        return super().final_eval(hooks, {**meta, "cap200_rerun": self.record()})

    def write_stalled(self, hooks, meta: dict) -> dict:
        return super().write_stalled(hooks, {**meta, "cap200_rerun": self.record()})


class RelAgeCap200(Cap200Run, rr.RelAgeLso):
    """P4: cell 190's loop gets cap + 1 epochs."""

    def install_training_patches(self):
        super().install_training_patches()
        self.extend_loop()


class SeqCap200(Cap200Run, seq.SeqLso):
    """P5: the final call's loop gets cap + 1 epochs."""

    def install_training_patches(self, s0, expected, reference: dict | None) -> None:
        super().install_training_patches(s0, expected, reference)
        self.extend_loop()


def option(cmd: list, flag: str, default=None):
    """The value of ``flag`` in a command line (``--flag value`` or ``--flag=value``), as P5's lock reads it."""
    for i, c in enumerate(cmd):
        if c == flag and i + 1 < len(cmd):
            return cmd[i + 1]
        if c.startswith(flag + "="):
            return c.split("=", 1)[1]
    return default


def holder_runs_this_script(pid: int, runner: str, fold, arm) -> bool:
    """True only if ``pid`` is a live python process running this script for ``runner``, ``fold`` and ``arm``."""
    import psutil
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        name, cmd = proc.name().lower(), [str(c) for c in proc.cmdline()]
    except (psutil.Error, OSError):        # gone, or not ours to inspect: not this script
        return False
    if "python" not in name or not any(Path(c).name == Path(__file__).name for c in cmd) or runner not in cmd:
        return False
    return option(cmd, "--lso-fold") == str(fold) and option(cmd, "--arm", "real") == arm


def seq_lock_holder(pid: int, fold=None, arm=None, init_check: bool = False) -> bool:
    """P5's ``lock_holder_is_this_run``, which also counts this script on the same fold and arm."""
    return (SEQ_LOCK_HOLDER(pid, fold, arm, init_check)
            or (not init_check and holder_runs_this_script(pid, "graphage_seq_lso", fold, arm)))


@contextlib.contextmanager
def cap200_mode(runner: str):
    """In this block, a run of ``runner`` with ``--max-epochs 200`` and protocol settings is a cap-200
    rerun (see the module docstring). Everything it changes is restored afterwards."""
    changes = [(rr, "LSO_MAX_EPOCHS", CAP200_MAX_EPOCHS), (rr, "CAPPED_EPOCH", CAP200_MAX_EPOCHS - CAPPED_MARGIN)]
    if runner == "relage_lso":
        changes.append((rr, "RelAgeLso", RelAgeCap200))
    else:
        changes += [(seq, "SeqLso", SeqCap200), (seq, "lock_holder_is_this_run", seq_lock_holder)]
    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in changes]
    for obj, name, value in changes:
        setattr(obj, name, value)
    try:
        yield RUNNERS[runner]
    finally:
        for obj, name, value in saved:
            setattr(obj, name, value)


def main(argv: list | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runner", choices=sorted(CAP200_RUNS),
                    help="relage_lso (P4, run_relage.py) or graphage_seq_lso (P5, run_graphage_seq_lso.py)")
    ap.add_argument("args", nargs=argparse.REMAINDER,
                    help=f"the runner's arguments, with --lso-fold, --arm, --tag {CAP200_TAG} and --max-epochs "
                         f"{CAP200_MAX_EPOCHS}")
    a = ap.parse_args(argv)
    # The arguments that make a run one of the reruns, read as the runners read them (exact names only).
    check = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    check.add_argument("--lso-fold", type=int, default=None)
    check.add_argument("--arm", default="real")
    check.add_argument("--tag", default="")
    check.add_argument("--max-epochs", type=int, default=None)
    known, _ = check.parse_known_args(a.args)
    err = cap200_error(a.runner, known)
    if err:
        ap.error(err)
    module = RUNNERS[a.runner]
    summary = module.OUT_DIR / f"summary_f{known.lso_fold}_{known.arm}{CAP200_TAG}.json"
    if summary.exists() and "cap200_rerun" not in json.loads(summary.read_text()):
        raise SystemExit(f"{summary} exists, but this script did not write it (another cap?): this script does not "
                         "continue or rescore it")
    with cap200_mode(a.runner):
        if module is rr:                     # run_relage.main() reads sys.argv
            argv0, sys.argv = sys.argv, [sys.argv[0], *a.args]
            try:
                rr.main()
            finally:
                sys.argv = argv0
        else:
            seq.main(a.args)


if __name__ == "__main__":
    main()
