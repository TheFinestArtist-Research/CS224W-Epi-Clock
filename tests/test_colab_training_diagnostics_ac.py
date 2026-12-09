"""Exercise the delivered notebook's diagnostics with synthetic child processes.

Only the diagnostic function and guarded setup AST nodes are extracted. Notebook
bootstrap, downloads, package installation, GPU work and training never run.
"""

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "ac_final_reproduction_20261208.ipynb"


def notebook_diagnostics():
    """Load only the diagnostic function and setup guard from the current source."""
    notebook = json.loads(NOTEBOOK.read_text())
    cells = {cell.get("id", cell.get("metadata", {}).get("id")): cell
             for cell in notebook["cells"]}
    bootstrap = ast.parse("".join(cells["saved-replay-bootstrap"]["source"]))
    functions = [node for node in bootstrap.body if isinstance(node, ast.FunctionDef)
                 and node.name == "run_full_training_with_diagnostics"]
    if len(functions) != 1:
        raise AssertionError("Expected exactly one full-training diagnostics function")
    function_module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    namespace = {}
    exec(compile(function_module, str(NOTEBOOK) + ":saved-replay-bootstrap", "exec"), namespace)

    optional = ast.parse("".join(cells["full-training-launcher"]["source"]))
    branches = [node for node in optional.body if isinstance(node, ast.If)
                and isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
                and isinstance(node.test.operand, ast.Name)
                and node.test.operand.id == "START_FULL_TRAINING"]
    if len(branches) != 1:
        raise AssertionError("Expected the optional full-training checkbox branch")
    setup_nodes = []
    for node in branches[0].orelse:
        setup_nodes.append(node)
        if isinstance(node, ast.Try):
            break
    if not setup_nodes or not isinstance(setup_nodes[-1], ast.Try):
        raise AssertionError("Expected guarded setup before the full-training command")
    setup_module = ast.fix_missing_locations(ast.Module(body=setup_nodes, type_ignores=[]))
    setup_guard = compile(setup_module, str(NOTEBOOK) + ":full-training-launcher:setup", "exec")
    return namespace["run_full_training_with_diagnostics"], setup_guard


run, SETUP_GUARD = notebook_diagnostics()


class DiagnosticChecks(unittest.TestCase):
    """Exercise failure handling without running notebook setup or model training."""

    def test_outer_stderr_is_visible_and_failure_recorded(self):
        """Outer stderr reaches the notebook and durable log with exact exit status."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), self.assertRaisesRegex(RuntimeError, "exit 2"):
                run([sys.executable, "-c", "import sys; print('progress'); print('synthetic stderr',file=sys.stderr); sys.exit(2)"],
                    root / "work", root / "diagnostics", "t3", [0], [0])
            receipt = json.loads(next((root / "diagnostics").glob("*/failure_receipt.json")).read_text())
            self.assertEqual(receipt["returncode"], 2)
            self.assertIn("synthetic stderr", stdout.getvalue())
            self.assertIn("synthetic stderr", Path(receipt["helper_stdout_stderr_log"]).read_text())
            self.assertFalse((root / "work").exists())

    def test_selected_first_party_log_tail_is_visible(self):
        """A shell-redirected failure is surfaced without reading unrelated logs."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code = """import sys
from pathlib import Path
work=Path(sys.argv[1])
assert not work.exists(), 'diagnostics created foreign work directory'
(work/'logs').mkdir(parents=True)
(work/'COLAB_TRAINING_OWNER.json').write_text('{}')
(work/'logs/support_tune_blend_ac_colab_frozen_s0f0.log').write_text('x'*14000 + '\\nSYNTHETIC UNIT FAILURE\\n')
(work/'logs/support_tune_blend_ac_colab_frozen.status.tsv').write_text('s0f0\\tFAILED_rc1_validate-1\\n')
(work/'logs/unrelated.log').write_text('DO NOT READ THIS')
sys.exit(2)
"""
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), self.assertRaises(RuntimeError):
                run([sys.executable, "-c", code, str(root / "work")],
                    root / "work", root / "diagnostics", "t3", [0], [0])
            receipt = json.loads(next((root / "diagnostics").glob("*/failure_receipt.json")).read_text())
            self.assertIn("SYNTHETIC UNIT FAILURE", stdout.getvalue())
            self.assertIn("FAILED_rc1_validate-1", stdout.getvalue())
            self.assertNotIn("DO NOT READ THIS", stdout.getvalue())
            self.assertEqual(len(receipt["unit_log_tails"]), 2)
            self.assertLessEqual(max(len(entry["tail"]) for entry in receipt["unit_log_tails"]), 12000)
            self.assertTrue(receipt["completion_markers"]["COLAB_TRAINING_OWNER.json"])
            self.assertFalse(receipt["completion_markers"]["DATA_READY.json"])

    def test_success_and_unbuffered_environment_leave_empty_work_untouched(self):
        """Diagnostics preserve successful status and an empty prospective work folder."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / "work"
            work.mkdir()
            code = "import os,sys; from pathlib import Path; assert not list(Path(sys.argv[1]).iterdir()); assert os.environ['PYTHONUNBUFFERED']=='1'; print('SUCCESS')"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                receipt = run([sys.executable, "-c", code, str(work)],
                              work, root / "diagnostics", "t3", [0], [0])
            self.assertEqual(receipt["returncode"], 0)
            self.assertEqual(receipt["status"], "helper_exited_successfully")
            self.assertEqual(list(work.iterdir()), [])
            self.assertIn("SUCCESS", stdout.getvalue())
            self.assertEqual(len(list((root / "diagnostics").glob("*/execution_receipt.json"))), 1)
            self.assertEqual(len(list((root / "diagnostics").glob("*/failure_receipt.json"))), 0)

    def test_diagnostics_inside_work_are_refused_before_creating_anything(self):
        """An invalid diagnostic destination cannot invalidate a clean training workspace."""
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / "work"
            with self.assertRaisesRegex(ValueError, "separate directory"):
                run([sys.executable, "-c", "raise AssertionError('must not launch')"],
                    work, work / "diagnostics", "t3", [0], [0])
            self.assertFalse(work.exists())

    def test_streaming_oserror_stops_owned_child(self):
        """A failed output write stops the process this wrapper started."""
        original_open = Path.open

        class FailFirstWrite:
            """Inject one local logging failure, then allow its error to be recorded."""

            def __init__(self, stream):
                """Keep the real log handle for all operations after the injected failure."""
                self.stream = stream
                self.failed = False

            def __enter__(self):
                """Use the real file's context so cleanup remains realistic."""
                self.stream.__enter__()
                return self

            def __exit__(self, *args):
                """Close the real file normally."""
                return self.stream.__exit__(*args)

            def write(self, text):
                """Fail once while the child is still alive."""
                if not self.failed:
                    self.failed = True
                    raise OSError("synthetic diagnostic write failure")
                return self.stream.write(text)

            def flush(self):
                """Flush the real file."""
                return self.stream.flush()

        def broken_log(path, *args, **kwargs):
            """Wrap only this call's diagnostic output file."""
            stream = original_open(path, *args, **kwargs)
            return FailFirstWrite(stream) if path.name == "helper_stdout_stderr.log" else stream

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code = "import time; print('child started',flush=True); time.sleep(60)"
            stdout = io.StringIO()
            with patch.object(Path, "open", broken_log), contextlib.redirect_stdout(stdout), self.assertRaises(RuntimeError):
                run([sys.executable, "-c", code], root / "work", root / "diagnostics", "t3", [0], [0])
            receipt = json.loads(next((root / "diagnostics").glob("*/failure_receipt.json")).read_text())
            self.assertIn("synthetic diagnostic write failure", receipt["stream_error"])
            self.assertIsNone(receipt["launch_error"])
            self.assertNotEqual(receipt["returncode"], 0)
            with self.assertRaises(ProcessLookupError):
                os.kill(receipt["process_id"], 0)

    def test_unreadable_or_disappearing_unit_log_preserves_original_failure(self):
        """Secondary diagnostic-read errors never replace the child's exit status."""
        original_open = Path.open
        for error in (PermissionError("synthetic permission failure"), FileNotFoundError("synthetic disappearing log")):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                code = """import sys
from pathlib import Path
logs=Path(sys.argv[1])/'logs'
logs.mkdir(parents=True)
(logs/'support_tune_blend_ac_colab_frozen_s0f0.log').write_text('inner failure')
print('outer helper failure',file=sys.stderr)
sys.exit(2)
"""

                def unreadable_log(path, *args, **kwargs):
                    """Simulate the log changing between the existence check and read."""
                    if path.name == "support_tune_blend_ac_colab_frozen_s0f0.log":
                        raise error
                    return original_open(path, *args, **kwargs)

                stdout = io.StringIO()
                with patch.object(Path, "open", unreadable_log), contextlib.redirect_stdout(stdout), self.assertRaisesRegex(RuntimeError, "exit 2"):
                    run([sys.executable, "-c", code, str(root / "work")],
                        root / "work", root / "diagnostics", "t3", [0], [0])
                receipt = json.loads(next((root / "diagnostics").glob("*/failure_receipt.json")).read_text())
                self.assertEqual(receipt["returncode"], 2)
                self.assertIn("outer helper failure", stdout.getvalue())
                self.assertEqual(len(receipt["unit_log_read_errors"]), 1)
                self.assertIn(type(error).__name__, receipt["unit_log_read_errors"][0]["error"])

    def test_setup_guard_exposes_pip_stderr_and_preserves_exception(self):
        """A synthetic dependency failure keeps its original exception and phase."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original_error = subprocess.CalledProcessError(7, ["fake-pip"], output="synthetic pip stdout", stderr="synthetic pip stderr")

            def failing_pip(command, **kwargs):
                """Fail without invoking an actual installer."""
                self.assertTrue(kwargs["capture_output"])
                self.assertTrue(kwargs["text"])
                raise original_error

            namespace = {
                "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
                "prepare_review_package": lambda mode: {"synthetic": True},
                "importlib": SimpleNamespace(util=SimpleNamespace(find_spec=lambda module: None)),
                "ON_COLAB": True, "subprocess": SimpleNamespace(run=failing_pip),
                "sys": sys, "Path": Path, "TEACHING_ROOT": root,
                "tempfile": tempfile, "json": json,
            }
            output = io.StringIO()
            with contextlib.redirect_stdout(output), self.assertRaises(subprocess.CalledProcessError) as caught:
                exec(SETUP_GUARD, namespace)
            self.assertIs(caught.exception, original_error)
            self.assertIn("synthetic pip stderr", output.getvalue())
            receipt = json.loads(next((root / "full_training_diagnostics").glob("*/failure_receipt.json")).read_text())
            self.assertEqual(receipt["phase"], "dependency installation")
            self.assertFalse(receipt["helper_was_launched"])

    def test_setup_guard_does_not_swallow_keyboard_interrupt(self):
        """Interrupting setup cannot become an ordinary reported training failure."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def interrupted_package(mode):
                """Interrupt before any download or package operation."""
                raise KeyboardInterrupt("synthetic interrupt")

            namespace = {
                "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
                "prepare_review_package": interrupted_package,
                "Path": Path, "TEACHING_ROOT": root,
            }
            with self.assertRaisesRegex(KeyboardInterrupt, "synthetic interrupt"):
                exec(SETUP_GUARD, namespace)
            self.assertFalse((root / "full_training_diagnostics").exists())

