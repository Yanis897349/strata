"""Check that CLI messages report aggregate results and safe failures."""

import json
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import torch
from PIL import Image

import data
import probe
import run
from contract import Split, Task
from errors import PipelineError, Reason
from test_cohorts import generated_releases


class CommandLine(unittest.TestCase):
    def test_fits_require_a_gpu_by_default_and_forward_an_explicit_cpu(self) -> None:
        with TemporaryDirectory() as folder, patch("os.umask"):
            for command, function in (
                (["fit", "rotation"], "fit.fit"),
                (["view", "fit", "128"], "view.fitting.Series.train"),
                (["view2", "fit", "consistent"], "view2.fitting.train"),
            ):
                argv = ["run.py", "--root", folder, *command]
                with (
                    patch("sys.argv", argv),
                    patch("sys.stderr", new_callable=StringIO) as errors,
                    patch("execution.select", side_effect=PipelineError(Reason.NO_GPU)) as select,
                    patch(function) as train,
                ):
                    self.assertEqual(run.main(), 1)
                    select.assert_called_once_with("auto")
                    train.assert_not_called()
                    self.assertIn("--device cpu", errors.getvalue())
                    self.assertNotIn(folder, errors.getvalue())
                with (
                    patch("sys.argv", [*argv, "--device", "cpu"]),
                    patch("sys.stdout", new_callable=StringIO) as output,
                    patch(function, return_value=1) as train,
                ):
                    self.assertEqual(run.main(), 0)
                    self.assertEqual(train.call_args.kwargs["device"], torch.device("cpu"))
                    self.assertIn("Training on cpu", output.getvalue())

    def test_device_options_are_exclusive_to_fit(self) -> None:
        for command in (
            ["freeze", "--device", "cpu"],
            ["view", "verify", "--device", "mps"],
            ["view2", "verify", "--device", "mps"],
            ["fit", "inspiration", "--device", "private-marker"],
        ):
            with (
                patch("sys.argv", ["run.py", "--root", ".", *command]),
                patch("sys.stderr", new_callable=StringIO) as errors,
                self.assertRaises(SystemExit) as exit_code,
            ):
                run.arguments()
            self.assertEqual(exit_code.exception.code, 2)
            self.assertNotIn("private-marker", errors.getvalue())

    def test_research_candidate_cannot_be_installed_even_with_a_stray_contract(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "view-v2.json").write_text("{}")
            with (
                patch("sys.argv", ["run.py", "--root", folder, "view2", "install"]),
                patch("sys.stderr", new_callable=StringIO),
                self.assertRaises(SystemExit) as exit_code,
            ):
                run.arguments()
            self.assertEqual(exit_code.exception.code, 2)

    def test_closed_comparison_stops_before_reading_a_run_or_loading_weights(self) -> None:
        with TemporaryDirectory() as folder:
            args = ["run.py", "--root", folder, "view2", "evaluate", "--baseline", folder]
            with (
                patch("sys.argv", args),
                patch("os.umask"),
                patch("sys.stderr", new_callable=StringIO) as errors,
                patch("artifact.read_file", side_effect=AssertionError("read a run")),
            ):
                self.assertEqual(run.main(), 1)
                self.assertIn(Reason.ARCHIVED_EVALUATION.value, errors.getvalue())
                self.assertEqual(list(Path(folder).iterdir()), [])

    def test_audit_reports_cross_collection_counts_without_record_details(self) -> None:
        def index(_: ZipFile, task: Task) -> list[data.Sample]:
            split: Split = "train" if task == "rotation" else "test"
            return [
                data.Sample(task, "private-marker", "private-marker", split, positive=False, sex="")
            ]

        with TemporaryDirectory() as folder:
            image = BytesIO()
            Image.fromarray(probe.pattern(512, 512)).save(image, format="PNG")
            for dataset in data.RELEASES.values():
                with ZipFile(Path(folder) / dataset.name, "w") as archive:
                    archive.writestr("private-marker", image.getvalue())
            with (
                patch.dict(data.RELEASES, generated_releases(Path(folder))),
                patch.object(data, "index", side_effect=index),
                patch("sys.argv", ["run.py", "--root", folder, "audit"]),
                patch("sys.stdout", new_callable=StringIO) as output,
                patch("os.umask"),
            ):
                self.assertEqual(run.main(), 0)
            self.assertNotIn("private-marker", output.getvalue())
            header, report = output.getvalue().split("\n", 1)
            self.assertIn("1 train/test", header)
            counts = json.loads(report)
            self.assertEqual(counts["rotation"]["train"]["images"], 0)
            self.assertEqual(counts["inspiration"]["test"]["images"], 1)

    def test_invalid_command_does_not_echo_an_accidental_path(self) -> None:
        with (
            patch("sys.argv", ["private-marker.py", "--root", ".", "private-marker"]),
            patch("sys.stderr", new_callable=StringIO) as errors,
            patch("os.umask"),
            self.assertRaises(SystemExit) as exit_code,
        ):
            run.main()
        self.assertEqual(exit_code.exception.code, 2)
        self.assertNotIn("private-marker", errors.getvalue())

    def test_cli_errors_only_display_reviewed_messages(self) -> None:
        argv = ["run.py", "--root", "private-marker", "audit"]
        unexpected = type("private-marker", (Exception,), {})
        for failure in (ValueError("private-marker"), unexpected(), PipelineError(Reason.RUN_BUSY)):
            # Third-party code can attach details to the exception after construction.
            failure.args = ("private-marker",)
            with (
                self.subTest(kind=type(failure).__name__),
                patch("sys.argv", argv),
                patch("sys.stderr", new_callable=StringIO) as errors,
                patch.object(run, "execute", side_effect=failure),
                patch("os.umask"),
            ):
                self.assertEqual(run.main(), 1)
                output = errors.getvalue()
                self.assertNotIn("private-marker", output)
                if isinstance(failure, PipelineError):
                    self.assertIn("Run directory is busy", output)
                else:
                    self.assertIn("audit failed", output)

    def test_untyped_record_cannot_supply_a_public_error_message(self) -> None:
        with self.assertRaises(TypeError):
            PipelineError(json.loads('"private-marker"'))
