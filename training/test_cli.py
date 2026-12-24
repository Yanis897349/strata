"""Check that CLI messages report aggregate results and safe failures."""

import json
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

import data
import probe
import run
from contract import Split, Task
from errors import PipelineError, Reason


class CommandLine(unittest.TestCase):
    def test_audit_reports_cross_collection_counts_without_record_details(self) -> None:
        def index(_: Path, task: Task) -> list[data.Sample]:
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
