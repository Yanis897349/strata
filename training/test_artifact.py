"""Exercise run storage and installation with only the standard library."""

import subprocess
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import artifact
from contract import CONTRACT
from view import contract as view


class Storage(unittest.TestCase):
    def test_installing_a_view_export_is_independent_of_the_quality_export(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            export = view.load().export
            source = root / export.filename
            source.write_bytes(b"synthetic")
            pin = replace(export, sha256=sha256(source.read_bytes()).hexdigest())
            target = root / "local"
            target.mkdir(mode=0o700)
            (target / CONTRACT.export.filename).write_bytes(b"existing")
            artifact.install(source, target, pin)
            artifact.install(source, target, pin)
            self.assertEqual((target / pin.filename).read_bytes(), b"synthetic")
            self.assertEqual((target / CONTRACT.export.filename).read_bytes(), b"existing")

    def test_private_workdir_cannot_be_created_inside_any_checkout(self) -> None:
        with self.assertRaises(ValueError):
            artifact.private_directory(Path(__file__).parent)
        with TemporaryDirectory() as folder:
            repo = Path(folder)
            (repo / ".git").touch()  # a worktree can use a file
            with self.assertRaises(ValueError):
                artifact.private_directory(repo / "run")
            self.assertFalse((repo / "run").exists())

    def test_install_refuses_changed_bytes_or_a_different_existing_model(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "generated"
            source.write_bytes(b"example")
            reviewed = replace(CONTRACT.export, sha256=sha256(source.read_bytes()).hexdigest())
            target = root / "local"
            artifact.install(source, target, reviewed)
            artifact.install(source, target, reviewed)
            (target / CONTRACT.export.filename).write_bytes(b"other")
            with self.assertRaises(FileExistsError):
                artifact.install(source, target, reviewed)
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                artifact.install(source, target, reviewed)
            self.assertEqual((target / CONTRACT.export.filename).read_bytes(), b"other")

    def test_installer_checks_the_export_with_only_the_standard_library(self) -> None:
        script = Path(__file__).with_name("run.py").resolve()
        for pin, command in (
            (CONTRACT.export, ("install",)),
            (view.load().export, ("view", "install")),
        ):
            with self.subTest(command=command), TemporaryDirectory() as folder:
                root = Path(folder)
                (root / pin.filename).write_bytes(b"unreviewed")
                # -S keeps the training environment's site-packages off the import path.
                result = subprocess.run(
                    [sys.executable, "-EBS", script, "--root", root, *command],
                    cwd=root,
                    env={"HOME": folder},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 1)
                self.assertEqual(
                    result.stderr.strip(), f"{command[0]} stopped. Unrecognized export."
                )
                self.assertFalse((root / ".strata").exists())

    def test_concurrent_run_stops_before_any_work_and_releases_on_failure(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(KeyboardInterrupt), artifact.exclusive(root):
                with self.assertRaisesRegex(ValueError, "busy"), artifact.exclusive(root):
                    self.fail("second writer was admitted")
                raise KeyboardInterrupt
            with artifact.exclusive(root):
                self.assertEqual(list(root.iterdir()), [])

    def test_install_does_not_follow_a_link_or_write_into_a_checkout(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, other = root / "source", root / "other"
            source.write_bytes(b"generated")
            other.mkdir(mode=0o700)
            link = root / "models"
            link.symlink_to(other, target_is_directory=True)
            reviewed = replace(CONTRACT.export, sha256=sha256(source.read_bytes()).hexdigest())
            for target in (link, link / "nested", link / "a" / "b"):
                with self.assertRaises(ValueError):
                    artifact.install(source, target, reviewed)
            self.assertFalse(list(other.iterdir()))
            (other / ".git").mkdir()
            with self.assertRaises(ValueError):
                artifact.install(source, other / "nested", reviewed)
            self.assertFalse((other / "nested").exists())

    def test_interrupted_pair_only_accepts_identical_bytes_and_commits_once(self) -> None:
        with TemporaryDirectory() as folder:
            first, final = Path(folder) / "graph", Path(folder) / "record"
            artifact.publish(first, b"graph")
            with self.assertRaises(FileExistsError):
                artifact.publish_pair(first, b"other", final, b"record")
            self.assertFalse(final.exists())
            artifact.publish_pair(first, b"graph", final, b"record")
            with self.assertRaises(FileExistsError):
                artifact.publish_pair(first, b"graph", final, b"different")
            self.assertEqual(first.read_bytes(), b"graph")
            self.assertEqual(final.read_bytes(), b"record")
