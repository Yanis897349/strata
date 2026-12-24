"""Exercise run storage and installation with only the standard library."""

import subprocess
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import artifact
from contract import CONTRACT


class Storage(unittest.TestCase):
    def test_private_workdir_cannot_be_created_inside_another_checkout(self) -> None:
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
            reviewed = replace(CONTRACT, sha256=sha256(source.read_bytes()).hexdigest())
            target = root / "local"
            with patch.object(artifact, "CONTRACT", reviewed):
                artifact.install(source, target)
                artifact.install(source, target)
                (target / CONTRACT.filename).write_bytes(b"other")
                with self.assertRaises(FileExistsError):
                    artifact.install(source, target)
                source.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    artifact.install(source, target)
                self.assertEqual((target / CONTRACT.filename).read_bytes(), b"other")

    def test_installer_checks_the_export_with_only_the_standard_library(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / CONTRACT.filename).write_bytes(b"unreviewed")
            # -S keeps the training environment's site-packages off the import path.
            script = Path(__file__).with_name("run.py").resolve()
            result = subprocess.run(
                [sys.executable, "-EBS", script, "--root", root, "install"],
                cwd=root,
                env={"HOME": folder},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stderr.strip(), "install stopped. Unrecognized export.")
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
            reviewed = replace(CONTRACT, sha256=sha256(source.read_bytes()).hexdigest())
            with patch.object(artifact, "CONTRACT", reviewed):
                for target in (link, link / "nested", link / "a" / "b"):
                    with self.assertRaises(ValueError):
                        artifact.install(source, target)
                self.assertFalse(list(other.iterdir()))
                (other / ".git").mkdir()
                with self.assertRaises(ValueError):
                    artifact.install(source, other / "nested")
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
